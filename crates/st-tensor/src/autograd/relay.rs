// SPDX-License-Identifier: AGPL-3.0-or-later

//! Keep relay cotangents sparse in source rows. Visit each node in reverse
//! topological order, combining ordinary and relay edges BEFORE applying its
//! Jacobian. Rounding an observable gradient must not round its continuation.

use super::{validate_finite_tensor, AutogradOperation as Op, AutogradTensor as Node};
use crate::{choice_sum::Sum, Layout, PureResult, Tensor, TensorError};
use std::collections::{BTreeMap, HashMap, HashSet};

mod dense;
use dense::Dense;

type Rows = BTreeMap<usize, Vec<Sum>>;

#[derive(Default)]
pub(super) struct RelayEdges {
    scope: HashSet<u64>,
    pending: HashMap<u64, Rows>,
    dense: HashMap<u64, Dense>,
}

fn row_map(op: &Op) -> bool {
    matches!(
        op,
        Op::Add { .. }
            | Op::Sub { .. }
            | Op::Hadamard { .. }
            | Op::AddRow { .. }
            | Op::GatherRows { .. }
            | Op::Scale { .. }
            | Op::Relu { .. }
            | Op::Gelu { .. }
            | Op::RowSoftmax { .. }
            | Op::RowEntmax15 { .. }
            | Op::RowLogSoftmax { .. }
    )
}

fn add_row(dst: &mut Rows, index: usize, values: &[Sum]) {
    let row = dst
        .entry(index)
        .or_insert_with(|| vec![Sum::default(); values.len()]);
    for (a, v) in row.iter_mut().zip(values) {
        a.join_pending(v, 1.);
    }
}

fn materialize(node: &Node, rows: &Rows, dense: &Dense) -> PureResult<Tensor> {
    let (n, d) = node.shape();
    let mut data = vec![0.; n * d];
    // A dense ordinary edge (e.g. table.sum()) must not turn a sparse
    // gather into a heap allocation for every element of the table.
    let mut scratch = Sum::default();
    for (i, dst) in data.chunks_exact_mut(d).enumerate() {
        let sparse = rows.get(&i);
        if sparse.is_none() && dense.is_empty() {
            continue;
        }
        for (j, v) in dst.iter_mut().enumerate() {
            scratch.clear();
            if let Some(row) = sparse {
                scratch.join_pending(&row[j], 1.);
            }
            dense.accumulate(i * d + j, &mut scratch);
            let grad = scratch.rounded_f32();
            *v = if grad == 0. { 0. } else { grad };
        }
    }
    let grad = Tensor::from_vec(n, d, data)?;
    validate_finite_tensor("autograd_shared_gradient", &grad)?;
    Ok(grad)
}

impl RelayEdges {
    // Choosing one VJP target can prune work but must not change which
    // paths share a precision boundary. Use the full trainable graph here.
    pub(super) fn new(topology: &[Node]) -> Self {
        let mut state = Self::default();
        for node in topology {
            if let Op::ChoiceRelay { keys, routes } = &node.node.operation {
                for parent in [keys, routes].into_iter().filter(|n| n.requires_grad()) {
                    state.scope.insert(parent.id());
                }
            }
        }
        if state.scope.is_empty() {
            return state;
        }
        // Include ordinary sibling paths too. Rounding just one side of
        // e.g. scale(x) - scale(x) can create a gradient out of nothing.
        let mut edges = HashMap::<u64, Vec<u64>>::new();
        for node in topology {
            let op = &node.node.operation;
            if row_map(op) && node.requires_grad() {
                for parent in op.parents().iter().filter(|n| n.requires_grad()) {
                    edges.entry(parent.id()).or_default().push(node.id());
                    edges.entry(node.id()).or_default().push(parent.id());
                }
            }
        }
        let mut todo = state.scope.iter().copied().collect::<Vec<_>>();
        while let Some(id) = todo.pop() {
            if let Some(neighbors) = edges.get(&id) {
                for &other in neighbors {
                    if state.scope.insert(other) {
                        todo.push(other);
                    }
                }
            }
        }
        state
    }

    pub(super) fn backward(
        &mut self,
        keys: &Node,
        routes: &Node,
        upstream: &Tensor,
        needed: &dyn Fn(&Node) -> bool,
    ) -> PureResult<Vec<(Node, Tensor)>> {
        let grads =
            keys.value()
                .relay_pullback(routes.value(), upstream, needed(keys), needed(routes))?;
        if let Some(keys_grad) = grads.keys {
            let dst = self.pending.entry(keys.id()).or_default();
            for (i, row) in keys_grad.cells.chunks_exact(keys.shape().1).enumerate() {
                add_row(dst, i, row);
            }
        }
        if let Some(route_grad) = grads.routes {
            add_row(self.pending.entry(routes.id()).or_default(), 0, &route_grad);
        }
        Ok(Vec::new())
    }

    // Ordinary consumers at a shared node must use exactly the same accumulator.
    pub(super) fn accumulate(&mut self, node: &Node, gradient: &Tensor) -> PureResult<bool> {
        if !self.scope.contains(&node.id()) {
            return Ok(false);
        }
        if node.shape() != gradient.shape() {
            return Err(TensorError::ShapeMismatch {
                left: gradient.shape(),
                right: node.shape(),
            });
        }
        validate_finite_tensor("autograd_backward_gradient", gradient)?;
        let values = gradient.to_layout(Layout::RowMajor)?;
        let rows = self.pending.entry(node.id()).or_default();
        let (n, width) = node.shape();
        // A single selected row can reach many pending siblings before
        // any is visited. Do not retain a table per sibling. Count only
        // up to the point where a dense plane costs less than sparse rows.
        let limit = n / 16;
        let live = || {
            values
                .data()
                .chunks_exact(width)
                .enumerate()
                .filter(|(_, row)| row.iter().any(|&v| v != 0.))
        };
        let dense = self.dense.entry(node.id()).or_default();
        if limit > 0 && live().take(limit + 1).count() <= limit {
            for (i, row) in live() {
                let dst = rows.entry(i).or_insert_with(|| vec![Sum::default(); width]);
                for (sum, &x) in dst.iter_mut().zip(row) {
                    sum.add(f64::from(x));
                }
            }
        } else {
            dense.add(values.data());
        }
        if limit > 0 && rows.len() > limit {
            dense.promote(values.len(), rows);
        }
        Ok(true)
    }

    pub(super) fn visit(
        &mut self,
        node: &Node,
        target: Option<u64>,
        needed: &dyn Fn(&Node) -> bool,
        gradients: &mut HashMap<u64, Tensor>,
    ) -> PureResult<bool> {
        let Some(mut rows) = self.pending.remove(&node.id()) else {
            return Ok(false);
        };
        let op = &node.node.operation;
        let selected = target == Some(node.id());
        let mut dense = self.dense.remove(&node.id()).unwrap_or_default();
        // Repeated Add/Sub can amplify even an ordinary seed without a
        // product. Transfer extreme values to the exact pending-row path
        // before any further doubling can overflow a compact plane.
        if dense.needs_row_join() {
            dense.expand(node.shape(), &mut rows);
            dense = Dense::default();
        }
        if target.is_none() || selected || !row_map(op) {
            gradients.insert(node.id(), materialize(node, &rows, &dense)?);
        } else {
            dense.validate_combined(&rows, node.shape())?;
        }
        if selected {
            return Ok(true);
        }
        if row_map(op)
            && !matches!(
                op,
                Op::AddRow { .. }
                    | Op::Add { .. }
                    | Op::Sub { .. }
                    | Op::Relu { .. }
                    | Op::Hadamard { .. }
            )
        {
            dense.expand(node.shape(), &mut rows);
        }
        match op {
            Op::Hadamard { lhs, rhs } => {
                for (parent, factor) in [(lhs, rhs), (rhs, lhs)] {
                    if !needed(parent) {
                        continue;
                    }
                    let factor = factor.value().to_layout(Layout::RowMajor)?;
                    let dst = self.pending.entry(parent.id()).or_default();
                    self.dense
                        .entry(parent.id())
                        .or_default()
                        .merge_product(dst, &dense, &rows, &factor)?;
                }
            }
            Op::Add { lhs, rhs } | Op::Sub { lhs, rhs } => {
                let sign = if matches!(op, Op::Sub { .. }) {
                    -1.
                } else {
                    1.
                };
                for (parent, scale) in [(lhs, 1.), (rhs, sign)] {
                    if !needed(parent) {
                        continue;
                    }
                    let dst = self.pending.entry(parent.id()).or_default();
                    for (&i, row) in &rows {
                        let out = dst
                            .entry(i)
                            .or_insert_with(|| vec![Sum::default(); row.len()]);
                        for (v, g) in out.iter_mut().zip(row) {
                            v.join_pending(g, scale);
                        }
                    }
                    self.dense
                        .entry(parent.id())
                        .or_default()
                        .merge_signed(&dense, scale);
                }
            }
            Op::AddRow { input, bias } => {
                if needed(bias) {
                    let dst = self.pending.entry(bias.id()).or_default();
                    for row in rows.values() {
                        add_row(dst, 0, row);
                    }
                    // The input Jacobian is identity. Only the single
                    // broadcast row needs a wide dense reduction.
                    let width = bias.shape().1;
                    if !dense.is_empty() {
                        let sum = dst.entry(0).or_insert_with(|| vec![Sum::default(); width]);
                        dense.add_bias(node.shape().0, sum);
                    }
                }
                if needed(input) {
                    let dst = self.pending.entry(input.id()).or_default();
                    for (i, row) in &rows {
                        add_row(dst, *i, row);
                    }
                    self.dense.entry(input.id()).or_default().merge(dense);
                }
            }
            Op::GatherRows { input, indices } => {
                let dst = self.pending.entry(input.id()).or_default();
                for (i, row) in &rows {
                    add_row(dst, indices[*i], row);
                }
            }
            _ if row_map(op) => {
                let parent = transform(op, &mut rows)?;
                if matches!(op, Op::Relu { .. }) && !dense.is_empty() {
                    let x = parent.value().to_layout(Layout::RowMajor)?;
                    self.dense
                        .entry(parent.id())
                        .or_default()
                        .merge_open(&dense, x.data());
                }
                let dst = self.pending.entry(parent.id()).or_default();
                for (i, row) in &rows {
                    add_row(dst, *i, row);
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

// For a row-local operator use the actual logical row, even across a
// permutation or repeated gather. Relay rows have at most 64 columns.
fn transform<'a>(op: &'a Op, rows: &mut Rows) -> PureResult<&'a Node> {
    // An absorbing derivative (e.g. a closed ReLU) is not evidence that
    // the incoming row was representable.
    if let Some(value) = rows
        .values()
        .flatten()
        .map(Sum::total)
        .find(|v| !v.is_finite())
    {
        return Err(TensorError::NonFiniteValue {
            label: "relay incoming row adjoint",
            value: value as f32,
        });
    }
    let (parent, values) = match op {
        Op::Scale { input, factor } => {
            for g in rows.values_mut().flatten() {
                let v = std::mem::take(g);
                g.add_scaled(&v, f64::from(*factor));
                if !g.total().is_finite() {
                    return Err(TensorError::NonFiniteValue {
                        label: "relay scale gradient",
                        value: g.total() as f32,
                    });
                }
            }
            return Ok(input);
        }
        Op::Relu { input } | Op::RowEntmax15 { input } | Op::RowLogSoftmax { input } => {
            (input, input.value().to_layout(Layout::RowMajor)?)
        }
        Op::Gelu { input } => {
            let (n, d) = input.shape();
            let seed = Tensor::from_vec(n, d, vec![1.; n * d])?;
            (
                input,
                input
                    .value()
                    .gelu_backward(&seed)?
                    .to_layout(Layout::RowMajor)?,
            )
        }
        Op::RowSoftmax {
            input,
            probabilities,
        } => (input, probabilities.to_layout(Layout::RowMajor)?),
        _ => unreachable!("only unary row maps reach this path"),
    };
    let width = parent.shape().1;
    let mut work = Vec::new();
    for (&i, row) in rows.iter_mut() {
        let x = &values.data()[i * width..(i + 1) * width];
        if matches!(op, Op::Relu { .. } | Op::Gelu { .. }) {
            for (g, &v) in row.iter_mut().zip(x) {
                if matches!(op, Op::Gelu { .. }) {
                    let seed = std::mem::take(g);
                    g.add_scaled(&seed, f64::from(v));
                } else if v <= 0. {
                    g.clear();
                }
            }
            continue;
        }
        let weights = match op {
            Op::RowSoftmax { .. } => x
                .iter()
                .map(|&v| Sum::from(f64::from(v)))
                .collect::<Vec<_>>(),
            Op::RowLogSoftmax { .. } => {
                let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                x.iter()
                    .map(|&v| Sum::from((f64::from(v) - f64::from(max)).exp()))
                    .collect()
            }
            Op::RowEntmax15 { .. } => {
                let (pivot, least) = crate::entmax::roots(x, &mut work);
                x.iter()
                    .zip(&work)
                    .map(|(&v, &r)| {
                        let mut weight = Sum::default();
                        if r > 0. {
                            weight.add(0.5 * f64::from(v));
                            weight.add(-pivot);
                            weight.add(least);
                        }
                        weight
                    })
                    .collect()
            }
            _ => unreachable!(),
        };
        let mut mass = Sum::default();
        let mut dot = Sum::default();
        let log = matches!(op, Op::RowLogSoftmax { .. });
        for (g, w) in row.iter().zip(&weights) {
            mass.add_scaled(w, 1.);
            if log {
                dot.add_scaled(g, 1.);
            } else {
                dot.add_product_sum(g, w);
            }
        }
        if !dot.total().is_finite() {
            return Err(TensorError::NonFiniteValue {
                label: "relay row adjoint",
                value: dot.total() as f32,
            });
        }
        let denominator = if matches!(op, Op::RowSoftmax { .. }) {
            mass.product(&mass)
        } else {
            mass.clone()
        };
        for (g, w) in row.iter_mut().zip(weights) {
            let leading = mass.product(g);
            let numerator = if log {
                leading.difference(&dot.product(&w))
            } else {
                leading.difference(&dot).product(&w)
            };
            *g = numerator.divided_by(&denominator);
            if !g.total().is_finite() {
                return Err(TensorError::NonFiniteValue {
                    label: "relay row gradient",
                    value: g.total() as f32,
                });
            }
        }
    }
    Ok(parent)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_branch(x: &Node) -> Node {
        let offset = Node::constant(Tensor::from_vec(3, 3, vec![1.; 9]).unwrap()).unwrap();
        let routes =
            Node::constant(Tensor::from_vec(1, 6, vec![1., 0., 0., 0., 0., 0.]).unwrap()).unwrap();
        x.add(&offset).unwrap().choice_relay(&routes).unwrap()
    }
    fn product_chain(x: &Node, exponent: i32) -> Node {
        let factor =
            Node::constant(Tensor::from_vec(3, 3, vec![2f32.powi(exponent); 9]).unwrap()).unwrap();
        (0..9).fold(x.clone(), |input, _| input.hadamard(&factor).unwrap())
    }
    fn first_entry() -> Tensor {
        let mut g = Tensor::zeros(3, 3).unwrap();
        g.data_mut()[0] = 1.;
        g
    }
    #[test]
    fn layout_gate_dense_and_sparse_product_tails_agree() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let z = product_chain(&x, 120);
        let a = product_chain(&z, -120).scale(1.).unwrap();
        let b = product_chain(&z, -120);
        let y = a.sub(&b).unwrap().add(&identity_branch(&x)).unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry()).unwrap();
        y.backward_with_grad(&first_entry()).unwrap();
        assert_eq!((dx.data()[0], x.grad().unwrap().data()[0]), (0., 0.));
    }
    // Product gradients entering a join may straddle both ends of
    // binary64's range even when every input and forward value is zero.
    fn large_branch(x: &Node, last: f32) -> Node {
        let mul = |v: &Node, k: f32| {
            v.hadamard(&Node::constant(Tensor::from_vec(3, 3, vec![k; 9]).unwrap()).unwrap())
                .unwrap()
        };
        let v = (0..8).fold(x.clone(), |out, _| mul(&out, 2f32.powi(120)));
        mul(&v, last)
    }

    #[test]
    fn layout_gate_partial_dense_sum_does_not_decide_range() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let r = x.relu().unwrap();
        for split in [false, true] {
            let a = 3. * 2f32.powi(62);
            let neg = large_branch(&r, -a);
            let neg = if split { neg.scale(1.).unwrap() } else { neg };
            let u = large_branch(&r, a)
                .add(&large_branch(&r, a))
                .unwrap()
                .add(&neg)
                .unwrap();
            let y = u.add(&identity_branch(&x)).unwrap();
            let dx = y.vector_jacobian_product(&x, &first_entry()).unwrap();
            assert_eq!(dx.data(), &[0.; 9]);
        }
    }

    #[test]
    fn layout_gate_exact_range_includes_product_tail() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let r = x.relu().unwrap();
        let a = large_branch(&r, 3. * 2f32.powi(62));
        let b = large_branch(&r, 512.);
        let tiny = product_chain(&r, -120);
        let sparse = a.add(&b).unwrap().add(&tiny).unwrap().scale(1.).unwrap();
        let dense = large_branch(&r, 2f32.powi(62))
            .add(&large_branch(&r, -1536.))
            .unwrap();
        let y = dense
            .add(&sparse)
            .unwrap()
            .add(&identity_branch(&x))
            .unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry());
        assert!(
            matches!(dx, Err(TensorError::NonFiniteValue { .. })),
            "{dx:?}"
        );
    }

    #[test]
    fn layout_gate_limit_accounts_for_dense_correction_at_the_same_cell() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let r = x.relu().unwrap();
        let a = large_branch(&r, 3. * 2f32.powi(62));
        let b = large_branch(&r, 512.);
        let tiny = product_chain(&r, -120);
        let sparse = a.add(&b).unwrap().add(&tiny).unwrap().scale(1.).unwrap();
        let dense = large_branch(&r, 2f32.powi(62))
            .add(&large_branch(&r, -2560.))
            .unwrap();
        let edge = dense.add(&sparse).unwrap();
        let y = edge.sub(&r).unwrap().add(&identity_branch(&x)).unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry()).unwrap();
        // The relay produces the identity *matrix* independently of the
        // keys. Only an explicit direct path from x should pass the seed.
        assert_eq!(dx.data(), &[0.; 9]);
        let direct = y
            .add(&x)
            .unwrap()
            .vector_jacobian_product(&x, &first_entry())
            .unwrap();
        assert_eq!(direct.data(), first_entry().data());
        let broadcast = Tensor::from_vec(3, 3, vec![1.; 9]).unwrap();
        let direct = y
            .add(&x)
            .unwrap()
            .vector_jacobian_product(&x, &broadcast)
            .unwrap();
        assert_eq!(direct.data(), broadcast.data());
        let bad = edge.add(&identity_branch(&x)).unwrap();
        assert!(matches!(
            bad.vector_jacobian_product(&x, &first_entry()),
            Err(TensorError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn layout_gate_repeated_doubling_after_mixed_cancellation() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let mut path = vec![x.clone()];
        for i in 0..1100 {
            path.push(path[i].add(&path[i]).unwrap());
        }
        let d = &path[1100];
        let y = identity_branch(&x)
            .add(&d.sub(&d.scale(1.).unwrap()).unwrap())
            .unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry()).unwrap();
        assert_eq!(dx.data(), &[0.; 9]);
        drop(y);
        while path.pop().is_some() {}
    }

    #[test]
    fn layout_gate_doubling_dense_seeds_can_cancel_before_relu() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let r = x.relu().unwrap();
        let mut path = vec![r.clone()];
        for i in 0..1024 {
            path.push(path[i].add(&path[i]).unwrap());
        }
        let corrected = path[1024]
            .sub(&large_branch(&r, 2048.))
            .unwrap()
            .add(&identity_branch(&x))
            .unwrap();
        for seed in [first_entry(), Tensor::from_vec(3, 3, vec![1.; 9]).unwrap()] {
            let dx = corrected.vector_jacobian_product(&x, &seed).unwrap();
            assert_eq!(dx.data(), &[0.; 9]);
            let too_large = corrected.add(&r).unwrap();
            assert!(matches!(
                too_large.vector_jacobian_product(&x, &seed),
                Err(TensorError::NonFiniteValue { .. })
            ));
        }
        drop(corrected);
        while path.pop().is_some() {}
    }

    #[test]
    fn layout_gate_one_dense_product_can_recover_the_entire_tail() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let y = product_chain(&product_chain(&x, 120), -120)
            .add(&identity_branch(&x))
            .unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry()).unwrap();
        assert_eq!(dx.data(), first_entry().data());
        y.backward_with_grad(&first_entry()).unwrap();
        assert_eq!(x.grad().unwrap().data(), first_entry().data());
    }

    #[test]
    fn layout_gate_mask_cannot_hide_overflow_when_finite_products_meet() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let r = x.relu().unwrap();
        let u = product_chain(&r, 120).add(&product_chain(&r, 120)).unwrap();
        let y = u
            .add(&u.scale(2.).unwrap())
            .unwrap()
            .add(&identity_branch(&x))
            .unwrap();
        let seed = first_entry().scale(2f32.powi(-58)).unwrap();
        let dx = y.vector_jacobian_product(&x, &seed);
        assert!(y.backward_with_grad(&seed).is_err());
        assert!(r.grad().is_none());
        assert!(
            matches!(dx, Err(TensorError::NonFiniteValue { .. })),
            "{dx:?}"
        );
        assert!(x.grad().is_none());
    }

    #[test]
    fn layout_gate_mask_cannot_hide_a_dense_product_overflow() {
        let x = Node::variable(Tensor::zeros(3, 3).unwrap()).unwrap();
        let y = product_chain(&x.relu().unwrap(), 120)
            .add(&identity_branch(&x))
            .unwrap();
        let dx = y.vector_jacobian_product(&x, &first_entry());
        assert!(
            matches!(dx, Err(TensorError::NonFiniteValue { .. })),
            "{dx:?}"
        );
        assert!(x.grad().is_none());
    }

    #[test]
    fn layout_gate_hadamard_and_scale_cancel_on_identity_relay() {
        let x = Node::variable(Tensor::from_vec(3, 3, vec![1.; 9]).unwrap()).unwrap();
        let factor = Node::constant(Tensor::from_vec(3, 3, vec![1.5; 9]).unwrap()).unwrap();
        let routes =
            Node::constant(Tensor::from_vec(1, 6, vec![1., 0., 0., 0., 0., 0.]).unwrap()).unwrap();
        let a = x.scale(1.5).unwrap();
        let b = x.hadamard(&factor).unwrap();
        let y = a
            .sub(&b)
            .unwrap()
            .add(&a.choice_relay(&routes).unwrap())
            .unwrap();
        let mut seed = Tensor::zeros(3, 3).unwrap();
        seed.data_mut()[0] = 16_777_214.;
        let vjp = y
            .local_gradients(&y.topological_order(), &seed, Some(x.id()))
            .unwrap();
        y.backward_with_grad(&seed).unwrap();
        assert_eq!(
            (x.grad().unwrap().data()[0], vjp[&x.id()].data()[0]),
            (0., 0.)
        );
    }

    #[test]
    fn dense_residues_from_disjoint_sparse_collisions_share_a_plane() {
        let n = 512;
        let table = Node::variable(Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap()).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.insert(table.id());
        let mut feed = |v| {
            assert!(edges
                .accumulate(&table, &Tensor::from_vec(n, 3, v).unwrap())
                .unwrap());
        };
        let large = 2f32.powi(120);
        feed([large, 1., 1.].repeat(n));
        for batch in 0..16 {
            let mut s = vec![0.; n * 3];
            for i in batch * (n / 16)..(batch + 1) * (n / 16) {
                s[i * 3] = 1.;
            }
            feed(s);
        }
        assert!(edges.pending[&table.id()].len() <= n / 16);
        assert_eq!(edges.dense[&table.id()].plane_count(), 2);
        edges
            .accumulate(
                &table,
                &Tensor::from_vec(n, 3, [-large, 0., 0.].repeat(n)).unwrap(),
            )
            .unwrap();
        let mut map = HashMap::new();
        edges.visit(&table, None, &|_| true, &mut map).unwrap();
        assert_eq!(map[&table.id()].data(), vec![1.; n * 3]);
    }

    #[test]
    fn successive_sparse_collisions_cannot_expand_an_existing_plane() {
        let n = 512;
        let table = Node::variable(Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap()).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.insert(table.id());
        let mut feed = |v| {
            assert!(edges
                .accumulate(&table, &Tensor::from_vec(n, 3, v).unwrap())
                .unwrap());
        };
        let mut dense = vec![1.; n * 3];
        dense[0] = 2f32.powi(120);
        feed(dense);
        for exp in [60, 0, -60, -120] {
            let mut s = vec![0.; n * 3];
            s[0] = 2f32.powi(exp);
            feed(s);
            let mut many = vec![0.; n * 3];
            for i in 1..=n / 16 {
                many[i * 3] = 1.;
            }
            feed(many);
        }
        for exp in [120, 60, 0, -60] {
            let mut s = vec![0.; n * 3];
            s[0] = -2f32.powi(exp);
            feed(s);
        }
        assert_eq!(edges.dense[&table.id()].plane_count(), 1);
        let mut map = HashMap::new();
        edges.visit(&table, None, &|_| true, &mut map).unwrap();
        let grad = map[&table.id()].data();
        assert_eq!(grad[0], 2f32.powi(-120));
        assert_eq!(grad[3], 5.);
    }

    #[test]
    fn dense_promotion_preserves_the_sparse_exception_across_the_threshold() {
        let n = 512;
        let table = Node::variable(Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap()).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.insert(table.id());
        let mut dense = vec![1.; n * 3];
        dense[0] = 0.;
        let feed = |edges: &mut RelayEdges, v| {
            assert!(edges
                .accumulate(&table, &Tensor::from_vec(n, 3, v).unwrap())
                .unwrap());
        };
        feed(&mut edges, dense);
        for exponent in [120, 60, 0, -60, -120] {
            let mut s = vec![0.; n * 3];
            s[0] = 2f32.powi(exponent);
            feed(&mut edges, s);
        }
        let mut other = vec![0.; n * 3];
        for i in 1..=n / 16 {
            other[3 * i] = i as f32;
        }
        feed(&mut edges, other);
        assert_eq!(edges.dense[&table.id()].plane_count(), 1);
        for exponent in [120, 60, 0, -60] {
            let mut s = vec![0.; n * 3];
            s[0] = -2f32.powi(exponent);
            feed(&mut edges, s);
        }
        let mut map = HashMap::new();
        edges.visit(&table, None, &|_| true, &mut map).unwrap();
        let grad = map[&table.id()].data();
        assert_eq!(grad[0], 2f32.powi(-120));
        for i in 1..=n / 16 {
            assert_eq!(grad[3 * i], (i + 1) as f32);
        }
    }

    #[test]
    fn sparse_residuals_do_not_multiply_dense_planes() {
        let n = 512;
        let table = Node::variable(Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap()).unwrap();
        let mut seeds = vec![];
        for exponent in [120, 60, 0, -60, -120] {
            let mut values = vec![if exponent == 120 { 1. } else { 0. }; n * 3];
            values[0] = 2f32.powi(exponent);
            seeds.push(Tensor::from_vec(n, 3, values).unwrap());
        }
        for _ in 0..2 {
            let mut edges = RelayEdges::default();
            edges.scope.insert(table.id());
            for seed in &seeds {
                assert!(edges.accumulate(&table, seed).unwrap());
            }
            assert_eq!(edges.dense[&table.id()].plane_count(), 1);
            assert_eq!(edges.pending[&table.id()].len(), 1);
            let mut map = HashMap::new();
            edges.visit(&table, None, &|_| true, &mut map).unwrap();
            let grad = map[&table.id()].data();
            assert_eq!(grad[0], 2f32.powi(120));
            assert!(grad[1..].iter().all(|&x| x == 1.));
            seeds.reverse();
        }
    }

    #[test]
    fn disjoint_sparse_seeds_promote_when_their_union_becomes_dense() {
        let n = 512;
        let table = Node::variable(Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap()).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.insert(table.id());
        for i in 0..16 {
            let mut values = vec![0.; n * 3];
            for (j, x) in values
                .iter_mut()
                .enumerate()
                .take((i + 1) * 3 * n / 16)
                .skip(i * 3 * n / 16)
            {
                *x = (j + 1) as f32;
            }
            assert!(edges
                .accumulate(&table, &Tensor::from_vec(n, 3, values).unwrap())
                .unwrap());
        }
        assert!(edges.pending[&table.id()].len() <= n / 16);
        assert_eq!(edges.dense[&table.id()].plane_count(), 1);
        let mut map = HashMap::new();
        edges.visit(&table, None, &|_| true, &mut map).unwrap();
        for (i, &v) in map[&table.id()].data().iter().enumerate() {
            assert_eq!(v, (i + 1) as f32);
        }
    }

    #[test]
    fn sparse_seeds_on_repeated_siblings_do_not_allocate_table_planes() {
        let n = 512;
        let mut table = vec![1.; n * 3];
        table[..9].copy_from_slice(&[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        let x = Node::variable(Tensor::from_vec(n, 3, table).unwrap()).unwrap();
        let routes =
            Node::constant(Tensor::from_vec(1, 6, vec![1., 0., 0., 0., 0., 0.]).unwrap()).unwrap();
        let branches = (0..24).map(|_| x.relu().unwrap()).collect::<Vec<_>>();
        let mut y = branches[0].clone();
        for b in branches.iter().skip(1).chain(&branches) {
            y = y.add(b).unwrap();
        }
        let keys = x.gather_rows(&[0, 1, 2]).unwrap();
        let loss = y
            .sum()
            .unwrap()
            .add(&keys.choice_relay(&routes).unwrap().sum().unwrap())
            .unwrap();
        let mut edges = RelayEdges::new(&loss.topological_order());
        let mut values = vec![0.; n * 3];
        values[3 * n - 1] = 2.;
        let seed = Tensor::from_vec(n, 3, values).unwrap();
        for b in branches.iter().chain(&branches) {
            assert!(edges.accumulate(b, &seed).unwrap());
        }
        let planes: usize = edges.dense.values().map(Dense::plane_count).sum();
        assert_eq!(planes, 0);
        assert_eq!(
            edges.pending.values().map(Rows::len).sum::<usize>(),
            branches.len()
        );
        let linear = y.dot(&Node::constant(seed.clone()).unwrap()).unwrap();
        let active = linear
            .add(&keys.choice_relay(&routes).unwrap().sum().unwrap())
            .unwrap();
        let selected = active
            .vector_jacobian_product(&x, &Tensor::from_vec(1, 1, vec![1.]).unwrap())
            .unwrap();
        assert_eq!(selected.data(), seed.scale(48.).unwrap().data());
    }

    #[test]
    fn repeated_dense_consumers_have_bounded_storage() {
        let n = 512;
        let ones = Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap();
        let table = Node::variable(ones.clone()).unwrap();
        let bias = Node::variable(Tensor::from_vec(1, 3, vec![0.; 3]).unwrap()).unwrap();
        let shifted = table.add_row(&bias).unwrap();
        let routes =
            Node::constant(Tensor::from_vec(1, 6, vec![1., 0., 0., 0., 0., 0.]).unwrap()).unwrap();
        let r = table
            .gather_rows(&[0, 1, 2])
            .unwrap()
            .choice_relay(&routes)
            .unwrap();
        let mut loss = r.sum().unwrap();
        let mut shifts = vec![];
        for _ in 0..24 {
            shifts.push(shifted.sum().unwrap());
            loss = loss.add(shifts.last().unwrap()).unwrap();
        }
        let mut edges = RelayEdges::new(&loss.topological_order());
        for _ in &shifts {
            assert!(edges.accumulate(&shifted, &ones).unwrap());
        }
        assert_eq!(edges.dense[&shifted.id()].plane_count(), 0);
        assert!(edges.pending[&shifted.id()].is_empty());
        let mut map = HashMap::new();
        edges.visit(&shifted, None, &|_| true, &mut map).unwrap();
        assert!(map[&shifted.id()].data().iter().all(|&x| x == 24.));
        loss.backward().unwrap();
        assert_eq!(bias.grad().unwrap().data(), &[24. * n as f32; 3]);
    }

    #[test]
    fn selected_intermediate_stops_before_dense_row_expansion() {
        let n = 512;
        let ones = Tensor::from_vec(n, 3, vec![1.; n * 3]).unwrap();
        let x = Node::variable(ones.clone()).unwrap();
        let a = x.relu().unwrap();
        let b = Node::variable(Tensor::from_vec(1, 3, vec![1.; 3]).unwrap()).unwrap();
        let shifted = a.add_row(&b).unwrap();
        let routes =
            Node::constant(Tensor::from_vec(1, 6, vec![1., 0., 0., 0., 0., 0.]).unwrap()).unwrap();
        let r = b
            .gather_rows(&[0, 0, 0])
            .unwrap()
            .choice_relay(&routes)
            .unwrap();
        let loss = shifted.sum().unwrap().add(&r.sum().unwrap()).unwrap();
        let mut edges = RelayEdges::new(&loss.topological_order());
        let target = Some(a.id());
        let mut map = HashMap::new();
        assert!(edges.accumulate(&shifted, &ones).unwrap());
        assert!(edges
            .visit(&shifted, target, &|n| n.id() == a.id(), &mut map)
            .unwrap());
        assert!(edges.pending[&a.id()].is_empty());
        assert!(edges.visit(&a, target, &|_| true, &mut map).unwrap());
        assert_eq!(map[&a.id()].data(), ones.data());
        assert!(edges.pending.is_empty());
    }

    #[test]
    fn dense_broadcast_contributions_stay_compact_through_to_leaf() {
        let n = 4096;
        let ones = Tensor::from_vec(n, 6, vec![1.; n * 6]).unwrap();
        let table = Node::variable(ones.clone()).unwrap();
        let bias = Node::variable(Tensor::from_vec(1, 6, vec![0.; 6]).unwrap()).unwrap();
        let shifted = table.add_row(&bias).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.extend([table.id(), shifted.id(), bias.id()]);
        assert!(edges.accumulate(&shifted, &ones).unwrap());
        assert_eq!(edges.pending[&shifted.id()].len(), 0);
        let mut map = HashMap::new();
        assert!(edges.visit(&shifted, None, &|_| true, &mut map).unwrap());
        assert_eq!(edges.pending[&table.id()].len(), 0);
        for node in [&table, &bias] {
            assert!(!edges.visit(node, None, &|_| true, &mut map).unwrap());
        }
        assert_eq!(map[&table.id()].data(), ones.data());
        assert_eq!(map[&bias.id()].data(), &[n as f32; 6]);
    }

    #[test]
    fn regression_dense_relu_does_not_expand_a_whole_table_to_sparse_rows() {
        let n = 4096;
        let v = Tensor::from_vec(n, 3, [1., 0., -1.].repeat(n)).unwrap();
        let table = Node::variable(v).unwrap();
        let gate = table.relu().unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.extend([table.id(), gate.id()]);
        let ones = Tensor::from_vec(n, 3, vec![1.; 3 * n]).unwrap();
        assert!(edges.accumulate(&gate, &ones).unwrap());
        let mut map = HashMap::new();
        assert!(edges.visit(&gate, None, &|_| true, &mut map).unwrap());
        assert!(edges.pending[&table.id()].is_empty());
        assert!(!edges.visit(&table, None, &|_| true, &mut map).unwrap());
        assert_eq!(map[&table.id()].data(), [1., 0., 0.].repeat(n));
    }

    #[test]
    fn dense_signed_zero_is_normalized_like_sparse_zero() {
        let zeros = Tensor::from_vec(1, 3, vec![-0.; 3]).unwrap();
        let table = Node::variable(zeros.clone()).unwrap();
        let mut dense = Dense::default();
        dense.add(zeros.data());
        let grad = materialize(&table, &Rows::default(), &dense).unwrap();
        assert!(grad.data().iter().all(|v| v.to_bits() == 0));
    }

    #[test]
    fn dense_leaf_contributions_do_not_expand_untouched_rows() {
        let n = 4096;
        let ones = Tensor::from_vec(n, 6, vec![1.; n * 6]).unwrap();
        let table = Node::variable(ones.clone()).unwrap();
        let mut edges = RelayEdges::default();
        edges.scope.insert(table.id());
        let big = 2.0_f32.powi(80);
        let rows = edges.pending.entry(table.id()).or_default();
        add_row(
            rows,
            n - 2,
            &std::array::from_fn::<_, 6, _>(|_| Sum::from(f64::from(big))),
        );
        for g in [&ones, &ones.scale(-big).unwrap()] {
            assert!(edges.accumulate(&table, g).unwrap());
        }
        assert_eq!(edges.pending[&table.id()].len(), 1);
        let mut map = HashMap::new();
        assert!(!edges.visit(&table, None, &|_| true, &mut map).unwrap());
        let grad = map[&table.id()].data();
        assert_eq!(&grad[(n - 2) * 6..(n - 1) * 6], &[1.; 6]);
        assert_eq!(&grad[(n - 1) * 6..], &[-big; 6]);
    }
}
