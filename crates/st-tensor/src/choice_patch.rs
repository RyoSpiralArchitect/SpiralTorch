// SPDX-License-Identifier: AGPL-3.0-or-later

//! A trainable mixture of *possible* writes to a categorical memory.
//!
//! Candidate permutations need not include the correct answer. They specify
//! allowed edits, not a teacher trajectory. Normalize each connected set of
//! IDs independently, or agreement in one set can steal mass from another.

use crate::{AutogradTensor, Layout, PureResult, Tensor, TensorError};
use serde::Deserialize;
use std::sync::Arc;

const MAX_SIZE: usize = 64;

mod boundary;
mod handoff;
pub use handoff::{ChoiceLedgerAxes, ChoiceLedgerSnapshot};

/// Two geometries for the same routes. Root normalizes a chordal mean of
/// square-root probabilities. Probability mixes ordinary probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoicePatchGeometry {
    Root,
    Probability,
}

impl<'de> Deserialize<'de> for ChoicePatchGeometry {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match String::deserialize(d)?.as_str() {
            "root" => Ok(Self::Root),
            "probability" => Ok(Self::Probability),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["root", "probability"],
            )),
        }
    }
}

/// Validated, immutable candidate maps. Inverse maps gather from old slots.
#[derive(Clone, Debug)]
pub struct ChoicePatch {
    sources: Vec<Vec<usize>>,
    components: Vec<Vec<usize>>,
    geometry: ChoicePatchGeometry,
    write_mask: Option<Arc<[bool]>>,
}

/// Persistent state with an immutable per-row write policy. This is
/// protection within the edit chain, not an access-control boundary.
#[derive(Clone, Debug)]
pub struct ChoiceLedger {
    state: AutogradTensor,
    write_mask: Arc<[bool]>,
    route_history: Arc<[bool]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceLedgerSpec {
    pub write_mask: Vec<bool>,
}

/// One ledger event, never a replacement for the ledger's policy.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceLedgerEvent {
    pub candidates: Vec<Vec<usize>>,
    pub geometry: ChoicePatchGeometry,
    #[serde(default, deserialize_with = "present_mask")]
    pub event_mask: Option<Vec<bool>>,
}

impl ChoiceLedger {
    pub fn new(state: &AutogradTensor, write_mask: Vec<bool>) -> PureResult<Self> {
        let (rows, cols) = state.shape();
        if rows == 0 || !(2..=MAX_SIZE).contains(&cols) || write_mask.len() != rows {
            return Err(invalid(
                "choice ledger needs 2..=64 IDs and one boolean per state row",
            ));
        }
        Ok(Self {
            state: state.clone(),
            write_mask: write_mask.into(),
            route_history: vec![false; rows].into(),
        })
    }

    pub fn state(&self) -> &AutogradTensor {
        &self.state
    }

    pub fn write_mask(&self) -> &[bool] {
        &self.write_mask
    }

    /// Rows that participated in a choice of distinct permutations with
    /// a tracked routes tensor since creation, detach or restore. Tracking
    /// is tensor-wide, not a row-to-leaf dependency or a gradient test.
    pub fn route_history(&self) -> &[bool] {
        &self.route_history
    }

    /// Fork this ledger. A step may vary candidates and geometry, but
    /// cannot replace the original row permissions.
    pub fn advance(&self, routes: &AutogradTensor, plan: ChoicePatch) -> PureResult<Self> {
        self.advance_inner(routes, plan, Arc::clone(&self.write_mask))
    }

    /// Affect only rows present in this event AND permitted on this branch.
    /// The next event still uses the original policy.
    pub fn advance_for(
        &self,
        routes: &AutogradTensor,
        plan: ChoicePatch,
        event_mask: &[bool],
    ) -> PureResult<Self> {
        if event_mask.len() != self.write_mask.len() {
            return Err(invalid("event_mask needs one boolean per ledger row"));
        }
        let effective = self
            .write_mask
            .iter()
            .zip(event_mask)
            .map(|(allowed, present)| *allowed && *present)
            .collect::<Vec<_>>();
        self.advance_inner(routes, plan, effective.into())
    }

    pub fn advance_event(
        &self,
        routes: &AutogradTensor,
        event: ChoiceLedgerEvent,
    ) -> PureResult<Self> {
        let plan = ChoicePatch::new(event.candidates, event.geometry)?;
        match event.event_mask {
            Some(mask) => self.advance_for(routes, plan, &mask),
            None => self.advance(routes, plan),
        }
    }

    fn advance_inner(
        &self,
        routes: &AutogradTensor,
        mut plan: ChoicePatch,
        effective: Arc<[bool]>,
    ) -> PureResult<Self> {
        if plan.write_mask.is_some() {
            return Err(invalid(
                "ledger steps cannot replace permissions; use an event_mask",
            ));
        }
        plan.write_mask = Some(Arc::clone(&effective));
        if !effective.iter().any(|&write| write) {
            // Validate even on a no-op, but never attach the unused route.
            // Otherwise zero_grad_graph() here could clear a sibling's leaf.
            plan.visit(self.state.value(), routes.value(), |_, _, _, _, _| Ok(()))?;
            return Ok(self.clone());
        }
        // A forced permutation still acts on the state, but it does not
        // read a trainable choice. Clearing this graph must leave sibling
        // uses of the same route leaf untouched.
        let distinct = plan.sources[1..].iter().any(|s| s != &plan.sources[0]);
        let state = if distinct {
            self.state.choice_patch(routes, &plan)?
        } else {
            self.state.choice_patch(&routes.detach()?, &plan)?
        };
        let mut history = Arc::clone(&self.route_history);
        if routes.requires_grad()
            && distinct
            && effective
                .iter()
                .zip(history.iter())
                .any(|(&now, &old)| now && !old)
        {
            history = effective
                .iter()
                .zip(history.iter())
                .map(|(&now, &old)| now || old)
                .collect::<Vec<_>>()
                .into();
        }
        Ok(Self {
            state,
            write_mask: Arc::clone(&self.write_mask),
            route_history: history,
        })
    }

    /// Cut the differentiation history while retaining values and locks.
    pub fn detach(&self) -> PureResult<Self> {
        Ok(Self {
            state: self.state.detach()?,
            write_mask: Arc::clone(&self.write_mask),
            route_history: vec![false; self.write_mask.len()].into(),
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoicePatchSpec {
    pub candidates: Vec<Vec<usize>>,
    pub geometry: ChoicePatchGeometry,
    /// Omit to permit every row. Do not treat JSON null as permission.
    #[serde(default, deserialize_with = "present_mask")]
    pub write_mask: Option<Vec<bool>>,
}

fn present_mask<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Vec<bool>>, D::Error> {
    Vec::<bool>::deserialize(d).map(Some)
}

impl ChoicePatchSpec {
    pub fn build(self) -> PureResult<ChoicePatch> {
        let plan = ChoicePatch::new(self.candidates, self.geometry)?;
        Ok(match self.write_mask {
            Some(mask) => plan.with_write_mask(mask),
            None => plan,
        })
    }
}

fn invalid(label: &'static str) -> TensorError {
    TensorError::InvalidValue { label }
}

impl ChoicePatch {
    /// Each candidate maps old IDs to new IDs, in the same frame. Repeated
    /// maps are valid: their separate route probabilities add.
    pub fn new(candidates: Vec<Vec<usize>>, geometry: ChoicePatchGeometry) -> PureResult<Self> {
        let n = candidates.first().map_or(0, Vec::len);
        if !(2..=MAX_SIZE).contains(&n) || candidates.len() > MAX_SIZE {
            return Err(invalid(
                "choice patch needs 1..=64 permutations of 2..=64 IDs",
            ));
        }
        let mut sources = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let mut inverse = vec![n; n];
            if candidate.len() != n {
                return Err(invalid("choice patch permutation width"));
            }
            for (i, dst) in candidate.into_iter().enumerate() {
                if dst >= n || inverse[dst] != n {
                    return Err(invalid("choice patch requires bijections"));
                }
                inverse[dst] = i;
            }
            sources.push(inverse);
        }
        // On a finite permutation, walking inverse edges also reaches all
        // forward neighbors. These sets do not depend on route probabilities.
        let mut seen = [false; MAX_SIZE];
        let mut components = Vec::new();
        for start in 0..n {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let mut group = vec![start];
            let mut head = 0;
            while head < group.len() {
                for source in &sources {
                    let i = source[group[head]];
                    if !seen[i] {
                        seen[i] = true;
                        group.push(i);
                    }
                }
                head += 1;
            }
            group.sort_unstable();
            components.push(group);
        }
        Ok(Self {
            sources,
            components,
            geometry,
            write_mask: None,
        })
    }

    /// Bind an explicit write permission per state row, never broadcast.
    /// A false row is an identity map in both forward and reverse mode.
    /// Shape is checked against the actual state before any write.
    pub fn with_write_mask(mut self, mask: Vec<bool>) -> Self {
        self.write_mask = Some(mask.into());
        self
    }

    /// The mass of each component is conserved separately. Singletons are
    /// copied bit for bit, including the sign of a floating-point zero.
    pub fn components(&self) -> &[Vec<usize>] {
        &self.components
    }

    fn deterministic(&self, group: &[usize]) -> bool {
        group.len() == 1
            || self.sources[1..]
                .iter()
                .all(|source| group.iter().all(|&j| source[j] == self.sources[0][j]))
    }

    // Different permutations may still read exactly the same logit at
    // each destination. Their common image need not be a constant vector.
    fn same_image(&self, group: &[usize], x: &[f32]) -> bool {
        self.sources[1..]
            .iter()
            .all(|src| group.iter().all(|&j| x[src[j]] == x[self.sources[0][j]]))
    }

    /// Host implementation. State = (rows, IDs), routes = (rows, candidates)
    /// or (1, candidates) to share the same route distribution across rows.
    /// Both inputs and the output are logits, not probabilities.
    pub fn apply(&self, state: &Tensor, routes: &Tensor) -> PureResult<Tensor> {
        let (rows, cols) = state.shape();
        let mut values = Vec::with_capacity(state.len());
        self.visit(state, routes, |_, _, input, _, row| {
            values.extend_from_slice(row.map_or(input, |r| r.output.as_slice()));
            Ok(())
        })?;
        Tensor::from_vec(rows, cols, values)
    }

    /// VJP with an arbitrary seed in output-logit coordinates. A shared
    /// route row receives the sum, not the mean, across memory rows.
    pub fn backward(
        &self,
        state: &Tensor,
        routes: &Tensor,
        seed: &Tensor,
    ) -> PureResult<(Tensor, Tensor)> {
        let (dx, dr) = self.backward_for(state, routes, seed, true, true)?;
        Ok((
            dx.expect("requested state gradient"),
            dr.expect("requested route gradient"),
        ))
    }

    pub(crate) fn backward_for(
        &self,
        state: &Tensor,
        routes: &Tensor,
        seed: &Tensor,
        need_state: bool,
        need_routes: bool,
    ) -> PureResult<(Option<Tensor>, Option<Tensor>)> {
        let (rows, n) = state.shape();
        let (r, k) = routes.shape();
        if seed.shape() != state.shape() {
            return Err(TensorError::ShapeMismatch {
                left: seed.shape(),
                right: state.shape(),
            });
        }
        let seed = row_major(seed, "choice patch seed")?;
        use crate::choice_sum::Sum;
        use boundary::{Comparison, PairTail, Slot};
        let mut tail = PairTail::default();
        let mut state_grad = Vec::with_capacity(if need_state { state.len() } else { 0 });
        let mut dx = vec![Sum::default(); if need_state { n } else { 0 }];
        let mut route_grad = vec![Sum::default(); if need_routes { k } else { 0 }];
        let mut rounded_routes = Vec::with_capacity(if need_routes { routes.len() } else { 0 });
        self.visit(state, routes, |pos, _, input, scores, row| {
            let grad = &seed.data()[pos..pos + n];
            let resolve = |slot, midpoint| {
                let mut check = Comparison::new(slot, midpoint)?;
                if row.is_some() {
                    check.row(self, input, scores, grad)?;
                }
                check.finish()
            };
            if r != 1 {
                tail = PairTail::default();
                route_grad.iter_mut().for_each(Sum::clear);
            }
            if let Some(row) = row {
                if need_routes {
                    tail.observe(self, input, scores, grad);
                }
                let dr = &mut route_grad[..];
                dx.iter_mut().for_each(Sum::clear);
                row.pullback::<false>(self, input, scores, grad, &mut dx, dr);
                // A finite expansion covers the f32 dynamic range. Only
                // a rounding midpoint can need the residual of a quotient.
                let tie_x = dx.iter().any(Sum::needs_tiebreak);
                let tie_r = r != 1 && dr.iter().any(Sum::needs_tiebreak);
                if tie_x || tie_r {
                    let states = if tie_x { &mut dx[..] } else { &mut [] };
                    let routes = if tie_r { dr } else { &mut [] };
                    states
                        .iter_mut()
                        .chain(routes.iter_mut())
                        .for_each(Sum::clear);
                    row.pullback::<true>(self, input, scores, grad, states, routes);
                }
                state_grad.extend(
                    dx.iter()
                        .enumerate()
                        .map(|(i, g)| f64::from(g.round_with(|m| resolve(Slot::State(i), m)))),
                );
            } else if need_state {
                state_grad.extend(grad.iter().copied().map(f64::from));
            }
            if r != 1 {
                let mut first_sign = None;
                rounded_routes.extend(route_grad.iter().enumerate().map(|(a, g)| {
                    f64::from(tail.round(a, g, &mut first_sign, |m| resolve(Slot::Route(a), m)))
                }));
            }
            Ok(())
        })?;
        // Shared routes round after the entire batch has been accumulated.
        // Do not keep one exact denominator per observation.
        let certified = r == 1
            && route_grad.iter().any(Sum::needs_tiebreak)
            && self.certify_saturated_routes(state, routes, &seed, &mut route_grad)?;
        // An unrequested sibling gradient need not be representable in f32.
        let dx = need_state
            .then(|| Tensor::from_vec(rows, n, finite_cast(state_grad)?))
            .transpose()?;
        let dr = need_routes
            .then(|| {
                if r == 1 {
                    let mut first_sign = None;
                    for (a, g) in route_grad.iter().enumerate() {
                        if certified {
                            rounded_routes.push(f64::from(g.rounded_f32()));
                            continue;
                        }
                        let rounded = tail.round(a, g, &mut first_sign, |m| {
                            let mut check = Comparison::new(Slot::Route(a), m)?;
                            // The symbolic comparison needs logit values,
                            // not a fresh forward pass for each tied route.
                            self.visit_inputs(state, routes, |pos, _, input, scores, enabled| {
                                if enabled {
                                    check
                                        .row(self, input, scores, &seed.data()[pos..pos + n])
                                        .ok_or_else(|| invalid("choice patch comparison budget"))?;
                                }
                                Ok(())
                            })
                            .ok()?;
                            check.finish()
                        });
                        rounded_routes.push(f64::from(rounded));
                    }
                }
                Tensor::from_vec(r, k, finite_cast(rounded_routes)?)
            })
            .transpose()?;
        Ok((dx, dr))
    }

    fn beta(&self) -> f64 {
        match self.geometry {
            ChoicePatchGeometry::Root => 0.5,
            ChoicePatchGeometry::Probability => 1.,
        }
    }

    // Recompute responsibilities on backward. This keeps only O(N K) scratch,
    // independent of batch size and the length of a recurrent graph.
    fn visit(
        &self,
        state: &Tensor,
        routes: &Tensor,
        mut accept: impl FnMut(usize, usize, &[f32], &[f32], Option<&Row>) -> PureResult<()>,
    ) -> PureResult<()> {
        let mut scratch = None;
        self.visit_inputs(state, routes, |pos, route, input, scores, enabled| {
            if !enabled {
                return accept(pos, route, input, scores, None);
            }
            let row = scratch.get_or_insert_with(|| Row::new(input.len(), scores.len()));
            row.evaluate(self, input, scores)?;
            accept(pos, route, input, scores, Some(row))
        })
    }

    fn visit_inputs(
        &self,
        state: &Tensor,
        routes: &Tensor,
        mut accept: impl FnMut(usize, usize, &[f32], &[f32], bool) -> PureResult<()>,
    ) -> PureResult<()> {
        let (rows, n) = state.shape();
        let (r, k) = routes.shape();
        if n != self.sources[0].len() || rows == 0 {
            return Err(invalid("choice patch state shape"));
        }
        if k != self.sources.len() || (r != rows && r != 1) {
            return Err(invalid("choice patch routes shape"));
        }
        if self
            .write_mask
            .as_ref()
            .is_some_and(|mask| mask.len() != rows)
        {
            return Err(invalid(
                "choice patch write_mask needs one boolean per state row",
            ));
        }
        let state = row_major(state, "choice patch state")?;
        let routes = row_major(routes, "choice patch routes")?;
        for i in 0..rows {
            let pos = i * n;
            let route = if r == 1 { 0 } else { i * k };
            let input = &state.data()[pos..pos + n];
            let scores = &routes.data()[route..route + k];
            let enabled = self.write_mask.as_ref().is_none_or(|mask| mask[i]);
            accept(pos, route, input, scores, enabled)?;
        }
        Ok(())
    }
}

fn row_major(tensor: &Tensor, label: &'static str) -> PureResult<Tensor> {
    if let Some(&value) = tensor.data().iter().find(|x| !x.is_finite()) {
        return Err(TensorError::NonFiniteValue { label, value });
    }
    tensor.to_layout(Layout::RowMajor)
}

fn finite_cast(values: Vec<f64>) -> PureResult<Vec<f32>> {
    values
        .into_iter()
        .map(|x| {
            let value = x as f32;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(TensorError::NonFiniteValue {
                    label: "choice patch gradient",
                    value,
                })
            }
        })
        .collect()
}

mod row;
mod saturated;
use row::Row;

#[cfg(test)]
mod tests;
