// SPDX-License-Identifier: AGPL-3.0-or-later
//! Dense fan-in without a separate tensor per edge. Each plane is an
//! error-free residual of the preceding plane, allocated only on demand.
//! Uniform seeds (including sum and mean) need just one scalar expansion.

use super::{PureResult, Rows, Sum, Tensor, TensorError};
use std::collections::HashMap;

// A mostly dense adjoint can have just one cell requiring a second
// limb. Let each residual choose its own representation, including
// limbs formed by merging two already-dense consumers.
enum Plane {
    Sparse {
        len: usize,
        cells: HashMap<usize, f64>,
    },
    Full(Vec<f64>),
}

impl Plane {
    fn get(&self, i: usize) -> f64 {
        match self {
            Self::Full(v) => v[i],
            Self::Sparse { cells, .. } => cells.get(&i).copied().unwrap_or_default(),
        }
    }

    fn set(&mut self, i: usize, x: f64) {
        match self {
            Self::Full(v) => v[i] = x,
            Self::Sparse { len, cells } => {
                if x == 0. {
                    cells.remove(&i);
                } else {
                    cells.insert(i, x);
                    if cells.len() > *len / 16 {
                        let mut v = vec![0.; *len];
                        for (&idx, &value) in cells.iter() {
                            v[idx] = value;
                        }
                        *self = Self::Full(v);
                    }
                }
            }
        }
    }

    fn visit(&self, mut f: impl FnMut(usize, usize, f64)) {
        match self {
            Self::Full(v) => {
                for (i, &x) in v.iter().enumerate() {
                    f(v.len(), i, x);
                }
            }
            Self::Sparse { len, cells } => {
                for (&i, &x) in cells {
                    f(*len, i, x);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Dense {
    constant: Sum,
    planes: Vec<Plane>,
    wide_plane: bool,
}

// Keep more than one pointer-width of exponent headroom: even if every
// incoming edge contributes at the ceiling a plane cannot overflow before
// the next node visit. Products already leave the compact path much sooner.
const WIDE: f64 = f64::from_bits((1023 + 900) << 52);

// A dense plane cannot hold a subnormal tail. Keep large products in
// the same expansion as sparse siblings too: partitioning a finite sum
// into two storage classes must not overflow either subtotal.
fn needs_expansion(value: &Sum) -> bool {
    value.has_remainder() || value.components().any(|x| x.abs() > f64::from(f32::MAX))
}

impl Dense {
    pub(super) fn needs_row_join(&self) -> bool {
        self.wide_plane || self.constant.components().any(|v| v.abs() >= WIDE)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.planes.is_empty() && self.constant.total() == 0.
    }

    pub(super) fn promote(&mut self, length: usize, rows: &mut Rows) {
        rows.retain(|&i, row| {
            if row.iter().any(needs_expansion) {
                return true;
            }
            for (j, cell) in row.iter().enumerate() {
                for v in cell.components() {
                    self.add_cell(length, i * row.len() + j, v);
                }
            }
            false
        });
    }

    #[cfg(test)]
    pub(super) fn plane_count(&self) -> usize {
        self.planes
            .iter()
            .filter(|p| matches!(p, Plane::Full(_)))
            .count()
    }

    fn add_cell(&mut self, n: usize, index: usize, mut x: f64) {
        self.wide_plane |= x.abs() >= WIDE;
        for plane in &mut self.planes {
            if x == 0. {
                return;
            }
            let (high, low) = residual(x, plane.get(index));
            self.wide_plane |= high.abs() >= WIDE;
            if !high.is_finite() {
                // Poison the cell until the next boundary check; never
                // turn an overflow into an extra residual plane.
                plane.set(index, f64::NAN);
                return;
            }
            plane.set(index, high);
            x = low;
        }
        if x != 0. {
            let mut plane = if self.planes.is_empty() {
                Plane::Full(vec![0.; n])
            } else {
                Plane::Sparse {
                    len: n,
                    cells: HashMap::new(),
                }
            };
            plane.set(index, x);
            self.planes.push(plane);
        }
    }

    pub(super) fn add(&mut self, values: &[f32]) {
        if let Some(&v) = values.first() {
            if values.iter().all(|&x| x == v) {
                self.constant.add(f64::from(v));
                return;
            }
        }
        for (i, &v) in values.iter().enumerate() {
            self.add_cell(values.len(), i, f64::from(v));
        }
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.constant.add_scaled(&other.constant, 1.);
        if self.planes.is_empty() {
            self.planes = other.planes;
            self.wide_plane = other.wide_plane;
            return;
        }
        for plane in other.planes {
            plane.visit(|n, i, x| self.add_cell(n, i, x));
        }
    }

    pub(super) fn merge_signed(&mut self, other: &Self, sign: f64) {
        self.constant.add_scaled(&other.constant, sign);
        for plane in &other.planes {
            plane.visit(|n, i, x| self.add_cell(n, i, x * sign));
        }
    }

    // Keep the product residue, just as on sparse rows, without allocating
    // an expansion per table cell for a dense consumer.
    pub(super) fn merge_product(
        &mut self,
        dst: &mut Rows,
        other: &Self,
        rows: &Rows,
        factor: &Tensor,
    ) -> PureResult<()> {
        let (height, width) = factor.shape();
        let sparse = other.is_empty();
        let mut incoming = Sum::default();
        let mut product = Sum::default();
        let mut visit = |i: usize| -> PureResult<()> {
            let row = rows.get(&i);
            for j in 0..width {
                let index = i * width + j;
                incoming.clear();
                if let Some(r) = row {
                    incoming.join_pending(&r[j], 1.);
                }
                other.accumulate(index, &mut incoming);
                product.clear();
                product.add_scaled(&incoming, f64::from(factor.data()[index]));
                if !product.total().is_finite() {
                    return Err(TensorError::NonFiniteValue {
                        label: "relay product gradient",
                        value: product.total() as f32,
                    });
                }
                if sparse || needs_expansion(&product) {
                    dst.entry(i).or_insert_with(|| vec![Sum::default(); width])[j]
                        .join_pending(&product, 1.);
                } else {
                    for x in product.components() {
                        self.add_cell(factor.len(), index, x);
                    }
                }
            }
            Ok(())
        };
        if sparse {
            for &i in rows.keys() {
                visit(i)?;
            }
        } else {
            for i in 0..height {
                visit(i)?;
            }
        }
        Ok(())
    }

    // Keep a dense table seed compact through ReLU. The sparse exceptions
    // still flow through the ordinary row transform, including its checks.
    pub(super) fn merge_open(&mut self, other: &Self, input: &[f32]) {
        if input.iter().all(|&x| x > 0.) {
            self.merge_signed(other, 1.);
            return;
        }
        for (i, &x) in input.iter().enumerate() {
            if x > 0. {
                for v in other.constant.components() {
                    self.add_cell(input.len(), i, v);
                }
            }
        }
        for plane in &other.planes {
            plane.visit(|n, i, x| {
                if input[i] > 0. {
                    self.add_cell(n, i, x);
                }
            });
        }
    }

    pub(super) fn accumulate(&self, index: usize, cell: &mut Sum) {
        cell.join_pending(&self.constant, 1.);
        for plane in &self.planes {
            let limb = plane.get(index);
            if cell.has_remainder() {
                cell.join_pending(&Sum::from(limb), 1.);
            } else {
                cell.add(limb);
            }
        }
        cell.finish_join();
    }

    // A selected VJP skips materialization of intermediate gradients.
    // Check the *combined* value before any mask can erase an overflow,
    // without forcing a representable f64 through a narrower f32 buffer.
    pub(super) fn validate_combined(&self, rows: &Rows, (n, d): (usize, usize)) -> PureResult<()> {
        let invalid = || TensorError::NonFiniteValue {
            label: "relay incoming row adjoint",
            value: f32::NAN,
        };
        if !self.constant.total().is_finite() {
            return Err(invalid());
        }
        if self.planes.is_empty() && rows.len() < n && self.needs_row_join() {
            let mut plain = self.constant.clone();
            plain.finish_join();
            if !plain.total().is_finite() {
                return Err(invalid());
            }
        }
        let mut cell = Sum::default();
        let mut check_row = |i: usize| -> PureResult<()> {
            let sparse = rows.get(&i);
            for j in 0..d {
                cell.clear();
                if let Some(row) = sparse {
                    cell.join_pending(&row[j], 1.);
                }
                self.accumulate(i * d + j, &mut cell);
                if !cell.total().is_finite() {
                    return Err(invalid());
                }
            }
            Ok(())
        };
        if self.planes.is_empty() {
            for &i in rows.keys() {
                check_row(i)?;
            }
        } else {
            for i in 0..n {
                check_row(i)?;
            }
        }
        Ok(())
    }

    pub(super) fn add_bias(&self, n: usize, row: &mut [Sum]) {
        for cell in row.iter_mut() {
            cell.join_pending(&self.constant, n as f64);
        }
        for plane in &self.planes {
            let width = row.len();
            plane.visit(|_, i, x| row[i % width].add(x));
        }
    }

    pub(super) fn expand(&self, (n, d): (usize, usize), dst: &mut Rows) {
        if self.planes.is_empty() && self.constant.total() == 0. {
            return;
        }
        for i in 0..n {
            if self.constant.total() == 0.
                && self
                    .planes
                    .iter()
                    .all(|p| (i * d..(i + 1) * d).all(|j| p.get(j) == 0.))
            {
                continue;
            }
            let row = dst.entry(i).or_insert_with(|| vec![Sum::default(); d]);
            for (j, cell) in row.iter_mut().enumerate() {
                self.accumulate(i * d + j, cell);
            }
        }
    }
}

fn residual(mut x: f64, mut y: f64) -> (f64, f64) {
    if y.abs() > x.abs() {
        std::mem::swap(&mut x, &mut y);
    }
    let high = x + y;
    (high, y - (high - x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_gate_unadjusted_constant_checks_the_exact_range() {
        for sign in [-1., 1.] {
            let mut dense = Dense::default();
            dense.constant.add(sign * f64::MAX);
            assert!(dense.validate_combined(&Rows::default(), (3, 3)).is_ok());
            dense.constant.add(sign);
            assert!(dense.validate_combined(&Rows::default(), (3, 3)).is_err());
        }
    }

    #[test]
    fn a_single_colliding_cell_does_not_allocate_a_dense_residual() {
        let n = 512;
        for merge in [false, true] {
            let mut a = Dense::default();
            let mut x = [0., 1., 1.].repeat(n);
            x[0] = 2f32.powi(120);
            a.add(&x);
            for exponent in [60, 0, -60, -120] {
                let mut y = [0., 1., 1.].repeat(n);
                y[0] = 2f32.powi(exponent);
                if merge {
                    let mut b = Dense::default();
                    b.add(&y);
                    a.merge(b);
                } else {
                    a.add(&y);
                }
            }
            assert_eq!(a.plane_count(), 1);
            let mut first = Sum::default();
            a.accumulate(0, &mut first);
            let mut bias = vec![Sum::default(); 3];
            a.add_bias(n, &mut bias);
            for exp in [120, 60, 0, -60] {
                first.add(-2f64.powi(exp));
                bias[0].add(-2f64.powi(exp));
            }
            assert_eq!(first.total(), 2f64.powi(-120));
            assert_eq!(bias[0].total(), first.total());
            assert_eq!(bias[1].total(), (n * 5) as f64);
        }
    }

    #[test]
    fn fan_in_retains_every_limb_across_merges() {
        let large = 2f32.powi(120);
        let tiny = 2f32.powi(-90);
        let mut a = Dense::default();
        let mut b = Dense::default();
        for _ in 0..96 {
            a.add(&[large, 1., 0.]);
            a.add(&[tiny, 0., 0.]);
            b.add(&[-large, -1., 0.]);
            b.add(&[0., tiny, 0.]);
        }
        a.merge(b);
        assert!(a.plane_count() <= 3);
        for i in 0..3 {
            let mut s = Sum::default();
            a.accumulate(i, &mut s);
            assert_eq!(s.total(), if i < 2 { 96. * f64::from(tiny) } else { 0. });
        }
    }
}
