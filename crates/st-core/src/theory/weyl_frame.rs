// SPDX-License-Identifier: AGPL-3.0-or-later
//! Electric and magnetic representations in a Lorentz-orthonormal frame.

use super::DIM;
use nalgebra::{Matrix4, Vector4};
use num_complex::Complex64;

type Curvature = [[[[f64; DIM]; DIM]; DIM]; DIM];

fn oriented_frame(
    mut axes: Matrix4<f64>,
    mut eigenvalues: Vector4<f64>,
    timelike: usize,
) -> Matrix4<f64> {
    axes.swap_columns(0, timelike);
    eigenvalues.swap_rows(0, timelike);
    if axes.determinant() < 0.0 {
        axes.column_mut(3).neg_mut();
    }
    for (mut axis, &lambda) in axes.column_iter_mut().zip(eigenvalues.iter()) {
        axis /= lambda.abs().sqrt();
    }
    axes
}

fn axes(g: Matrix4<f64>, tol: f64) -> Option<(Matrix4<f64>, [i8; DIM])> {
    let eig = nalgebra::SymmetricEigen::try_new(g, f64::EPSILON, 128)?;
    if eig
        .eigenvalues
        .iter()
        .any(|v| !v.is_finite() || v.abs() <= tol)
    {
        return None;
    }
    let mut time = eig.eigenvalues.iter().enumerate().filter(|(_, x)| **x < 0.);
    let (timelike, _) = time.next()?;
    if time.next().is_some() {
        return None;
    }
    // oriented_frame always moves the timelike axis to column zero.
    Some((
        oriented_frame(eig.eigenvectors, eig.eigenvalues, timelike),
        [-1, 1, 1, 1],
    ))
}

// A rotated short axis can lose its length twice: first in the
// eigenvalue, then in the ordinary matrix product used to check it.
// Refine only a nearby frame. The eigenvalue floor and the final
// orthonormality tolerance remain independent checks.
fn verify_frame(metric: &Matrix4<f64>, mut f: Matrix4<f64>) -> Option<Matrix4<f64>> {
    let eta = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
    if (f.transpose() * metric * f - eta).norm() < 1e-11 {
        return Some(f);
    }
    for _ in 0..6 {
        let correction = frame_correction(metric, &f);
        let defect = 2. * correction.norm();
        if defect < 1e-11 {
            return Some(f);
        }
        if !defect.is_finite() || defect >= 0.25 {
            return None;
        }
        f += f * correction;
    }
    None
}

// A subdiagonal can be negligible in coordinate units but still order
// one after normalization. Keep the existing observer whenever it passes.
pub(super) fn checked_frame(
    metric: &Matrix4<f64>,
    tolerance: f64,
) -> Option<(Matrix4<f64>, [i8; DIM])> {
    // Since F^T G F is within 1e-11 of eta, ||G^-1||_2 is bounded
    // by 2 ||F||_F^2. An inconclusive bound is not a rejection: test
    // the original spectrum exactly, even after equilibration.
    let certify = |f| {
        verify_frame(metric, f).filter(|frame| {
            frame.norm_squared() * tolerance < 0.5
                || super::curvature_exact::clears_eigen_floor(metric, tolerance)
        })
    };
    if let Some((frame, signature)) = axes(*metric, tolerance) {
        if let Some(frame) = certify(frame) {
            return Some((frame, signature));
        }
    }

    // Equilibrate by positive diagonal congruence, not similarity.
    // Row maxima work for null axes too. Each step roughly halves
    // the remaining binary exponent range (at most 1074).
    let mut scaled = *metric;
    let mut scale = Vector4::repeat(1.);
    for _ in 0..12 {
        let d = Vector4::from_fn(|i, _| {
            let m = scaled.row(i).amax();
            if m == 0. {
                1.
            } else {
                2f64.powi(-(m.log2().floor() as i32 / 2))
            }
        });
        if d == Vector4::repeat(1.) {
            break;
        }
        scale.component_mul_assign(&d);
        for i in 0..DIM {
            for j in 0..=i {
                let x = scaled[(i, j)] * d[i] * d[j];
                scaled[(i, j)] = x;
                scaled[(j, i)] = x;
            }
        }
    }
    let (axes, signature) = axes(scaled, 0.)?;
    let frame = Matrix4::from_diagonal(&scale) * axes;
    certify(frame).map(|frame| (frame, signature))
}

// Ordered pairs of the oriented orthonormal frame. Opposite pairs
// differ by three positions, with *01 = 23 and *23 = -01 (component
// convention). Antisymmetry and exchange of pairs give 21 components.
pub(super) const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)];

pub(super) struct WeylFrame {
    pub(super) ricci_square: f64,
    pub(super) square: f64,
    pub(super) dual_contract: f64,
    pub(super) matrix: [[Complex64; 3]; 3],
    pub(super) residual: [[Complex64; 3]; 3],
}

// Keep a second word through normalization. Even exactly specified
// components can require irrational axis lengths, e.g. sqrt(2).
#[derive(Clone, Copy, Default)]
struct Component {
    value: f64,
    tail: f64,
}

impl Component {
    fn sum(a: f64, b: f64) -> Self {
        let value = a + b;
        let rounded_b = value - a;
        let tail = (a - (value - rounded_b)) + (b - rounded_b);
        Self { value, tail }
    }

    fn divide(self, axis: Self) -> Self {
        let q = self.value / axis.value;
        let remainder = (-q).mul_add(axis.value, self.value) + self.tail;
        Self::sum(q, (-q).mul_add(axis.tail, remainder) / axis.value)
    }

    fn negative_mean(self, other: Self) -> Self {
        let mean = Self::sum(-0.5 * self.value, -0.5 * other.value);
        Self::sum(mean.value, mean.tail - 0.5 * (self.tail + other.tail))
    }
}

// For an axis-aligned frame, divide by the original axis lengths. A
// rounded reciprocal times a large field can lose a bit that determines I.
fn axis_lengths(metric: &super::LorentzianMetric) -> Option<[(usize, Component); DIM]> {
    let g = metric.diagonal_components()?;
    let mut axes = [(0, Component::default()); DIM];
    for (out, col) in axes
        .iter_mut()
        .zip(metric.orthonormal_frame().column_iter())
    {
        let mut nonzero = col.iter().enumerate().filter(|(_, x)| **x != 0.0);
        let (i, &v) = nonzero.next()?;
        if nonzero.next().is_some() {
            return None;
        }
        let value = g[i].abs().sqrt().copysign(v);
        let tail = (-value).mul_add(value, g[i].abs()) / (2.0 * value);
        *out = (i, Component { value, tail });
    }
    Some(axes)
}

// Even when a shear is entirely in the transverse plane, rounding
// another axis (e.g. 4/3) can spoil E^2 - B^2. For F^T g F = eta + R,
// F (Id - eta R/2) is orthonormal up to second order in R. Keep the
// correction separate from F so that it survives rounding.
fn frame_correction(g: &Matrix4<f64>, f: &Matrix4<f64>) -> Matrix4<f64> {
    Matrix4::from_fn(|b, a| {
        let sign = if b == 0 { -1.0 } else { 1.0 };
        let mut residual = TraceSum::default();
        if a == b {
            residual.add(-sign);
        }
        for m in 0..DIM {
            for n in 0..DIM {
                residual.triple(f[(m, b)], g[(m, n)], f[(n, a)]);
            }
        }
        -0.5 * sign * residual.value()
    })
}

fn refined_axes(metric: &super::LorentzianMetric) -> [[Component; DIM]; DIM] {
    let f = metric.orthonormal_frame();
    let correction = frame_correction(metric.components(), f);
    std::array::from_fn(|a| {
        let coeff = correction.column(a);
        std::array::from_fn(|m| Component::sum(f[(m, a)], f.row(m).transpose().dot(&coeff)))
    })
}

type RicciFrame = [[Component; DIM]; DIM];
fn sign(i: usize) -> f64 {
    if i == 0 {
        -1.0
    } else {
        1.0
    }
}

fn in_frame(ricci: &super::RicciTensor, metric: &super::LorentzianMetric) -> RicciFrame {
    let aligned = axis_lengths(metric);
    let refined = std::cell::LazyCell::new(|| refined_axes(metric));
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            if let Some(axes) = &aligned {
                let ((mu, u), (nu, v)) = (axes[a], axes[b]);
                Component::sum(ricci.component(mu, nu), 0.0)
                    .divide(u)
                    .divide(v)
            } else {
                let mut sum = TraceSum::default();
                for mu in 0..DIM {
                    for nu in 0..DIM {
                        sum.bilinear(refined[a][mu], refined[b][nu], ricci.component(mu, nu));
                    }
                }
                sum.component()
            }
        })
    })
}

pub(super) fn ricci_trace(ricci: &super::RicciTensor, metric: &super::LorentzianMetric) -> f64 {
    let mut trace = TraceSum::default();
    for (a, row) in in_frame(ricci, metric).iter().enumerate() {
        trace.scaled(row[a], sign(a));
    }
    trace.value()
}

fn contracted_ricci(r: &RicciFrame) -> f64 {
    let mut sum = TraceSum::default();
    for (a, row) in r.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            sum.bilinear(value, value, sign(a) * sign(b));
        }
    }
    sum.value()
}

pub(super) fn ricci_square(ricci: &super::RicciTensor, metric: &super::LorentzianMetric) -> f64 {
    contracted_ricci(&in_frame(ricci, metric))
}

fn lower(riemann: &super::RiemannTensor, metric: &super::LorentzianMetric) -> Curvature {
    let diagonal = metric.diagonal_components();
    let first = |a: usize, b: usize, c: usize, d: usize| {
        if let Some(g) = &diagonal {
            // The four forms differ only by a pair exchange or a sign.
            // Prefer a power-of-two metric entry: undoing the raising
            // division with an inexact scale can spoil even a null wave.
            for (i, j, k, l, s) in [
                (a, b, c, d, 1.0),
                (b, a, c, d, -1.0),
                (c, d, a, b, 1.0),
                (d, c, a, b, -1.0),
            ] {
                if g[i].to_bits() & ((1_u64 << 52) - 1) == 0 {
                    return s * g[i] * riemann.component(i, j, k, l);
                }
            }
            return g[a] * riemann.component(a, b, c, d);
        }
        let mut sum = TraceSum::default();
        for r in 0..DIM {
            sum.triple(
                metric.components()[(a, r)],
                riemann.component(r, b, c, d),
                1.0,
            );
        }
        sum.value()
    };
    use std::array::from_fn;
    from_fn(|a| from_fn(|b| from_fn(|c| from_fn(|d| first(a, b, c, d)))))
}

pub(super) fn project(
    riemann: &super::RiemannTensor,
    metric: &super::LorentzianMetric,
    ricci: &super::RicciTensor,
    scalar: f64,
) -> WeylFrame {
    let lowered = lower(riemann, metric);
    let r = in_frame(ricci, metric);
    let axes = axis_lengths(metric);
    let refined = std::cell::LazyCell::new(|| refined_axes(metric));
    let mut c = [[Component::default(); 6]; 6];
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        if let Some(axes) = &axes {
            let ((mu, u), (nu, v)) = (axes[a], axes[b]);
            for (q, &(k, l)) in PAIRS.iter().enumerate().skip(p) {
                let ((rho, r), (sigma, s)) = (axes[k], axes[l]);
                let raw = Component {
                    value: lowered[mu][nu][rho][sigma],
                    tail: 0.0,
                };
                c[p][q] = [u, v, r, s].into_iter().fold(raw, Component::divide);
                c[q][p] = c[p][q];
            }
            continue;
        }
        // A null chart can place both a large and a small wave in each
        // orthonormal component. Keep both through the two pair transforms.
        let slice = Matrix4::from_fn(|rho, sigma| {
            let mut sum = TraceSum::default();
            for mu in 0..DIM {
                for nu in 0..DIM {
                    sum.bilinear(refined[a][mu], refined[b][nu], lowered[mu][nu][rho][sigma]);
                }
            }
            sum.0
        });
        for (q, &(k, l)) in PAIRS.iter().enumerate().skip(p) {
            let mut sum = TraceSum::default();
            for rho in 0..DIM {
                for sigma in 0..DIM {
                    for part in slice[(rho, sigma)] {
                        sum.bilinear(refined[k][rho], refined[l][sigma], part);
                    }
                }
            }
            c[p][q] = sum.component();
            c[q][p] = c[p][q];
        }
    }

    // The pair metric has signs (---+++). Both orders of each
    // antisymmetric pair occur, hence the factor four in each square.
    let pair_sign = |p| if p < 3 { -1.0 } else { 1.0 };
    let sixth = Component::sum(scalar, 0.0).divide(Component::sum(6.0, 0.0));
    // Remove the Ricci traces only after projection. Keeping both words
    // of R/6 and of each projected component is important when, for
    // example, a pair of components differs from 2^29 by just 1/6.
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        for (q, &(k, l)) in PAIRS.iter().enumerate() {
            let value = c[p][q];
            let mut projected = TraceSum::default();
            projected.scaled(value, 1.0);
            if a == k {
                projected.scaled(r[b][l], -0.5 * sign(a));
            }
            if a == l {
                projected.scaled(r[b][k], 0.5 * sign(a));
            }
            if b == k {
                projected.scaled(r[a][l], 0.5 * sign(b));
            }
            if b == l {
                projected.scaled(r[a][k], -0.5 * sign(b));
            }
            if p == q {
                projected.scaled(sixth, pair_sign(p));
            }
            c[p][q] = projected.component();
        }
    }
    let mut square = TraceSum::default();
    let mut dual = TraceSum::default();
    for (p, row) in c.iter().enumerate() {
        for q in 0..3 {
            let (time, space) = (row[q], row[q + 3]);
            square.bilinear(time, time, -pair_sign(p));
            square.bilinear(space, space, pair_sign(p));
            dual.bilinear(time, space, -pair_sign(p));
        }
    }
    // Q = E - iB is complex symmetric, not Hermitian. Symmetrise
    // the two evaluations of the magnetic components in the upper block.
    let mut matrix = [[Complex64::default(); 3]; 3];
    let mut residual = matrix;
    for i in 0..3 {
        for j in 0..3 {
            let e = c[i][j];
            let b = c[i][j + 3].negative_mean(c[j][i + 3]);
            matrix[i][j] = Complex64::new(e.value, b.value);
            residual[i][j] = Complex64::new(e.tail, b.tail);
        }
    }
    WeylFrame {
        ricci_square: contracted_ricci(&r),
        square: 4.0 * square.value(),
        dual_contract: 8.0 * dual.value(),
        matrix,
        residual,
    }
}

// For traceless Q, x^3 - I*x + 2J = 0. Normalize by the invariants,
// not by matrix entries: a boost can make the latter arbitrarily large
// without bringing the three roots any closer together.
pub(super) fn roots_with_delta(i: Complex64, j: Complex64, delta: Complex64) -> [Complex64; 3] {
    let scale = i.norm().sqrt().max(j.norm().cbrt());
    if scale == 0.0 {
        return [Complex64::default(); 3];
    }
    let p = i / scale / scale / 3.0;
    let q = j / scale / scale / scale;
    let disc = -delta / 27.0 / scale.powi(6);
    if disc == Complex64::default() {
        // At a double root r, p=r^2 and q=r^3.
        let r = (q / p) * scale;
        return [-2.0 * r, r, r];
    }

    // Only take a cube root on the larger branch. Recover the other
    // factor from u*v=p, including when one of the radicands rounds to 0.
    let d = disc.sqrt();
    let (a, b) = (-q + d, -q - d);
    let z = if a.norm_sqr() >= b.norm_sqr() { a } else { b };
    let u = if z.im == 0.0 {
        Complex64::new(z.re.cbrt(), 0.0)
    } else {
        Complex64::from_polar(z.norm().cbrt(), z.arg() / 3.0)
    };
    let v = p / u;
    let omega = Complex64::new(-0.5, 3.0_f64.sqrt() * 0.5);
    let mut values = [
        u + v,
        omega * u + omega.conj() * v,
        omega.conj() * u + omega * v,
    ];

    // Avoid losing a small third root in u+v. The other two roots cannot
    // both be small in these units (and the triple zero is handled above).
    let mut small = 0;
    for k in 1..3 {
        if values[k].norm_sqr() < values[small].norm_sqr() {
            small = k;
        }
    }
    let product = values[(small + 1) % 3] * values[(small + 2) % 3];
    values[small] = -2.0 * q / product;
    if p.im == 0.0 && q.im == 0.0 && disc.re < 0.0 {
        for x in &mut values {
            x.im = 0.0;
        }
    }
    values.map(|x| x * scale)
}

// Keep the product residuals through all three factors of a projection.
#[derive(Default)]
struct TraceSum([f64; 4]);

impl TraceSum {
    fn scaled(&mut self, term: Component, factor: f64) {
        self.add(term.value * factor);
        self.add(term.tail * factor);
    }

    fn component(self) -> Component {
        // Cancellation can leave the first two slots equal and opposite.
        // Collapse those first, propagating each residual through the rest.
        let [a, b, c, d] = self.0;
        let x = Component::sum(a, b);
        let y = Component::sum(x.value, c);
        let z = Component::sum(y.value, d);
        Component::sum(z.value, x.tail + y.tail + z.tail)
    }

    fn bilinear(&mut self, a: Component, b: Component, factor: f64) {
        for x in [a.value, a.tail] {
            for y in [b.value, b.tail] {
                self.triple(x, y, factor);
            }
        }
    }

    fn add(&mut self, mut term: f64) {
        for slot in &mut self.0 {
            if term == 0.0 {
                break;
            }
            let total = *slot + term;
            let b = total - *slot;
            term = (*slot - (total - b)) + (term - b);
            *slot = total;
        }
    }

    fn triple(&mut self, x: f64, y: f64, z: f64) {
        if x == 0.0 || y == 0.0 || z == 0.0 {
            return;
        }
        let xy = x * y;
        for part in [xy, x.mul_add(y, -xy)] {
            let xyz = part * z;
            self.add(xyz);
            self.add(part.mul_add(z, -xyz));
        }
    }

    fn value(self) -> f64 {
        self.component().value
    }
}

pub(super) use super::curvature_exact::from_matrix as spectrum_with_residual;

#[cfg(test)]
fn spectrum(q: [[Complex64; 3]; 3]) -> (Complex64, Complex64, Complex64, [Complex64; 3]) {
    spectrum_with_residual(q, [[Complex64::default(); 3]; 3])
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use nalgebra::Vector4;

    use super::Curvature;

    // Oriented pairs (01,02,03;23,31,12). The Weyl tensor built this way
    // has zero Ricci contraction precisely because both inputs are trace-free.
    fn diagonal_weyl(e: [f64; 3], b: [f64; 3]) -> Curvature {
        let mut c = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for i in 0..3 {
            let time = (0, i + 1);
            let dual = ((i + 1) % 3 + 1, (i + 2) % 3 + 1);
            for (p, q, value) in [
                (time, time, e[i]),
                (dual, dual, -e[i]),
                (time, dual, b[i]),
                (dual, time, b[i]),
            ] {
                for (u, v, sign) in [(p.0, p.1, 1.0), (p.1, p.0, -1.0)] {
                    c[u][v][q.0][q.1] = sign * value;
                    c[u][v][q.1][q.0] = -sign * value;
                }
            }
        }
        c
    }

    fn measure(j: Matrix4<f64>, c: &Curvature) -> CurvatureDiagnostics {
        let eta = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0));
        let metric = LorentzianMetric::try_new(j.transpose() * eta * j).unwrap();
        let frame = metric.orthonormal_frame();
        assert!(frame.determinant() > 0.0);
        assert!((frame.transpose() * metric.components() * frame - eta).norm() < 1e-11);
        // Pull the four covariant slots back independently, then raise the
        // first one. This fixture never uses the production frame or dual.
        let raised = metric.inverse() * j.transpose();
        // Contract one slot per pass, appending the new slot at the end.
        fn pull_first(c: &Curvature, a: &Matrix4<f64>) -> Curvature {
            use std::array::from_fn;
            from_fn(|j| {
                from_fn(|k| {
                    from_fn(|l| from_fn(|m| (0..DIM).map(|i| a[(i, m)] * c[i][j][k][l]).sum()))
                })
            })
        }
        let mut r = pull_first(c, &raised.transpose());
        for _ in 1..DIM {
            r = pull_first(&r, &j);
        }
        let r = RiemannTensor::from_components(r);
        let ricci = RicciTensor::from_riemann(&r);
        assert!(ricci.is_near_zero(1e-11));
        CurvatureDiagnostics::from_fields(&r, &metric, &ricci, ricci.scalar_curvature(&metric))
    }

    fn perturbed_scale(first_axis: f64, tidal: f64, wave: f64) -> CurvatureDiagnostics {
        // The last axis is flat throughout. Multiplication by three
        // rounds its metric component, but not any active component.
        let u = 1. + f64::EPSILON;
        let metric = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(
            -1., first_axis, 1., u,
        )))
        .unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (1, 1, 0, 0) => -2. * tidal,
            (2, 2, 0..=1, 0..=1) => -2. * wave,
            _ => 0.,
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        let g = metric.scaled(3.).unwrap();
        CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g))
    }

    #[test]
    fn replay_inconsistent_scaling_cannot_borrow_a_foreign_ricci_square() {
        for extreme in [false, true] {
            let axes = if extreme {
                Vector4::new(-5., 5., 5., 5.)
            } else {
                Vector4::new(-1., 9., 5., 5.)
            };
            let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&axes)).unwrap();
            let p = g.scaled(0.1).unwrap();
            let dg = MetricDerivatives::zero();
            let build = |metric: &LorentzianMetric, multiplier: f64| {
                let v = multiplier * 2f64.powi(if extreme { 510 } else { 30 });
                let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                    let (u, w) = (a.min(b), a.max(b));
                    match (extreme, i, j, u, w) {
                        (false, 3, 3, 0, 2) => -v,
                        (false, 3, 3, 1, 2) => -3. * v,
                        (true, 0, 0, 1, 2 | 3) => v,
                        _ => 0.,
                    }
                });
                RiemannTensor::from_connection(
                    &LeviCivitaConnection::from_metric(metric, &dg),
                    &ConnectionDerivatives::from_metric(metric, &dg, &h),
                )
            };
            let a = build(&g, 10.);
            let b = build(&p, 1.);
            let ra = RicciTensor::from_riemann(&a);
            let rb = RicciTensor::from_riemann(&b);
            assert_eq!(ra, rb);
            assert_eq!(ra.scalar_curvature(&p), 0.);
            assert_eq!(rb.scalar_curvature(&p), 0.);
            assert_ne!(ra.contracted_square(&p), rb.contracted_square(&p));
            for (r, ric) in [(&a, &rb), (&b, &ra)] {
                for scalar in [1., 0.] {
                    let result = CurvatureDiagnostics::from_fields(r, &p, ric, scalar);
                    assert_eq!(result.ricci_square, ric.contracted_square(&p));
                    assert!(result.weyl_square.is_nan());
                }
            }
        }
    }

    #[test]
    fn replay_inconsistent_scaling_preserves_binary_units_but_not_integer_order() {
        let raw = Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.));
        let x = LorentzianMetric::try_new(raw).unwrap();
        assert_eq!(x, x.scaled(2.).unwrap().scaled(0.5).unwrap());
        for (u, v) in [(3., 5.), (1.5, 2.5)] {
            let p = x.scaled(u).unwrap().scaled(v).unwrap();
            let q = x.scaled(v).unwrap().scaled(u).unwrap();
            assert_eq!(p.components(), q.components());
            assert_ne!(p, q);
            assert_eq!(
                p,
                LorentzianMetric::try_scaled(raw, u)
                    .unwrap()
                    .scaled(v)
                    .unwrap()
            );
            assert_eq!(p, p.scaled(2.).unwrap().scaled(0.5).unwrap());
        }
    }

    #[test]
    fn replay_inconsistent_scaling_keeps_exact_initial_order() {
        let factor = 1. + 3. * f64::EPSILON;
        let mut reference = None;
        for z in [1. + f64::EPSILON, 1.] {
            let raw = Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., z));
            let x = LorentzianMetric::try_new(raw).unwrap();
            let p = x
                .scaled(3.)
                .unwrap()
                .scaled(5.)
                .unwrap()
                .scaled(factor)
                .unwrap();
            let dg = MetricDerivatives::zero();
            let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                if (i, j) == (2, 2) && a == b && a < 2 {
                    -2f64.powi(61) * p.components()[(a, b)].abs()
                } else {
                    0.
                }
            });
            let r = RiemannTensor::from_connection(
                &LeviCivitaConnection::from_metric(&p, &dg),
                &ConnectionDerivatives::from_metric(&p, &dg, &h),
            );
            let ric = RicciTensor::from_riemann(&r);
            let measure = |m: &LorentzianMetric| {
                let s = ric.scalar_curvature(m);
                (
                    s,
                    CurvatureDiagnostics::from_fields(&r, m, &ric, s).weyl_square,
                )
            };
            let direct = p.scaled(2.).unwrap();
            let (s, k) = measure(&direct);
            assert!(s == 0. && k.is_finite(), "s={s}, K={k}");
            for initial in [
                x.scaled(5.).unwrap(),
                LorentzianMetric::try_scaled(raw, 5.).unwrap(),
            ] {
                let other = initial
                    .scaled(3.)
                    .unwrap()
                    .scaled(factor)
                    .unwrap()
                    .scaled(2.)
                    .unwrap();
                // Both paths agree on the curved plane. The last, flat
                // axis must not decide whether the two histories match.
                for i in 0..3 {
                    assert_eq!(other.components()[(i, i)], direct.components()[(i, i)]);
                }
                let (t, w) = measure(&other);
                let first = *reference.get_or_insert(t);
                assert!(
                    t == first && t < -3. && t > -3.1 && w.is_nan(),
                    "z={z} t={t} first={first} W={w}"
                );
            }
        }
    }

    #[test]
    fn replay_inconsistent_scaling_cannot_jump_across_sibling_metrics() {
        let u = f64::EPSILON;
        let x = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(
            -1.,
            1. + 3. * u,
            1.,
            1.,
        )))
        .unwrap();
        let p = x.scaled(3.).unwrap();

        let scale = 2f64.powi(52);
        let dg = MetricDerivatives::zero();
        let ddg = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (2, 2, 0, 0) => -6. * scale,
            (2, 2, 1, 1) => -2. * (3. + 8. * u) * scale,
            _ => 0.,
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&p, &dg),
            &ConnectionDerivatives::from_metric(&p, &dg, &ddg),
        );
        let ric = RicciTensor::from_riemann(&r);
        let check = |m: &LorentzianMetric| {
            let scalar = ric.scalar_curvature(m);
            (
                scalar,
                CurvatureDiagnostics::from_fields(&r, m, &ric, scalar).weyl_square,
            )
        };
        for factor in [5., 7.] {
            let h = x.scaled(factor).unwrap();
            let y = h.scaled(3.).unwrap();
            let direct = p.scaled(factor).unwrap();
            // The second case even has identical displayed components.
            if factor == 7. {
                assert_eq!(y.components(), direct.components());
            }
            let (s, w) = check(&h);
            let (t, z) = check(&y);
            assert!(s < 0. && w.is_nan(), "s={s}, w={w}");
            assert!(
                (t - s / 3.).abs() <= u * t.abs() && z.is_nan(),
                "s={s}, t={t}, z={z}"
            );
            let (d, q) = check(&direct);
            assert!(d == 0. && q.is_finite(), "d={d}, q={q}");
        }
    }

    #[test]
    fn replay_inconsistent_scaling_must_start_at_the_latest_jet() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
                .unwrap()
                .scaled(0.1)
                .unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            if (i, j) == (2, 2) && x == y && x < 2 {
                -2. * metric.components()[(x, x)].abs() * 2f64.powi(55)
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        for g in [
            metric.clone(),
            metric.scaled(2.).unwrap(),
            metric.scaled(0.3).unwrap(),
            metric.scaled(0.3).unwrap().scaled(0.2).unwrap(),
            LorentzianMetric::try_scaled(*metric.components(), 0.3).unwrap(),
        ] {
            let scalar = ricci.scalar_curvature(&g);
            assert_eq!(scalar, 0.);
            let d = CurvatureDiagnostics::from_fields(&r, &g, &ricci, scalar);
            assert!(d.weyl_square.is_finite());
        }
        let measure = |g: &LorentzianMetric| {
            CurvatureDiagnostics::from_fields(&r, g, &ricci, ricci.scalar_curvature(g)).weyl_square
        };
        let twice = metric.scaled(2.).unwrap();
        let k = measure(&metric);
        assert!(k.is_finite() && k != 0.);
        assert_eq!(measure(&twice), k / 4.);
        assert_eq!(
            measure(&LorentzianMetric::try_scaled(*metric.components(), 2.).unwrap()),
            k / 4.
        );
    }

    #[test]
    fn replay_inconsistent_signature_follows_oriented_frame_columns() {
        for t in 0..4 {
            let mut diag = Vector4::new(1., 2., 3., 4.);
            diag[t] = -diag[t];
            let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&diag)).unwrap();
            assert_eq!(g.signature(), [-1, 1, 1, 1]);
        }
    }

    #[test]
    fn replay_inconsistent_new_jet_uses_the_visible_polar_metric() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let scaled = metric.scaled(0.1).unwrap().scaled(10.).unwrap();
        assert_eq!(metric.components(), scaled.components());
        // A flat plane in polar coordinates with g_22 = (1 + k*x)^2.
        let k = 2f64.powi(27);
        let first =
            MetricDerivatives::from_fn(|i, a, b| if (i, a, b) == (1, 2, 2) { 2. * k } else { 0. });
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 2, 2) {
                2. * k * k
            } else {
                0.
            }
        });
        for g in [&metric, &scaled] {
            let r = RiemannTensor::from_connection(
                &LeviCivitaConnection::from_metric(g, &first),
                &ConnectionDerivatives::from_metric(g, &first, &second),
            );
            let ric = RicciTensor::from_riemann(&r);
            assert_eq!(ric.scalar_curvature(g), 0.);
            assert!(r.is_near_zero(0.));
        }
    }

    #[test]
    fn replay_inconsistent_complex_overflow_midpoint_keeps_the_perturbation() {
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 1, 0, 0) => 3. * 2f64.powi(1022),
                (2, 2, 0, 0) => -2f64.powi(968),
                (3, 3, 0, 0) => 2f64.powi(968),
                (2, 3, 0, 0) => -2f64.powi(-302),
                (2, 3, 0, 1) => -0.125,
                _ => 0.,
            }
        });
        // The small side of 2^1024 +/- sqrt((2^970+i)^2+2^-600)
        // is strictly below the overflow midpoint, not on it.
        let (d, _) = from_hessian([-0.25, 0.25, 0.25, 0.25], h);
        let r = d.weyl_self_dual_eigenvalues;
        assert_eq!(
            r.map(|z| z.re),
            [f64::NEG_INFINITY, f64::MAX, f64::INFINITY],
            "{r:?}"
        );
    }

    #[test]
    fn replay_inconsistent_scaling_has_canonical_binary_units() {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
            .unwrap()
            .scaled(0.1)
            .unwrap();
        let mut current = g.clone();
        for n in [1, 128, 128, 128] {
            current = current
                .scaled(2f64.powi(n))
                .unwrap()
                .scaled(2f64.powi(-n))
                .unwrap();
            assert!(
                current == g,
                "reversible scaling by 2^{n} changed the metric"
            );
        }
    }

    #[test]
    fn replay_inconsistent_small_electric_root_does_not_round_to_zero() {
        let t = f64::from_bits(1);
        let b = 2f64.powi(-30);
        let s = 1. + b;
        for sign in [1., -1.] {
            let h = MetricSecondDerivatives::from_fn(|i, j, x, y| match (i, j, x, y) {
                (1, 1, 0, 0) => -3. * t * sign,
                (2, 2, 0, 0) => -4. * s,
                (3, 3, 0, 0) => 4. * s,
                _ => 0.,
            });
            let (d, _) = from_hessian([-s, 1. - b, 1., 1.], h);
            // The middle root is sign*t/(2*(1-b*b)), strictly past
            // the tie between zero and the first subnormal.
            let r = d.weyl_self_dual_eigenvalues;
            assert_eq!(r.map(|z| z.re), [-1., sign * t, 1.], "{r:?}");
        }
    }

    #[test]
    fn replay_inconsistent_complex_small_roots_keep_the_lifted_residual() {
        let t = f64::from_bits(1);
        let b = 2f64.powi(-30);
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 1, 0, 0) => 6. * t,
                (1, 2, 0, 3) => 2. * t,
                _ => 0.,
            }
        });
        let (d, _) = from_hessian([-1. - b, 1. - b, 1., 1.], h);
        let r = d.weyl_self_dual_eigenvalues;
        assert_eq!(r.map(|z| z.re), [-t, t, t], "{r:?}");
    }

    #[test]
    fn replay_inconsistent_nonfinite_sibling_does_not_erase_finite_imaginary_parts() {
        let m = 3. * 2f64.powi(1017);
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 1, 0, 0) => 12. * m,
                (2, 2, 0, 0) => -4. * m,
                (3, 3, 0, 0) => -8. * m,
                (2, 3, 0, 1) => 2f64.powi(-100),
                _ => 0.,
            }
        });
        let (d, _) = from_hessian([-0.25, 0.25, 0.25, 0.25], h);
        let r = d.weyl_self_dual_eigenvalues;
        assert_eq!(r.iter().filter(|z| z.re.is_infinite()).count(), 1, "{r:?}");
        let mut imag = r.map(|z| z.im);
        imag.sort_by(f64::total_cmp);
        let h = 2f64.powi(-97);
        assert_eq!(imag, [-h, 0., h], "{r:?}");
    }

    #[test]
    fn replay_inconsistent_conjugate_pair_rounds_each_lane_once() {
        let t = f64::from_bits(1);
        for imaginary in [false, true] {
            let g = if imaginary { 2. } else { 1. };
            let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
                match (imaginary, i.min(j), i.max(j), x.min(y), x.max(y)) {
                    (false, 1, 1, 0, 0) => 8. * t,
                    (false, 2, 3, 0, 1) => 2.,
                    (true, 2, 2, 0, 0) => -16.,
                    (true, 3, 3, 0, 0) => 16.,
                    (true, 1, 2, 0, 3) => 5. * t,
                    (true, 1, 3, 0, 2) => -5. * t,
                    _ => 0.,
                }
            });
            let (d, _) = from_hessian([-g, g, g, g], h);
            // The common projection is 2t/3 in magnitude, not
            // half of an already rounded 4t/3.
            let roots = d.weyl_self_dual_eigenvalues;
            let minor = roots.map(|v| if imaginary { v.im.abs() } else { v.re.abs() });
            assert_eq!(minor, [t; 3], "{roots:?}");
        }
    }

    #[test]
    fn replay_inconsistent_double_root_straddles_the_subnormal_midpoint() {
        let t = f64::from_bits(1);
        let b = 2f64.powi(-30);
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 1, 0, 0) => 6. * t,
                (1, 2, 0, 3) => t,
                (1, 3, 0, 2) => -t,
                _ => 0.,
            }
        });
        let (d, _) = from_hessian([-1. - b, 1. - b, 1., 1.], h);
        let roots = d.weyl_self_dual_eigenvalues;
        assert!(
            roots.iter().all(|v| v.re.abs() == t && v.im.abs() == t),
            "{roots:?}"
        );
    }

    #[test]
    fn replay_inconsistent_dual_channel_at_the_last_finite_bin() {
        let u = f64::EPSILON;
        let m = 2f64.powi(510);
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 2, 0, 0) => -4. * (1. - u) * m,
                (1, 3, 0, 0) => -6. * m,
                (1, 1, 0, 3) => 2. * m,
                (2, 2, 0, 1) => 4. * u * m,
                _ => 0.,
            }
        });
        let (d, _) = from_hessian([-1., 1., 1., 1.], h);
        assert_eq!(d.weyl_self_dual_squared, f64::MAX);
    }

    #[test]
    fn replay_inconsistent_scaling_preserves_the_electric_axis() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 0, 0) {
                12.
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        let mut g = metric;
        for _ in 0..325 {
            g = g
                .scaled(1. + f64::EPSILON)
                .unwrap()
                .scaled(1. - f64::EPSILON)
                .unwrap();
        }
        let d = CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g));
        let roots = d.weyl_self_dual_eigenvalues;
        assert_eq!(roots.map(|z| z.re), [-2., 1., 1.], "{roots:?}");
        assert!(roots.iter().all(|z| z.im == 0.));
    }

    #[test]
    fn replay_inconsistent_newton_start_below_the_subnormal_range() {
        let g = 2f64.powi(35);
        let a = 2f64.powi(-1014);
        let t = f64::from_bits(1);
        let second = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 2, 0, 0) => -12. * a,
                (2, 3, 0, 0) => -16. * a,
                (1, 1, 0, 2) => 20. * a,
                (3, 3, 0, 0) => 12. * t,
                _ => 0.,
            }
        });
        // Even the largest eigenvalue is below 10 * 2^-1084.
        let (d, _) = from_hessian([-g, g, g, g], second.clone());
        let roots = d.weyl_self_dual_eigenvalues;
        assert!(roots.iter().all(|z| z.re == 0. && z.im == 0.), "{roots:?}");

        // At 2^30 the unit is now the smallest subnormal. Ignoring
        // terms below 2^-60 of that unit, the cube has magnitude 120.
        let g = 2f64.powi(30);
        let (d, _) = from_hessian([-g, g, g, g], second);
        let roots = d.weyl_self_dual_eigenvalues;
        let mut re = roots.map(|z| z.re.abs().to_bits());
        let mut im = roots.map(|z| z.im.abs().to_bits());
        re.sort_unstable();
        im.sort_unstable();
        assert_eq!(re, [0, 4, 4]);
        assert_eq!(im, [2, 2, 5]);
    }

    #[test]
    fn replay_inconsistent_warp_preserves_the_mixed_tensor() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 0, 0) {
                -2.
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        let scale = 0.1;
        let mut input = *metric.components();
        input[(2, 3)] = f64::EPSILON;
        input[(3, 2)] = -f64::EPSILON;
        let normalized = LorentzianMetric::try_scaled(input, scale).unwrap();
        assert_eq!(
            normalized.components(),
            metric.scaled(scale).unwrap().components()
        );
        for (base, warp) in [
            (normalized, None),
            (
                metric.clone(),
                Some(WarpFactor::from_multiplier(scale).unwrap()),
            ),
            (metric.scaled(scale).unwrap(), None),
        ] {
            let internal = InternalMetric::try_new(nalgebra::DMatrix::identity(1, 1)).unwrap();
            let product = ProductMetric::try_new(base, internal, None, warp).unwrap();
            let g = product.effective_base_metric().unwrap();
            let d = CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g));
            let expected = 4. / (27. * scale * scale);
            assert!(
                (d.weyl_square / expected - 1.).abs() < 1e-13,
                "{warp:?}: {}",
                d.weyl_square
            );
        }
    }

    #[test]
    fn replay_flat_axis_roundoff_preserves_weyl() {
        let d = perturbed_scale(3., 1., 0.);
        assert_eq!(d.weyl_square, 4. / 243.);
    }

    #[test]
    fn replay_flat_axis_roundoff_preserves_trace() {
        let d = perturbed_scale(1., 3., 2.0_f64.powi(60));
        assert_eq!(d.scalar_curvature, -2.);
    }

    #[test]
    fn invariants_are_covariant_under_oriented_coordinate_changes() {
        let c = diagonal_weyl([-1.0, -1.0, 2.0], [0.0, 1.0, -1.0]);
        // Q = E - i B, so the exact spectrum is (-1, -1-i, 2+i).
        let i = Complex64::new(2.0, 3.0);
        let j = Complex64::new(-0.5, -1.5);
        let shear = Matrix4::new(
            1.0, 0.25, 0.0, 0.0, 0.0, 1.0, 0.0, -0.5, 0.0, 0.0, 2.0, 0.0, 0.5, 0.0, 0.0, 1.0,
        );
        let boost = Matrix4::new(
            1.25, 0.75, 0.0, 0.0, 0.75, 1.25, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let flip = Matrix4::from_diagonal(&Vector4::new(1.0, -1.0, 1.0, 1.0));
        for change in [Matrix4::identity(), shear, boost, shear * flip] {
            let expected = |v: Complex64| {
                if change.determinant() < 0.0 {
                    v.conj()
                } else {
                    v
                }
            };
            let d = measure(change, &c);
            assert!((d.weyl_self_dual_invariant_i - expected(i)).norm() < 1e-11);
            assert!((d.weyl_self_dual_invariant_j - expected(j)).norm() < 1e-11);
            assert!((d.weyl_square - 16.0 * i.re).abs() < 1e-10);
            assert!((d.weyl_dual_contraction + 16.0 * expected(i).im).abs() < 1e-10);
            let q = d.weyl_self_dual_matrix;
            assert!((q[0][0] + q[1][1] + q[2][2]).norm() < 1e-12);
            for (u, row) in q.iter().enumerate() {
                for (v, &value) in row.iter().enumerate() {
                    assert!((value - q[v][u]).norm() < 1e-12);
                    assert_eq!(d.weyl_anti_self_dual_matrix[u][v], value.conj());
                }
            }
            for root in [
                Complex64::new(-1.0, 0.0),
                Complex64::new(-1.0, -1.0),
                Complex64::new(2.0, 1.0),
            ] {
                assert!(d
                    .weyl_self_dual_eigenvalues
                    .iter()
                    .any(|&v| (v - expected(root)).norm() < 1e-11));
            }
        }
    }

    #[test]
    fn diagonal_inverse_respects_independent_axes_and_degeneracy() {
        let s = 7.0 / 16.0;
        let mut g = Matrix4::from_diagonal(&Vector4::new(-1.0, s * s, 1.0, 1.0));
        let metric = LorentzianMetric::try_new(g).unwrap();
        assert_eq!(metric.inverse()[(0, 0)], -1.0);
        assert_eq!(metric.inverse()[(1, 1)], 1.0 / (s * s));
        assert_eq!(metric.inverse()[(2, 2)], 1.0);
        g[(1, 1)] = 0.0;
        assert!(matches!(
            LorentzianMetric::try_new(g),
            Err(MetricError::Degenerate)
        ));
    }

    #[test]
    fn a_boost_does_not_merge_distinct_roots() {
        let c = diagonal_weyl([0.0, -1.0, 1.0], [0.0; 3]);
        let (a, b) = (257.0 / 32.0, 255.0 / 32.0);
        let boost = Matrix4::new(
            a, b, 0.0, 0.0, b, a, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let d = measure(boost, &c);
        assert!((d.weyl_self_dual_invariant_i - 1.0).norm() < 1e-10);
        assert!(d.weyl_self_dual_invariant_j.norm() < 1e-10);
        for (root, want) in d.weyl_self_dual_eigenvalues.iter().zip([-1.0, 0.0, 1.0]) {
            assert!((*root - want).norm() < 1e-9, "{root:?} versus {want}");
        }
    }

    #[test]
    fn boosted_cubic_keeps_the_small_difference_of_large_products() {
        let c = diagonal_weyl([-1.0, -1.0, 2.0], [0.0; 3]);
        let (a, b) = (512.0 + 1.0 / 2048.0, 512.0 - 1.0 / 2048.0);
        assert_eq!(a * a - b * b, 1.0);
        let boost = Matrix4::new(
            a, b, 0.0, 0.0, b, a, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let d = measure(boost, &c);
        let (i, j) = (d.weyl_self_dual_invariant_i, d.weyl_self_dual_invariant_j);
        assert!((j + 1.0).norm() < 1e-10, "I={i}, J={j}");
        assert!((i - 3.0).norm() < 1e-10, "I={i}, J={j}");
        assert!(d.weyl_self_dual_discriminant.norm() < 1e-9);
    }

    #[test]
    fn boosted_close_pair_is_still_resolved() {
        let z = |x| Complex64::new(x, 0.0);
        let m = |x: f64| Complex64::new(0.0, -x);
        let (a, b) = (512.0 + 1.0 / 2048.0, 512.0 - 1.0 / 2048.0);
        for d in [2.0_f64.powi(-17), 2.0_f64.powi(-31), 0.0] {
            let q = [
                [z(1.0), z(a * d), m(b * d)],
                [z(a * d), z(a * a + 2.0 * b * b), m(3.0 * a * b)],
                [m(b * d), m(3.0 * a * b), z(-b * b - 2.0 * a * a)],
            ];
            let (i, j, delta, mut roots) = super::spectrum(q);
            roots.sort_by(|x, y| x.re.total_cmp(&y.re));
            assert!((i - (3.0 + d * d)).norm() < 1e-14);
            assert!((j - (1.0 - d * d)).norm() < 1e-14);
            let expected = d * d * (9.0 - d * d).powi(2);
            assert!(
                (delta - expected).norm() <= 1e-10 * expected,
                "{delta} vs {expected}"
            );
            for (root, want) in roots.into_iter().zip([-2.0, 1.0 - d, 1.0 + d]) {
                assert!((root - want).norm() < 1e-12, "d={d}: {root} vs {want}");
            }
        }
    }

    #[test]
    fn discriminant_survives_rounded_traces() {
        let d = 2.0_f64.powi(-31);
        let mut q = [[Complex64::default(); 3]; 3];
        for (k, value) in [-2.0, 1.0 - d, 1.0 + d].into_iter().enumerate() {
            q[k][k] = Complex64::new(1024.0 * value, 0.0);
        }
        let (_, _, delta, _) = super::spectrum(q);
        assert!((delta - 20.25).norm() < 1e-12, "{delta} vs 20.25");
    }

    fn tidal(s: f64, second: MetricSecondDerivatives) -> CurvatureDiagnostics {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-s * s, 1.0, 1.0, 1.0)))
                .unwrap();
        let first = MetricDerivatives::zero();
        let connection = LeviCivitaConnection::from_metric(&metric, &first);
        let partials = ConnectionDerivatives::from_metric(&metric, &first, &second);
        let tensor = RiemannTensor::from_connection(&connection, &partials);
        let ricci = RicciTensor::from_riemann(&tensor);
        CurvatureDiagnostics::from_fields(&tensor, &metric, &ricci, ricci.scalar_curvature(&metric))
    }

    fn from_hessian(g: [f64; 4], second: MetricSecondDerivatives) -> (CurvatureDiagnostics, f64) {
        let metric = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::from(g))).unwrap();
        let first = MetricDerivatives::zero();
        let connection = LeviCivitaConnection::from_metric(&metric, &first);
        let partials = ConnectionDerivatives::from_metric(&metric, &first, &second);
        let tensor = RiemannTensor::from_connection(&connection, &partials);
        let ricci = RicciTensor::from_riemann(&tensor);
        let scalar = ricci.scalar_curvature(&metric);
        (
            CurvatureDiagnostics::from_fields(&tensor, &metric, &ricci, scalar),
            ricci.contracted_square(&metric),
        )
    }

    #[test]
    fn replay_inconsistent_four_form_above_a_mixed_background() {
        let g = Matrix4::from_diagonal(&Vector4::new(-2., 2., 2., 2.)) + Matrix4::repeat(1.);
        let metric = LorentzianMetric::try_new(g).unwrap();
        let dg = MetricDerivatives::zero();
        let c = LeviCivitaConnection::from_metric(&metric, &dg);
        for skew in [0., 1., -1.] {
            let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                let flat =
                    g[(i, a)] * g[(j, b)] + g[(i, b)] * g[(j, a)] - 2. * g[(i, j)] * g[(a, b)];
                flat * 2f64.powi(46) + skew * levi_civita_symbol([i, j, a, b])
            });
            let r = RiemannTensor::from_connection(
                &c,
                &ConnectionDerivatives::from_metric(&metric, &dg, &h),
            );
            let ric = RicciTensor::from_riemann(&r);
            let d =
                CurvatureDiagnostics::from_fields(&r, &metric, &ric, ric.scalar_curvature(&metric));
            assert!(d.kretschmann.is_finite());
            assert_eq!(d.weyl_square.is_nan(), skew != 0., "skew={skew}");
        }
    }

    #[test]
    fn replay_inconsistent_invalid_derivative_cannot_certify_a_foreign_ricci() {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
            .unwrap();
        let dg = MetricDerivatives::zero();
        let connection = LeviCivitaConnection::from_metric(&g, &dg);
        let build = |invalid| {
            let second = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (2, 2, 0..=1, 0..=1) => -2. * 2f64.powi(27),
                (3, 3, 0, 0) | (3, 3, 1, 1) if invalid => -2. * 2f64.powi(-27),
                // This nonsymmetric partial disappears on antisymmetrization.
                (1, 2, 1, 2) if invalid => 2.,
                _ => 0.,
            });
            RiemannTensor::from_connection(
                &connection,
                &ConnectionDerivatives::from_metric(&g, &dg, &second),
            )
        };
        let good = build(false);
        let bad = build(true);
        let a = RicciTensor::from_riemann(&good);
        let b = RicciTensor::from_riemann(&bad);
        assert!(a == b);
        assert_eq!(b.contracted_square(&g), 4.);
        assert!(CurvatureDiagnostics::from_fields(&good, &g, &a, 0.)
            .weyl_square
            .is_finite());
        for (r, ric) in [(&good, &b), (&bad, &a), (&bad, &b)] {
            let d = CurvatureDiagnostics::from_fields(r, &g, ric, 0.);
            assert!(d.weyl_square.is_nan());
            assert!(d.weyl_self_dual_invariant_i.re.is_nan());
        }
    }

    #[test]
    fn replay_inconsistent_equal_rounded_ricci_can_hide_a_null_perturbation() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::zero();
        let c = LeviCivitaConnection::from_metric(&metric, &dg);
        let build = |u: f64| {
            let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (2, 2, 0..=1, 0..=1) => -2. * 2f64.powi(27),
                (3, 3, 0, 0) | (3, 3, 1, 1) => -2. * u,
                _ => 0.,
            });
            RiemannTensor::from_connection(
                &c,
                &ConnectionDerivatives::from_metric(&metric, &dg, &h),
            )
        };
        let a = build(0.);
        let b = build(2f64.powi(-27));
        let ra = RicciTensor::from_riemann(&a);
        let rb = RicciTensor::from_riemann(&b);
        assert!(ra == rb);
        assert_eq!(ra.scalar_curvature(&metric), 0.);
        assert_eq!(rb.scalar_curvature(&metric), 0.);
        assert_eq!(ra.contracted_square(&metric), 0.);
        assert_eq!(rb.contracted_square(&metric), 4.);
        for (r, ric) in [(&a, &rb), (&b, &ra)] {
            let diag = CurvatureDiagnostics::from_fields(r, &metric, ric, 0.);
            assert!(diag.weyl_square.is_nan());
            assert_eq!(diag.ricci_square, ric.contracted_square(&metric));
        }
        let rebuilt = RicciTensor::from_riemann(&build(2f64.powi(-27)));
        assert!(CurvatureDiagnostics::from_fields(&b, &metric, &rebuilt, 0.)
            .weyl_square
            .is_finite());
    }

    #[test]
    fn replay_inconsistent_permutation_is_not_roundoff() {
        let g = LorentzianMetric::try_new(Matrix4::new(
            0., 0., -1., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.,
        ))
        .unwrap();
        let dg = MetricDerivatives::zero();
        let m = 2.0_f64.powi(47);
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (2, 2, 0, 1) => -2. * (m + 1.),
            (2, 2, 1, 0) => -2. * m,
            _ => 0.,
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&g, &dg),
            &ConnectionDerivatives::from_metric(&g, &dg, &h),
        );
        let bianchi = r.component(0, 0, 2, 1) + r.component(0, 2, 1, 0) + r.component(0, 1, 0, 2);
        assert_eq!(bianchi.abs(), 1.);
        let ricci = RicciTensor::from_riemann(&r);
        let d = CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g));
        assert!(d.weyl_square.is_nan());
    }

    #[test]
    fn replay_inconsistent_scalar_cannot_define_a_weyl_spectrum() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let first = MetricDerivatives::zero();
        let second = MetricSecondDerivatives::zero();
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &first),
            &ConnectionDerivatives::from_metric(&metric, &first, &second),
        );
        let ricci = RicciTensor::from_riemann(&r);
        for scalar in [6., f64::EPSILON] {
            let d = CurvatureDiagnostics::from_fields(&r, &metric, &ricci, scalar);
            assert_eq!(d.kretschmann, 0.);
            assert_eq!(d.ricci_square, 0.);
            assert_eq!(d.scalar_curvature, scalar);
            assert!(d.weyl_square.is_nan());
            assert!(d.weyl_self_dual_matrix[0][0].re.is_nan());
            assert!(d.weyl_self_dual_eigenvalues.iter().all(|v| v.re.is_nan()));
        }
    }

    #[test]
    fn replay_inconsistent_ricci_with_matching_trace_is_not_a_weyl_tensor() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let first = MetricDerivatives::zero();
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (1, 1, 0, 0) => -2.,
            (2, 2, 0, 0) => 2.,
            _ => 0.,
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &first),
            &ConnectionDerivatives::from_metric(&metric, &first, &second),
        );
        let flat = RiemannTensor::from_components([[[[0.; DIM]; DIM]; DIM]; DIM]);
        let actual = RicciTensor::from_riemann(&r);
        assert_eq!(actual.scalar_curvature(&metric), 0.);
        let empty = RicciTensor::from_riemann(&flat);
        for (tensor, ricci) in [(&r, &empty), (&flat, &actual)] {
            let d = CurvatureDiagnostics::from_fields(tensor, &metric, ricci, 0.);
            assert!(d.weyl_square.is_nan());
        }
    }

    #[test]
    fn replay_stencil_constant_metric_has_zero_derivatives() {
        let mut g = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0));
        g[(0, 1)] = f64::EPSILON;
        let (_, first, second) =
            finite_difference_metric_data(|_| g, [0.0; 4], 2.0_f64.powi(-26)).unwrap();
        assert_eq!(first, MetricDerivatives::zero());
        for i in 0..DIM {
            assert_eq!(second.partial(i, i, 0, 1), 0.0);
            assert_eq!(second.partial(i, i, 1, 0), 0.0);
        }
        assert_eq!(second, MetricSecondDerivatives::zero());
    }

    #[test]
    fn replay_stencil_accepts_roundoff_in_a_null_chart() {
        // Pulling back diag(-9,1,1,1) can round g02 and g20 differently.
        let tiny = -2.0_f64.powi(-54);
        let mut g = Matrix4::new(
            0.0, -2.0, tiny, 0.0, -2.0, 0.0, -0.6, 0.0, 0.0, -0.6, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let m = LorentzianMetric::try_new(g).unwrap();
        assert_eq!(m.components()[(0, 2)], tiny * 0.5);
        assert_eq!(m.components()[(2, 0)], tiny * 0.5);
        g[(0, 2)] = 1e-6;
        assert!(matches!(
            LorentzianMetric::try_new(g),
            Err(MetricError::NonSymmetric(_))
        ));
    }

    fn frame_from_independent_inputs(dg: f64, curvature: f64) -> CurvatureDiagnostics {
        let mut g = Matrix4::zeros();
        g[(0, 1)] = -1.;
        g[(1, 0)] = -1.;
        g[(2, 2)] = 1.;
        g[(3, 3)] = 1.;
        let metric = LorentzianMetric::try_new(g).unwrap();
        let first =
            MetricDerivatives::from_fn(|i, j, k| if (i, j, k) == (1, 2, 1) { dg } else { 0. });
        let second = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if (i, j, k, l) == (2, 2, 3, 3) {
                curvature
            } else {
                0.
            }
        });
        let conn = LeviCivitaConnection::from_metric(&metric, &first);
        assert_eq!(conn.coefficient(0, 1, 2), -dg / 2.);
        assert_eq!(conn.coefficient(0, 2, 1), 0.);
        let partials =
            ConnectionDerivatives::from_metric(&metric, &MetricDerivatives::zero(), &second);
        let r = RiemannTensor::from_connection(&conn, &partials);
        let ricci = RicciTensor::from_riemann(&r);
        CurvatureDiagnostics::from_fields(&r, &metric, &ricci, ricci.scalar_curvature(&metric))
    }

    #[test]
    fn replay_inconsistent_constant_partials_keep_commuting_symbols_flat() {
        // Embedded two-dimensional null chart. A_0=[2u,b;0,0],
        // A_1=[b,b;0,1-u] commute, but summing rounded products leaves
        // a spurious 2^-53. D_i=A_i^T g+g A_i and H_ij=A_j^T D_i+D_i A_j.
        let u = 2f64.powi(-27);
        let b = 1. + u;
        let mut g = Matrix4::identity();
        g[(0, 0)] = 0.;
        g[(0, 1)] = 1.;
        g[(1, 0)] = 1.;
        let metric = LorentzianMetric::try_new(g).unwrap();
        let first = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (0, 0, 1) | (0, 1, 0) => 2. * u,
            (0, 1, 1) => 2. * b,
            (1, 0, 1) | (1, 1, 0) => 2.,
            (1, 1, 1) => 4.,
            _ => 0.,
        });
        let second = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            let (off, diag) = match (i, j) {
                (0, 0) => (4. * u * u, 4. * u * b),
                (0, 1) | (1, 0) => (4. * u, 4. * b),
                (1, 1) => (4., 12. - 4. * u),
                _ => return 0.,
            };
            match (k, l) {
                (0, 1) | (1, 0) => off,
                (1, 1) => diag,
                _ => 0.,
            }
        });
        let conn = LeviCivitaConnection::from_metric(&metric, &first);
        let from_chart = ConnectionDerivatives::from_metric(&metric, &first, &second);
        let constant = ConnectionDerivatives::from_metric(
            &metric,
            &MetricDerivatives::zero(),
            &MetricSecondDerivatives::zero(),
        );
        assert_eq!(from_chart, constant);
        for partials in [from_chart, constant] {
            let r = RiemannTensor::from_connection(&conn, &partials);
            assert_eq!(r.component(0, 1, 0, 1), 0.);
            assert!(r.is_near_zero(0.));
            let rc = RicciTensor::from_riemann(&r);
            let d = CurvatureDiagnostics::from_fields(&r, &metric, &rc, 0.);
            assert_eq!(d.weyl_square, 0.);
        }
    }

    #[test]
    fn replay_inconsistent_connections_can_share_all_rounded_components() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let m = 2f64.powi(27);
        let first = |d: f64| {
            MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
                (1, 2, 3) | (1, 3, 2) => 2. * m,
                (3, 1, 2) | (3, 2, 1) => 2. * d,
                _ => 0.,
            })
        };
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 2, 2) {
                2. * m * m
            } else {
                0.
            }
        });
        let a = LeviCivitaConnection::from_metric(&metric, &first(0.));
        let b = LeviCivitaConnection::from_metric(&metric, &first(1. / m));
        assert_eq!(a.coefficients(), b.coefficients());
        let partials = ConnectionDerivatives::from_metric(&metric, &first(1. / m), &second);
        let valid = RiemannTensor::from_connection(&b, &partials);
        assert_eq!(valid.component(1, 2, 1, 2), -2.);
        let mixed = RiemannTensor::from_connection(&a, &partials);
        // Use the supplied coefficients and partials literally, not B's hidden jet.
        assert_eq!(mixed.component(1, 2, 1, 2), 0.);
        assert_eq!(mixed.component(2, 1, 1, 2), 2.);
        let ricci = RicciTensor::from_riemann(&mixed);
        let d = CurvatureDiagnostics::from_fields(
            &mixed,
            &metric,
            &ricci,
            ricci.scalar_curvature(&metric),
        );
        assert!(d.weyl_square.is_nan());
    }

    #[test]
    fn replay_inconsistent_real_leakage_from_a_magnetic_spectrum() {
        let m = 2f64.powi(60);
        let n = 5. * 2f64.powi(45);
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (1, 1, 0, 2) | (1, 1, 2, 0) => 4. * m,
            (2, 2, 0, 3) | (2, 2, 3, 0) => 4. * n,
            (3, 3, 0, 1) | (3, 3, 1, 0) => 4.,
            _ => 0.,
        });
        let (d, _) = from_hessian([-1., 1., 1., 1.], second);
        let roots = d.weyl_self_dual_eigenvalues;
        assert!(d.weyl_self_dual_invariant_i.re < 0.);
        assert!(
            roots.iter().all(|z| z.im.is_finite() && z.re == 0.),
            "{roots:?}"
        );
        assert!(roots.iter().any(|z| z.im.abs() >= m));
    }

    #[test]
    fn replay_inconsistent_connection_cannot_certify_flatness() {
        assert_eq!(frame_from_independent_inputs(0., 0.).weyl_square, 0.);
        let d = frame_from_independent_inputs(2., 0.);
        assert_eq!(d.kretschmann, 0.);
        assert!(d.weyl_square.is_nan());
    }

    #[test]
    fn replay_inconsistent_connection_cannot_borrow_a_valid_jet() {
        let valid = frame_from_independent_inputs(0., -6.);
        assert_eq!(valid.weyl_square, 12.);
        // All connection coefficients round to zero, but the metric
        // derivative is not symmetric and cannot certify a Weyl tensor.
        let d = frame_from_independent_inputs(-f64::from_bits(1), -6.);
        assert_eq!(d.kretschmann, valid.kretschmann);
        assert!(d.weyl_self_dual_invariant_i.re.is_nan());
    }

    #[test]
    fn replay_stencil_a_four_form_is_not_a_weyl_tensor() {
        let second =
            MetricSecondDerivatives::from_fn(|i, j, a, b| levi_civita_symbol([i, j, a, b]));
        let d = tidal(1.0, second);
        assert_eq!(d.kretschmann, -24.0);
        assert!(d.weyl_square.is_nan());
        assert!(d
            .weyl_self_dual_eigenvalues
            .iter()
            .all(|v| v.re.is_nan() && v.im.is_nan()));
    }

    #[test]
    fn replay_chart_subtracts_the_einstein_trace_before_rounding() {
        let m = 2.0_f64.powi(53);
        let observed = [1., 9.].map(|scale| {
            let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(
                -scale, 1., 1., 1.,
            )))
            .unwrap();
            let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (1, 1, 0, 0) => -2. * m * scale,
                (2, 2, 0, 0) => -4. * scale,
                (3, 3, 0, 0) => 2. * scale,
                (2, 2, 3, 3) => -2.,
                _ => 0.,
            });
            let f = MetricDerivatives::zero();
            let r = RiemannTensor::from_connection(
                &LeviCivitaConnection::from_metric(&g, &f),
                &ConnectionDerivatives::from_metric(&g, &f, &h),
            );
            let ric = RicciTensor::from_riemann(&r);
            let scalar = ric.scalar_curvature(&g);
            assert_eq!(scalar, -2. * m);
            let with_zero = EinsteinTensor::from_ricci(&ric, 0., &g);
            assert_eq!(with_zero.component(0, 0), ric.component(0, 0));
            EinsteinTensor::from_ricci(&ric, scalar, &g).component(0, 0)
        });
        // R00=(m+1)*scale; the trace subtraction cancels m*scale.
        assert_eq!(observed, [1., 9.]);
    }

    #[test]
    fn replay_chart_averages_a_linear_stencil_only_after_differencing() {
        let h = 2.0_f64.powi(-26);
        let sample = |x: &[f64; 4]| {
            let mut g = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
            g[(0, 1)] = 1.5 + h * x[2];
            g[(1, 0)] = g[(0, 1)] + f64::EPSILON;
            g
        };
        let (_, first, second) = finite_difference_metric_data(sample, [0.; 4], h).unwrap();
        assert_eq!(second.partial(2, 2, 0, 1), 0.);
        assert_eq!(first.partial(2, 0, 1), h);
        assert_eq!(first.partial(2, 1, 0), h);
        assert_eq!(second, MetricSecondDerivatives::zero());
    }

    #[test]
    fn replay_chart_detects_a_unit_defect_beside_a_large_wave() {
        for power in [44, 52] {
            let m = 2.0_f64.powi(power);
            let d = tidal(
                1.,
                MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                    (2, 2, 0, 1) => -2. * (m + 1.),
                    (2, 2, 0..=1, 0..=1) => -2. * m,
                    _ => 0.,
                }),
            );
            // Four copies of M^2 - (M+1)^2 after all four contractions.
            assert_eq!(d.kretschmann, -8. * m - 4.);
            assert!(d.weyl_square.is_nan());
        }
    }

    #[test]
    fn replay_chart_subtraction_preserves_mixed_stencil() {
        let h = 2.0_f64.powi(-29);
        let sample = |p: &[f64; 4]| {
            let mut g = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
            let (x, y) = (p[2], p[3]);
            let entry = y * (y + h) / (2. * h * h) + (h - x) * (h - y);
            g[(0, 1)] = entry;
            g[(1, 0)] = entry;
            g
        };
        let (_, _, second) = finite_difference_metric_data(sample, [0.; 4], h).unwrap();
        assert_eq!(second.partial(2, 3, 0, 1), 1.);
        assert_eq!(second.partial(3, 2, 1, 0), 1.);
    }

    #[test]
    fn replay_chart_roundoff_in_a_second_null_chart() {
        let u = 1. + 2.0_f64.powi(-51);
        let a = Matrix4::new(
            9. / 8.,
            u,
            0.,
            0.,
            27. / 8.,
            3. * u,
            1. / 8.,
            0.,
            0.,
            1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
        );
        let diagonal = [-9., 1., 1., 1.];
        let g = Matrix4::from_fn(|i, j| {
            (0..DIM)
                .map(|p| a[(p, i)] * diagonal[p] * a[(p, j)])
                .sum::<f64>()
        });
        assert_eq!(g[(0, 1)], 0.);
        assert_eq!(g[(1, 0)], 8. * f64::EPSILON);
        let metric = LorentzianMetric::try_new(g).unwrap();
        assert_eq!(metric.components()[(0, 1)], 4. * f64::EPSILON);
    }

    #[test]
    fn replay_chart_equivalent_ricci_from_another_wave() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let first = MetricDerivatives::zero();
        let conn = LeviCivitaConnection::from_metric(&metric, &first);
        let wave = |axis: usize| {
            let second = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                if (i, j, a, b) == (2, 2, 3, 3) {
                    -6.
                } else if i == axis && j == axis && a < 2 && b < 2 {
                    -2. * 2.0_f64.powi(512)
                } else {
                    0.
                }
            });
            let derivatives = ConnectionDerivatives::from_metric(&metric, &first, &second);
            RiemannTensor::from_connection(&conn, &derivatives)
        };
        let (a, b) = (wave(2), wave(3));
        assert_ne!(a, b);
        let ricci = RicciTensor::from_riemann(&b);
        assert_eq!(RicciTensor::from_riemann(&a), ricci);
        assert_eq!(ricci.scalar_curvature(&metric), 6.);
        let cross = CurvatureDiagnostics::from_fields(&a, &metric, &ricci, 6.);
        assert_eq!(cross.ricci_square, 18.);
        assert_eq!(cross.kretschmann, 36.);
    }

    #[test]
    fn replay_chart_wave_does_not_hide_unrelated_asymmetry() {
        let m = 2.0_f64.powi(46);
        let d = tidal(
            1.,
            MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (0, 1, 2, 3) | (0, 1, 3, 2) => 2.,
                (2, 2, 0..=1, 0..=1) => -2. * m,
                (3, 3, 0..=1, 0..=1) => 2. * m,
                _ => 0.,
            }),
        );
        assert_eq!(d.kretschmann, -12.);
        assert!(d.weyl_square.is_nan());
    }

    #[test]
    fn replay_chart_zero_determinant_retains_both_eigenvalue_components() {
        let m = 2.0_f64.powi(60);
        let d = tidal(
            1.,
            MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (1, 1, 0, 0) => 4. * m,
                (2, 2, 0, 0) => -4. * m,
                (1, 2, 0, 3) | (1, 2, 3, 0) | (2, 1, 0, 3) | (2, 1, 3, 0) => -2.,
                _ => 0.,
            }),
        );
        // Q is diagonal: (-M+i, M-i, 0). The small channel is not optional.
        let mut roots = d.weyl_self_dual_eigenvalues;
        roots.sort_by(|x, y| x.re.total_cmp(&y.re));
        assert_eq!((roots[0].re, roots[0].im), (-m, 1.), "{roots:?}");
        assert_eq!((roots[1].re, roots[1].im), (0., 0.));
        assert_eq!((roots[2].re, roots[2].im), (m, -1.));
    }

    #[test]
    fn replay_chart_constant_connection_has_vanishing_derivative() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 103., 1., 1.)))
                .unwrap();
        let k = 2.0_f64.powi(27);
        // g_11 = 103 exp(k x^1) gives Gamma^1_11 = k/2 everywhere.
        let first = MetricDerivatives::from_fn(
            |i, a, b| if (i, a, b) == (1, 1, 1) { 103. * k } else { 0. },
        );
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 1, 1) {
                103. * k * k
            } else {
                0.
            }
        });
        let d = ConnectionDerivatives::from_metric(&metric, &first, &second);
        assert_eq!(d.partial(1, 1, 1, 1), 0.);
    }

    #[test]
    fn replay_chart_unrelated_shear_does_not_hide_a_unit_defect() {
        let m = 2.0_f64.powi(48);
        let mut g = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 2.));
        g[(2, 3)] = 1.;
        g[(3, 2)] = 1.;
        let metric = LorentzianMetric::try_new(g).unwrap();
        let first = MetricDerivatives::zero();
        let second = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (1, 1, 0, 0) => -2. * m,
            (0, 1, 0, 1) | (0, 1, 1, 0) => 1.,
            _ => 0.,
        });
        let conn = LeviCivitaConnection::from_metric(&metric, &first);
        let d = ConnectionDerivatives::from_metric(&metric, &first, &second);
        let r = RiemannTensor::from_connection(&conn, &d);
        let ricci = RicciTensor::from_riemann(&r);
        let diagnostics =
            CurvatureDiagnostics::from_fields(&r, &metric, &ricci, ricci.scalar_curvature(&metric));
        assert!(diagnostics.weyl_square.is_nan(), "{diagnostics:?}");
    }

    fn at_new_scale(h: MetricSecondDerivatives, scale: f64) -> CurvatureDiagnostics {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::zero();
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        let g = metric.scaled(scale).unwrap();
        let d = CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g));
        assert_eq!(d.ricci_square, ricci.contracted_square(&g));
        d
    }

    #[test]
    fn replay_rescale_ricci_before_rounding() {
        let m = 2.0_f64.powi(60);
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (2, 2, 0..=1, 0..=1) => -2. * m,
            (3, 3, 0, 0) => -2.,
            _ => 0.,
        });
        let d = at_new_scale(h, 4.);
        assert_eq!(d.scalar_curvature, -0.5);
        assert_eq!(d.ricci_square, (2. * m + 2.) / 16.);
    }

    #[test]
    fn replay_rescale_nearly_chiral_wave() {
        let m = 2.0_f64.powi(27);
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            match (i.min(j), i.max(j), a.min(b), a.max(b)) {
                (1, 1, 0, 0) => 8. * m,
                (2, 2, 0, 0) => -8. * m,
                (1, 2, 0, 0) => -4. * m,
                (1, 3, 0, 0) => -4.,
                (1, 2, 0, 3) => -2. * m,
                _ => 0.,
            }
        });
        let d = at_new_scale(h, 4.);
        assert_eq!(d.weyl_anti_self_dual_squared, 0.5);
    }

    #[test]
    fn replay_rescale_null_wave_with_large_components() {
        let m = 2.0_f64.powi(520);
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
            (2, 2, 3, 3) => -6.,
            (2, 2, 0..=1, 0..=1) => -2. * m,
            (3, 3, 0..=1, 0..=1) => 2. * m,
            _ => 0.,
        });
        let d = at_new_scale(h, 4.);
        assert_eq!(d.weyl_square, 0.75);
    }

    #[test]
    fn replay_inconsistent_scaling_cannot_overflow_the_discriminant() {
        let m = 2f64.powi(170);
        let t = 2f64.powi(141);
        for s in [1., 3., 5., 7., 9., 13., 16.] {
            let second = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                match (i.min(j), i.max(j), a.min(b), a.max(b)) {
                    (1, 1, 0, 0) | (1, 2, 0, 0) => -2. * m,
                    (2, 2, 0, 0) => 2. * m,
                    (1, 3, 0, 0) => -28. * s * t,
                    (1, 2, 0, 3) => -3. * s * m,
                    (1, 1, 0, 3) => 2. * s * m,
                    (1, 1, 0, 2) => 20. * t,
                    _ => 0.,
                }
            });
            let (d, _) = from_hessian([-1., 1., 1., s * s], second);
            // Im(Delta)/2^1024 = 1 - 9*2^-56 + O(2^-106).
            assert_eq!(d.weyl_self_dual_discriminant.im, f64::MAX, "s={s}");
            assert_eq!(
                d.weyl_self_dual_discriminant.re.to_bits(),
                f64::MAX.to_bits() - 2
            );
        }
    }

    #[test]
    fn replay_scale_preserves_the_mixed_tensor() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
            if (i, j, a, b) == (1, 1, 0, 0) {
                -2.
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&metric, &dg),
            &ConnectionDerivatives::from_metric(&metric, &dg, &h),
        );
        let ricci = RicciTensor::from_riemann(&r);
        for scale in [2., 3., 0.25, 0.1, 0.3] {
            for g in [
                metric.scaled(scale).unwrap(),
                LorentzianMetric::try_scaled(*metric.components(), scale).unwrap(),
                metric
                    .scaled(scale)
                    .unwrap()
                    .scaled(0.1)
                    .unwrap()
                    .scaled(10.)
                    .unwrap(),
            ] {
                let d =
                    CurvatureDiagnostics::from_fields(&r, &g, &ricci, ricci.scalar_curvature(&g));
                let expected = 4. / (27. * scale * scale);
                assert!(
                    (d.weyl_square / expected - 1.).abs() < 1e-13,
                    "{scale}: {}",
                    d.weyl_square
                );
            }
        }
        // Literal components alone cannot prove that the off-ratio
        // entry was a final rounding and not a change of one axis.
        let literal = LorentzianMetric::try_new(*metric.scaled(0.1).unwrap().components()).unwrap();
        let d = CurvatureDiagnostics::from_fields(
            &r,
            &literal,
            &ricci,
            ricci.scalar_curvature(&literal),
        );
        assert!(d.weyl_square.is_nan());
    }

    #[test]
    fn replay_scale_keeps_small_orthogonal_components() {
        let m = 2.0_f64.powi(60);
        let d = tidal(
            1.,
            MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (1, 1, 0, 0) => 12. * m,
                (2, 2, 0, 0) => -4. * m,
                (3, 3, 0, 0) => -8. * m,
                (2, 3, 0, 1) | (3, 2, 0, 1) | (2, 3, 1, 0) | (3, 2, 1, 0) => 2.,
                _ => 0.,
            }),
        );
        let mut roots = d.weyl_self_dual_eigenvalues;
        roots.sort_by(|x, y| x.re.total_cmp(&y.re));
        for (root, (re, im)) in roots.iter().zip([(-3., 0.), (1., -1.), (2., 1.)]) {
            assert!(
                (root.re / m - re).abs() < 1e-13 && (root.im - im).abs() < 1e-13,
                "{roots:?}"
            );
        }
    }

    #[test]
    fn replay_scale_finite_christoffel_coefficient() {
        let metric = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(
            -1.,
            49. / 64.,
            1.,
            1.,
        )))
        .unwrap();
        let dg = MetricDerivatives::from_fn(|i, a, b| match (i, a, b) {
            (2, 1, 2) | (2, 2, 1) => 49. * 2.0_f64.powi(1017),
            _ => 0.,
        });
        let c = LeviCivitaConnection::from_metric(&metric, &dg);
        assert_eq!(c.coefficient(1, 2, 2), 2.0_f64.powi(1023));
    }

    #[test]
    fn replay_chart_large_conjugate_pair_retains_real_part() {
        let b = 2.0_f64.powi(60);
        let d = tidal(
            1.,
            MetricSecondDerivatives::from_fn(|i, j, a, c| match (i, j, a, c) {
                (1, 1, 0, 0) => 12.,
                (2, 3, 0, 1) | (3, 2, 0, 1) | (2, 3, 1, 0) | (3, 2, 1, 0) => 2. * b,
                _ => 0.,
            }),
        );
        let mut roots = d.weyl_self_dual_eigenvalues;
        roots.sort_by(|x, y| x.im.total_cmp(&y.im));
        assert!(
            (roots[0].re - 1.).abs() < 1e-12 && (roots[2].re - 1.).abs() < 1e-12,
            "{roots:?}"
        );
        assert!(
            (roots[1].re + 2.).abs() < 1e-12 && roots[1].im == 0.,
            "{roots:?}"
        );
    }

    #[test]
    fn replay_fields_distinguish_close_complex_conjugate_roots() {
        let r = 2.0_f64.powi(60);
        for b in [1.0, 2.0] {
            let d = tidal(
                1.0,
                MetricSecondDerivatives::from_fn(|i, j, a, c| match (i, j, a, c) {
                    (1, 1, 0, 0) => 12.0 * r,
                    (2, 3, 0, 1) | (3, 2, 0, 1) | (2, 3, 1, 0) | (3, 2, 1, 0) => 2.0 * b,
                    _ => 0.0,
                }),
            );
            let mut roots = d.weyl_self_dual_eigenvalues;
            roots.sort_by(|x, y| x.im.total_cmp(&y.im));
            assert!(
                (roots[0].im + b).abs() < 1e-12 && (roots[2].im - b).abs() < 1e-12,
                "{roots:?}"
            );
        }
    }

    #[test]
    fn replay_fields_smallest_root_survives_invariant_scaling() {
        let m = 2.0_f64.powi(100);
        let t = 2.0_f64.powi(-1000);
        let h = [0.0, -4.0 * m, 4.0 * m, -6.0 * t];
        let d = tidal(
            1.0,
            MetricSecondDerivatives::from_fn(|i, j, a, b| {
                if i == j && a == 0 && b == 0 {
                    h[i]
                } else {
                    0.0
                }
            }),
        );
        let roots = d.weyl_self_dual_eigenvalues;
        assert!((roots[1] / t - 1.0).norm() < 1e-13, "{roots:?}");
    }

    #[test]
    fn replay_fields_exponent_near_the_normal_boundary() {
        let tiny = 2.0_f64.powi(-500);
        let z = |v| Complex64::new(v, 0.0);
        let (_, j, _, _) = super::spectrum([
            [z(1.0), z(0.0), z(tiny)],
            [z(0.0), z(-1.0), z(0.0)],
            [z(tiny), z(0.0), z(0.0)],
        ]);
        assert_eq!(j, z(-2.0_f64.powi(-1001)));
    }

    #[test]
    fn replay_fields_an_asymmetric_jet_cannot_claim_flatness() {
        let d = tidal(
            1.0,
            MetricSecondDerivatives::from_fn(|i, j, a, b| match (i, j, a, b) {
                (0, 1, 2, 3) | (0, 1, 3, 2) => 2.0,
                _ => 0.0,
            }),
        );
        // No Riemann pair-exchange symmetry: do not copy the upper half.
        assert_eq!(d.kretschmann, -12.0);
    }

    #[test]
    fn replay_fields_tensor_equality_ignores_precision_storage() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();
        let first = MetricDerivatives::zero();
        let conn = LeviCivitaConnection::from_metric(&metric, &first);
        let tensor = |v| {
            let h = MetricSecondDerivatives::from_fn(|i, j, a, b| {
                if (i, j, a, b) == (1, 1, 1, 1) {
                    v
                } else {
                    0.0
                }
            });
            let partials = ConnectionDerivatives::from_metric(&metric, &first, &h);
            RiemannTensor::from_connection(&conn, &partials)
        };
        let (a, b) = (tensor(0.0), tensor(1.0));
        assert!(a == b && RicciTensor::from_riemann(&a) == RicciTensor::from_riemann(&b));
    }

    #[test]
    fn replay_fields_small_metric_requires_relative_symmetry() {
        let mut g = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)) * 2.0_f64.powi(-39);
        g[(0, 1)] = 2.0_f64.powi(-40);
        assert!(matches!(
            LorentzianMetric::try_new(g),
            Err(MetricError::NonSymmetric(_))
        ));
    }

    #[test]
    fn replay_chart_null_wave_survives_nonbinary_axes() {
        let m = 2.0_f64.powi(34);
        for s in [3.0, 1.0] {
            let v = [s, 3.0, 0.0, 0.0];
            let h = MetricSecondDerivatives::from_fn(|l, k, i, j| match (l, k) {
                (2, 2) => -2.0 * m * v[i] * v[j],
                (3, 3) => 2.0 * m * v[i] * v[j],
                _ => 0.0,
            });
            let (d, contraction) = from_hessian([-49.0 * s * s, 441.0, 9.0, 9.0], h);
            assert!(
                d.weyl_self_dual_invariant_i.norm() < 1e-10,
                "s={s}, I={}",
                d.weyl_self_dual_invariant_i
            );
            assert!(contraction.abs() < 1e-10 && d.kretschmann.abs() < 1e-10);
        }
    }

    #[test]
    fn replay_chart_ricci_square_preserves_division_residuals() {
        let m = 2.0_f64.powi(30);
        let h = MetricSecondDerivatives::from_fn(|l, k, i, j| {
            if (l, k) == (2, 2) && i < 2 && j < 2 {
                -2.0 * [[m + 1.0, m], [m, m - 1.0]][i][j]
            } else {
                0.0
            }
        });
        let (d, r) = from_hessian([-1.0, 1.0, 9.0, 1.0], h);
        assert!((r - 6.0 / 81.0).abs() < 1e-12, "Ricci^2={r}");
        assert_eq!(d.ricci_square, r);
        assert!((d.scalar_curvature + 4.0 / 9.0).abs() < 1e-12);
        assert!((d.kretschmann - 8.0 / 81.0).abs() < 1e-12);
        assert!((d.weyl_square - 4.0 / 243.0).abs() < 1e-12);
    }

    fn mixed_wave(power: i32) -> CurvatureDiagnostics {
        let v = [1.0, 1.0, 0.0, 0.0];
        let m = 2.0_f64.powi(power);
        tidal(
            1.0,
            MetricSecondDerivatives::from_fn(|l, k, i, j| match (l, k) {
                (2, 2) if i == 3 && j == 3 => -6.0,
                (2, 2) => -2.0 * m * v[i] * v[j],
                (3, 3) => 2.0 * m * v[i] * v[j],
                _ => 0.0,
            }),
        )
    }

    #[test]
    fn replay_chart_wave_keeps_the_small_spatial_curvature() {
        let d = mixed_wave(60);
        let i = d.weyl_self_dual_invariant_i;
        assert!((i - 0.75).norm() < 1e-12, "I={i}");
        assert_eq!(
            (d.scalar_curvature, d.ricci_square, d.kretschmann),
            (6.0, 18.0, 36.0)
        );
        assert_eq!(d.weyl_square, 12.0);
    }

    #[test]
    fn replay_chart_intermediate_overflow_does_not_destroy_contractions() {
        let d = mixed_wave(512);
        assert_eq!((d.kretschmann, d.weyl_square), (36.0, 12.0));
        assert!((d.weyl_self_dual_invariant_i - 0.75).norm() < 1e-12);
    }

    #[test]
    fn replay_chart_degree_six_survives_trace_normalization() {
        let m = 2.0_f64.powi(180);
        let u = 2.0_f64.powi(-70);
        let t = u + 2.0_f64.powi(-90);
        let z = |x| Complex64::new(x, 0.0);
        let b = |x: f64| Complex64::new(0.0, -x);
        let q = [
            [z(m), b(m), z(t)],
            [b(m), z(-m), b(u)],
            [z(t), b(u), z(0.0)],
        ];
        let (i, j, delta, roots) = super::spectrum(q);
        assert_eq!(i, z((t - u) * (t + u)));
        assert_eq!(j, z(-0.5));
        assert!((delta + 6.75).norm() < 1e-12, "D={delta}, roots={roots:?}");
        for root in roots {
            assert!((root.powu(3) - 1.0).norm() < 1e-12);
        }
    }

    #[test]
    fn replay_review_null_wave_is_invariant_under_a_change_of_time_unit() {
        let a = 2.0_f64.powi(26);
        for s in [1.0, 49.0 / 32.0] {
            let v = [s, 1.0, 0.0, 0.0];
            let d = tidal(
                s,
                MetricSecondDerivatives::from_fn(|l, m, i, j| match (l, m) {
                    (2, 2) => 2.0 * a * v[i] * v[j],
                    (3, 3) => -2.0 * a * v[i] * v[j],
                    _ => 0.0,
                }),
            );
            assert!(d.weyl_self_dual_invariant_i.norm() < 1e-10, "s={s}: {d:?}");
            assert!(d.weyl_self_dual_invariant_j.norm() < 1e-10);
            assert!(d.weyl_square.abs() < 1e-10);
            assert!(d.kretschmann.abs() < 1e-10);
        }
    }

    #[test]
    fn replay_review_ricci_and_weyl_keep_the_finite_residual() {
        let m = 2.0_f64.powi(30);
        let d = tidal(
            1.0,
            MetricSecondDerivatives::from_fn(|l, k, i, j| {
                if (l, k) == (2, 2) && i < 2 && j < 2 {
                    -2.0 * [[m + 1.0, m], [m, m - 1.0]][i][j]
                } else {
                    0.0
                }
            }),
        );
        assert_eq!(d.scalar_curvature, -4.0);
        assert!((d.ricci_square - 6.0).abs() < 1e-10, "{d:?}");
        assert!((d.kretschmann - 8.0).abs() < 1e-10);
        assert!((d.weyl_square - 4.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn replay_review_cubic_keeps_tiny_products_of_large_entries() {
        let m = 2.0_f64.powi(360);
        let t = 2.0_f64.powi(-180);
        let z = |x| Complex64::new(x, 0.0);
        let b = Complex64::new(0.0, -m);
        let q = [[z(m), b, z(t)], [b, z(-m), z(0.0)], [z(t), z(0.0), z(0.0)]];
        let (i, j, delta, roots) = super::spectrum(q);
        assert_eq!(i, z(t * t), "J={j}, delta={delta}, roots={roots:?}");
        assert_eq!(j, z(-0.5));
        assert!((delta + 6.75).norm() < 1e-12);
        for root in roots {
            assert!((root.norm() - 1.0).abs() < 1e-12);
            assert!((root.powu(3) - 1.0).norm() < 1e-12);
        }
    }

    #[test]
    fn invalid_components_have_no_flat_spectrum() {
        for invalid in [f64::NAN, f64::INFINITY] {
            let q = [[Complex64::new(invalid, invalid); 3]; 3];
            let (i, j, d, values) = super::spectrum(q);
            assert!([i, j, d].into_iter().chain(values).all(|x| !x.is_finite()));
        }
    }

    #[test]
    fn nearly_cancelling_cubic_keeps_the_real_root() {
        let b = 113_511.0 / 65_536.0;
        for sign in [-1.0, 1.0] {
            let c = diagonal_weyl([-2.0 * sign, sign, sign], [0.0, b, -b]);
            let d = measure(Matrix4::identity(), &c);
            let roots = d.weyl_self_dual_eigenvalues;
            for expected in [
                Complex64::new(-2.0 * sign, 0.0),
                Complex64::new(sign, b),
                Complex64::new(sign, -b),
            ] {
                assert!(
                    roots.iter().any(|&v| (v - expected).norm() < 1e-10),
                    "{roots:?} missing {expected}"
                );
            }
        }
    }

    #[test]
    fn resolvable_neighbours_are_not_an_exact_double_root() {
        let gap = 2f64.powi(-17);
        let expected = [-2.0, 1.0 - gap, 1.0 + gap];
        let c = diagonal_weyl(expected, [0.0; 3]);
        let d = measure(Matrix4::identity(), &c);
        for (root, want) in d.weyl_self_dual_eigenvalues.iter().zip(expected) {
            assert!((*root - want).norm() < 1e-9, "{root:?} versus {want}");
        }
    }

    #[test]
    fn weak_trace_free_mode_is_not_mistaken_for_a_triple_root() {
        let weak = 2f64.powi(-45);
        let c = diagonal_weyl([weak, -weak, 0.0], [0.0; 3]);
        let d = measure(Matrix4::identity(), &c);
        assert!((d.weyl_self_dual_invariant_i.re / (weak * weak) - 1.0).abs() < 1e-11);
        for (actual, expected) in d.weyl_self_dual_eigenvalues.iter().zip([-1.0, 0.0, 1.0]) {
            assert!((*actual / weak - expected).norm() < 1e-10)
        }
    }
}
