// SPDX-License-Identifier: AGPL-3.0-or-later
//! Contract a finite metric jet before rounding any of its raised components.
//!
//! Every binary64 input is an integer divided by a common power q of two.
//! Use the 4x4 adjugate and the six oriented pairs: no numerical inverse,
//! square root or choice of observer enters the rational contractions. Only
//! the pseudoscalar part carries a factor sqrt(-det(q*g)). The *displayed*
//! matrix is separately projected into the metric's floating point frame.

use super::{
    weyl_frame::{roots_with_delta, PAIRS},
    CurvatureDiagnostics, LeviCivitaConnection, LorentzianMetric, MetricDerivatives,
    MetricSecondDerivatives, RiemannTensor, DIM,
};
use nalgebra::Matrix4;
use num_bigint::BigInt as Z;
use num_complex::Complex64;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::array::from_fn;
use std::sync::{Arc, OnceLock};

type Square<const N: usize> = [[Z; N]; N];
type Four = Square<DIM>;
type Six = Square<6>;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Jet {
    pub(super) metric: LorentzianMetric,
    first: MetricDerivatives,
    second: MetricSecondDerivatives,
}

#[derive(Debug)]
pub(super) struct Contractions {
    mixed: Arc<Mixed>,
    original: bool,
    pub(super) metric: Matrix4<f64>,
    scale: Option<Arc<UniformMetric>>,
    pub(super) ricci: [[f64; DIM]; DIM],
    pub(super) einstein: [[f64; DIM]; DIM],
    pub(super) scalar_curvature: f64,
    pub(super) ricci_square: f64,
    frame: Matrix4<f64>,
    grid: Four,
    bits: usize,
    det: Z,
    trace_r: Z,
    square: OnceLock<(f64, Option<Six>)>,
    full: OnceLock<CurvatureDiagnostics>,
}

fn table<const N: usize>(f: impl Fn(usize, usize) -> Z) -> Square<N> {
    from_fn(|i| from_fn(|j| f(i, j)))
}

fn product<const N: usize>(a: &Square<N>, b: &Square<N>) -> Square<N> {
    table(|i, j| (0..N).map(|k| &a[i][k] * &b[k][j]).sum())
}

fn trace<const N: usize>(a: &Square<N>) -> Z {
    (0..N).map(|k| &a[k][k]).sum()
}

// Smallest nonnegative shift making the significand integral.
fn shift(x: f64) -> usize {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 2047) as usize;
    let low = (bits.trailing_zeros() as usize).min(52);
    1075_usize.saturating_sub(biased.max(1) + low)
}

fn integer(x: f64, bits: usize) -> Z {
    let raw = x.to_bits();
    let exponent = ((raw >> 52) & 2047) as usize;
    let mantissa = (raw & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
    let aligned = (Z::from(mantissa) << (exponent.max(1) + bits)) >> 1075_usize;
    if x.is_sign_negative() {
        -aligned
    } else {
        aligned
    }
}

type ScaleStep = (i32, f64);

// Store a canonical, descending sequence of power-of-two blocks. Forking
// a metric copies only the block handles. On append, coalesce the binary
// carry in one pass; each step is recopied at most once per level on a
// linear path. Keep values rather than hashes for exact prefix checks.
#[derive(Clone, Debug, Default, PartialEq)]
struct ScaleSteps(Vec<Arc<[ScaleStep]>>);

impl ScaleSteps {
    fn push(&mut self, step: ScaleStep) {
        let mut size = 1;
        let mut split = self.0.len();
        while split > 0 && self.0[split - 1].len() == size {
            split -= 1;
            size *= 2;
        }
        let mut block = Vec::with_capacity(size);
        for part in &self.0[split..] {
            block.extend_from_slice(part);
        }
        block.push(step);
        self.0.truncate(split);
        self.0.push(block.into());
    }

    fn iter(&self) -> impl Iterator<Item = &ScaleStep> {
        self.0.iter().flat_map(|part| part.iter())
    }

    fn starts_with(&self, prefix: &Self) -> bool {
        let mut steps = self.iter();
        prefix.iter().all(|step| steps.next() == Some(step))
    }
}

// A uniform rescaling preserves antisymmetry exactly. Rounding each
// entry of (say) diag(-1,3,1,1)*0.1 separately loses this relation.
// Retain the pre-rounding metric for contractions, but only when the
// caller actually applied a uniform scaling through the metric API.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct UniformMetric {
    entries: Four,
    bits: usize,
    origin: Matrix4<f64>,
    // Ordered factors other than reversible binary conversions, with
    // the exact unit change before each.
    steps: Arc<ScaleSteps>,
    unit_power: i32,
}

impl UniformMetric {
    pub(super) fn scaled(
        components: &Matrix4<f64>,
        previous: Option<&Self>,
        factor: f64,
        rounded: &Matrix4<f64>,
    ) -> Option<Arc<Self>> {
        let base = previous.map_or_else(
            || components.iter().copied().map(shift).max().unwrap_or(0),
            |p| p.bits,
        );
        let extra = shift(factor);
        let multiplier = integer(factor, extra);
        let product_bits = base + extra;
        // try_scaled validates the scaled input. Symmetrizing before
        // scaling can round a particular pair differently. Keep the
        // verified representative for that pair, not for unrelated
        // entries whose exact products still describe the input.
        let bits = if previous.is_none() {
            rounded
                .iter()
                .copied()
                .map(shift)
                .fold(product_bits, usize::max)
        } else {
            product_bits
        };
        let entries = table(|i, j| {
            let v = if let Some(p) = previous {
                // Continue from the captured products, not their
                // rounded display (even on a lossy subnormal step).
                &p.entries[i][j] * &multiplier
            } else {
                let x = components[(i, j)];
                if x != components[(j, i)] || x * factor != rounded[(i, j)] {
                    return integer(rounded[(i, j)], bits);
                }
                integer(x, base) * &multiplier
            };
            v << (bits - product_bits)
        });
        // Exact products do not imply interchangeable scaling histories:
        // 3 then 5 and 5 then 3 can agree on every displayed component.
        // Only a reversible binary change can start a fresh unit system.
        let reversible = factor > 0.
            && multiplier
                .trailing_zeros()
                .is_some_and(|n| n + 1 == multiplier.bits())
            && rounded
                .iter()
                .zip(components.iter())
                .all(|(&x, &y)| x == y * factor && x / factor == y);
        if previous.is_none() && reversible {
            return None;
        }
        let (origin, mut steps, mut unit_power) = previous.map_or_else(
            || (*components, Arc::default(), 0),
            |p| (p.origin, Arc::clone(&p.steps), p.unit_power),
        );
        // A run of exact power-of-two conversions is reversible. Its
        // exponent is bounded by the range of a nonzero f64 component.
        // Do not compress a lossy subnormal conversion.
        if reversible {
            unit_power += multiplier.bits() as i32 - 1 - extra as i32;
        } else {
            Arc::make_mut(&mut steps).push((unit_power, factor));
            unit_power = 0;
        }
        // Equivalent dyadics must compare equal. In particular do not
        // grow the determinant's input on every scale/unscale cycle.
        let common = entries
            .iter()
            .flatten()
            .filter_map(Z::trailing_zeros)
            .min()
            .unwrap_or(0)
            .min(bits as u64) as usize;
        Some(Arc::new(Self {
            entries: entries.map(|row| row.map(|x| x >> common)),
            bits: bits - common,
            origin,
            steps,
            unit_power,
        }))
    }

    // A jet can start *after* a rounded scaling. Only a further uniform
    // dyadic change applies to its grid; never infer one from approximate
    // equality, or from the displayed components of an unrelated metric.
    fn factor_to(&self, next: &Self) -> Option<(Z, usize)> {
        // A ratio of final products cannot distinguish (x*3)*5 from
        // (x*5)*3. Only a continuation of this path inherits the jet's
        // rounded starting grid. Exact binary unit changes stay free.
        if self.origin != next.origin || !next.steps.starts_with(&self.steps) {
            return None;
        }
        let mut pairs = self
            .entries
            .iter()
            .flatten()
            .zip(next.entries.iter().flatten());
        let (a, b) = pairs.clone().find(|(x, _)| !x.is_zero())?;
        if a.sign() != b.sign() || !pairs.all(|(x, y)| x * b == y * a) {
            return None;
        }
        let factor = BigRational::new(b << self.bits, a << next.bits);
        let shift = factor.denom().trailing_zeros()?;
        (factor.denom().bits() == shift + 1).then(|| (factor.numer().clone(), shift as usize))
    }
}

fn ratio(value: &Z, scale: &Z) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    // Denominators are shared by all entries of a tensor. Avoid doing a
    // large gcd for every element; ratio_to_f64 rounds the quotient itself.
    BigRational::new_raw(value.clone(), scale.clone())
        .to_f64()
        .unwrap_or(f64::NAN)
}

// The stencil inputs are binary64 samples. Sum them as integers in a
// common binary unit, and divide only once. In particular neither h*h
// nor two differences that almost cancel need fit in a rounded f64.
pub(super) fn stencil<const N: usize>(
    samples: [&Matrix4<f64>; N],
    step: f64,
    factor: u8,
) -> [[f64; DIM]; DIM] {
    let mut result = [[0.; DIM]; DIM];
    for (i, j) in (0..DIM).flat_map(|i| (0..=i).map(move |j| (i, j))) {
        let v = entry(&samples, i, j, step, factor);
        result[i][j] = v;
        result[j][i] = v;
    }
    result
}

fn entry<const N: usize>(
    samples: &[&Matrix4<f64>; N],
    i: usize,
    j: usize,
    step: f64,
    factor: u8,
) -> f64 {
    debug_assert!((N == 2 || N == 4) && step.is_finite() && step > 0.);
    // The sample-by-sample symmetric mean may land on alternate sides
    // of rounding ties. Difference the two entries before dividing by two.
    let mut terms = samples.map(|g| [g[(i, j)], g[(j, i)]]);
    if terms.chunks(2).all(|p| p[0] == p[1]) {
        return 0.;
    }
    for t in terms.iter_mut().skip(1).step_by(2) {
        *t = [-t[0], -t[1]];
    }
    let bits = terms
        .iter()
        .flatten()
        .copied()
        .map(shift)
        .fold(shift(step), usize::max);
    let sum: Z = terms.iter().flatten().map(|&x| integer(x, bits)).sum();
    let h = integer(step, bits);
    let factor = 2 * factor;
    if N == 2 {
        ratio(&sum, &(h * factor))
    } else {
        ratio(&(sum << bits), &(&h * &h * factor))
    }
}

// A metric change acts on the first slot of the *mixed* tensor.
// Do this before rounding: unrelated flat directions may change scale
// independently without invalidating the curvature on the other axes.
#[derive(Clone, Debug)]
enum Numerators {
    // For a consistent jet, retain the compact pair representation.
    Jet { r: Box<Six>, lift: Arc<Four> },
    // The supplied mixed tensor need not have the curvature symmetries
    // in the chart where its connection partials were computed.
    Literal(Box<Array4>),
}

#[derive(Clone, Debug)]
struct Mixed {
    source: Numerators,
    rd: Z,
    ric: Four,
}

impl Contractions {
    // Two captured jets may differ below an ulp of every visible
    // component. Compare Ricci itself, not its trace, norm or allocation.
    pub(super) fn same_ricci(&self, other: &Self) -> bool {
        let (a, b) = (&self.mixed, &other.mixed);
        Arc::ptr_eq(a, b)
            || a.ric
                .iter()
                .flatten()
                .zip(b.ric.iter().flatten())
                .all(|(x, y)| x * &b.rd == y * &a.rd)
    }

    pub(super) fn matches_components(&self, components: &[[f64; DIM]; DIM]) -> bool {
        self.mixed
            .ric
            .iter()
            .flatten()
            .zip(components.iter().flatten())
            .all(|(x, &y)| {
                if !y.is_finite() {
                    return false;
                }
                let bits = shift(y);
                (x << bits) == integer(y, bits) * &self.mixed.rd
            })
    }

    fn contraction_grid(&self, metric: &LorentzianMetric) -> (Four, usize) {
        if let Some(next) = &metric.uniform {
            if let Some((factor, shift)) = self.scale.as_ref().and_then(|s| s.factor_to(next)) {
                return (table(|i, j| &self.grid[i][j] * &factor), self.bits + shift);
            }
            return (next.entries.clone(), next.bits);
        }
        let bits = metric
            .components
            .iter()
            .copied()
            .map(shift)
            .max()
            .unwrap_or(0);
        (table(|i, j| integer(metric.components[(i, j)], bits)), bits)
    }

    pub(super) fn at(self: &Arc<Self>, metric: &LorentzianMetric) -> Option<Arc<Self>> {
        if self.metric == metric.components && self.scale == metric.uniform {
            return Some(Arc::clone(self));
        }
        let (g, bits) = self.contraction_grid(metric);
        let adj = adjugate(&g);
        let det: Z = (0..DIM).map(|i| &g[0][i] * &adj[i][0]).sum();
        if det >= Z::zero() {
            return None;
        }
        Some(self.mixed.measure(metric, g, &adj, det, bits, false))
    }
}

impl Mixed {
    // The last pair antisymmetry and first Bianchi identity hold for
    // the captured mixed tensor. Check both remaining symmetries with
    // exact integers, including all diagonal slots of the first pair.
    fn lower(&self, g: &Four, original: Option<&Z>) -> Option<Six> {
        let (r, lift) = match &self.source {
            Numerators::Jet { r, lift } => (r, lift),
            Numerators::Literal(raw) => return literal_pairs(&apply(raw, g)),
        };
        if let Some(det) = original {
            return Some(table(|i, j| &r[i][j] * det));
        }
        let map = product(g, lift);
        let entry = |a, b, j: usize| {
            let (c, d) = PAIRS[j];
            raised(r, &map, a, b, c, d)
        };
        let lower: Six = table(|i, j| {
            let (a, b) = PAIRS[i];
            entry(a, b, j)
        });
        for (i, &(a, b)) in PAIRS.iter().enumerate() {
            if (0..DIM).any(|p| !entry(p, p, i).is_zero()) {
                return None;
            }
            for j in 0..PAIRS.len() {
                if lower[i][j] != lower[j][i] || lower[i][j] != -entry(b, a, j) {
                    return None;
                }
            }
        }
        Some(lower)
    }
}

type Array4 = [[[[Z; DIM]; DIM]; DIM]; DIM];

// apply rotates the contracted axis to the end. Verify every slot,
// including both diagonals, before reducing a literal tensor to pairs.
fn literal_pairs(lower: &Array4) -> Option<Six> {
    let entry = |a: usize, b: usize, c: usize, d: usize| &lower[b][c][d][a];
    for a in 0..DIM {
        for b in 0..DIM {
            for c in 0..DIM {
                for d in 0..DIM {
                    let v = entry(a, b, c, d);
                    if v != entry(c, d, a, b)
                        || !(v + entry(b, a, c, d)).is_zero()
                        || !(v + entry(a, c, d, b) + entry(a, d, b, c)).is_zero()
                    {
                        return None;
                    }
                }
            }
        }
    }
    Some(table(|i, j| {
        let (a, b) = PAIRS[i];
        let (c, d) = PAIRS[j];
        entry(a, b, c, d).clone()
    }))
}

fn apply(t: &Array4, a: &Four) -> Array4 {
    from_fn(|j| {
        from_fn(|k| from_fn(|l| from_fn(|i| (0..DIM).map(|p| &a[i][p] * &t[p][j][k][l]).sum())))
    })
}

// Lower one slot and raise three. For g = G/q, the net factor is
// q^2/det(G)^3 and the mixed tensor's denominator is applied twice.
fn square_numerator(raw: &Array4, lower: Array4, adj: &Four) -> Z {
    let mut raised = lower;
    for _ in 0..3 {
        raised = apply(&raised, adj);
    }
    raw.iter()
        .flatten()
        .flatten()
        .flatten()
        .zip(raised.iter().flatten().flatten().flatten())
        .map(|(x, y)| x * y)
        .sum()
}

// A literal Riemann tensor has no saved Ricci numerator. Sum its four
// binary64 entries before rounding, even if a partial sum would overflow.
pub(super) fn ricci_entry(r: &RiemannTensor, i: usize, j: usize) -> f64 {
    let v: [f64; DIM] = from_fn(|a| r.component(a, i, a, j));
    if v.iter().any(|x| !x.is_finite()) || v.iter().filter(|&&x| x != 0.).count() < 2 {
        return v.iter().sum();
    }
    let bits = v.iter().copied().map(shift).max().unwrap_or(0);
    let sum = v.into_iter().map(|x| integer(x, bits)).sum();
    ratio(&sum, &(Z::one() << bits))
}

// A symmetric captured jet is certified before raising and rounding.
// Return (K, Weyl symmetries). Never reuse the symmetry decision to
// reduce K: a single unit defect can dominate an indefinite contraction.
pub(super) fn riemann_square(riemann: &RiemannTensor, metric: &LorentzianMetric) -> (f64, bool) {
    if let Some(p) = riemann.precision.as_ref().and_then(|p| p.at(metric)) {
        let (k, lower) = p.square();
        return (*k, !riemann.invalid_jet && lower.is_some());
    }
    let entries = riemann.components().iter().flatten().flatten().flatten();
    if !entries.clone().all(|v| v.is_finite()) {
        return (f64::NAN, false);
    }
    let (bits, g) = if let Some(scale) = &metric.uniform {
        let bits = scale
            .bits
            .max(entries.copied().map(shift).max().unwrap_or(0));
        (
            bits,
            table(|i, j| &scale.entries[i][j] << (bits - scale.bits)),
        )
    } else {
        let bits = entries
            .chain(metric.components.iter())
            .copied()
            .map(shift)
            .max()
            .unwrap_or(0);
        (bits, table(|i, j| integer(metric.components[(i, j)], bits)))
    };
    let raw: Array4 = from_fn(|i| {
        from_fn(|j| from_fn(|k| from_fn(|l| integer(riemann.component(i, j, k, l), bits))))
    });
    let lower = apply(&raw, &g);
    // Only sums of multiple products warrant mixed-chart roundoff.
    // In particular a null chart can merely permute and negate slots.
    let scale = |a: usize, b: usize, c: usize, d: usize| {
        let mut terms = 0;
        let mut bound = Z::zero();
        for p in 0..DIM {
            let term = &g[a][p] * &raw[p][b][c][d];
            if !term.is_zero() {
                terms += 1;
                bound += term.abs();
            }
        }
        (bound, terms > 1)
    };
    let small = |diff: Z, bound: Z, coupled: bool| {
        diff.is_zero() || (coupled && (diff.abs() << 48_usize) <= bound)
    };
    // Never let an ill-formed metric jet regain a Weyl spectrum
    // because raising an index dwarfed its defect. Independently
    // transformed tensors can still have genuine mixed-chart roundoff.
    let mut valid = !riemann.invalid_jet;
    'check: for a in 0..DIM {
        for b in 0..DIM {
            for c in 0..DIM {
                for d in 0..DIM {
                    let v = &lower[b][c][d][a];
                    let (u, mix) = scale(a, b, c, d);
                    let (first, m1) = scale(b, a, c, d);
                    let (last, m2) = scale(a, b, d, c);
                    let (swap, m3) = scale(c, d, a, b);
                    let (left, m4) = scale(a, c, d, b);
                    let (right, m5) = scale(a, d, b, c);
                    if !small(v + &lower[a][c][d][b], &u + first, mix || m1)
                        || !small(v + &lower[b][d][c][a], &u + last, mix || m2)
                        || !small(v - &lower[d][a][b][c], &u + swap, mix || m3)
                        || !small(
                            v + &lower[c][d][b][a] + &lower[d][b][c][a],
                            u + left + right,
                            mix || m4 || m5,
                        )
                    {
                        valid = false;
                        break 'check;
                    }
                }
            }
        }
    }
    // Lower one slot and raise three. The binary units cancel against det^3.
    let adj = adjugate(&g);
    let det: Z = (0..DIM).map(|i| &g[0][i] * &adj[i][0]).sum();
    if det.is_zero() {
        return (f64::NAN, false);
    }
    (
        ratio(&square_numerator(&raw, lower, &adj), &det.pow(3)),
        valid,
    )
}

fn cofactors(metric: &Matrix4<f64>) -> (Four, Z, usize) {
    let bits = metric.iter().map(|&x| shift(x)).max().unwrap_or_default();
    let g: Four = table(|i, j| integer(metric[(i, j)], bits));
    let adj = adjugate(&g);
    let det: Z = (0..DIM).map(|i| &g[0][i] * &adj[i][0]).sum();
    (adj, det, bits)
}

// For G = A / 2^b, det(G) = det(A) / 2^(4b). Its square
// root may still fit even if the determinant rounds to infinity.
pub(super) fn determinant(metric: &Matrix4<f64>) -> f64 {
    let (_, det, bits) = cofactors(metric);
    scaled(&det, &Z::one(), 4 * bits as i32)
}

pub(super) fn volume(metric: &Matrix4<f64>) -> Option<f64> {
    let (_, det, bits) = cofactors(metric);
    det.is_negative()
        .then(|| scaled_volume(&Z::one(), &Z::one(), &(-det), 2 * bits as i32))
}

// A 4x4 cofactor can overflow even when the determinant and every
// inverse entry fit. Invert the integer grid first: for G = A / 2^b,
// G^-1 = 2^b adj(A) / det(A). Round only the final quotients.
pub(super) fn inverse(metric: &Matrix4<f64>) -> Option<Matrix4<f64>> {
    let (adj, det, bits) = cofactors(metric);
    if det.is_zero() {
        return None;
    }
    Some(Matrix4::from_fn(|i, j| ratio(&(&adj[i][j] << bits), &det)))
}

// For symmetric G, |lambda_min| here means the smallest absolute
// eigenvalue. It exceeds t iff G^2 - t^2 I is positive definite.
// Test its leading principal minors in one exact binary unit, without
// squaring extreme coordinates in f64 or rescaling the absolute floor.
pub(super) fn clears_eigen_floor(metric: &Matrix4<f64>, tolerance: f64) -> bool {
    let bits = metric
        .iter()
        .map(|&x| shift(x))
        .fold(shift(tolerance), usize::max);
    let g: Four = table(|i, j| integer(metric[(i, j)], bits));
    let floor = integer(tolerance, bits).pow(2);
    let mut m = product(&g, &g);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] -= &floor;
    }
    if !m[0][0].is_positive() || !minor(&m, (0, 1), (0, 1)).is_positive() {
        return false;
    }
    let adj = adjugate(&m);
    adj[3][3].is_positive()
        && (0..DIM)
            .map(|i| &m[0][i] * &adj[i][0])
            .sum::<Z>()
            .is_positive()
}

fn minor(g: &Four, (a, b): (usize, usize), (c, d): (usize, usize)) -> Z {
    &g[a][c] * &g[b][d] - &g[a][d] * &g[b][c]
}

fn adjugate(g: &Four) -> Four {
    let others = |i| [(i + 1) % 4, (i + 2) % 4, (i + 3) % 4];
    table(|i, j| {
        let [a, b, c] = others(j);
        let [u, v, w] = others(i);
        // Cyclic permutations of the three remaining indices are even.
        let det = &g[a][u] * minor(g, (b, c), (v, w)) - &g[a][v] * minor(g, (b, c), (u, w))
            + &g[a][w] * minor(g, (b, c), (u, v));
        if (i + j) % 2 == 0 {
            det
        } else {
            -det
        }
    })
}

// det(G) * wedge^2(G^-1) is the complementary second minor.
fn inverse_pairs(g: &Four) -> Six {
    table(|i, j| minor(g, PAIRS[(j + 3) % 6], PAIRS[(i + 3) % 6]))
}

fn pair(a: usize, b: usize) -> (usize, i32) {
    match (a, b) {
        (0, b) => (b - 1, 1),
        (a, 0) => (a - 1, -1),
        _ => (8 - a - b, if b == a % 3 + 1 { 1 } else { -1 }),
    }
}

fn raised(r: &Six, adj: &Four, i: usize, j: usize, k: usize, l: usize) -> Z {
    if k == l {
        return Z::zero();
    }
    let (b, sb) = pair(k, l);
    (0..DIM)
        .filter(|&p| p != j)
        .map(|p| {
            let (a, sa) = pair(p, j);
            &adj[i][p] * &r[a][b] * (sa * sb)
        })
        .sum()
}

// The rounded symbols do not identify their exact values. Keep a
// common rational scale so separately constructed first and second
// jets can agree even when they used different binary units.
#[derive(Clone, Debug)]
pub(super) struct Connection {
    numerators: [Four; DIM],
    det: Z,
}

impl Connection {
    fn matches(&self, ag: &[Four; DIM], det: &Z) -> bool {
        self.numerators
            .iter()
            .flatten()
            .flatten()
            .zip(ag.iter().flatten().flatten())
            .all(|(a, b)| a * det == b * &self.det)
    }

    fn commutator(m: &[Four; DIM], a: usize, b: usize, c: usize, d: usize) -> Z {
        (0..DIM)
            .map(|i| &m[a][i][c] * &m[i][b][d] - &m[a][i][d] * &m[i][b][c])
            .sum()
    }

    // The commutator belongs to the displayed metric that generated
    // these symbols. A zero curl cannot change its contraction basis.
    pub(super) fn curvature_from_products(&self, metric: &LorentzianMetric) -> RiemannTensor {
        let rd = &self.det * &self.det * 4;
        Self::from_columns(metric, rd, |a, b, c, d| {
            Self::commutator(&self.numerators, a, b, c, d)
        })
    }

    fn from_columns(
        metric: &LorentzianMetric,
        rd: Z,
        component: impl Fn(usize, usize, usize, usize) -> Z,
    ) -> RiemannTensor {
        let mut raw: Array4 = Default::default();
        for (a, row) in raw.iter_mut().enumerate() {
            for (b, pair) in row.iter_mut().enumerate() {
                for (c, d) in PAIRS {
                    let value = component(a, b, c, d);
                    pair[d][c] = -&value;
                    pair[c][d] = value;
                }
            }
        }
        let components =
            from_fn(|i| from_fn(|j| from_fn(|k| from_fn(|l| ratio(&raw[i][j][k][l], &rd)))));
        RiemannTensor {
            components,
            precision: Jet::contract_raw(metric, raw, rd),
            invalid_jet: false,
        }
    }
}

struct ConnectionBasis {
    bits: usize,
    g: Four,
    adj: Four,
    det: Z,
    t: [Four; DIM],
    ag: [Four; DIM],
}

impl Jet {
    pub(super) fn capture(
        metric: &LorentzianMetric,
        first: &MetricDerivatives,
        second: &MetricSecondDerivatives,
    ) -> Option<Arc<Self>> {
        // Keep the literal connection path for incomplete or invalid jets.
        let mut nonzero = false;
        for i in 0..DIM {
            for j in 0..DIM {
                if metric.components[(i, j)] != metric.components[(j, i)] {
                    return None;
                }
                for k in 0..DIM {
                    let x = first.partial(k, i, j);
                    if !x.is_finite() || x != first.partial(k, j, i) {
                        return None;
                    }
                    nonzero |= x != 0.0;
                    for l in 0..DIM {
                        let y = second.partial(l, k, i, j);
                        if !y.is_finite()
                            || y != second.partial(l, k, j, i)
                            || y != second.partial(k, l, i, j)
                        {
                            return None;
                        }
                        nonzero |= y != 0.0;
                    }
                }
            }
        }
        nonzero.then(|| {
            Arc::new(Self {
                metric: metric.clone(),
                first: first.clone(),
                second: second.clone(),
            })
        })
    }

    fn basis(&self) -> Option<ConnectionBasis> {
        let bits = self
            .first
            .partials
            .iter()
            .flatten()
            .flatten()
            .chain(self.second.partials.iter().flatten().flatten().flatten())
            // Derivatives belong to the caller's visible metric. A
            // pre-rounding product is only for re-contracting a prior jet.
            .chain(self.metric.components.iter())
            .copied()
            .map(shift)
            .max()?;
        let g = table(|i, j| integer(self.metric.components[(i, j)], bits));
        let adj = adjugate(&g);
        let det: Z = (0..DIM).map(|i| &g[0][i] * &adj[i][0]).sum();
        if det >= Z::zero() {
            return None;
        }
        // Twice the Christoffel symbols of the first kind in units of 1/q.
        let f = |k, i, j| integer(self.first.partial(k, i, j), bits);
        let t: [Four; DIM] = from_fn(|a| table(|b, c| f(b, a, c) + f(c, a, b) - f(a, b, c)));
        let ag: [Four; DIM] =
            from_fn(|a| table(|b, c| (0..DIM).map(|u| &adj[a][u] * &t[u][b][c]).sum()));
        Some(ConnectionBasis {
            bits,
            g,
            adj,
            det,
            t,
            ag,
        })
    }

    // The factor of two belongs in the denominator before any division,
    // including the public connection, not just its contracted curvature.
    pub(super) fn connection(&self) -> Option<LeviCivitaConnection> {
        let ConnectionBasis { det, ag, .. } = self.basis()?;
        let denominator = &det * 2;
        Some(LeviCivitaConnection {
            coefficients: from_fn(|i| from_fn(|j| from_fn(|k| ratio(&ag[i][j][k], &denominator)))),
            metric: self.metric.clone(),
            precision: Some(Arc::new(Connection {
                numerators: ag,
                det,
            })),
            invalid_jet: false,
        })
    }

    pub(super) fn connection_partials(self: &Arc<Self>) -> Option<super::ConnectionDerivatives> {
        // Differentiate g Gamma = T/2 before dividing. Rounding the two
        // terms separately leaves a fictitious derivative for constant Gamma.
        let ConnectionBasis {
            bits, adj, det, ag, ..
        } = self.basis()?;
        let den = &det * &det * 2;
        let mut previous: Vec<[Four; DIM]> = Vec::with_capacity(DIM);
        let mut curl_free = true;
        let partials = from_fn(|l| {
            let dg: Four = table(|s, p| integer(self.first.partial(l, s, p), bits));
            let h = |i, j, k| integer(self.second.partial(l, i, j, k), bits);
            let residual: [Four; DIM] = from_fn(|s| {
                table(|u, v| {
                    let dt = h(u, s, v) + h(v, s, u) - h(s, u, v);
                    let dga: Z = (0..DIM).map(|p| &dg[s][p] * &ag[p][u][v]).sum();
                    &det * dt - dga
                })
            });
            // The adjugate acts on s only and is invertible. Compare
            // crossed derivatives before division, not the exposed f64s.
            if curl_free {
                curl_free = previous.iter().enumerate().all(|(k, row)| {
                    (0..DIM).all(|s| (0..DIM).all(|u| residual[s][u][k] == row[s][u][l]))
                });
            }
            let values = from_fn(|r| {
                from_fn(|u| {
                    from_fn(|v| {
                        let n: Z = (0..DIM).map(|s| &adj[r][s] * &residual[s][u][v]).sum();
                        ratio(&n, &den)
                    })
                })
            });
            if curl_free {
                previous.push(residual);
            }
            values
        });
        let source = if curl_free {
            super::DerivativeSource::CurlFree { invalid_jet: false }
        } else {
            super::DerivativeSource::Jet(self.clone())
        };
        Some(super::ConnectionDerivatives { partials, source })
    }

    // Retain every supplied slot and its exact Ricci sum. The diagnostic
    // metric (not the chart of the borrowed partials) decides symmetry.
    pub(super) fn contract_literal(
        metric: &LorentzianMetric,
        components: &[[[[f64; DIM]; DIM]; DIM]; DIM],
    ) -> Option<Arc<Contractions>> {
        let entries = components.iter().flatten().flatten().flatten().copied();
        if !entries.clone().all(f64::is_finite) || entries.clone().all(|v| v == 0.) {
            return None;
        }
        let scale = entries.map(shift).max()?;
        let raw: Array4 = from_fn(|i| {
            from_fn(|j| from_fn(|k| from_fn(|l| integer(components[i][j][k][l], scale))))
        });
        Self::contract_raw(metric, raw, Z::one() << scale)
    }

    fn contract_raw(metric: &LorentzianMetric, raw: Array4, rd: Z) -> Option<Arc<Contractions>> {
        if raw.iter().flatten().flatten().flatten().all(Z::is_zero) {
            return None;
        }
        let bits = metric.components.iter().copied().map(shift).max()?;
        let g = table(|i, j| integer(metric.components[(i, j)], bits));
        let adj = adjugate(&g);
        let det: Z = (0..DIM).map(|i| &g[0][i] * &adj[i][0]).sum();
        if det >= Z::zero() {
            return None;
        }
        let ric = table(|i, j| (0..DIM).map(|a| &raw[a][i][a][j]).sum());
        let mixed = Arc::new(Mixed {
            source: Numerators::Literal(Box::new(raw)),
            rd,
            ric,
        });
        Some(mixed.measure(metric, g, &adj, det, bits, false))
    }

    pub(super) fn contract(
        self: &Arc<Self>,
        connection: &LeviCivitaConnection,
    ) -> Option<RiemannTensor> {
        let ConnectionBasis {
            bits,
            g,
            adj,
            det,
            t,
            ag,
        } = self.basis()?;
        // Even identical symbols in two different charts do not
        // certify the lowered symmetries in the connection's chart.
        // A zero first jet uses the allocation-free connection path.
        let same = self.metric == connection.metric
            && match &connection.precision {
                Some(original) => original.matches(&ag, &det),
                None => ag.iter().flatten().flatten().all(Z::is_zero),
            };
        let d2 = &det * &det;
        let bilinear = |a: usize, b: usize, c: usize, d: usize| -> Z {
            (0..DIM).map(|i| &t[i][a][b] * &ag[i][c][d]).sum()
        };
        let h = |i, j, k, l| integer(self.second.partial(i, j, k, l), bits);
        // R_abcd has denominator 4*q*det. Raising its first index and
        // contracting gives the SAME denominator 4*det^2 for R^a_bcd and Ricci.
        let r = table(|i, j| {
            let (a, b) = PAIRS[i];
            let (c, d) = PAIRS[j];
            let linear = h(b, c, a, d) + h(a, d, b, c) - h(b, d, a, c) - h(a, c, b, d);
            linear * &det * 2 - bilinear(a, c, b, d) + bilinear(a, d, b, c)
        });
        let rd = &d2 * 4;
        let curl =
            |a, b, c, d| raised(&r, &adj, a, b, c, d) - Connection::commutator(&ag, a, b, c, d);
        if !same {
            // R(jet) = curl(dGamma) + [Gamma_jet, Gamma_jet].
            // Use the jet grid only for the curl. Express the result
            // on the supplied connection's chart, never on a borrowed
            // derivative's grid. The two denominators remain independent.
            let supplied = connection.precision.as_deref();
            let scale = supplied.map_or_else(Z::one, |p| &p.det * &p.det);
            return Some(Connection::from_columns(
                &connection.metric,
                &rd * &scale,
                |a, b, c, d| {
                    let mut value = curl(a, b, c, d) * &scale;
                    if let Some(p) = supplied {
                        value += Connection::commutator(&p.numerators, a, b, c, d) * &d2;
                    }
                    value
                },
            ));
        }
        let ric = table(|i, j| (0..DIM).map(|a| raised(&r, &adj, a, i, a, j)).sum());
        let components = from_fn(|i| {
            from_fn(|j| from_fn(|k| from_fn(|l| ratio(&raised(&r, &adj, i, j, k, l), &rd))))
        });
        let adj = Arc::new(adj);
        let mixed = Arc::new(Mixed {
            source: Numerators::Jet {
                r: Box::new(r),
                lift: adj.clone(),
            },
            rd,
            ric,
        });
        // The metric used to construct the jet already certifies all
        // four symmetries. Avoid raising and lowering it again.
        let precision = mixed.measure(&self.metric, g, &adj, det, bits, true);
        Some(RiemannTensor {
            components,
            precision: Some(precision),
            invalid_jet: false,
        })
    }
}

impl Mixed {
    fn measure(
        self: &Arc<Self>,
        metric: &LorentzianMetric,
        g: Four,
        adj: &Four,
        det: Z,
        bits: usize,
        original: bool,
    ) -> Arc<Contractions> {
        let q = Z::one() << bits;
        let rd = &self.rd;
        let ric = &self.ric;
        let ricci = from_fn(|i| from_fn(|j| ratio(&ric[i][j], rd)));
        let ric_op = product(adj, ric);
        let trace_r = trace(&ric_op);
        let scalar_curvature = ratio(&(&q * &trace_r), &(rd * &det));
        // R_ij - R*g_ij/2 with a common denominator; the rounded Ricci
        // entry alone does not retain the residual for a large trace.
        let two_det = &det * 2;
        let ed = rd * &two_det;
        let einstein =
            from_fn(|i| from_fn(|j| ratio(&(&ric[i][j] * &two_det - &trace_r * &g[i][j]), &ed)));
        // A non-metric supplied tensor can have a nonsymmetric Ricci.
        // Raise both slots before contracting against the original entries.
        let raised_ric = product(&ric_op, adj);
        let norm: Z = raised_ric
            .iter()
            .flatten()
            .zip(ric.iter().flatten())
            .map(|(x, y)| x * y)
            .sum();
        let ricci_square = ratio(&(&q * &q * norm), &(rd * &det).pow(2));
        Arc::new(Contractions {
            mixed: Arc::clone(self),
            original,
            metric: metric.components,
            scale: metric.uniform.clone(),
            ricci,
            einstein,
            scalar_curvature,
            ricci_square,
            frame: *metric.orthonormal_frame(),
            grid: g,
            bits,
            det,
            trace_r,
            square: OnceLock::new(),
            full: OnceLock::new(),
        })
    }
}

impl Contractions {
    // Ricci and Einstein need neither the 4-index contraction nor the
    // Weyl eigensystem. A caller requesting only K needs just this tier.
    fn square(&self) -> &(f64, Option<Six>) {
        self.square.get_or_init(|| {
            let g = &self.grid;
            let det = &self.det;
            let rd = &self.mixed.rd;
            let q = Z::one() << self.bits;
            let lower = self.mixed.lower(g, self.original.then_some(det));
            let Some(lower) = lower else {
                // A different metric can genuinely break first-pair
                // antisymmetry. K still includes all 256 mixed components.
                let restored;
                let raw: &Array4 = match &self.mixed.source {
                    Numerators::Literal(raw) => raw,
                    Numerators::Jet { r, lift } => {
                        restored = from_fn(|i| {
                            from_fn(|j| from_fn(|k| from_fn(|l| raised(r, lift, i, j, k, l))))
                        });
                        &restored
                    }
                };
                let square = square_numerator(raw, apply(raw, g), &adjugate(g));
                let k = ratio(&(square * &q * &q), &(det.pow(3) * rd.pow(2)));
                return (k, None);
            };
            let b_inv = inverse_pairs(g);
            let riemann_op = product(&b_inv, &lower);
            let kretschmann = ratio(
                &(&q * &q * trace(&product(&riemann_op, &riemann_op)) * 4),
                &(rd * det).pow(2),
            );
            (kretschmann, Some(lower))
        })
    }

    pub(super) fn kretschmann(&self) -> f64 {
        self.square().0
    }

    pub(super) fn diagnostics(&self) -> &CurvatureDiagnostics {
        self.full.get_or_init(|| {
            let (k, lower) = self.square();
            let kretschmann = *k;
            let scalar_curvature = self.scalar_curvature;
            let ricci_square = self.ricci_square;
            let Some(lower) = lower else {
                return CurvatureDiagnostics::without_weyl(
                    scalar_curvature,
                    ricci_square,
                    kretschmann,
                );
            };
            let g = &self.grid;
            let det = &self.det;
            let d2 = det * det;
            let q = Z::one() << self.bits;
            let rd = &self.mixed.rd;
            let ric = &self.mixed.ric;
            let trace_r = &self.trace_r;
            let b_inv = inverse_pairs(g);
            // C_abcd has denominator 6*q*rd*det. Keep rd independent
            // of the current metric, even on a different coordinate scale.
            let c = table(|i, j| {
                let (a, b) = PAIRS[i];
                let (u, v) = PAIRS[j];
                let tr = &g[a][u] * &ric[b][v] - &g[a][v] * &ric[b][u] - &g[b][u] * &ric[a][v]
                    + &g[b][v] * &ric[a][u];
                &lower[i][j] * det * 6 - tr * det * 3 + minor(g, (a, b), (u, v)) * trace_r
            });
            let matrix = project(&c, &(&q * rd * det * 6), &self.frame);
            let op = product(&b_inv, &c);
            let op = table(|i, j| -&op[i][j] * &q);
            let denominator = &d2 * rd * 6;
            let spectrum = spectrum(&op, &denominator, &b_inv, &(-det));
            CurvatureDiagnostics {
                scalar_curvature,
                ricci_square,
                kretschmann,
                weyl_square: spectrum.square,
                weyl_dual_contraction: spectrum.dual,
                weyl_self_dual_squared: spectrum.plus,
                weyl_anti_self_dual_squared: spectrum.minus,
                weyl_self_dual_matrix: matrix,
                weyl_anti_self_dual_matrix: matrix.map(|row| row.map(|z| z.conj())),
                weyl_self_dual_invariant_i: spectrum.i,
                weyl_self_dual_invariant_j: spectrum.j,
                weyl_self_dual_discriminant: spectrum.delta,
                weyl_self_dual_eigenvalues: spectrum.roots,
            }
        })
    }
}

fn project(c: &Six, denominator: &Z, axes: &Matrix4<f64>) -> [[Complex64; 3]; 3] {
    let bits = axes.iter().copied().map(shift).max().unwrap_or(0);
    let frame = table(|i, j| integer(axes[(i, j)], bits));
    let change = table(|i, j| minor(&frame, PAIRS[i], PAIRS[j]));
    let transpose = table(|i, j| change[j][i].clone());
    let displayed = product(&transpose, &product(c, &change));
    let scale = denominator << (4 * bits);
    from_fn(|i| {
        from_fn(|j| {
            Complex64::new(
                ratio(&displayed[i][j], &scale),
                -ratio(
                    &(&displayed[i][j + 3] + &displayed[j][i + 3]),
                    &(&scale * 2),
                ),
            )
        })
    })
}

struct Spectrum {
    square: f64,
    dual: f64,
    plus: f64,
    minus: f64,
    i: Complex64,
    j: Complex64,
    delta: Complex64,
    roots: [Complex64; 3],
}

// (re + i*im*sqrt(w)) / den. All traces use the same w = -det(G).
struct Radical {
    re: Z,
    im: Z,
    den: Z,
}

fn exponent(n: &Z, d: &Z) -> i32 {
    if n.is_zero() {
        -65536
    } else {
        n.bits() as i32 - d.bits() as i32
    }
}

fn power(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

fn scaled(n: &Z, d: &Z, e: i32) -> f64 {
    if e >= 0 {
        ratio(n, &(d << e as usize))
    } else {
        ratio(&(n << (-e) as usize), d)
    }
}

// Round (n/d)*sqrt(w)*2^-e once. A separately rounded volume and
// coefficient can cross the overflow midpoint even for w = 9.
fn scaled_volume(n: &Z, d: &Z, w: &Z, e: i32) -> f64 {
    if n.is_zero() || w.is_zero() {
        return 0.;
    }
    let sign = if n.sign() == d.sign() { 1. } else { -1. };
    let mut a = n * n * w;
    let mut b = d * d;
    let k = exponent(&a, &b);
    let below = if k >= 0 {
        a < (&b << k as usize)
    } else {
        (&a << (-k) as usize) < b
    };
    let order = (k - i32::from(below)).div_euclid(2) - e;
    if order > 1023 {
        return sign * f64::INFINITY;
    }
    if order < -1075 {
        return sign * 0.;
    }
    let ulp = order.max(-1022) - 52;
    let shift = 2 * (e + ulp);
    if shift >= 0 {
        b <<= shift as usize;
    } else {
        a <<= (-shift) as usize;
    }
    // Compare the square to the exact midpoint in units of one ulp.
    let mut m = (&a / &b).sqrt().to_u64().expect("at most 53 bits");
    let midpoint = 2 * m + 1;
    let mid_sq = b * midpoint * midpoint;
    let four = a << 2usize;
    if four > mid_sq || (four == mid_sq && m & 1 != 0) {
        m += 1;
    }
    let step = if ulp >= -1022 {
        power(ulp)
    } else {
        f64::from_bits(1 << (ulp + 1074))
    };
    sign * m as f64 * step
}

impl Radical {
    fn order(&self, w: &Z) -> i32 {
        // Zero has no exponent. Adding the volume's order to the
        // sentinel makes a purely real invariant look arbitrarily large
        // after many uniform rescalings, even when their product is one.
        let re = exponent(&self.re, &self.den);
        if self.im.is_zero() || w.is_zero() {
            return re;
        }
        let im = exponent(&self.im, &self.den) + w.bits() as i32 / 2;
        if self.re.is_zero() {
            im
        } else {
            re.max(im)
        }
    }

    fn rounded(&self, w: &Z, e: i32) -> Complex64 {
        Complex64::new(
            scaled(&self.re, &self.den, e),
            scaled_volume(&self.im, &self.den, w, e),
        )
    }

    // Round 8*(Re I +/- Im I) directly. Every binary64 midpoint is
    // integral in units of 2^-1075, even at overflow. In the numerator
    // lattice the real term and every threshold are integers. An
    // inexact square root can therefore be placed halfway between its
    // enclosing integers without changing any rounding decision.
    fn split(&self, w: &Z) -> [f64; 2] {
        if self.im.is_zero() {
            return [scaled(&self.re, &self.den, -3); 2];
        }
        let sq = (&self.im * &self.im * w) << 2156usize;
        let floor = sq.sqrt();
        let sticky = i32::from(&floor * &floor != sq);
        let a = &self.re << 1079usize;
        let b: Z = self.im.signum() * ((floor << 1usize) + sticky);
        let d = &self.den << 1076usize;
        [ratio(&(&a - &b), &d), ratio(&(a + b), &d)]
    }
}

// Restore each output component on its own exponent. In particular J/2^(3e)
// can round to zero even though the small eigenvalue 2J/I is representable.
fn rescale(z: Complex64, e: i32) -> Complex64 {
    let scale = |mut x: f64| {
        if x == 0.0 {
            return x;
        }
        if !(-2098..=2098).contains(&e) {
            return if e < 0 {
                0.0_f64.copysign(x)
            } else {
                f64::INFINITY.copysign(x)
            };
        }
        let part = e / 3;
        x *= power(part);
        x *= power(part);
        x * power(e - 2 * part)
    };
    Complex64::new(scale(z.re), scale(z.im))
}

// Compare on the lattice of binary64 midpoints. The ordered positive
// encodings run through the last finite bin to the infinity sentinel.
fn round_positive(compare: impl Fn(&Z) -> std::cmp::Ordering) -> f64 {
    let (mut lo, mut hi) = (0, f64::INFINITY.to_bits());
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let half_step = (k >> 52).max(1) as usize - 1;
        let midpoint = integer(f64::from_bits(k), 1075) + (Z::one() << half_step);
        let ord = compare(&midpoint);
        if ord.is_lt() || (ord.is_eq() && k & 1 != 0) {
            lo = k + 1;
        } else {
            hi = k;
        }
    }
    f64::from_bits(lo)
}

// For a cubic symmetric about an axis, rotate it onto the real
// axis and compare each component independently in physical units.
// Halving a rounded subnormal (or infinity) can lose the entire
// projection. |r| is the only positive root of x^3 - a*x - 2*|b| = 0.
// Here a,b have two and three powers of the midpoint unit respectively.
fn axis_roots(i: &Radical, j: &Radical, w: &Z, imaginary: bool, three: bool) -> [Complex64; 3] {
    use std::cmp::Ordering;
    let a = (&i.re << 2150usize) * if imaginary { -1i32 } else { 1 };
    let d = &i.den;
    let value = if imaginary { &j.im } else { &j.re };
    let negative = value.is_negative() ^ j.den.is_negative() ^ !imaginary;
    let b = value.abs() << 3225usize;
    let mut b2 = &b * &b;
    if imaginary {
        b2 *= w;
    }
    let den2 = &j.den * &j.den;
    let rhs = &b2 * d * d * 4i32;
    let compare = |x: &Z| {
        let gap = x * x * d - &a;
        if !gap.is_positive() {
            return Ordering::Less;
        }
        let lhs = gap * x;
        (&lhs * &lhs * &den2).cmp(&rhs)
    };
    let sign = if negative { -1. } else { 1. };
    let r = sign * round_positive(compare);
    let rotate = |x: Complex64| {
        if imaginary {
            Complex64::new(-x.im, x.re)
        } else {
            x
        }
    };
    if three {
        // The two roots of the opposite sign solve y*(a-y^2)=2|b|.
        // Compare on each monotone branch, split at sqrt(a/3).
        let other = |small: bool| {
            -sign
                * round_positive(|y| {
                    let v = y * y * d;
                    let falling = &v * 3i32 >= a;
                    if small && falling {
                        return Ordering::Greater;
                    }
                    if !small && !falling {
                        return Ordering::Less;
                    }
                    if v >= a {
                        return Ordering::Greater;
                    }
                    let h = y * (&a - v);
                    let ord = (&h * &h * &den2).cmp(&rhs);
                    if small {
                        ord
                    } else {
                        ord.reverse()
                    }
                })
        };
        return [r, other(true), other(false)].map(|v| rotate(Complex64::new(v, 0.)));
    }
    let mid = -sign * round_positive(|x| compare(&(x << 1usize)));
    // Eliminate |r| using h^2 = 3*r^2/4 - a. On h^2+a >= 0
    // the left side (h^2+a)*(4*h^2+a)^2 increases to 27*b^2.
    let bound = b2 * d * d * d * 27i32;
    let h = round_positive(|x| {
        let y = x * x * d;
        let left = &y + &a;
        if !left.is_positive() {
            return Ordering::Less;
        }
        let right = (y << 2usize) + &a;
        (left * &right * right * &den2).cmp(&bound)
    });
    [
        Complex64::new(r, 0.),
        Complex64::new(mid, h),
        Complex64::new(mid, -h),
    ]
    .map(rotate)
}

fn eigenvalues(i: &Radical, j: &Radical, delta: &Radical, w: &Z) -> [Complex64; 3] {
    if delta.re.is_zero() && delta.im.is_zero() {
        // A double root is exactly 3J/I; the isolated one is -6J/I.
        // Scale the quotient before rounding, not the rounded double root.
        if i.re.is_zero() && i.im.is_zero() {
            return [Complex64::default(); 3];
        }
        let den = (&i.re * &i.re + &i.im * &i.im * w) * &j.den;
        let root = Radical {
            re: (&j.re * &i.re + &j.im * &i.im * w) * &i.den * 3,
            im: (&j.im * &i.re - &j.re * &i.im) * &i.den * 3,
            den,
        };
        let pair = root.rounded(w, 0);
        return [-root.rounded(w, -1), pair, pair];
    }
    let e = (i.order(w) / 2).max(j.order(w) / 3);
    if e < -1080 {
        return [Complex64::default(); 3];
    }
    // Near either limit do not round a small root, half-separation
    // or component into the units of the largest root first.
    let extreme = !(-970..1000).contains(&e);
    if j.im.is_zero() && j.re.is_zero() {
        if i.im.is_zero() {
            let v = scaled_volume(&Z::one(), &i.den, &(&i.re.abs() * &i.den), 0);
            let z = if i.re.is_negative() {
                Complex64::new(0., v)
            } else {
                Complex64::new(v, 0.)
            };
            return [z, -z, Complex64::default()];
        }
        if extreme || exponent(&i.im, &i.den) + w.bits() as i32 / 2 - e < -970 {
            // x^2 = I: 2*Re(x)^2 = |I| + Re(I), and likewise
            // with a minus for Im(x). Compare after moving Re(I)
            // across the equality, avoiding subtractive cancellation.
            let sq = (&i.re * &i.re + &i.im * &i.im * w) << 4300usize;
            let a = &i.re << 2150usize;
            let component = |real: &Z| {
                round_positive(|x| {
                    let v = x * x * &i.den * 2i32 - real;
                    if v.is_negative() {
                        std::cmp::Ordering::Less
                    } else {
                        (&v * &v).cmp(&sq)
                    }
                })
            };
            let sign = if i.im.is_negative() { -1. } else { 1. };
            let z = Complex64::new(component(&a), sign * component(&-&a));
            return [z, -z, Complex64::default()];
        }
    }
    if i.im.is_zero() && (extreme || j.order(w) - 2 * e < -970 || delta.order(w) / 2 - 2 * e < -970)
    {
        if j.im.is_zero() {
            return axis_roots(i, j, w, false, delta.re.is_positive());
        }
        if j.re.is_zero() {
            return axis_roots(i, j, w, true, delta.re.is_negative());
        }
    }
    if extreme {
        // Only the Newton *seed* is in normalized units. Refine in
        // physical fixed point before any lane can overflow or underflow.
        let unit = |v: &Radical, degree: usize| {
            let k = degree * e.unsigned_abs() as usize;
            let (up, down) = if e < 0 { (k, 0) } else { (0, k) };
            Radical {
                re: &v.re << up,
                im: &v.im << up,
                den: &v.den << down,
            }
        };
        let seed = initial_roots(&unit(i, 2), &unit(j, 3), &unit(delta, 6), w, 0);
        return refine_lanes(seed, i, j, delta, w, e);
    }
    let roots = initial_roots(i, j, delta, w, e);
    refine_lanes(roots, i, j, delta, w, 0)
}

fn initial_roots(i: &Radical, j: &Radical, delta: &Radical, w: &Z, e: i32) -> [Complex64; 3] {
    let a = i.rounded(w, 2 * e);
    if j.re.is_zero() && j.im.is_zero() {
        // x(x^2-I)=0. Recover the small lane from 2*re*im = Im I,
        // keeping its own exponent even if the scaled I lost that lane.
        let large = ((a.norm() + a.re.abs()) * 0.5).sqrt();
        let minor = if i.im.is_zero() {
            0.
        } else {
            let k = exponent(&i.im, &i.den) + w.bits() as i32 / 2;
            let unit = i.rounded(w, k).im;
            rescale(Complex64::new(unit / (2. * large), 0.), k - e).re
        };
        let major = rescale(Complex64::new(large, 0.), e).re;
        let z = if a.re >= 0. {
            Complex64::new(major, minor)
        } else {
            Complex64::new(minor.abs(), major.copysign(minor))
        };
        return [z, -z, Complex64::default()];
    }
    let b = j.rounded(w, 3 * e);
    let disc = delta.rounded(w, 6 * e);
    let threshold = f64::EPSILON.sqrt() * (a.norm().powi(3) + 27.0 * b.norm_sqr());
    if disc.norm() <= threshold && a != Complex64::default() {
        // With isolated root x and pair -x/2 +/- h, Delta = h^2 p'(x)^2.
        // Keep h on its own scale; the two Cardano radicands can coincide
        // in floating point even for a resolvable imaginary split.
        let mut x = -6.0 * b / a;
        for _ in 0..2 {
            x -= (x * (x * x - a) + 2.0 * b) / (3.0 * x * x - a);
        }
        let f = delta.order(w) / 2;
        let h = if delta.re.is_zero() && delta.im.is_zero() {
            Complex64::default()
        } else {
            rescale(
                delta.rounded(w, 2 * f).sqrt() / (3.0 * x * x - a),
                f - 2 * e,
            )
        };
        let midpoint = rescale(-0.5 * x, e);
        return [rescale(x, e), midpoint - h, midpoint + h];
    }

    let roots = roots_with_delta(a, b, disc);
    let mut actual = roots.map(|x| rescale(x, e));
    if j.order(w) < 3 * e - 30 && a != Complex64::default() {
        let small = if roots[0].norm() <= roots[1].norm() && roots[0].norm() <= roots[2].norm() {
            0
        } else if roots[1].norm() <= roots[2].norm() {
            1
        } else {
            2
        };
        let f = j.order(w);
        actual[small] = if j.re.is_zero() && j.im.is_zero() {
            Complex64::default()
        } else {
            rescale(
                2.0 * j.rounded(w, f) / (a - roots[small] * roots[small]),
                f - 2 * e,
            )
        };
    }
    // A real cubic can have a tiny real root r and a pair -r/2 +/- i*h.
    // Cardano subtracts quantities of size h in their real parts. Use
    // the trace instead, even when r only became visible after rescaling.
    // The same reflection holds about the imaginary axis after x -> i*x.
    if i.im.is_zero() {
        let real_pair = j.im.is_zero() && disc.re < 0.;
        let imag_pair = j.re.is_zero() && disc.re > 0.;
        if real_pair || imag_pair {
            let rotate = |v: Complex64| {
                if real_pair {
                    v
                } else {
                    Complex64::new(v.im, -v.re)
                }
            };
            let mut k = 0;
            for t in 1..3 {
                if rotate(roots[t]).im.abs() < rotate(roots[k]).im.abs() {
                    k = t;
                }
            }
            let r = rotate(actual[k]).re;
            let h = rotate(actual[(k + 1) % 3])
                .im
                .abs()
                .max(rotate(actual[(k + 2) % 3]).im.abs());
            let pair = [
                Complex64::new(r, 0.),
                Complex64::new(-0.5 * r, h),
                Complex64::new(-0.5 * r, -h),
            ];
            return pair.map(|x| {
                if real_pair {
                    x
                } else {
                    Complex64::new(-x.im, x.re)
                }
            });
        }
    }
    actual
}

// A caller may provide already assembled, rounded tensor components.
// Use the same binary units, trace conventions, and root solver as for jets.
pub(super) fn from_matrix(
    q: [[Complex64; 3]; 3],
    tail: [[Complex64; 3]; 3],
) -> (Complex64, Complex64, Complex64, [Complex64; 3]) {
    use num_complex::Complex;
    let values = q.iter().chain(&tail).flatten();
    if !values.clone().all(|z| z.is_finite()) {
        let invalid = Complex64::new(f64::NAN, f64::NAN);
        return (invalid, invalid, invalid, [invalid; 3]);
    }
    let bits = values
        .map(|z| shift(z.re).max(shift(z.im)))
        .max()
        .unwrap_or(0);
    let a: [[Complex<Z>; 3]; 3] = from_fn(|r| {
        from_fn(|s| {
            let (x, y) = (q[r][s], tail[r][s]);
            Complex::new(
                integer(x.re, bits) + integer(y.re, bits),
                integer(x.im, bits) + integer(y.im, bits),
            )
        })
    });
    let mut t2 = Complex::new(Z::zero(), Z::zero());
    let mut t3 = t2.clone();
    for r in 0..3 {
        for s in 0..3 {
            t2 += &a[r][s] * &a[s][r];
            for t in 0..3 {
                t3 += &a[r][s] * &a[s][t] * &a[t][r];
            }
        }
    }
    let i = Radical {
        re: t2.re,
        im: t2.im,
        den: Z::from(2) << (bits * 2),
    };
    let j = Radical {
        re: -t3.re,
        im: -t3.im,
        den: Z::from(6) << (bits * 3),
    };
    let s = invariants(i, j, &Z::one());
    (s.i, s.j, s.delta, s.roots)
}

#[cfg(test)]
thread_local! {
    static SPECTRA: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn spectrum(l: &Six, d: &Z, b_inv: &Six, w: &Z) -> Spectrum {
    #[cfg(test)]
    SPECTRA.with(|c| c.set(c.get() + 1));
    // L = -wedge^2(g^-1) C is the real 6x6 representation of Q.
    // The Hodge map represents multiplication by i. Thus the real and
    // imaginary parts of tr(Q^k) are tr(L^k)/2 and -tr(* L^k)/2.
    let star = table(|i, j| b_inv[i][(j + 3) % 6].clone());
    let square = product(l, l);
    let cube = product(&square, l);
    let i = Radical {
        re: trace(&square) * w,
        im: trace(&product(&star, &square)),
        den: d * d * w * 4,
    };
    let j = Radical {
        re: -trace(&cube) * w,
        im: -trace(&product(&star, &cube)),
        den: d * d * d * w * 12,
    };
    invariants(i, j, w)
}

// A well-separated cubic may still have a component much smaller than
// the error in a Cardano subtraction. Refine the isolated root (largest
// |p'|) against the original invariants, not rounded I/J. If the other
// roots are -x/2 +/- h, h*p'(x) = sqrt(Delta) up to sign. This also keeps
// the separation of a nearly double pair independent of its midpoint.
fn refine_lanes(
    roots: [Complex64; 3],
    i: &Radical,
    j: &Radical,
    delta: &Radical,
    w: &Z,
    unit: i32,
) -> [Complex64; 3] {
    use num_complex::Complex;
    let fallback = || roots.map(|x| rescale(x, unit));
    // Pure-axis symmetry and the J=0 factorization have dedicated paths.
    if (i.im.is_zero() && (j.re.is_zero() || j.im.is_zero()))
        || (j.re.is_zero() && j.im.is_zero())
        || !roots.iter().all(|x| x.is_finite())
    {
        return fallback();
    }
    // Physical units below the binary64 grid. At the overflow midpoint
    // a squared subnormal perturbation divided by a large separation
    // can still decide between MAX and infinity (2^-2148 / 2^1024).
    let bits = if unit >= 1000 { 3456usize } else { 1408 };
    let fixed = |v: &Radical, degree: usize| {
        let k = degree * bits;
        let y = if v.im.is_zero() {
            Z::zero()
        } else {
            v.im.signum() * (((&v.im * &v.im * w) << (2 * k)) / (&v.den * &v.den)).sqrt()
        };
        Complex::new((&v.re << k) / &v.den, y)
    };
    let a = fixed(i, 2);
    let twice_b = fixed(j, 3) * Z::from(2);
    let derivative = |z: &Complex<Z>| z * z * Z::from(3) - &a;
    let divide = |n: &Complex<Z>, d: &Complex<Z>| {
        let t = n * d.conj();
        let norm = d.norm_sqr();
        Complex::new(t.re / &norm, t.im / norm)
    };
    let input = (bits as i32 + unit) as usize;
    let mut x = roots
        .map(|v| Complex::new(integer(v.re, input), integer(v.im, input)))
        .into_iter()
        .max_by_key(|v| derivative(v).norm_sqr())
        .unwrap();
    // With a separated root the number of good bits doubles each step.
    for _ in 0..8 {
        let dp = derivative(&x);
        if dp.is_zero() {
            return fallback();
        }
        let residual = &x * (&x * &x - &a) + &twice_b;
        let correction = divide(&residual, &dp);
        if correction.is_zero() {
            break;
        }
        x -= correction;
    }
    let dp = derivative(&x);
    if dp.is_zero() {
        return fallback();
    }
    let d = fixed(delta, 6);
    let r = d.norm_sqr().sqrt();
    let mut v = ((&r - &d.re) >> 1usize).sqrt();
    if d.im.is_negative() {
        v = -v;
    }
    let h = divide(&Complex::new(((r + d.re) >> 1usize).sqrt(), v), &dp);
    let q = Z::one() << bits;
    // Keep the isolated root's last bit when forming the midpoint.
    let out = |z: &Complex<Z>, d: &Z| Complex64::new(ratio(&z.re, d), ratio(&z.im, d));
    let two_q = &q << 1usize;
    let two_h = h * Z::from(2);
    [
        out(&x, &q),
        out(&(-&x - &two_h), &two_q),
        out(&(two_h - &x), &two_q),
    ]
}

fn invariants(i: Radical, j: Radical, w: &Z) -> Spectrum {
    let c = &i.re * &i.re;
    let s = &i.im * &i.im * w;
    let u = &j.den * &j.den;
    let v = i.den.pow(3);
    let delta = Radical {
        re: &i.re * (&c - &s * 3) * &u - (&j.re * &j.re - w * &j.im * &j.im) * &v * 27,
        im: &i.im * (&c * 3 - &s) * &u - &j.re * &j.im * &v * 54,
        den: u * v,
    };

    let mut roots = eigenvalues(&i, &j, &delta, w);
    // For a real cubic with nonnegative discriminant the roots are
    // real. Substituting x = i*y reverses the discriminant sign for
    // the imaginary-axis analogue. Decide from exact invariants, not
    // the size of the Cardano residue after undoing normalization.
    if i.im.is_zero() {
        let real = j.im.is_zero() && delta.re >= Z::zero();
        let imaginary = j.re.is_zero() && delta.re <= Z::zero();
        for root in &mut roots {
            if real {
                root.im = 0.;
            }
            if imaginary {
                root.re = 0.;
            }
        }
    }
    super::sort_roots(&mut roots);
    let quadratic = i.rounded(w, -4);
    let [plus, minus] = i.split(w);
    Spectrum {
        square: quadratic.re,
        dual: -quadratic.im,
        plus,
        minus,
        i: i.rounded(w, 0),
        j: j.rounded(w, 0),
        delta: delta.rounded(w, 0),
        roots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector4;

    #[test]
    fn scale_history_preserves_prefixes_across_block_boundaries() {
        let mut steps = Arc::new(ScaleSteps::default());
        let mut expected = Vec::new();
        let mut appended = 0;
        for i in 1usize..=1024 {
            let previous = Arc::clone(&steps);
            let step = (i as i32, 1. + f64::EPSILON);
            Arc::make_mut(&mut steps).push(step);
            assert!(steps.starts_with(&previous));
            assert!(!previous.starts_with(&steps));
            assert!(previous.iter().eq(expected.iter()));
            expected.push(step);
            assert!(steps.iter().eq(expected.iter()));
            assert_eq!(steps.0.len(), i.count_ones() as usize);
            let (tail, kept) = steps.0.split_last().unwrap();
            assert!(kept.iter().zip(&previous.0).all(|(a, b)| Arc::ptr_eq(a, b)));
            appended += tail.len();
        }
        // Count materialized entries, not wall-clock time or allocations.
        assert_eq!(appended, 6144);
        let mut fork = ScaleSteps::default();
        for entry in expected[..1022].iter().chain(expected[1022..].iter().rev()) {
            fork.push(*entry);
        }
        assert!(!steps.starts_with(&fork));
        assert!(!fork.starts_with(&steps));
    }

    #[test]
    fn exact_volume_rounds_after_scaling_at_both_ends() {
        let one = Z::one();
        let tiny = f64::from_bits(1);
        let edge: Z = (Z::one() << 54usize) - 1;
        for sign in [-1, 1] {
            let n = Z::from(sign);
            let dir = f64::from(sign);
            let scale = |x: Z, e| scaled_volume(&(x * &n), &Z::from(3), &Z::from(9), e);
            assert_eq!(scale(one.clone(), 1075).to_bits(), (dir * 0.).to_bits());
            assert_eq!(scale(Z::from(3), 1075), dir * 2. * tiny);
            assert_eq!(scale(&edge - 1, -970), dir * f64::MAX);
            assert_eq!(scale(edge.clone(), -970), dir * f64::INFINITY);
            assert_eq!(scale(&edge + 1, -970), dir * f64::INFINITY);
            assert_eq!(scaled_volume(&n, &one, &Z::from(2), 0), dir * 2f64.sqrt());
        }
    }

    #[test]
    fn replay_inconsistent_infinite_root_has_finite_pair() {
        // r = +/-2^1024 and -r/2 +/- i*2^-1074. Neither the size
        // of the largest root nor that of the tiny split may leak
        // into the other output. Also rotate all roots by i.
        let q = Z::one() << 1074usize;
        for sign in [-1, 1] {
            let r = Z::from(sign) << 2098usize;
            let a = (&r * &r * 3i32 - 4i32, &q * &q * 4i32);
            let b = (-&r * (&r * &r + 4i32), q.pow(3) * 8i32);
            for imaginary in [false, true] {
                let i = Radical {
                    re: if imaginary { -&a.0 } else { a.0.clone() },
                    im: Z::zero(),
                    den: a.1.clone(),
                };
                let j = if imaginary {
                    Radical {
                        re: Z::zero(),
                        im: -&b.0,
                        den: &b.1 * 3,
                    }
                } else {
                    Radical {
                        re: b.0.clone(),
                        im: Z::zero(),
                        den: b.1.clone(),
                    }
                };
                let roots = invariants(i, j, &Z::from(9)).roots.map(|x| {
                    if imaginary {
                        Complex64::new(x.im, -x.re)
                    } else {
                        x
                    }
                });
                let s = f64::from(sign);
                assert!(
                    roots.contains(&Complex64::new(s * f64::INFINITY, 0.)),
                    "{roots:?}"
                );
                for h in [-1., 1.] {
                    assert!(
                        roots.contains(&Complex64::new(-s * power(1023), h * f64::from_bits(1))),
                        "{roots:?}"
                    );
                }
            }
        }
    }

    fn evaluate(
        g: Matrix4<f64>,
        f: MetricDerivatives,
        h: MetricSecondDerivatives,
    ) -> Arc<Contractions> {
        let metric = LorentzianMetric::try_new(g).unwrap();
        let connection = LeviCivitaConnection::from_metric(&metric, &f);
        Jet::capture(&metric, &f, &h)
            .unwrap()
            .contract(&connection)
            .unwrap()
            .precision
            .unwrap()
    }

    #[test]
    fn replay_inconsistent_ricci_work_never_solves_the_weyl_cubic() {
        use super::super::{EinsteinTensor, RicciTensor};
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        let other = metric.scaled(2.).unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            match (i.min(j), i.max(j), x.min(y), x.max(y)) {
                (1, 1, 0, 0) => 12.,
                (2, 2, 0, 0) => -4.,
                (3, 3, 0, 0) => -8.,
                (2, 3, 0, 1) => 2.,
                _ => 0.,
            }
        });
        let conn = LeviCivitaConnection::from_metric(&metric, &dg);
        SPECTRA.with(|c| c.set(0));
        let r = Jet::capture(&metric, &dg, &h)
            .unwrap()
            .contract(&conn)
            .unwrap();
        let ric = RicciTensor::from_riemann(&r);
        for m in [&metric, &other, &other] {
            let scalar = ric.scalar_curvature(m);
            assert!(scalar.is_finite() && ric.contracted_square(m).is_finite());
            let _ = EinsteinTensor::from_ricci(&ric, scalar, m);
            assert!(riemann_square(&r, m).0.is_finite());
        }
        assert_eq!(SPECTRA.with(|c| c.get()), 0);
        let full =
            || CurvatureDiagnostics::from_fields(&r, &metric, &ric, ric.scalar_curvature(&metric));
        let a = full();
        let b = full();
        assert_eq!(a.weyl_self_dual_eigenvalues, b.weyl_self_dual_eigenvalues);
        assert_eq!(SPECTRA.with(|c| c.get()), 1);
    }

    #[test]
    fn changing_an_active_axis_invalidates_weyl_but_preserves_full_contractions() {
        let diag = |x| Matrix4::from_diagonal(&Vector4::new(-1., x, 1., 1.));
        let p = evaluate(
            diag(1.),
            MetricDerivatives::zero(),
            MetricSecondDerivatives::from_fn(|i, j, a, b| {
                if (i, j, a, b) == (1, 1, 0, 0) {
                    -2.
                } else {
                    0.
                }
            }),
        );
        let other = LorentzianMetric::try_new(diag(2.)).unwrap();
        let other = p.at(&other).unwrap();
        assert!(other.square().1.is_none());
        assert!(other.diagnostics().weyl_square.is_nan());
        assert_eq!(other.scalar_curvature, -1.5);
        assert_eq!(other.ricci_square, 1.25);
        assert_eq!(other.kretschmann(), 2.5);
        let back = other
            .at(&LorentzianMetric::try_new(diag(1.)).unwrap())
            .unwrap();
        assert!(back.square().1.is_some());
        assert_eq!(back.kretschmann(), 4.);
    }

    #[test]
    fn first_derivatives_cancel_the_hessian_in_flat_polar_coordinates() {
        // ds^2 = -dt^2 + dr^2 + r^2 dphi^2 + dz^2 at r=3.
        let g = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 9.0, 1.0));
        let f =
            MetricDerivatives::from_fn(|r, i, j| if (r, i, j) == (1, 2, 2) { 6.0 } else { 0.0 });
        let h = MetricSecondDerivatives::from_fn(|r, s, i, j| {
            if (r, s, i, j) == (1, 1, 2, 2) {
                2.0
            } else {
                0.0
            }
        });
        let a = evaluate(g, f, h);
        assert_eq!(a.ricci, [[0.0; 4]; 4]);
        assert_eq!(a.kretschmann(), 0.0);
    }

    #[test]
    fn signed_magnetic_trace_in_sheared_coordinates() {
        // A trace-free diagonal electric/magnetic pair. Prescribe it in
        // normal coordinates via h_kl,ij = -(R_ikjl + R_iljk)/3. A factor
        // of three in both fields makes this a fully integral test.
        let mut r = [[[[0.0; 4]; 4]; 4]; 4];
        for i in 0..3 {
            let e = [-3.0, -3.0, 6.0][i];
            let b = [0.0, 3.0, -3.0][i];
            for (p, q, value) in [(i, i, e), (i + 3, i + 3, -e), (i, i + 3, b), (i + 3, i, b)] {
                let (a, t) = PAIRS[p];
                let (c, d) = PAIRS[q];
                r[a][t][c][d] = value;
                r[t][a][c][d] = -value;
                r[a][t][d][c] = -value;
                r[t][a][d][c] = value;
            }
        }
        let eta = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0));
        for s in [-3.0, 3.0] {
            let mut j = Matrix4::from_diagonal(&Vector4::new(s, 1.0, 1.0, 1.0));
            j[(0, 1)] = 2.0;
            let h = MetricSecondDerivatives::from_fn(|k, l, u, v| {
                let mut sum = 0.0;
                for a in 0..4 {
                    for b in 0..4 {
                        for c in 0..4 {
                            for d in 0..4 {
                                sum -= (r[a][b][c][d] + r[a][d][c][b]) / 3.0
                                    * j[(a, u)]
                                    * j[(b, k)]
                                    * j[(c, v)]
                                    * j[(d, l)];
                            }
                        }
                    }
                }
                sum
            });
            let fields = evaluate(j.transpose() * eta * j, MetricDerivatives::zero(), h);
            let d = fields.diagnostics();
            let i = Complex64::new(18.0, 27.0 * s.signum());
            let j = Complex64::new(-13.5, -40.5 * s.signum());
            assert_eq!(d.weyl_self_dual_invariant_i, i);
            assert_eq!(d.weyl_self_dual_invariant_j, j);
            assert_eq!(d.weyl_dual_contraction, -16.0 * i.im);
            assert_eq!(d.weyl_self_dual_discriminant, i.powu(3) - 27.0 * j * j);
            assert_eq!(d.weyl_self_dual_squared, 8.0 * (i.re - i.im));
            assert_eq!(d.weyl_anti_self_dual_squared, 8.0 * (i.re + i.im));
        }
    }
}
