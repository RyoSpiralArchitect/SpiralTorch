use super::super::expansion::Partials;
use super::*;
use crate::causal_lm::sum::Sum;

/// One label-informed trial on a frozen readout. The candidate is not an optimizer commit.
#[derive(Debug, Serialize)]
pub struct CausalLmRoleMarginProposal {
    pub schema: &'static str,
    pub tokens: [usize; 2],
    pub target_margin: f64,
    pub max_distance: f64,
    #[serde(serialize_with = "serialize_logit_pair")]
    pub before_logits: [f32; 2],
    #[serde(serialize_with = "serialize_logit_pair")]
    pub after_logits: [f32; 2],
    pub before_margin: f64,
    pub after_margin: f64,
    pub role_gradient: Vec<f64>,
    pub gradient_l2: f64,
    /// Cauchy-Schwarz bound for the local linearization, not the nonlinear head.
    pub linear_budget_gain: f64,
    pub linear_gain: f64,
    pub measured_gain: f64,
    pub distance: f64,
    #[serde(serialize_with = "serialize_role")]
    pub candidate_role: Vec<f32>,
    pub meets_target: bool,
}

pub(super) fn serialize_role<S: serde::Serializer>(role: &[f32], s: S) -> Result<S::Ok, S::Error> {
    if s.is_human_readable() {
        s.collect_seq(role.iter().copied().map(f64::from))
    } else {
        role.serialize(s)
    }
}

fn serialize_logit_pair<S: serde::Serializer>(pair: &[f32; 2], s: S) -> Result<S::Ok, S::Error> {
    if s.is_human_readable() {
        pair.map(f64::from).serialize(s)
    } else {
        pair.serialize(s)
    }
}

fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let mut acc = Sum::default();
    for x in xs {
        acc.add(x);
    }
    acc.value()
}

pub(super) fn norm(xs: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = xs.clone().map(f64::abs).fold(0., f64::max);
    if top == 0. {
        return 0.;
    }
    top * sum(xs.map(|x| (x / top).powi(2))).sqrt()
}

// Compare the *stored* f32 displacement, not its rounded f64 norm. For instance,
// [1, 2^-60] lies outside the unit ball even though hypot rounds to exactly 1.
pub(super) fn inside(origin: &[f32], candidate: &[f32], radius: f64) -> bool {
    if radius < f64::from(f32::from_bits(1)) {
        return origin == candidate;
    }
    let square = radius * radius;
    let mut excess = Partials::default();
    excess.add(-square);
    excess.add(-radius.mul_add(radius, -square));
    add_squared_displacement(&mut excess, origin, candidate);
    excess.leading() <= 0.
}

fn add_squared_displacement(sum: &mut Partials, origin: &[f32], candidate: &[f32]) {
    for (&a, &b) in origin.iter().zip(candidate) {
        if a != b {
            let (a, b) = (f64::from(a), f64::from(b));
            for x in [a * a, -2. * a * b, b * b] {
                sum.add(x);
            }
        }
    }
}

pub(super) fn stored_distance(origin: &[f32], candidate: &[f32]) -> f64 {
    let mut square = Partials::default();
    add_squared_displacement(&mut square, origin, candidate);
    let y = square.total().sqrt();
    if y == 0. {
        return 0.;
    }
    let yy = y * y;
    square.add(-yy);
    square.add(-y.mul_add(y, -yy));
    let side = square.leading();
    if side == 0. {
        return y;
    }
    // sqrt of the rounded square is at most one neighbour away. Compare the
    // exact square with (y + half_ulp)^2 before deciding a half-even tie.
    let other = f64::from_bits(if side > 0. {
        y.to_bits() + 1
    } else {
        y.to_bits() - 1
    });
    let half_ulp = (other - y) * 0.5;
    square.add(-2. * y * half_ulp);
    square.add(-half_ulp * half_ulp);
    let rem = square.leading();
    if (rem == 0. && y.to_bits() & 1 != 0) || (rem != 0. && (rem > 0.) == (side > 0.)) {
        other
    } else {
        y
    }
}

pub(super) fn rounded_step(
    origin: &[f32],
    gradient: &[f64],
    slope: f64,
    step: f64,
    radius: f64,
) -> Vec<f32> {
    let mut v = origin.to_vec();
    if slope == 0. || step == 0. {
        return v;
    }
    let write = |v: &mut [f32], length: f64| {
        for ((dest, &x), &g) in v.iter_mut().zip(origin).zip(gradient) {
            let cap = f64::from(f32::MAX);
            *dest = (g / slope).mul_add(length, f64::from(x)).clamp(-cap, cap) as f32;
        }
    };
    fit_stored_radius(origin, &mut v, step, radius, write);
    v
}

fn fit_stored_radius(
    origin: &[f32],
    v: &mut [f32],
    step: f64,
    radius: f64,
    write: impl Fn(&mut [f32], f64),
) {
    write(v, step);
    if !inside(origin, v, radius) {
        // Each rounded coordinate moves monotonically away from its origin along
        // this ray. Binary-search positive f64 bit patterns; no model re-evaluation.
        let (mut lo, mut hi) = (0u64, step.to_bits());
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            write(v, f64::from_bits(mid));
            if inside(origin, v, radius) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        write(v, f64::from_bits(lo));
    }
}

/// Cap backtracking at the endpoint without excluding it when its norm rounds down.
pub(super) fn segment_search_radius(
    origin: &[f32],
    endpoint: &[f32],
    estimate: f64,
    cap: f64,
) -> f64 {
    if cap <= estimate || inside(origin, endpoint, estimate) {
        return cap.min(estimate);
    }
    let next = estimate.next_up().min(cap);
    if inside(origin, endpoint, next) {
        return next;
    }
    // First admissible radius up to cap, or cap itself if the endpoint is out of reach.
    let (mut lo, mut hi) = (next.to_bits(), cap.to_bits());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if inside(origin, endpoint, f64::from_bits(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    f64::from_bits(lo)
}

/// Retract along a finite parameter segment, with the same exact stored-radius guard as training.
pub(super) fn capped_segment(origin: &[f32], endpoint: &[f32], radius: f64) -> Vec<f32> {
    if radius == 0. {
        return origin.to_vec();
    }
    if inside(origin, endpoint, radius) {
        return endpoint.to_vec();
    }
    let mut v = origin.to_vec();
    fit_stored_radius(origin, &mut v, 1., radius, |out, t| {
        if t == 0. {
            out.copy_from_slice(origin);
            return;
        }
        if t == 1. {
            out.copy_from_slice(endpoint);
            return;
        }
        for ((v, &a), &b) in out.iter_mut().zip(origin).zip(endpoint) {
            if a == b {
                *v = a;
                continue;
            }
            let (a, b) = (f64::from(a), f64::from(b));
            // Anchor at the nearer end; x + (y-x)*t can erase a small y near t=1.
            let x = if t <= 0.5 {
                (b - a).mul_add(t, a)
            } else {
                (a - b).mul_add(1. - t, b)
            };
            *v = x.clamp(a.min(b), a.max(b)) as f32;
        }
    });
    v
}

#[cfg(test)]
mod endpoint_radius_tests {
    use super::*;
    #[test]
    fn a_rounded_norm_equal_to_the_cap_is_not_a_membership_test() {
        let tiny = 2f32.powi(-60);
        assert_eq!(norm([1., f64::from(tiny)].into_iter()), 1.);
        let a = [0., 0.];
        let b = [1., tiny];
        let c = capped_segment(&a, &b, 1.);
        assert_ne!(c, b);
        assert!(inside(&a, &c, 1.));
        assert!(c[0] > 0.99999 && c[1] > 0.);
        assert_eq!(capped_segment(&a, &b, 2.), b);
    }

    #[test]
    fn caps_include_the_origin_and_never_extrapolate_at_extreme_scales() {
        let z = f32::from_bits(1);
        for (a, b) in [
            ([f32::MAX, -f32::MAX, 0.], [-1., f32::MAX, z]),
            ([-z, 2. * z, 3. * z], [3. * z, -z, 0.]),
        ] {
            for r in [0., f64::from(z), 0.125, 1., f64::from(f32::MAX)] {
                let c = capped_segment(&a, &b, r);
                assert!(inside(&a, &c, r));
                assert!(c
                    .iter()
                    .zip(a.iter().zip(b))
                    .all(|(&x, (&a, b))| (a.min(b)..=a.max(b)).contains(&x)));
            }
        }
        assert_eq!(
            capped_segment(&[-0.], &[0.], 0.)[0].to_bits(),
            (-0f32).to_bits()
        );
        assert_eq!(capped_segment(&[-0.], &[0.], 1.)[0].to_bits(), 0);
    }
}

pub(super) fn exact_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut s = Partials::default();
    for x in xs {
        s.add(x);
    }
    s.total()
}

/// Positive means lower total full-vocabulary NLL. Compare the stored
/// per-decision scores, not rounded means or individually rounded deltas.
pub(super) fn nll_sum_gain(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    exact_sum(pairs.flat_map(|(before, after)| [before, -after]))
}

#[test]
fn nll_guard_preserves_cancellation_and_allows_offsetting_gains() {
    let tiny = f64::from_bits(1);
    let gain = |a: [f64; 2], b| nll_sum_gain(a.into_iter().zip(b));
    assert_eq!(gain([0., 56.], [tiny, 56.]), -tiny);
    assert_eq!(gain([tiny, 56.], [56., 0.]), tiny);
    assert_eq!(gain([1., 2.], [2., 1.]), 0.);
    assert_eq!(gain([1., 2.], [1.5, 1.]), 0.5);
}

impl NativeCausalLmKeyedReadout {
    /// Propose the minimum linearized role-only displacement needed for a logit margin,
    /// capped by an L2 radius. Score the quantized candidate with the actual nonlinear readout.
    /// Neither the model, prefix, shared vector nor caller-owned role vector changes.
    pub fn propose_role_cue_margin(
        &self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        target_margin: f64,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmRoleMarginProposal> {
        if !target_margin.is_finite() || !(0.0..=f64::from(f32::MAX)).contains(&max_distance) {
            return Err(
                "role margin requires a finite target and a nonnegative radius within f32 range"
                    .into(),
            );
        }
        paired_token_gap::validate(
            self.model.config.vocabulary,
            tokens,
            CausalLmPairedGapObjective::Rank,
        )?;
        let s = f64::from(self.role_route()?.scale);
        let q = self.role_query(shared, role)?;
        let (h, z) = self.project(&q, gain)?;
        let before = tokens.map(|i| z.data()[i]);
        let mut grad = if s == 0. {
            vec![0.; self.width()]
        } else {
            self.gap_pullback(&q, &h, gain, tokens, 1.)?
        };
        for g in &mut grad {
            *g *= s;
        }
        if !grad.iter().all(|v| v.is_finite()) {
            return Err("nonfinite role margin derivative".into());
        }
        let slope = norm(grad.iter().copied());
        let bound = max_distance * slope;
        if !bound.is_finite() {
            return Err("nonfinite role margin linear budget".into());
        }
        let [a, b] = before.map(f64::from);
        let deficit = exact_sum([target_margin, -a, b]);
        let step = if slope == 0. || deficit <= 0. {
            0.
        } else {
            (deficit / slope).min(max_distance)
        };
        let candidate = rounded_step(role, &grad, slope, step, max_distance);
        let after = if candidate == role {
            before
        } else {
            let (_, z) = self.project(&self.role_query(shared, &candidate)?, gain)?;
            tokens.map(|i| z.data()[i])
        };
        let [c, d] = after.map(f64::from);
        let deltas = candidate
            .iter()
            .zip(role)
            .map(|(&y, &x)| f64::from(y) - f64::from(x));
        let distance = stored_distance(role, &candidate);
        let linear_gain = sum(deltas.zip(&grad).map(|(dx, g)| dx * g));
        if !linear_gain.is_finite() {
            return Err("nonfinite predicted role margin gain".into());
        }
        Ok(CausalLmRoleMarginProposal {
            schema: "spiraltorch.role_cue_margin_proposal.v1",
            tokens,
            target_margin,
            max_distance,
            before_logits: before,
            after_logits: after,
            before_margin: a - b,
            after_margin: c - d,
            role_gradient: grad,
            gradient_l2: slope,
            linear_budget_gain: bound,
            linear_gain,
            measured_gain: exact_sum([c, -d, -a, b]),
            distance,
            candidate_role: candidate,
            meets_target: exact_sum([c, -d, -target_margin]) >= 0.,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_radius_applies_to_stored_parameters_even_below_a_binary64_ulp() {
        assert!(inside(&[0., 0.], &[21., 220.], 221.));
        assert_eq!(stored_distance(&[0., 0.], &[21., 220.]), 221.);
        let next = f64::from_bits(1f64.to_bits() + 1);
        assert_eq!(stored_distance(&[-5. * 2f32.powi(-55)], &[1.]), next);
        assert_eq!(stored_distance(&[-2f32.powi(-53)], &[1.]), 1.);
        assert_eq!(stored_distance(&[2f32.powi(-54)], &[1.]), 1.);
        assert_eq!(
            stored_distance(&[3. * 2f32.powi(-55)], &[1.]),
            f64::from_bits(1f64.to_bits() - 1)
        );
        let tiny = 2f32.powi(-60);
        assert!(!inside(&[0., 0.], &[1., tiny], 1.));
        assert!(!inside(&[-tiny], &[1.], 1.));
        assert!(inside(&[tiny], &[1.], 1.));
        assert!(inside(&[0.], &[1.], 1.));
        let g = [1., f64::from(tiny)];
        let v = rounded_step(&[0., 0.], &g, norm(g.into_iter()), 1., 1.);
        assert!(v[0] < 1. && v[1] > 0. && inside(&[0., 0.], &v, 1.));
        // Nearest f32 would overshoot the cap; at large origins no admissible move exists.
        let x = 2f32.powi(24);
        assert_eq!(rounded_step(&[x], &[1.], 1., 1.5, 1.5), [x]);
        assert_eq!(rounded_step(&[x], &[1.], 1., 2., 2.), [x + 2.]);
        assert_eq!(rounded_step(&[f32::MAX], &[1.], 1., 1., 1.), [f32::MAX]);
        assert!(!inside(
            &[0.],
            &[f32::from_bits(1)],
            f64::from(f32::from_bits(1)) * 0.5
        ));
    }
}
