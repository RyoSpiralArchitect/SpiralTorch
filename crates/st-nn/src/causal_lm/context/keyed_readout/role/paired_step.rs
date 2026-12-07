use super::super::margin::{exact_sum, norm, rounded_step, stored_distance};
use super::*;

#[path = "raw_maximin.rs"]
mod raw_maximin;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmPairedRoleDirection {
    /// Bisect the two unit ascent directions, not the raw gradients.
    Common,
    /// Follow the smaller origin margin (equal raw weights at a tie).
    Weakest,
    /// Maximize the smaller first-order change in the two raw logit margins.
    RawMaximin,
}

impl CausalLmPairedRoleDirection {
    const NAMES: [(Self, &'static str); 3] = [
        (Self::Common, "common"),
        (Self::Weakest, "weakest"),
        (Self::RawMaximin, "raw_maximin"),
    ];

    pub const MAX_NAME_BYTES: usize = {
        let (mut i, mut max) = (0, 0);
        while i < Self::NAMES.len() {
            let len = Self::NAMES[i].1.len();
            if len > max {
                max = len;
            }
            i += 1;
        }
        max
    };

    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        Self::NAMES
            .into_iter()
            .find_map(|(value, s)| (s == name).then_some(value))
            .ok_or_else(|| "paired role direction must be common, weakest or raw_maximin".into())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CausalLmPairedRoleStepOptions {
    pub gain: f32,
    pub site: CausalLmRoleSite,
    pub max_distance: f64,
    pub direction: CausalLmPairedRoleDirection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmPairedRoleStepStatus {
    Accepted,
    NoDirection,
    RoundedToOrigin,
    WouldRegress,
    NoMeasuredGain,
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleStep {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub direction: CausalLmPairedRoleDirection,
    /// Preferred token of the first and second prefix, respectively.
    pub tokens: [usize; 2],
    pub max_distance: f64,
    pub status: CausalLmPairedRoleStepStatus,
    /// Each row is [preferred, rival] in that prefix, widened losslessly from f32.
    pub before_logits: [[f64; 2]; 2],
    pub trial_logits: Option<[[f64; 2]; 2]>,
    pub margin_gains: Option<[f64; 2]>,
    /// Distance of the tested candidate, even if it was rejected.
    pub trial_distance: f64,
    /// Candidate on acceptance; otherwise the original role, unchanged.
    #[serde(serialize_with = "serialize_role")]
    pub next_role: Vec<f32>,
}

fn serialize_role<S: serde::Serializer>(role: &[f32], s: S) -> Result<S::Ok, S::Error> {
    if s.is_human_readable() {
        s.collect_seq(role.iter().copied().map(f64::from))
    } else {
        role.serialize(s)
    }
}

fn margin_change([a, b]: [f64; 2], [c, d]: [f64; 2]) -> f64 {
    // Compare the four stored logits without rounding two large margins first.
    exact_sum([c, -d, -a, b])
}

fn choose_direction(
    [a, b]: [&[f64]; 2],
    norms: [f64; 2],
    before: [[f64; 2]; 2],
    direction: CausalLmPairedRoleDirection,
) -> (Vec<f64>, f64) {
    let (v, floor) = match direction {
        CausalLmPairedRoleDirection::RawMaximin => return raw_maximin::ray(a, b, norms),
        CausalLmPairedRoleDirection::Common => {
            let unit = |x, n| if n == 0. { 0. } else { x / n };
            // For two nonzero gradients this is the equal-angle ascent ray.
            // A zero gradient supplies no first-order constraint; the trial still must pass.
            let v: Vec<_> = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| unit(x, norms[0]) + unit(y, norms[1]))
                .collect();
            (v, 1e-10)
        }
        CausalLmPairedRoleDirection::Weakest => {
            let ordering = margin_change(before[0], before[1]);
            let v = if ordering > 0. {
                a.to_vec()
            } else if ordering < 0. {
                b.to_vec()
            } else {
                a.iter().zip(b).map(|(a, b)| 0.5 * a + 0.5 * b).collect()
            };
            (v, 0.)
        }
    };
    let length = norm(v.iter().copied());
    (v, if length <= floor { 0. } else { length })
}

fn verdict(gains: [f64; 2]) -> CausalLmPairedRoleStepStatus {
    use CausalLmPairedRoleStepStatus::*;
    if gains.iter().any(|&g| g < 0.) {
        WouldRegress
    } else if gains.iter().any(|&g| g > 0.) {
        Accepted
    } else {
        NoMeasuredGain
    }
}

impl NativeCausalLmKeyedReadout {
    /// Test one radius-bounded role-only step on the same two frozen prefixes.
    /// Return the origin if either realized margin falls or neither improves.
    /// No decoder replay, parameter mutation, or nonlinear line search.
    pub fn propose_paired_role_step(
        &self,
        other: &Self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        options: CausalLmPairedRoleStepOptions,
    ) -> CausalLmResult<CausalLmPairedRoleStep> {
        let CausalLmPairedRoleStepOptions {
            gain,
            site,
            max_distance,
            direction,
        } = options;
        if !(0.0..=f64::from(f32::MAX)).contains(&max_distance) {
            return Err(
                "paired role step needs a nonnegative radius within finite f32 range".into(),
            );
        }
        let [s, t] = self.matched_role_scales(other)?;
        paired_token_gap::validate(
            self.model.config.vocabulary,
            tokens,
            CausalLmPairedGapObjective::Rank,
        )?;
        let reversed = [tokens[1], tokens[0]];
        let lane = |p: &Self, ids: [usize; 2], scale: f64| -> CausalLmResult<_> {
            let (ctx, z) = p.role_project_at(shared, role, gain, site)?;
            let logits = ids.map(|i| f64::from(z.data()[i]));
            drop(z);
            let grad = p.role_only_pullback(&ctx, ids, gain, scale, site)?;
            if !grad.iter().all(|g| g.is_finite()) {
                return Err("nonfinite paired role gradient".into());
            }
            Ok((logits, grad))
        };
        let (a, ga) = lane(self, tokens, s)?;
        let (b, gb) = lane(other, reversed, t)?;
        let before_logits = [a, b];
        let norms = [norm(ga.iter().copied()), norm(gb.iter().copied())];
        let (ray, length) = choose_direction([&ga, &gb], norms, before_logits, direction);
        if !length.is_finite() || !norms.iter().all(|n| n.is_finite()) {
            return Err("nonfinite paired role direction".into());
        }
        let mut report = CausalLmPairedRoleStep {
            schema: "spiraltorch.paired_role_step.v1",
            tokens,
            site,
            direction,
            max_distance,
            status: CausalLmPairedRoleStepStatus::NoDirection,
            before_logits,
            trial_logits: None,
            margin_gains: None,
            trial_distance: 0.,
            next_role: role.to_vec(),
        };
        if length == 0. {
            return Ok(report);
        }
        let candidate = rounded_step(role, &ray, length, max_distance, max_distance);
        if candidate == role {
            report.status = CausalLmPairedRoleStepStatus::RoundedToOrigin;
            return Ok(report);
        }
        let trial = |p: &Self, ids: [usize; 2]| -> CausalLmResult<_> {
            let (_, z) = p.role_project_at(shared, &candidate, gain, site)?;
            Ok(ids.map(|i| f64::from(z.data()[i])))
        };
        let trials = [trial(self, tokens)?, trial(other, reversed)?];
        let gains = std::array::from_fn(|i| margin_change(before_logits[i], trials[i]));
        report.status = verdict(gains);
        report.trial_logits = Some(trials);
        report.margin_gains = Some(gains);
        report.trial_distance = stored_distance(role, &candidate);
        if report.status == CausalLmPairedRoleStepStatus::Accepted {
            report.next_role = candidate;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_role_json_widens_exactly_but_binary_layout_stays_f32() {
        #[derive(Serialize)]
        struct Wire<'a>(#[serde(serialize_with = "serialize_role")] &'a [f32]);
        let role = [0.1f32, -0., f32::from_bits(1)];
        assert_eq!(
            bincode::serialize(&Wire(&role)).unwrap(),
            bincode::serialize(&role[..]).unwrap()
        );
        let json = serde_json::to_string(&Wire(&role)).unwrap();
        let actual: [f64; 3] = serde_json::from_str(&json).unwrap();
        assert_eq!(
            actual.map(f64::to_bits),
            role.map(|x| f64::from(x).to_bits())
        );
    }

    #[test]
    fn paired_role_verdict_detects_a_regression_below_a_margin_ulp() {
        let hi = 2f64.powi(80);
        assert_eq!(hi - 1., hi);
        assert_eq!(margin_change([hi, 0.], [hi, 1.]), -1.);
        let next = f64::from_bits(1f64.to_bits() + 1);
        assert_eq!(
            margin_change([0., 2f64.powi(-107)], [1., -2f64.powi(-53)]),
            next
        );
        assert_eq!(
            verdict([-1., 2.]),
            CausalLmPairedRoleStepStatus::WouldRegress
        );
        assert_eq!(
            verdict([0., 0.]),
            CausalLmPairedRoleStepStatus::NoMeasuredGain
        );
        assert_eq!(verdict([0., 1.]), CausalLmPairedRoleStepStatus::Accepted);
    }

    #[test]
    fn paired_role_common_direction_balances_units_and_conservatively_refuses_opposition() {
        let common = CausalLmPairedRoleDirection::Common;
        let before = [[0.; 2]; 2];
        let (v, n) = choose_direction([&[16., 0.], &[0., 1.]], [16., 1.], before, common);
        assert_eq!(v, [1., 1.]);
        assert_eq!(n, 2f64.sqrt());
        let (_, n) = choose_direction([&[1., 0.], &[-1., 1e-12]], [1., 1.], before, common);
        assert_eq!(n, 0.);
        let (v, n) = choose_direction([&[2., 0.], &[0., 0.]], [2., 0.], before, common);
        assert_eq!(v, [1., 0.]);
        assert_eq!(n, 1.);
    }
}
