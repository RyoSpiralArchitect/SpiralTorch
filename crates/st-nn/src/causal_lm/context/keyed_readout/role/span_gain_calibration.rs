//! Fit the two physical simplex-gate parameters to minimum gains measured on training rows.
use super::*;
use crate::causal_lm::span_crossover::{GainColumn, GainDecision, Row as Competition};
#[path = "gain_calibration_interval.rs"]
mod interval;
#[path = "gain_calibration_projected.rs"]
mod projected;
pub use projected::ProjectedGainFit;
#[path = "gain_calibration_regression.rs"]
mod regression;
use regression::{linear, Example};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelegateGainConstraint {
    Soft,
    ZeroInterval,
}
impl DelegateGainConstraint {
    pub fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "soft" => Ok(Self::Soft),
            "zero_interval" => Ok(Self::ZeroInterval),
            _ => Err("delegate constraint must be soft or zero_interval".into()),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GainCalibrationObjective {
    LatentMse,
    DeployedMse,
}
impl GainCalibrationObjective {
    pub fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "latent_mse" => Ok(Self::LatentMse),
            "deployed_mse" => Ok(Self::DeployedMse),
            _ => Err("gain objective must be latent_mse or deployed_mse".into()),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct DelegateZeroInterval {
    pub mode: &'static str,
    pub coordinate_range: [f64; 2],
    pub before_endpoint_gains: [f64; 2],
    pub after_endpoint_gains: [f64; 2],
    pub repaired_parent: bool,
}

#[derive(Debug, Serialize)]
pub struct GainCalibrationDecision {
    pub group: &'static str,
    pub preparation_id: String,
    pub decision: usize,
    pub coordinate: f64,
    pub target: usize,
    pub successor_weight: f64,
    pub columns: Vec<GainColumn>,
    pub example_weight: f64,
    pub desired_gain: f64,
    /// Only copy rows run the clearance search; delegates demand zero intervention.
    pub first: Option<GainDecision>,
    pub predecessor: Option<GainDecision>,
    pub search_intervals: Option<usize>,
    pub before: GainDecision,
    pub after: GainDecision,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct GainCalibrationScore {
    /// Mean squared error in the *unclipped* gain coordinate; class and answer balanced.
    pub latent_mse: f64,
    pub deployed_gain_mse: f64,
    pub copy_wins: usize,
    pub copy_clear: usize,
    pub delegate_wins: usize,
}
#[derive(Debug, Serialize)]
pub struct GainCalibrationReport {
    pub schema: &'static str,
    pub status: &'static str,
    pub parent_id: String,
    pub deployed_id: String,
    pub family_id: String,
    pub bypass_id: String,
    pub copy_preparations: Vec<String>,
    pub delegate_references: Vec<String>,
    pub required_copy_margin: f64,
    pub cases: [usize; 2],
    pub all_decisions: [usize; 2],
    pub eligible_decisions: [usize; 2],
    pub before_weights: [f64; 2],
    pub after_weights: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delegate_constraint: Option<DelegateZeroInterval>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub objective: Option<ProjectedGainFit>,
    pub before: GainCalibrationScore,
    pub after: GainCalibrationScore,
    pub decisions: Vec<GainCalibrationDecision>,
}
pub struct GainCalibrationUpdate {
    pub report: GainCalibrationReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

struct Observation {
    group: usize,
    prep: String,
    decision: usize,
    target: usize,
    x: f64,
    desired: f64,
    weight: f64,
    curve: Competition,
    first: Option<GainDecision>,
    previous: Option<GainDecision>,
    work: Option<usize>,
}

impl Observation {
    fn score(&self, w: [f32; 2], gap: f64, s: &mut GainCalibrationScore) -> GainDecision {
        let z = f64::from(w[0]) + f64::from(w[1]) * self.x;
        let g = crate::causal_lm::simplex_window::value_and_derivative(z).0;
        let d = self.curve.at(g);
        let win = d.winner == self.target;
        s.latent_mse += self.weight * (linear(w, self.x) - self.desired).powi(2);
        s.deployed_gain_mse += self.weight * (g - self.desired).powi(2);
        if self.group == 0 {
            s.copy_wins += usize::from(win);
            s.copy_clear += usize::from(win && d.margin >= gap)
        } else {
            s.delegate_wins += usize::from(win)
        }
        d
    }
}

impl NativeCausalLmBoundRoleArtifact {
    /// Fit a marked physical simplex gate. Only training copies nominate a token; each
    /// delegate uses its sealed bypass history. No token label is stored for serving.
    /// Unreachable or unresolved copy clearances reject the whole fit.
    pub fn fit_span_gain_calibration(
        &self,
        copies: &[&NativeCausalLmPreparedBoundRoleContinuation],
        refs: &[&NativeCausalLmSpanBypassReference],
        required_copy_margin: f64,
    ) -> CausalLmResult<GainCalibrationUpdate> {
        self.fit_span_gain_calibration_with_constraint(
            copies,
            refs,
            required_copy_margin,
            DelegateGainConstraint::Soft,
        )
    }

    /// Optionally require exact zero deployed gain on the interval spanned by the
    /// observed delegate decisions. Feasibility takes precedence over latent MSE.
    pub fn fit_span_gain_calibration_with_constraint(
        &self,
        copies: &[&NativeCausalLmPreparedBoundRoleContinuation],
        refs: &[&NativeCausalLmSpanBypassReference],
        required_copy_margin: f64,
        constraint: DelegateGainConstraint,
    ) -> CausalLmResult<GainCalibrationUpdate> {
        self.fit_span_gain_calibration_with_objective(
            copies,
            refs,
            required_copy_margin,
            constraint,
            GainCalibrationObjective::LatentMse,
        )
    }

    /// Choose the training loss explicitly. Deployed MSE fits the same bounded
    /// two-weight gate using its actual clipped gain, keeping serving unchanged.
    pub fn fit_span_gain_calibration_with_objective(
        &self,
        copies: &[&NativeCausalLmPreparedBoundRoleContinuation],
        refs: &[&NativeCausalLmSpanBypassReference],
        required_copy_margin: f64,
        constraint: DelegateGainConstraint,
        objective: GainCalibrationObjective,
    ) -> CausalLmResult<GainCalibrationUpdate> {
        if copies.is_empty() || refs.is_empty() {
            return Err("gain calibration requires both copy and delegate cases".into());
        }
        if !required_copy_margin.is_finite() || required_copy_margin < 0. {
            return Err("copy clearance must be finite and nonnegative".into());
        }
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let trust = slot.successor_trust.ok_or("missing source trust")?;
        if !matches!(trust.policy(), ("tag_contrast", "simplex_projection", _, _)) {
            return Err("gain calibration requires tag_contrast and simplex_projection".into());
        }
        let origin = trust.weights();
        let family_id = family(self, slot)?;
        let (rows, all_decisions) = admit(self, slot, &family_id, copies, refs)?;
        let sizes = [copies.len(), refs.len()];
        let mut eligible = [0; 2];
        let bypass = self
            .without_span_successor_trust()?
            .without_span_successor()?;
        let successor_weight =
            f64::from(slot.successor.ok_or("missing direct successor")?.weight());
        let mut obs = Vec::new();
        for (case, reference) in rows {
            let group = usize::from(reference.is_some());
            let start = obs.len();
            for d in 1..=case.target_count() {
                let (_, view, t) = case.point(d)?;
                if !slot.applies_at(d - 1) {
                    continue;
                }
                let Some(SuccessorBasis::Logit(moves)) = slot.successor_basis(view, d - 1)? else {
                    continue;
                };
                let sig = trust.signal(slot, view, d - 1)?;
                let x = sig
                    .coordinate
                    .filter(|_| sig.state == "tagged")
                    .ok_or("eligible calibration decision lacks a physical tag")?;
                let base = case.decision_logit_tensor(&bypass, d, None)?;
                let curve = Competition::new(base.data(), t.token_id, successor_weight, moves)?;
                let (desired, first, previous, work) = if let Some(ds) = reference {
                    let z = curve.at(0.);
                    let witness = &ds[d - 1];
                    if z.winner != t.token_id
                        || z.rival != witness.runner_up
                        || z.margin != witness.margin
                    {
                        return Err(
                            "calibration bypass does not reproduce the sealed decision".into()
                        );
                    }
                    (0., None, None, None)
                } else {
                    let cutoff = curve.first_with_clearance(required_copy_margin)?;
                    let f = cutoff.first.ok_or_else(|| {
                        format!(
                            "copy clearance {} for preparation {} decision {d}",
                            cutoff.status,
                            case.preparation_id()
                        )
                    })?;
                    (f.gain, Some(f), cutoff.predecessor, Some(cutoff.intervals))
                };
                obs.push(Observation {
                    group,
                    prep: case.preparation_id().to_owned(),
                    decision: d,
                    target: t.token_id,
                    x,
                    desired,
                    weight: 0.,
                    curve,
                    first,
                    previous,
                    work,
                });
            }
            let n = obs.len() - start;
            if n == 0 {
                return Err("gain calibration case has no eligible direct decision".into());
            }
            eligible[group] += n;
            for o in &mut obs[start..] {
                o.weight = 0.5 / sizes[group] as f64 / n as f64
            }
        }
        let data: Vec<_> = obs
            .iter()
            .map(|o| Example {
                x: o.x,
                gain: o.desired,
                p: o.weight,
            })
            .collect();
        let range = (constraint == DelegateGainConstraint::ZeroInterval).then(|| {
            obs.iter()
                .filter(|o| o.group == 1)
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], o| {
                    [lo.min(o.x), hi.max(o.x)]
                })
        });
        let limit = StoredSuffixReadout::LIMIT;
        let (best, profile) = match objective {
            GainCalibrationObjective::LatentMse => (
                match range {
                    Some(r) => interval::fit_interval(&data, origin, limit, r)?,
                    None => regression::fit(&data, origin, limit)?,
                },
                None,
            ),
            GainCalibrationObjective::DeployedMse => {
                let (w, stats) = projected::fit(&data, origin, limit, range)?;
                (w, Some(stats))
            }
        };
        let delegate_constraint = if let Some(r) = range {
            let pre = interval::endpoints(origin, r);
            let post = interval::endpoints(best, r);
            if post != [0.; 2] {
                return Err("stored calibration gate violates zero-gain interval".into());
            }
            Some(DelegateZeroInterval {
                mode: "zero_interval",
                coordinate_range: r,
                before_endpoint_gains: pre,
                after_endpoint_gains: post,
                repaired_parent: pre != [0.; 2],
            })
        } else {
            None
        };
        let repair = delegate_constraint
            .as_ref()
            .is_some_and(|c| c.repaired_parent);
        let (mut before, mut after) = (
            GainCalibrationScore::default(),
            GainCalibrationScore::default(),
        );
        let decisions = obs
            .into_iter()
            .map(|o| {
                let a = o.score(origin, required_copy_margin, &mut before);
                let b = o.score(best, required_copy_margin, &mut after);
                GainCalibrationDecision {
                    group: if o.group == 0 { "copy" } else { "delegate" },
                    preparation_id: o.prep,
                    decision: o.decision,
                    coordinate: o.x,
                    target: o.target,
                    successor_weight,
                    columns: o.curve.columns,
                    example_weight: o.weight,
                    desired_gain: o.desired,
                    first: o.first,
                    predecessor: o.previous,
                    search_intervals: o.work,
                    before: a,
                    after: b,
                }
            })
            .collect();
        let improved = match objective {
            GainCalibrationObjective::LatentMse => after.latent_mse < before.latent_mse,
            GainCalibrationObjective::DeployedMse => {
                after.deployed_gain_mse < before.deployed_gain_mse
            }
        };
        let artifact = if repair || improved {
            Some(Parameters::Trust.trial(self, slot, &best)?)
        } else {
            None
        };
        let report = GainCalibrationReport {
            schema: if profile.is_some() {
                "spiraltorch.span_gain_calibration.v3"
            } else if delegate_constraint.is_some() {
                "spiraltorch.span_gain_calibration.v2"
            } else {
                "spiraltorch.span_gain_calibration.v1"
            },
            status: if repair {
                "constraint_repaired"
            } else if artifact.is_some() {
                "accepted"
            } else {
                "no_measured_gain"
            },
            parent_id: self.id.clone(),
            deployed_id: artifact.as_ref().map_or(&self.id, |a| &a.id).clone(),
            family_id,
            bypass_id: bypass.id.clone(),
            copy_preparations: copies
                .iter()
                .map(|c| c.preparation_id().to_owned())
                .collect(),
            delegate_references: refs
                .iter()
                .map(|r| r.report().reference_id.clone())
                .collect(),
            required_copy_margin,
            cases: sizes,
            all_decisions,
            eligible_decisions: eligible,
            before_weights: origin.map(f64::from),
            after_weights: best.map(f64::from),
            delegate_constraint,
            objective: profile,
            before,
            after,
            decisions,
        };
        Ok(GainCalibrationUpdate { report, artifact })
    }
}
