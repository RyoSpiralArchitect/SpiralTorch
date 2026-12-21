//! A genuine four-prompt interaction VJP into the decoder's stored residual role matrix.
use super::super::super::margin::{norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::continuation::{logp_role_pullback, raw_score};
use super::*;
use crate::causal_lm::sum::Sum;
use st_tensor::classification::{
    CrossedRoleContrast, LogpRowSeed, OpenOutsidePressure, OpenOutsideScore,
};

#[derive(Debug, Serialize)]
pub struct CausalLmCrossedFirstScore {
    pub artifact_id: String,
    pub full_nll: f64,
    pub crossed_loss: f64,
    pub objective_loss: f64,
    pub target_ranks: [usize; 4],
    pub contrast: CrossedRoleContrast,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_rows: Option<[OpenOutsideScore; 4]>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCrossedFirstReport {
    pub schema: &'static str,
    pub preparation_ids: [String; 4],
    pub mix: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_policy: Option<OpenOutsidePressure>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside_weight: Option<f64>,
    pub max_distance: f64,
    pub descent_norm: f64,
    pub trial_distance: f64,
    pub status: CausalLmPairedRoleCommonStatus,
    pub before: CausalLmCrossedFirstScore,
    pub trial: Option<CausalLmCrossedFirstScore>,
}

pub struct CausalLmCrossedFirstUpdate {
    pub report: CausalLmCrossedFirstReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

struct Quartet<'a> {
    views: [&'a NativeCausalLmBoundRoleReadout; 4],
    ids: [usize; 2],
    gold: [usize; 4],
}

struct CrossedPass {
    score: CausalLmCrossedFirstScore,
    nll: [f64; 4],
    gradient: Vec<f64>,
}

pub(super) fn full_weight(mix: f64, outside_weight: f64) -> f64 {
    (1. - mix) - outside_weight
}

fn mixed_losses(
    full_nll: f64,
    contrast: &CrossedRoleContrast,
    mix: f64,
    outside_weight: f64,
    outside_loss: Option<f64>,
) -> (f64, f64) {
    let crossed = contrast.loss_f64();
    let full_weight = full_weight(mix, outside_weight);
    (
        crossed,
        full_weight * full_nll + mix * crossed + outside_weight * outside_loss.unwrap_or(0.),
    )
}

impl<'a> Quartet<'a> {
    fn admit(
        a: &NativeCausalLmBoundRoleArtifact,
        cases: [&'a NativeCausalLmPreparedBoundRoleContinuation; 4],
        prompt: &[usize],
    ) -> CausalLmResult<Self> {
        if cases.iter().any(|c| c.target_count() != 1) {
            return Err("crossed first step needs four first-token-only cases".into());
        }
        let [w, x, y, z] = cases;
        let points = [w.point(1)?, x.point(1)?, y.point(1)?, z.point(1)?];
        let views = points.map(|(_, view, _)| view);
        let first = views[0];
        let (readout, binding) = first.layout();
        let selector = readout.role_route()?.selector;
        let [l, r] = binding.positions;
        let ids = first.bound_token_ids();
        if prompt.len() != first.token_count()
            || !first.matches_history(prompt)
            || ids[0] == ids[1]
            || [l, r].contains(&selector.position)
            || ids
                .iter()
                .any(|id| [selector.positive_id, selector.negative_id].contains(id))
        {
            return Err(
                "invalid crossed first reference prompt, source identity or cue positions".into(),
            );
        }
        let gold = [ids[0], ids[1], ids[1], ids[0]];
        let segments = first.preparation_digests().1;
        let mut expected = prompt.to_vec();
        for (i, (_, view, t)) in points.iter().enumerate() {
            a.validate_origin(view)?;
            let route = view.layout().0.role_route()?;
            let ab = if i < 2 { ids } else { [ids[1], ids[0]] };
            let positive = i % 2 == 0;
            let cue = if positive {
                selector.positive_id
            } else {
                selector.negative_id
            };
            expected[l] = ab[0];
            expected[r] = ab[1];
            expected[selector.position] = cue;
            if route.selector != selector
                || route.observed_id != cue
                || (if positive {
                    route.scale <= 0.
                } else {
                    route.scale >= 0.
                })
                || view.bound_token_ids() != ab
                || view.preparation_digests().1 != segments
                || !view.matches_history(&expected)
                || t.token_id != gold[i]
                || t.foil_id.is_some()
            {
                return Err("crossed first cases must differ only by source order and cue, with aligned targets and preparation".into());
            }
        }
        Ok(Self { views, ids, gold })
    }

    fn pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        mix: f64,
        outside: Option<(OpenOutsidePressure, f64)>,
        differentiate: bool,
    ) -> CausalLmResult<CrossedPass> {
        let vocab = a.payload.runtime.vocabulary;
        let gain = f32::from_bits(a.payload.gain_bits);
        let site = a.payload.site;
        let mut data =
            Vec::with_capacity(vocab.checked_mul(4).ok_or("crossed logit size overflow")?);
        let mut frames = Vec::with_capacity(4);
        let mut scratch = BoundRoleProjectionScratch::default();
        for &view in &self.views {
            let (ctx, z) = a
                .mixed_role(view, a.role_parameters())?
                .at_decision(0)
                .project_at(view, &a.shared, gain, site, None, &mut scratch)?;
            data.extend_from_slice(z.data());
            if differentiate {
                frames.push((ctx, scratch.features_for(view).to_vec()));
            }
        }
        let z = Tensor::from_vec(4, vocab, data)?;
        let contrast = z.crossed_role_contrast(self.ids)?;
        let cross_grad = if differentiate && mix != 0. {
            Some(z.crossed_role_loss_backward(self.ids, &Tensor::from_vec(1, 1, vec![1.])?)?)
        } else {
            None
        };
        let mut nll = Sum::default();
        let mut rows = [0.; 4];
        let outside_w = outside.map_or(0., |x| x.1);
        let full_w = full_weight(mix, outside_w);
        let mut outside_rows = Vec::with_capacity(4);
        let mut outside_nll = Sum::default();
        let mut outside_seed = (differentiate && outside.is_some()).then(|| vec![0.; vocab]);
        let mut ranks = [0; 4];
        let mut descent = if differentiate {
            vec![Sum::default(); a.role_parameters().len()]
        } else {
            Vec::new()
        };
        for (i, logits) in z.data().chunks_exact(vocab).enumerate() {
            let raw = raw_score(logits, self.gold[i]);
            nll.add(raw.nll);
            rows[i] = raw.nll;
            ranks[i] = raw.rank;
            if let Some((policy, _)) = outside {
                let other = if self.gold[i] == self.ids[0] {
                    self.ids[1]
                } else {
                    self.ids[0]
                };
                let row = policy.row(logits, self.gold[i], other, outside_seed.as_deref_mut())?;
                outside_nll.add(row.loss);
                outside_rows.push(row);
            }
            if !differentiate {
                continue;
            }
            // CE's existing seed is ascent of log p. The crossed VJP is descent
            // of a loss and already includes the factor 1/4 for this quartet.
            let ce = if full_w != 0. {
                Some(raw.logp_seed(logits, self.gold[i])?)
            } else {
                None
            };
            let seed = (0..vocab)
                .map(|j| {
                    let logp = ce.as_ref().map_or(0., |x| f64::from(x.data()[j]));
                    let cross = cross_grad
                        .as_ref()
                        .map_or(0., |x| f64::from(x.data()[i * vocab + j]));
                    let external = outside_seed.as_ref().map_or(0., |s| f64::from(s[j]));
                    (full_w * 0.25 * logp - mix * cross + outside_w * 0.25 * external) as f32
                })
                .collect();
            let (ctx, features) = &frames[i];
            let view = self.views[i];
            let dx = logp_role_pullback(
                view.layout().0,
                ctx,
                &LogpRowSeed::Dense(Tensor::from_vec(1, vocab, seed)?),
                gain,
                site,
            )?;
            for (row, &f) in descent.chunks_exact_mut(view.width()).zip(features) {
                for (g, &x) in row.iter_mut().zip(&dx) {
                    g.add(f64::from(f) * x);
                }
            }
        }
        let full_nll = nll.mean(4);
        let outside_loss = outside.map(|_| outside_nll.mean(4));
        let (crossed_loss, objective_loss) =
            mixed_losses(full_nll, &contrast, mix, outside_w, outside_loss);
        let outside_rows = if outside.is_some() {
            Some(
                outside_rows
                    .try_into()
                    .map_err(|_| "missing crossed outside rows")?,
            )
        } else {
            None
        };
        let gradient: Vec<_> = descent.into_iter().map(|s| s.value()).collect();
        if !full_nll.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
            return Err("nonfinite crossed first role pass".into());
        }
        Ok(CrossedPass {
            score: CausalLmCrossedFirstScore {
                artifact_id: a.artifact_id().into(),
                full_nll,
                crossed_loss,
                objective_loss,
                target_ranks: ranks,
                contrast,
                outside_rows,
                outside_loss,
            },
            nll: rows,
            gradient,
        })
    }
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn a_quartet_regression_smaller_than_one_f32_ulp_is_not_an_improvement() {
        let score = |eps: f32| {
            let mut values = Vec::new();
            let mut ce = Sum::default();
            for gold in [0usize, 1, 1, 0] {
                let mut row = [0., 0., -eps, -eps];
                row[1 - gold] = eps;
                ce.add(raw_score(&row, gold).nll);
                values.extend(row);
            }
            let logits = Tensor::from_vec(4, 4, values).unwrap();
            let contrast = logits.crossed_role_contrast([0, 1]).unwrap();
            let (crossed, objective) = mixed_losses(ce.mean(4), &contrast, 0.5, 0., None);
            (
                ce.mean(4),
                crossed,
                objective,
                logits.crossed_role_loss([0, 1]).unwrap().data()[0],
            )
        };
        let before = score(0.);
        let trial = score(2f32.powi(-26));
        assert_eq!(trial.3.to_bits(), before.3.to_bits());
        assert!(trial.0 < before.0 && trial.1 > before.1 && trial.2 > before.2);
    }
}

impl NativeCausalLmBoundRoleArtifact {
    pub(super) fn crossed_source_ids(
        &self,
        cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
        ab_positive: &[usize],
    ) -> CausalLmResult<[usize; 2]> {
        Ok(Quartet::admit(self, cases, ab_positive)?.ids)
    }
    /// Propose one immutable first-decision residual-role update. Supply the complete
    /// AB/positive prompt; all four actual token histories and segmentations are checked.
    pub fn propose_crossed_first_step(
        &self,
        cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
        ab_positive: &[usize],
        mix: f64,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmCrossedFirstUpdate> {
        self.crossed_first_trial(cases, ab_positive, mix, None, max_distance)
    }

    /// Add a row-local gold-versus-outsider term. Both candidates are re-mined
    /// on their own unrestricted logits; no outside ID is accepted from a caller.
    pub fn propose_crossed_first_outside_step(
        &self,
        cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
        ab_positive: &[usize],
        mix: f64,
        policy: OpenOutsidePressure,
        outside_weight: f64,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmCrossedFirstUpdate> {
        if !outside_weight.is_finite()
            || outside_weight <= 0.
            || outside_weight > 1. - mix
            || (outside_weight == 1. && mix != 0.)
        {
            return Err(
                "outside weight must be positive with total crossed and outside weight at most one"
                    .into(),
            );
        }
        self.crossed_first_trial(
            cases,
            ab_positive,
            mix,
            Some((policy, outside_weight)),
            max_distance,
        )
    }

    fn crossed_first_trial(
        &self,
        cases: [&NativeCausalLmPreparedBoundRoleContinuation; 4],
        ab_positive: &[usize],
        mix: f64,
        outside: Option<(OpenOutsidePressure, f64)>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmCrossedFirstUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        if !(0.0..=1.0).contains(&mix) {
            return Err("crossed first mix must be finite and in [0,1]".into());
        }
        validate_role_step_radius(max_distance)?;
        if self.payload.site != CausalLmRoleSite::Residual {
            return Err("crossed role-matrix training needs a residual role".into());
        }
        let q = Quartet::admit(self, cases, ab_positive)?;
        let CrossedPass {
            score: before,
            nll,
            gradient: direction,
        } = q.pass(self, mix, outside, true)?;
        let len = norm(direction.iter().copied());
        let mut report = CausalLmCrossedFirstReport {
            schema: if outside.is_some() {
                "spiraltorch.crossed_first_outside_step.v1"
            } else {
                "spiraltorch.crossed_first_role_step.v1"
            },
            preparation_ids: cases.map(|c| c.preparation_id().into()),
            mix,
            outside_policy: outside.map(|x| x.0),
            outside_weight: outside.map(|x| x.1),
            max_distance,
            descent_norm: len,
            trial_distance: 0.,
            status: NoActiveGradient,
            before,
            trial: None,
        };
        let mut artifact = None;
        if len > 0. {
            let start = self.role_parameters();
            let end = rounded_step(start, &direction, len, max_distance, max_distance);
            report.trial_distance = role_step_distance(start, &end);
            report.status = RoundedToOrigin;
            if end != start {
                let candidate = self.replace_role(&end)?;
                let CrossedPass {
                    score: after,
                    nll: trial,
                    ..
                } = q.pass(&candidate, mix, outside, false)?;
                report.status = if after.full_nll > report.before.full_nll
                    || after.objective_loss > report.before.objective_loss
                {
                    WouldRegress
                } else if after.objective_loss < report.before.objective_loss {
                    let crossed = (
                        mix,
                        [report.before.crossed_loss; 4],
                        [after.crossed_loss; 4],
                    );
                    let external = match (&report.before.outside_rows, &after.outside_rows, outside)
                    {
                        (Some(a), Some(b), Some((_, weight))) => Some((
                            weight,
                            std::array::from_fn(|i| a[i].loss),
                            std::array::from_fn(|i| b[i].loss),
                        )),
                        (None, None, None) => None,
                        _ => return Err("inconsistent crossed outside rows".into()),
                    };
                    super::loss_guard::confirm_crossed_gain(
                        nll,
                        trial,
                        full_weight(mix, outside.map_or(0., |x| x.1)),
                        crossed,
                        external,
                    )
                } else {
                    NoMeasuredGain
                };
                report.trial = Some(after);
                if report.status == Accepted {
                    artifact = Some(candidate);
                }
            }
        }
        Ok(CausalLmCrossedFirstUpdate { report, artifact })
    }
}
