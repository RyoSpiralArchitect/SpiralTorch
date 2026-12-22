//! Train the change in a two-prefix preference, not a lexical bias shared by both rows.
use super::super::super::margin::{nll_sum_gain, norm, rounded_step};
use super::super::bound_readout_identity::readout_id;
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::continuation::raw_score;
use super::release_learning::snapshot_bound;
use super::*;
use crate::causal_lm::sum::Sum;

/// Supervision and the frozen reference scores live on this handle, never on the deployed role.
pub struct NativeCausalLmPreparedBoundRoleMatch {
    views: [NativeCausalLmBoundRoleReadout; 2],
    targets: [usize; 2],
    position: usize,
    cues: [usize; 2],
    reference_id: String,
    reference_logits: [[f64; 2]; 2],
    id: String,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleMatchScore {
    pub schema: &'static str,
    pub preparation_id: String,
    pub reference_artifact_id: String,
    pub artifact_id: String,
    pub cue_position: usize,
    pub cue_ids: [usize; 2],
    pub target_ids: [usize; 2],
    /// Each lane stores [its correct token, the other lane's correct token].
    pub reference_logits: [[f64; 2]; 2],
    pub logits: [[f64; 2]; 2],
    pub nll: [f64; 2],
    pub mean_nll: f64,
    /// Mean of the two oriented logit margin changes relative to the fixed prior.
    pub interaction: f64,
    pub contrast_nll: f64,
    pub mix: f64,
    pub objective: f64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleMatchReport {
    pub schema: &'static str,
    pub origin_artifact_id: String,
    pub candidate_artifact_id: Option<String>,
    pub status: CausalLmPairedRoleCommonStatus,
    pub max_distance: f64,
    pub trial_distance: f64,
    pub ce_gradient_l2: f64,
    pub interaction_gradient_l2: f64,
    pub direction_l2: f64,
    pub before: CausalLmBoundRoleMatchScore,
    pub trial: Option<CausalLmBoundRoleMatchScore>,
}

pub struct CausalLmBoundRoleMatchUpdate {
    pub report: CausalLmBoundRoleMatchReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Fit no weights here. Admit only an exact one-token substitution outside
    /// all routing and binding slots, using the caller's actual cached histories.
    pub fn prepare_matched_contrast(
        &self,
        low: &NativeCausalLmBoundRoleReadout,
        high: &NativeCausalLmBoundRoleReadout,
        low_ids: &[usize],
        high_ids: &[usize],
        targets: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmPreparedBoundRoleMatch> {
        if self.payload.prefix_rotation.is_some()
            || self.payload.site != CausalLmRoleSite::Normalized
        {
            return Err("a matched contrast needs an unrotated normalized reference".into());
        }
        self.validate_origin(low)?;
        self.validate_origin(high)?;
        if targets[0] == targets[1]
            || targets
                .iter()
                .any(|&t| t >= self.payload.runtime.vocabulary)
        {
            return Err("matched targets must be distinct vocabulary IDs".into());
        }
        let count = low.token_count();
        if count != high.token_count()
            || count != low_ids.len()
            || count != high_ids.len()
            || !low.matches_history(low_ids)
            || !high.matches_history(high_ids)
            || low.preparation_digests().1 != high.preparation_digests().1
        {
            return Err("matched prefixes must have the supplied histories and identical cache segmentation".into());
        }
        let a = low.layout().0.role_route()?;
        let b = high.layout().0.role_route()?;
        if route_key(&a.selector) != route_key(&b.selector)
            || a.scale.to_bits() != b.scale.to_bits()
            || a.observed_id != b.observed_id
        {
            return Err("matched prefixes must keep the observed route".into());
        }
        let mut diffs = low_ids
            .iter()
            .zip(high_ids)
            .enumerate()
            .filter(|(_, (a, b))| a != b);
        let (position, (&x, &y)) = diffs.next().ok_or("matched prefixes must differ")?;
        if diffs.next().is_some()
            || self.payload.binding.positions.contains(&position)
            || position == a.selector.position
            || self
                .payload
                .companion_link
                .is_some_and(|c| c.positions.contains(&position))
        {
            return Err("matched prefixes need one non-binding, non-routing substitution".into());
        }
        let high_values = snapshot_bound(high, 0)?;
        snapshot_bound(low, 0)?
            .checked_add(high_values)
            .filter(|&n| n <= CausalLmBoundRoleReleasePlan::MAX_SNAPSHOT_VALUES)
            .ok_or("matched contrast exceeds retained prefix budget")?;
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.bound_role.matched_prefix_pair.v1\0");
        hash.update(self.artifact_id().as_bytes());
        let mut reference_logits = [[0.; 2]; 2];
        for (i, view) in [low, high].into_iter().enumerate() {
            hash.update(readout_id(view)?.as_bytes());
            hash.update((targets[i] as u64).to_le_bytes());
            let z = self.role_logits(view)?;
            reference_logits[i] = [f64::from(z[targets[i]]), f64::from(z[targets[1 - i]])];
            if !reference_logits[i].iter().all(|z| z.is_finite()) {
                return Err("nonfinite matched reference".into());
            }
        }
        Ok(NativeCausalLmPreparedBoundRoleMatch {
            views: [low.clone(), high.clone()],
            targets,
            position,
            cues: [x, y],
            reference_id: self.id.clone(),
            reference_logits,
            id: format!("sha256:{:x}", hash.finalize()),
        })
    }
}

struct Direction {
    ce: Vec<f64>,
    contrast: Vec<f64>,
}

impl Direction {
    fn combined(&self, score: &CausalLmBoundRoleMatchScore) -> Vec<f64> {
        let (_, weight) = logistic(score.interaction);
        self.ce
            .iter()
            .zip(&self.contrast)
            .map(|(&ce, &m)| (1. - score.mix) * ce + score.mix * weight * m)
            .collect()
    }
}

pub(super) fn logistic(x: f64) -> (f64, f64) {
    let e = libm::exp(-x.abs());
    (
        (-x).max(0.) + libm::log1p(e),
        if x >= 0. { e / (1. + e) } else { 1. / (1. + e) },
    )
}

impl NativeCausalLmPreparedBoundRoleMatch {
    pub fn preparation_id(&self) -> &str {
        &self.id
    }

    #[cfg(test)]
    pub(in crate::causal_lm) fn test_direction(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        mix: f64,
    ) -> Vec<f64> {
        let (score, dir) = self.pass(a, mix, true).unwrap();
        dir.unwrap().combined(&score)
    }

    fn admit(&self, a: &NativeCausalLmBoundRoleArtifact, mix: f64) -> CausalLmResult<()> {
        if !mix.is_finite() || !(0.0..=1.0).contains(&mix) {
            return Err("matched mix must be in [0,1]".into());
        }
        if a.without_prefix_rotation()?.id != self.reference_id {
            return Err("matched residual does not restore the pinned reference".into());
        }
        Ok(())
    }

    fn pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        mix: f64,
        differentiate: bool,
    ) -> CausalLmResult<(CausalLmBoundRoleMatchScore, Option<Direction>)> {
        let mut nll = [0.; 2];
        let mut logits = [[0.; 2]; 2];
        let mut change = Sum::default();
        let mut gradient = differentiate.then(|| Direction {
            ce: vec![0.; a.role.len()],
            contrast: Vec::new(),
        });
        let mut factors = [Vec::new(), Vec::new()];
        let mut scratch = BoundRoleProjectionScratch::default();
        for (i, v) in self.views.iter().enumerate() {
            let cue = a.generation_cue(v)?;
            let (_, z) = cue.mixed.at_decision(0).project_at(
                v,
                &cue.shared,
                cue.gain,
                cue.site,
                None,
                &mut scratch,
            )?;
            let row = z.data();
            if row.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite matched logits".into());
            }
            let t = self.targets[i];
            let score = raw_score(row, t);
            nll[i] = score.nll;
            logits[i] = [f64::from(row[t]), f64::from(row[self.targets[1 - i]])];
            for (k, sign) in [0.5, -0.5].into_iter().enumerate() {
                change.add(sign * logits[i][k]);
                change.add(-sign * self.reference_logits[i][k]);
            }
            if let Some(dir) = &mut gradient {
                let readout = v.layout().0;
                let scale = f64::from(readout.role_route()?.scale);
                let hidden = readout.head_pullback(&score.logp_seed(row, t)?)?;
                factors[i] = scratch
                    .features_for(v)
                    .iter()
                    .map(|&f| 0.5 * scale * f64::from(f))
                    .collect();
                for (&f, g) in factors[i].iter().zip(dir.ce.chunks_exact_mut(v.width())) {
                    for (sum, &h) in g.iter_mut().zip(hidden.data()) {
                        *sum += f * f64::from(h);
                    }
                }
            }
        }
        if let Some(dir) = &mut gradient {
            // Factor the *difference* before the outer product. With fixed features
            // this derivative is exactly zero, regardless of the prior's logits.
            let [low, high] = self.views[0].layout().0.output_weight_rows(self.targets)?;
            let axis: Vec<_> = low
                .iter()
                .zip(high)
                .map(|(&x, &y)| f64::from(x) - f64::from(y))
                .collect();
            dir.contrast = factors[0]
                .iter()
                .zip(&factors[1])
                .flat_map(|(l, r)| axis.iter().map(move |x| (l - r) * x))
                .collect();
        }
        let interaction = change.value();
        let (contrast_nll, _) = logistic(interaction);
        let mean_nll = 0.5 * (nll[0] + nll[1]);
        let objective = (1. - mix) * mean_nll + mix * contrast_nll;
        Ok((
            CausalLmBoundRoleMatchScore {
                schema: "spiraltorch.bound_role_matched_score.v1",
                preparation_id: self.id.clone(),
                reference_artifact_id: self.reference_id.clone(),
                artifact_id: a.id.clone(),
                cue_position: self.position,
                cue_ids: self.cues,
                target_ids: self.targets,
                reference_logits: self.reference_logits,
                logits,
                nll,
                mean_nll,
                interaction,
                contrast_nll,
                mix,
                objective,
            },
            gradient,
        ))
    }

    /// Score both first decisions, never append either training target.
    pub fn score(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        mix: f64,
    ) -> CausalLmResult<CausalLmBoundRoleMatchScore> {
        self.admit(a, mix)?;
        Ok(self.pass(a, mix, false)?.0)
    }

    /// One stored-radius proposal; require strict mixed-loss descent and
    /// non-increasing pair-mean full-vocabulary CE (not a per-lane guarantee).
    pub fn propose(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        mix: f64,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmBoundRoleMatchUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        self.admit(a, mix)?;
        let (before, dir) = self.pass(a, mix, true)?;
        let dir = dir.ok_or("missing matched gradient")?;
        let g = dir.combined(&before);
        if dir
            .ce
            .iter()
            .chain(&dir.contrast)
            .chain(&g)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite matched gradient".into());
        }
        let length = norm(g.iter().copied());
        let mut report = CausalLmBoundRoleMatchReport {
            schema: "spiraltorch.bound_role_matched_step.v1",
            origin_artifact_id: a.id.clone(),
            candidate_artifact_id: None,
            status: NoActiveGradient,
            max_distance,
            trial_distance: 0.,
            ce_gradient_l2: norm(dir.ce.iter().copied()),
            interaction_gradient_l2: norm(dir.contrast.iter().copied()),
            direction_l2: length,
            before,
            trial: None,
        };
        if length == 0. {
            return Ok(CausalLmBoundRoleMatchUpdate {
                report,
                artifact: None,
            });
        }
        let role = rounded_step(&a.role, &g, length, max_distance, max_distance);
        if role == a.role {
            report.status = RoundedToOrigin;
            return Ok(CausalLmBoundRoleMatchUpdate {
                report,
                artifact: None,
            });
        }
        let candidate = a.replace_role(&role)?;
        let trial = self.pass(&candidate, mix, false)?.0;
        report.trial_distance = role_step_distance(&a.role, &role);
        report.status = if trial.mean_nll > report.before.mean_nll
            || nll_sum_gain(report.before.nll.into_iter().zip(trial.nll)) < 0.
            || trial.objective > report.before.objective
        {
            WouldRegress
        } else if trial.objective < report.before.objective {
            Accepted
        } else {
            NoMeasuredGain
        };
        report.trial = Some(trial);
        let artifact = (report.status == Accepted).then_some(candidate);
        report.candidate_artifact_id = artifact.as_ref().map(|a| a.id.clone());
        Ok(CausalLmBoundRoleMatchUpdate { report, artifact })
    }
}
