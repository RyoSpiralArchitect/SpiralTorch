//! First-token training on observed-head geometry. Supervised form sets are never deployed.
use super::super::super::margin::{norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::super::source_plane::dot;
use super::continuation::raw_score;
use super::*;
use st_tensor::classification::DeclaredRivalRow;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSourcePlaneObjective {
    Full,
    Membership,
    Conditional,
}

impl CausalLmSourcePlaneObjective {
    pub const MAX_FORMS: usize = 16;
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "full" => Ok(Self::Full),
            "membership" => Ok(Self::Membership),
            "conditional" => Ok(Self::Conditional),
            _ => Err("unknown source-plane objective".into()),
        }
    }
    pub fn admit_form_count(n: usize) -> CausalLmResult<()> {
        if !(2..=Self::MAX_FORMS).contains(&n) {
            return Err("source-plane supervision needs 2..=16 distinct form IDs".into());
        }
        Ok(())
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmSourcePlaneScore {
    pub preparation_id: String,
    pub artifact_id: String,
    pub source_ids: [usize; 2],
    pub route_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
    /// Scale applied at the first scored decision, independently of the cue route.
    pub role_scale: f64,
    pub form_ids: Vec<usize>,
    pub target: usize,
    pub greedy: usize,
    pub rank: usize,
    pub policy: CausalLmSourcePlanePolicy,
    pub objective: CausalLmSourcePlaneObjective,
    pub gains: [f64; 2],
    pub membership_nll: f64,
    pub conditional_nll: f64,
    pub full_nll: f64,
    pub objective_nll: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSourcePlaneReport {
    pub schema: &'static str,
    pub status: CausalLmPairedRoleCommonStatus,
    pub max_distance: f64,
    pub trial_distance: f64,
    /// Ascent in (common gain, routed gain) coordinates, including the active policy.
    pub logp_gradient: [f64; 2],
    pub before: CausalLmSourcePlaneScore,
    pub trial: Option<CausalLmSourcePlaneScore>,
}
pub struct CausalLmSourcePlaneUpdate {
    pub report: CausalLmSourcePlaneReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Add two zero gains, leaving this prior unchanged and removable byte for byte.
    pub fn with_source_plane(&self) -> CausalLmResult<Self> {
        if self.payload.source_plane.is_some() {
            return Err("source plane already present".into());
        }
        let mut p = self.payload.clone();
        p.source_plane = Some(StoredSourcePlane {
            gain_bits: [0; 2],
            policy: CausalLmSourcePlanePolicy::Joint,
        });
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
    pub fn with_source_plane_policy(
        &self,
        policy: CausalLmSourcePlanePolicy,
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.source_plane
            .as_mut()
            .ok_or("missing source plane")?
            .policy = policy;
        Self::admit(p)
    }
    pub fn without_source_plane(&self) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.source_plane.take().ok_or("missing source plane")?;
        p.schema = p.schema().to_owned();
        Self::admit(p)
    }
}

impl NativeCausalLmPreparedBoundRoleContinuation {
    fn source_plane_pass(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        forms: &[usize],
        objective: CausalLmSourcePlaneObjective,
        release: Option<CausalLmBoundRoleRelease>,
        gradient: bool,
    ) -> CausalLmResult<(CausalLmSourcePlaneScore, [f64; 2])> {
        use CausalLmSourcePlaneObjective::*;
        let plane = a.payload.source_plane.ok_or("missing source plane")?;
        CausalLmSourcePlaneObjective::admit_form_count(forms.len())?;
        let (v, _, label) = self.point(1)?;
        let ids = v.bound_token_ids();
        let target = label.token_id;
        let mut form_ids = forms.to_vec();
        form_ids.sort_unstable();
        let site = v.layout().0;
        if form_ids.windows(2).any(|v| v[0] == v[1])
            || *form_ids.last().unwrap() >= site.model.config.vocabulary
            || !form_ids.contains(&target)
            || !ids.iter().all(|t| form_ids.contains(t))
        {
            return Err("distinct in-vocabulary form IDs must include both sources and the supervised target".into());
        }
        let row = self.decision_logits(a, 1, release)?;
        let raw = raw_score(&row, target);
        let z = Tensor::from_vec(1, row.len(), row)?;
        let labels = [i64::try_from(target)?];
        let set = [DeclaredRivalRow {
            position: 0,
            target,
            rivals: form_ids.iter().copied().filter(|&i| i != target).collect(),
        }];
        let scale = f64::from(release.map_or(1., |r| r.scale(0)));
        let mut grad = [0.; 2];
        let active = gradient && scale != 0. && plane.policy != CausalLmSourcePlanePolicy::Muted;
        let terms = if active {
            let axes = plane.axes(v)?;
            let contract = |seed: &Tensor, sign: f64| -> CausalLmResult<[f64; 2]> {
                let hidden = site.head_pullback(seed)?;
                Ok(axes.each_ref().map(|dir| {
                    scale * sign * dot(dir, hidden.data().iter().copied().map(f64::from))
                }))
            };
            if objective == Full {
                grad = contract(&raw.logp_seed(z.data(), target)?, 1.)?;
                z.declared_set_nll(&labels, &set)?
            } else {
                let (s, mass, within) = z.declared_set_nll_capture_within(
                    &labels,
                    &set,
                    |seed| -> CausalLmResult<_> {
                        if objective == Conditional {
                            contract(seed, -1.)
                        } else {
                            Ok([0.; 2])
                        }
                    },
                )?;
                grad = if objective == Membership {
                    contract(&mass, -1.)?
                } else {
                    within
                };
                s
            }
        } else {
            z.declared_set_nll(&labels, &set)?
        };
        if !grad.iter().all(|g| g.is_finite()) {
            return Err("nonfinite source-plane pullback".into());
        }
        let objective_nll = match objective {
            Full => raw.nll,
            Membership => terms.coverage_nll,
            Conditional => terms.within_nll,
        };
        Ok((
            CausalLmSourcePlaneScore {
                preparation_id: self.preparation_id().to_owned(),
                artifact_id: a.id.clone(),
                source_ids: ids,
                route_scale: f64::from(site.role_route()?.scale),
                role_release: release,
                role_scale: scale,
                form_ids,
                target,
                greedy: raw.top,
                rank: raw.rank,
                objective,
                policy: plane.policy,
                gains: plane.gain_bits.map(|x| f64::from(f32::from_bits(x))),
                full_nll: raw.nll,
                membership_nll: terms.coverage_nll,
                conditional_nll: terms.within_nll,
                objective_nll,
            },
            grad,
        ))
    }
    pub fn score_source_plane(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        forms: &[usize],
        objective: CausalLmSourcePlaneObjective,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmSourcePlaneScore> {
        Ok(self
            .source_plane_pass(a, forms, objective, release, false)?
            .0)
    }
    /// Change only the two deployment gains. A candidate must improve the chosen
    /// objective without raising the actual full-vocabulary target NLL.
    pub fn propose_source_plane_step(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        forms: &[usize],
        objective: CausalLmSourcePlaneObjective,
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSourcePlaneUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
        validate_role_step_radius(max_distance)?;
        let (before, grad) = self.source_plane_pass(a, forms, objective, release, true)?;
        let start = before.gains.map(|x| x as f32);
        let len = norm(grad.iter().copied());
        let mut report = CausalLmSourcePlaneReport {
            schema: "spiraltorch.first_source_plane_step.v1",
            before,
            trial: None,
            max_distance,
            trial_distance: 0.,
            logp_gradient: grad,
            status: NoActiveGradient,
        };
        let mut artifact = None;
        if len > 0. {
            let trial = rounded_step(&start, &grad, len, max_distance, max_distance);
            let end = [trial[0], trial[1]]
                .map(|x| x.clamp(-StoredSourcePlane::MAX_GAIN, StoredSourcePlane::MAX_GAIN));
            report.trial_distance = role_step_distance(&start, &end);
            if end == start {
                report.status = RoundedToOrigin;
            } else {
                let mut p = a.payload.clone();
                p.source_plane
                    .as_mut()
                    .ok_or("missing source plane")?
                    .gain_bits = end.map(f32::to_bits);
                let candidate = NativeCausalLmBoundRoleArtifact::admit(p)?;
                let after = self.score_source_plane(&candidate, forms, objective, release)?;
                report.status = if after.full_nll > report.before.full_nll
                    || after.objective_nll > report.before.objective_nll
                {
                    WouldRegress
                } else if after.objective_nll < report.before.objective_nll {
                    Accepted
                } else {
                    NoMeasuredGain
                };
                report.trial = Some(after);
                if report.status == Accepted {
                    artifact = Some(candidate);
                }
            }
        }
        Ok(CausalLmSourcePlaneUpdate { report, artifact })
    }
}
