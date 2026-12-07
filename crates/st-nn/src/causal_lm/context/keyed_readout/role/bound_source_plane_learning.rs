//! First-token training on observed-head geometry. Supervised form sets are never deployed.
use super::super::super::margin::{norm, rounded_step};
use super::super::common_bank::role_step_distance;
use super::super::paired_step::validate_role_step_radius;
use super::super::source_plane::dot;
use super::continuation::raw_score;
use super::*;
use st_tensor::classification::{DeclaredRivalRow, DeclaredSetComponent};
#[path = "bound_crossed_source_learning.rs"]
mod crossed;
#[path = "bound_source_radius_fit.rs"]
mod radius_fit;
#[path = "bound_source_plane_strength.rs"]
mod strength;
pub use radius_fit::{
    CausalLmSourceRadiusCohortReport, CausalLmSourceRadiusCohortUpdate, CausalLmSourceRadiusMember,
    CausalLmSourceRadiusReport, CausalLmSourceRadiusUpdate,
};
#[path = "bound_source_plane_turn.rs"]
mod turn;
pub use crossed::{
    CausalLmCrossedPlaneFit, CausalLmCrossedPlaneReport, CausalLmCrossedPlaneScore,
    CausalLmCrossedPlaneUpdate,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSourcePlaneObjective {
    Full,
    Membership,
    Conditional,
}

impl CausalLmSourcePlaneObjective {
    pub const MAX_FORMS: usize = 16;
    pub const ALL: [Self; 3] = [Self::Full, Self::Membership, Self::Conditional];
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Membership => "membership",
            Self::Conditional => "conditional",
        }
    }
    fn slot(self) -> usize {
        match self {
            Self::Full => 0,
            Self::Membership => 1,
            Self::Conditional => 2,
        }
    }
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
#[derive(Clone, Debug, Serialize)]
pub struct CausalLmSourcePlaneScore {
    pub preparation_id: String,
    pub artifact_id: String,
    pub source_ids: [usize; 2],
    pub route_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role_release: Option<CausalLmBoundRoleRelease>,
    /// Scale applied at the first scored decision, independently of the cue route.
    pub role_scale: f64,
    /// Marker match alone; a tail scope additionally checks the observed ending.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cue_anchor_matched: Option<bool>,
    /// Only for a tail scope with two observed tokens strictly after the cue.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_cue_tail_repeated: Option<bool>,
    /// For a tail scope, including false when both post-cue tokens are not available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tail_scope_applied: Option<bool>,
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

impl CausalLmSourcePlaneScore {
    fn for_objective(mut self, objective: CausalLmSourcePlaneObjective) -> Self {
        self.objective = objective;
        self.objective_nll = match objective {
            CausalLmSourcePlaneObjective::Full => self.full_nll,
            CausalLmSourcePlaneObjective::Membership => self.membership_nll,
            CausalLmSourcePlaneObjective::Conditional => self.conditional_nll,
        };
        self
    }
}

#[derive(Clone, Copy)]
enum Gradients {
    None,
    One(CausalLmSourcePlaneObjective),
    All,
}
impl Gradients {
    fn needs(self, objective: CausalLmSourcePlaneObjective) -> bool {
        match self {
            Self::None => false,
            Self::One(o) => o == objective,
            Self::All => true,
        }
    }
}

struct Origin {
    score: CausalLmSourcePlaneScore,
    gradients: [[f64; 2]; 3],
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
    fn with_plane_gains(&self, gains: [f32; 2]) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.source_plane
            .as_mut()
            .ok_or("missing source plane")?
            .gain_bits = gains.map(f32::to_bits);
        Self::admit(p)
    }
    /// Add two zero gains, leaving this prior unchanged and removable byte for byte.
    pub fn with_source_plane(&self) -> CausalLmResult<Self> {
        if self.payload.source_plane.is_some() {
            return Err("source plane already present".into());
        }
        let mut p = self.payload.clone();
        p.source_plane = Some(StoredSourcePlane {
            gain_bits: [0; 2],
            policy: CausalLmSourcePlanePolicy::Joint,
            scope: CausalLmSourcePlaneScope::Continuous,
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
        release: Option<CausalLmBoundRoleRelease>,
        request: Gradients,
    ) -> CausalLmResult<Origin> {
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
        let z = self.decision_logit_tensor(a, 1, release)?;
        let raw = raw_score(z.data(), target);
        let labels = [i64::try_from(target)?];
        let set = [DeclaredRivalRow {
            position: 0,
            target,
            rivals: form_ids.iter().copied().filter(|&i| i != target).collect(),
        }];
        let scale = f64::from(release.map_or(1., |r| r.scale(0)));
        let mut grads = [[0.; 2]; 3];
        let route = site.role_route()?;
        let tail = v.post_cue_tail_repeated(route.selector.position);
        let in_scope = plane.scope.accepts(route, tail);
        let active = !matches!(request, Gradients::None)
            && in_scope
            && scale != 0.
            && plane.policy != CausalLmSourcePlanePolicy::Muted;
        let terms = if active {
            let axes = plane.axes(v)?;
            let contract = |hidden: Tensor, sign: f64| {
                axes.each_ref().map(|dir| {
                    scale * sign * dot(dir, hidden.data().iter().copied().map(f64::from))
                })
            };
            if request.needs(Full) {
                // Keep the independent full-logp seed, not a sum of rounded components.
                grads[Full.slot()] =
                    contract(site.head_pullback(&raw.logp_seed(z.data(), target)?)?, 1.);
            }
            match (request.needs(Membership), request.needs(Conditional)) {
                (need_mass, true) => {
                    let row = z.declared_set_row_gradient(&set[0], need_mass)?;
                    grads[Conditional.slot()] = contract(
                        site.model.vocabulary_head_pullback_indexed(&row.within)?,
                        -1.,
                    );
                    if let Some(mass) = row.coverage {
                        grads[Membership.slot()] = contract(site.head_pullback(&mass)?, -1.);
                    }
                    row.loss
                }
                (true, false) => {
                    let (s, seed) =
                        z.declared_set_nll_gradient(&labels, &set, DeclaredSetComponent::Coverage)?;
                    grads[Membership.slot()] = contract(site.head_pullback(&seed)?, -1.);
                    s
                }
                _ => z.declared_set_nll(&labels, &set)?,
            }
        } else {
            z.declared_set_nll(&labels, &set)?
        };
        if !grads.iter().flatten().all(|g| g.is_finite()) {
            return Err("nonfinite source-plane pullback".into());
        }
        Ok(Origin {
            score: CausalLmSourcePlaneScore {
                preparation_id: self.preparation_id().to_owned(),
                artifact_id: a.id.clone(),
                source_ids: ids,
                route_scale: f64::from(route.scale),
                role_release: release,
                role_scale: scale,
                cue_anchor_matched: (plane.scope != CausalLmSourcePlaneScope::Continuous)
                    .then_some(CausalLmSourcePlaneScope::anchor(route)),
                post_cue_tail_repeated: plane.scope.required_tail().and(tail),
                tail_scope_applied: plane.scope.required_tail().map(|_| in_scope),
                form_ids,
                target,
                greedy: raw.top,
                rank: raw.rank,
                objective: Full,
                policy: plane.policy,
                gains: plane.gain_bits.map(|x| f64::from(f32::from_bits(x))),
                full_nll: raw.nll,
                membership_nll: terms.coverage_nll,
                conditional_nll: terms.within_nll,
                objective_nll: raw.nll,
            },
            gradients: grads,
        })
    }
    pub fn score_source_plane(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        forms: &[usize],
        objective: CausalLmSourcePlaneObjective,
        release: Option<CausalLmBoundRoleRelease>,
    ) -> CausalLmResult<CausalLmSourcePlaneScore> {
        Ok(self
            .source_plane_pass(a, forms, release, Gradients::None)?
            .score
            .for_objective(objective))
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
        validate_role_step_radius(max_distance)?;
        let origin = self.source_plane_pass(a, forms, release, Gradients::One(objective))?;
        self.source_plane_trial(
            a,
            origin.score.for_objective(objective),
            origin.gradients[objective.slot()],
            release,
            max_distance,
        )
    }

    /// Three independent guarded proposals from the exact same weights and policy,
    /// ordered as `CausalLmSourcePlaneObjective::ALL`. Only the origin is shared;
    /// each candidate is projected and admitted against its own measured loss.
    pub fn propose_source_plane_alternatives(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        forms: &[usize],
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<[CausalLmSourcePlaneUpdate; 3]> {
        validate_role_step_radius(max_distance)?;
        let origin = self.source_plane_pass(a, forms, release, Gradients::All)?;
        let trial = |o: CausalLmSourcePlaneObjective| {
            self.source_plane_trial(
                a,
                origin.score.clone().for_objective(o),
                origin.gradients[o.slot()],
                release,
                max_distance,
            )
        };
        let [full, membership, conditional] = CausalLmSourcePlaneObjective::ALL;
        Ok([trial(full)?, trial(membership)?, trial(conditional)?])
    }

    fn source_plane_trial(
        &self,
        a: &NativeCausalLmBoundRoleArtifact,
        before: CausalLmSourcePlaneScore,
        grad: [f64; 2],
        release: Option<CausalLmBoundRoleRelease>,
        max_distance: f64,
    ) -> CausalLmResult<CausalLmSourcePlaneUpdate> {
        use CausalLmPairedRoleCommonStatus::*;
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
            let end = bounded_plane_step(&start, &grad, len, max_distance);
            report.trial_distance = role_step_distance(&start, &end);
            if end == start {
                report.status = RoundedToOrigin;
            } else {
                let candidate = a.with_plane_gains(end)?;
                let after = self.score_source_plane(
                    &candidate,
                    &report.before.form_ids,
                    report.before.objective,
                    release,
                )?;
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

fn bounded_plane_step(start: &[f32; 2], grad: &[f64; 2], len: f64, r: f64) -> [f32; 2] {
    let end = rounded_step(start, grad, len, r, r);
    [end[0], end[1]].map(|x| x.clamp(-StoredSourcePlane::MAX_GAIN, StoredSourcePlane::MAX_GAIN))
}
