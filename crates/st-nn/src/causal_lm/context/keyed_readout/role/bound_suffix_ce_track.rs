//! An independent CE trajectory on an owned, immutable pair bank. No caller-supplied scores.
use super::*;
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixCeGate {
    /// Compute the same reference, without using its floors to steer or admit.
    Observe,
    Mass,
    MassAndCe,
}
impl CausalLmSuffixCeGate {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "observe" => Ok(Self::Observe),
            "mass" => Ok(Self::Mass),
            "mass_and_ce" => Ok(Self::MassAndCe),
            _ => Err("unknown CE track gate (observe, mass, mass_and_ce)".into()),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixCeFloor {
    pub gate: CausalLmSuffixCeGate,
    pub attempt: u32,
    pub origin_id: String,
    pub reference_parent_id: String,
    pub reference_id: String,
    pub ce: f64,
    pub mass: CausalLmSuffixMassMetric,
}
impl CausalLmSuffixCeFloor {
    pub(super) fn join_mass(&self, local: CausalLmSuffixMassMetric) -> CausalLmSuffixMassMetric {
        if self.gate == CausalLmSuffixCeGate::Observe {
            return local;
        }
        CausalLmSuffixMassMetric {
            mean_set_nll: local.mean_set_nll.min(self.mass.mean_set_nll),
            mean_set_probability: local
                .mean_set_probability
                .max(self.mass.mean_set_probability),
        }
    }
    pub(super) fn permits_ce(&self, ce: f64) -> bool {
        self.gate != CausalLmSuffixCeGate::MassAndCe || ce <= self.ce
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixCeTrackStep {
    pub schema: &'static str,
    pub status: &'static str,
    pub attempt: u32,
    pub committed_steps: u32,
    pub before_checkpoint: String,
    pub checkpoint_id: String,
    pub student_id: String,
    pub reference_id: String,
    pub reference_proposal: CausalLmSuffixReadoutReport,
    pub student_proposal: Option<CausalLmSuffixReadoutReport>,
}
#[derive(Clone)]
pub struct NativeCausalLmSuffixCeTrack {
    pairs: Vec<Arc<NativeCausalLmSuffixKeySwapPair>>,
    order: Vec<usize>,
    radius: f64,
    strength: f64,
    limit: u32,
    gate: CausalLmSuffixCeGate,
    origin_id: String,
    student: Arc<NativeCausalLmBoundRoleArtifact>,
    reference: Arc<NativeCausalLmBoundRoleArtifact>,
    attempts: u32,
    committed: u32,
    refused: bool,
    checkpoint: String,
}
fn pin(value: &impl Serialize) -> CausalLmResult<String> {
    Ok(format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_vec(value)?)
    ))
}
impl NativeCausalLmBoundRoleArtifact {
    pub fn begin_suffix_ce_track(
        &self,
        pairs: Vec<Arc<NativeCausalLmSuffixKeySwapPair>>,
        max_distance: f64,
        strength: f64,
        gate: CausalLmSuffixCeGate,
        max_steps: u32,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<NativeCausalLmSuffixCeTrack> {
        if !(1..=NativeCausalLmSuffixCeTrack::MAX_STEPS).contains(&max_steps)
            || !(1..=NativeCausalLmSuffixKeySwapPair::MAX_PAIRS).contains(&pairs.len())
        {
            return Err("invalid CE track bank or step budget".into());
        }
        validate_role_step_radius(max_distance)?;
        let refs = pairs.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let (cases, spec) = self.key_swap_bank(&refs, strength, right_order)?;
        let slot = self
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        for c in &cases {
            let v = c.point(1)?.0;
            self.validate_origin(v)?;
            slot.check_address_wire(v)?;
        }
        let ids = cases.iter().map(|c| c.preparation_id()).collect::<Vec<_>>();
        let checkpoint = pin(&(
            "spiraltorch.suffix_ce_track.origin.v1",
            self.artifact_id(),
            &ids,
            &spec.order,
            max_distance.to_bits(),
            strength.to_bits(),
            gate,
            max_steps,
        ))?;
        let root = Arc::new(self.clone());
        Ok(NativeCausalLmSuffixCeTrack {
            pairs,
            order: spec.order,
            radius: max_distance,
            strength,
            limit: max_steps,
            gate,
            origin_id: self.id.clone(),
            student: Arc::clone(&root),
            reference: root,
            attempts: 0,
            committed: 0,
            refused: false,
            checkpoint,
        })
    }
}
impl NativeCausalLmSuffixCeTrack {
    pub const MAX_STEPS: u32 = 64;
    pub fn student(&self) -> &NativeCausalLmBoundRoleArtifact {
        &self.student
    }
    pub fn reference(&self) -> &NativeCausalLmBoundRoleArtifact {
        &self.reference
    }
    pub fn checkpoint_id(&self) -> &str {
        &self.checkpoint
    }
    pub fn attempts(&self) -> u32 {
        self.attempts
    }
    pub fn committed_steps(&self) -> u32 {
        self.committed
    }
    pub fn finished(&self) -> bool {
        self.refused || self.attempts >= self.limit
    }

    /// A refusal is a measured terminal state, not a committed teacher-only step.
    /// A computation error leaves even the attempt/checkpoint unchanged.
    pub fn advance(&mut self) -> CausalLmResult<CausalLmSuffixCeTrackStep> {
        if self.finished() {
            return Err("CE track is terminal".into());
        }
        let attempt = self.attempts + 1;
        let refs = self.pairs.iter().map(Arc::as_ref).collect::<Vec<_>>();
        let (cases, spec) = self
            .student
            .key_swap_bank(&refs, self.strength, Some(&self.order))?;
        let tutor = self
            .reference
            .propose_suffix_readout_step(&cases, self.radius)?;
        let mut student_proposal = None;
        let mut accepted = None;
        if let Some(next) = tutor.artifact {
            let mut mass = mass_guard::MassRows::new(&spec);
            let mut ce = Sum::default();
            for c in &cases {
                let z = c.decision_logit_tensor(&next, 1, None)?;
                let target = c.point(1)?.2.token_id;
                mass.observe(&z, target, None)?;
                ce.add(raw_score(z.data(), target).nll);
            }
            let (m, _) = mass.finish(0)?;
            let ce = ce.mean(cases.len() as u64);
            if Some(ce) != tutor.report.trial_nll || tutor.report.deployed_id != next.id {
                return Err("independent CE endpoint did not replay".into());
            }
            let floor = CausalLmSuffixCeFloor {
                gate: self.gate,
                attempt,
                origin_id: self.origin_id.clone(),
                reference_parent_id: self.reference.id.clone(),
                reference_id: next.id.clone(),
                ce,
                mass: m,
            };
            let u = self.student.suffix_step_inner(
                &cases,
                self.radius,
                SuffixObjective::KeySwaps(
                    spec,
                    Some(CausalLmSuffixMassSearch::Bracket),
                    Some(floor),
                ),
            )?;
            if let Some(student) = u.artifact {
                accepted = Some((Arc::new(student), Arc::new(next)));
            }
            student_proposal = Some(u.report);
        }
        let status = if accepted.is_some() {
            "accepted"
        } else if student_proposal.is_some() {
            "student_refused"
        } else {
            "reference_refused"
        };
        let (student, reference) = accepted
            .as_ref()
            .map_or((&self.student, &self.reference), |(s, r)| (s, r));
        let student_id = student.id.clone();
        let reference_id = reference.id.clone();
        let before_checkpoint = self.checkpoint.clone();
        let checkpoint_id = pin(&(
            "spiraltorch.suffix_ce_track.transition.v1",
            &before_checkpoint,
            attempt,
            status,
            &student_id,
            &reference_id,
            &tutor.report.trial_id,
        ))?;
        if let Some((s, r)) = accepted {
            self.student = s;
            self.reference = r;
            self.committed += 1;
        } else {
            self.refused = true;
        }
        self.checkpoint = checkpoint_id.clone();
        self.attempts = attempt;
        Ok(CausalLmSuffixCeTrackStep {
            schema: "spiraltorch.suffix_ce_track_step.v1",
            status,
            attempt,
            committed_steps: self.committed,
            before_checkpoint,
            checkpoint_id,
            student_id,
            reference_id,
            reference_proposal: tutor.report,
            student_proposal,
        })
    }

    /// Recover from the original artifact and bank by deterministic replay, not by
    /// trusting two arbitrary artifacts as an alleged CE lineage. Failure is atomic.
    pub fn replay_to_checkpoint(&mut self, attempts: u32, expected: &str) -> CausalLmResult<()> {
        if self.attempts != 0 || attempts > self.limit || !valid_id(expected) {
            return Err("invalid CE track replay origin, count or checkpoint".into());
        }
        let mut work = self.clone();
        for _ in 0..attempts {
            work.advance()?;
        }
        if work.checkpoint != expected {
            return Err("CE track replay checkpoint mismatch".into());
        }
        *self = work;
        Ok(())
    }
}
