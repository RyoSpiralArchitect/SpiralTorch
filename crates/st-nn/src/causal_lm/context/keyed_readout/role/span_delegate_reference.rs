//! A delegate target is generated from the prompt, never from an external answer.
use super::*;

#[derive(Clone, Debug, Serialize)]
pub struct BypassDecision {
    pub token_id: usize,
    pub runner_up: usize,
    pub margin: f64,
}

#[derive(Debug, Serialize)]
pub struct BypassReferenceReport {
    pub schema: &'static str,
    pub reference_id: String,
    pub family_id: String,
    pub bypass_id: String,
    pub preparation_id: String,
    pub horizon: usize,
    pub finish: &'static str,
    pub decisions: Vec<BypassDecision>,
}

pub struct NativeCausalLmSpanBypassReference {
    pub(super) case: NativeCausalLmPreparedBoundRoleContinuation,
    pub(super) receipt: BypassReferenceReport,
}
impl NativeCausalLmSpanBypassReference {
    pub fn report(&self) -> &BypassReferenceReport {
        &self.receipt
    }
}

pub(super) fn family(
    a: &NativeCausalLmBoundRoleArtifact,
    slot: StoredSuffixReadout,
) -> CausalLmResult<String> {
    Parameters::Trust.point(slot)?;
    Ok(Parameters::Trust.trial(a, slot, &[0., 0.])?.id)
}

pub(super) fn strongest_other(z: &[f32], target: usize) -> CausalLmResult<usize> {
    if z.len() < 2 || target >= z.len() {
        return Err("delegate reference needs a target and a rival".into());
    }
    let mut rival = if target == 0 { 1 } else { 0 };
    for (i, &v) in z.iter().enumerate() {
        if !v.is_finite() {
            return Err("nonfinite delegate logits".into());
        }
        if i != target && v > z[rival] {
            rival = i;
        }
    }
    Ok(rival)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Greedily roll out the same readout with only the successor intervention removed.
    /// Freeze its choices and margins along its own history, including an emitted stop.
    pub fn prepare_span_bypass_reference(
        &self,
        prompt: &NativeCausalLmBoundRoleReadout,
        horizon: usize,
    ) -> CausalLmResult<NativeCausalLmSpanBypassReference> {
        let slot = self.payload.suffix_readout.ok_or("missing span readout")?;
        let p = slot
            .value_spans
            .filter(|v| v.follow)
            .ok_or("missing following span policy")?;
        if !(1..=p.max_tokens + 1).contains(&horizon) {
            return Err("delegate reference horizon exceeds span policy".into());
        }
        self.admit_suffix_work(horizon)?;
        super::super::super::super::continuation::admit_continuation_snapshots(prompt, horizon)?;
        tagged(self, slot, prompt)?;
        let family_id = family(self, slot)?;
        let teacher = self
            .without_span_successor_trust()?
            .without_span_successor()?;
        let mut cursor = teacher.greedy_generator(prompt, horizon, &[p.delimiter])?;
        let mut decisions = Vec::with_capacity(horizon);
        while let Some((step, z)) = cursor.step_with_logits()? {
            let i = step.token_id;
            let rival = strongest_other(z.data(), i)?;
            let margin = f64::from(z.data()[i]) - f64::from(z.data()[rival]);
            decisions.push(BypassDecision {
                token_id: i,
                runner_up: rival,
                margin,
            });
        }
        let finish = cursor
            .finish_reason()
            .ok_or("incomplete delegate reference")?;
        let case = prompt.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: decisions
                .iter()
                .map(|v| CausalLmBoundRoleContinuationTarget {
                    token_id: v.token_id,
                    foil_id: None,
                })
                .collect(),
        })?;
        let mut hash = Sha256::new();
        hash.update(b"spiraltorch.span_bypass_reference.v1\0");
        hash.update(family_id.as_bytes());
        hash.update(teacher.id.as_bytes());
        hash.update(case.preparation_id().as_bytes());
        hash.update((horizon as u64).to_le_bytes());
        hash.update(finish.as_bytes());
        for v in &decisions {
            hash.update((v.runner_up as u64).to_le_bytes());
            hash.update(v.margin.to_bits().to_le_bytes());
        }
        let receipt = BypassReferenceReport {
            schema: "spiraltorch.span_bypass_reference.v1",
            reference_id: format!("sha256:{:x}", hash.finalize()),
            family_id,
            bypass_id: teacher.id,
            preparation_id: case.preparation_id().to_owned(),
            horizon,
            finish,
            decisions,
        };
        Ok(NativeCausalLmSpanBypassReference { case, receipt })
    }
}
