//! Per-wire CE pullbacks. Observation and fitting share the same single-view VJP.
use super::*;

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixViewCredit {
    pub active: bool,
    /// Full-vocabulary cross entropy for the sealed next token.
    pub nll: f64,
    /// Ascent gradient of log p(target), not the gradient of positive NLL.
    pub logp_gradient: [f64; 4],
    /// Absent without a modulation slot; a gated-off slot has zero credit.
    pub modulation_logp_gradient: Option<[f64; 4]>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPositionCredit {
    pub schema: &'static str,
    pub parent_id: String,
    pub prompt_id: String,
    pub target_id: usize,
    pub modulation_signal: Option<CausalLmSuffixSignal>,
    pub preparation_ids: [String; 2],
    /// Physical wire and target are fixed. Order follows the left/right inputs.
    pub views: [CausalLmSuffixViewCredit; 2],
}

pub(super) fn pullback_at(
    artifact: &NativeCausalLmBoundRoleArtifact,
    c: &NativeCausalLmPreparedBoundRoleContinuation,
    slot: StoredSuffixReadout,
    decision: usize,
    competition: Option<&mut CompetitionTotals>,
    pairs: Option<&mut pair_rows::PairRows<'_>>,
    mass: Option<&mut mass_guard::MassRows<'_>>,
) -> CausalLmResult<CausalLmSuffixViewCredit> {
    let (_, v, t) = c.point(decision)?;
    let z = c.decision_logit_tensor(artifact, decision, None)?;
    let raw = raw_score(z.data(), t.token_id);
    let axes = slot.axes_at(v, decision - 1)?;
    if let Some(lane) = pairs {
        lane.observe(
            v,
            slot,
            axes.as_ref().ok_or("inactive key swap credit")?,
            z.data(),
        )?;
    }
    if let Some(lane) = mass {
        lane.observe(
            &z,
            t.token_id,
            Some((v, slot, axes.as_ref().ok_or("inactive mass guard credit")?)),
        )?;
    }
    let mut seed = axes
        .as_ref()
        .map(|_| raw.logp_seed(z.data(), t.token_id))
        .transpose()?;
    if let Some(lane) = competition {
        lane.observe(z.data(), t.token_id, raw.nll, seed.as_mut())?;
    }
    let mut shared = [0.; 4];
    let mut modulation = slot.modulation.map(|_| [0.; 4]);
    let active = axes.is_some();
    if let Some((axes, seed)) = axes.zip(seed) {
        let h = v.layout().0.head_pullback(&seed)?;
        let scalar = slot.modulation.map(|m| m.signal.value(v)).transpose()?;
        for (i, axis) in axes.iter().enumerate() {
            shared[i] = dot(axis, h.data().iter().copied().map(f64::from));
            if let Some((m, s)) = modulation.as_mut().zip(scalar) {
                m[i] = s * shared[i];
            }
        }
    }
    if !raw.nll.is_finite()
        || shared
            .iter()
            .chain(modulation.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return Err("nonfinite suffix view credit".into());
    }
    Ok(CausalLmSuffixViewCredit {
        active,
        nll: raw.nll,
        logp_gradient: shared,
        modulation_logp_gradient: modulation,
    })
}

impl NativeCausalLmSuffixPositionPair {
    /// Observe both full-CE gradients at the supplied weights without proposing
    /// a step, retaining a new KV branch, or changing the artifact.
    pub fn observe_credit(
        &self,
        artifact: &NativeCausalLmBoundRoleArtifact,
    ) -> CausalLmResult<CausalLmSuffixPositionCredit> {
        artifact.admit_suffix_work(self.cases.len())?;
        let slot = artifact
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        for c in &self.cases {
            artifact.validate_origin(c.point(1)?.0)?;
        }
        let [a, b] = &self.cases;
        Ok(CausalLmSuffixPositionCredit {
            schema: "spiraltorch.suffix_position_credit.v1",
            parent_id: artifact.artifact_id().to_owned(),
            prompt_id: self.prompt_id().to_owned(),
            target_id: a.point(1)?.2.token_id,
            modulation_signal: slot.modulation.map(|m| m.signal),
            preparation_ids: [a.preparation_id().to_owned(), b.preparation_id().to_owned()],
            views: [
                pullback_at(artifact, a, slot, 1, None, None, None)?,
                pullback_at(artifact, b, slot, 1, None, None, None)?,
            ],
        })
    }
}
