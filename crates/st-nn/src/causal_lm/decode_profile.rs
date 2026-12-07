use super::CausalLmResult;
use serde::Serialize;

/// Host milliseconds spent inside the three numerical stages of an IDs-only
/// advance. Cursor setup, publication, bindings and checkpointing are excluded.
#[derive(Clone, Debug, Serialize)]
pub struct CausalLmBoundRoleDecodeProfile {
    pub schema: &'static str,
    pub token_ids: Vec<usize>,
    pub kv_suffix_ms: f64,
    pub role_and_vocab_ms: f64,
    pub selection_ms: f64,
}

#[derive(Clone, Copy)]
pub(super) enum Mark {
    Begin,
    SuffixReady,
    ScoresReady,
    IdReady,
}

pub(super) fn unobserved(_: Mark) -> CausalLmResult<()> {
    Ok(())
}

pub(super) struct Timer {
    last: Option<f64>,
    stages: [f64; 3],
}

impl Timer {
    pub(super) fn new() -> Self {
        Self {
            last: None,
            stages: [0.; 3],
        }
    }

    pub(super) fn mark(&mut self, phase: Mark, now: f64) -> CausalLmResult<()> {
        let last = self.last.unwrap_or(now);
        if !now.is_finite() || now < 0. || now < last {
            return Err("decode clock must be nonnegative, finite and monotone".into());
        }
        self.last = Some(now);
        let stage = match phase {
            Mark::Begin => return Ok(()),
            Mark::SuffixReady => 0,
            Mark::ScoresReady => 1,
            Mark::IdReady => 2,
        };
        self.stages[stage] += now - last;
        if !self.stages[stage].is_finite() {
            return Err("decode phase time overflow".into());
        }
        Ok(())
    }

    pub(super) fn finish(self, token_ids: Vec<usize>) -> CausalLmBoundRoleDecodeProfile {
        let [kv_suffix_ms, role_and_vocab_ms, selection_ms] = self.stages;
        CausalLmBoundRoleDecodeProfile {
            schema: "spiraltorch.bound_role_decode_phases.v1",
            token_ids,
            kv_suffix_ms,
            role_and_vocab_ms,
            selection_ms,
        }
    }
}
