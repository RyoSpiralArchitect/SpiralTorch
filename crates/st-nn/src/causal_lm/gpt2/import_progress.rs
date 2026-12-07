use serde::Serialize;

/// Stages of a bounded tied GPT-2 import. The ready event follows assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmGpt2ImportPhase {
    Header,
    Tensors,
    Assembly,
    Ready,
}

impl CausalLmGpt2ImportPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Header => "header",
            Self::Tensors => "tensors",
            Self::Assembly => "assembly",
            Self::Ready => "ready",
        }
    }
}

/// Byte and tensor accounting, independent of any client's event loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CausalLmGpt2ImportProgress {
    pub phase: CausalLmGpt2ImportPhase,
    /// Exact bytes read and hashed; a consumed tensor may still be decoding.
    pub bytes_read: usize,
    pub total_bytes: usize,
    /// Tensors already validated and prepared, including validated causal masks.
    pub tensors_prepared: usize,
    /// Unknown until the complete header and shape admission pass.
    pub total_tensors: Option<usize>,
}
