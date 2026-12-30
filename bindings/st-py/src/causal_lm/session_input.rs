//! Bound immutable Python input before abi3 materializes a full UTF-8 buffer.
use super::error;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use st_nn::causal_lm::NativeCausalLmTrainingSession;

pub(super) fn text_bytes<'py>(
    s: &Bound<'py, PyString>,
    limit: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    crate::bounded_text::text_bytes(s, limit, "session text")
}

pub(super) fn payload<'py>(v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    payload_with_limit(v, NativeCausalLmTrainingSession::MAX_PAYLOAD_BYTES)
}

pub(super) fn payload_with_limit<'py>(
    v: &Bound<'py, PyAny>,
    limit: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if let Ok(b) = v.cast::<PyBytes>() {
        if b.as_bytes().len() > limit {
            return Err(error("session checkpoint exceeds byte budget"));
        }
        return Ok(b.clone());
    }
    text_bytes(v.cast::<PyString>()?, limit)
}

pub(super) fn pin(v: &Bound<'_, PyAny>) -> PyResult<String> {
    let bytes = text_bytes(v.cast::<PyString>()?, "sha256:".len() + 64)?;
    Ok(std::str::from_utf8(bytes.as_bytes())
        .map_err(error)?
        .to_owned())
}
