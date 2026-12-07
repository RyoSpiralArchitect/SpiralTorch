//! Little-endian vocabulary rows for the same core decisions exposed to WASM.
use super::{error, reject_bool, tokens};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods};
use st_core::inference::token_decoding::{
    greedy_token_id_f32, prepare_token_candidates_f32, sample_token_id_f32, DecodingResult,
    TokenDecodingConfig, TokenSelection,
};

fn from_row<T: Send>(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    history: &Bound<'_, PyAny>,
    json: &str,
    expected: TokenSelection,
    run: impl FnOnce(&[f32], &[usize], &TokenDecodingConfig) -> DecodingResult<T> + Send,
) -> PyResult<T> {
    if json.len() > 65_536 {
        return Err(error("token decoding config exceeds byte budget"));
    }
    let config: TokenDecodingConfig = serde_json::from_str(json).map_err(error)?;
    if config.selection != expected {
        return Err(error(match expected {
            TokenSelection::Greedy => "expected greedy selection",
            TokenSelection::Sample => "expected sample selection",
        }));
    }
    let (words, tail) = logits.as_bytes().as_chunks::<4>();
    if !tail.is_empty() {
        return Err(error("expected one row of little-endian f32 logits"));
    }
    let n = history.len()?;
    config.validate(words.len(), n).map_err(error)?;
    let history = tokens(history, n)?;
    py.detach(move || {
        let mut row = Vec::new();
        row.try_reserve_exact(words.len()).map_err(|_| {
            pyo3::exceptions::PyMemoryError::new_err("cannot allocate token decoding row")
        })?;
        row.extend(words.iter().copied().map(f32::from_le_bytes));
        run(&row, &history, &config).map_err(error)
    })
}

/// Select one greedy token; no model, NumPy, or diagnostic row is required.
#[pyfunction(signature=(logits,history,config_json="{}"))]
fn greedy_token_id_f32le(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    history: &Bound<'_, PyAny>,
    config_json: &str,
) -> PyResult<usize> {
    from_row(
        py,
        logits,
        history,
        config_json,
        TokenSelection::Greedy,
        greedy_token_id_f32,
    )
}

/// Select and report the greedy token, with the full filtered probability and entropy.
#[pyfunction(signature=(logits,history,config_json="{}"))]
fn greedy_token_decision_f32le(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    history: &Bound<'_, PyAny>,
    config_json: &str,
) -> PyResult<Py<PyAny>> {
    let decision = from_row(
        py,
        logits,
        history,
        config_json,
        TokenSelection::Greedy,
        |z, h, c| Ok(prepare_token_candidates_f32(z, h, c)?.greedy()),
    )?;
    crate::json::json_to_py(py, &serde_json::to_value(decision).map_err(error)?)
}

/// Sample with the supplied uniform; neither this function nor the report draws from a global RNG.
#[pyfunction(signature=(logits,history,uniform,config_json="{\"selection\":\"sample\"}"))]
fn sample_token_id_f32le(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    history: &Bound<'_, PyAny>,
    uniform: &Bound<'_, PyAny>,
    config_json: &str,
) -> PyResult<usize> {
    reject_bool(uniform)?;
    let u = uniform.extract::<f64>()?;
    from_row(
        py,
        logits,
        history,
        config_json,
        TokenSelection::Sample,
        |z, h, c| sample_token_id_f32(z, h, c, u),
    )
}

/// Report the same sampled token and its final filtered probability.
#[pyfunction(signature=(logits,history,uniform,config_json="{\"selection\":\"sample\"}"))]
fn sample_token_decision_f32le(
    py: Python<'_>,
    logits: &Bound<'_, PyBytes>,
    history: &Bound<'_, PyAny>,
    uniform: &Bound<'_, PyAny>,
    config_json: &str,
) -> PyResult<Py<PyAny>> {
    reject_bool(uniform)?;
    let u = uniform.extract::<f64>()?;
    let d = from_row(
        py,
        logits,
        history,
        config_json,
        TokenSelection::Sample,
        |z, h, c| prepare_token_candidates_f32(z, h, c)?.sample(u),
    )?;
    crate::json::json_to_py(py, &serde_json::to_value(d).map_err(error)?)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(greedy_token_id_f32le, module)?)?;
    module.add_function(wrap_pyfunction!(greedy_token_decision_f32le, module)?)?;
    module.add_function(wrap_pyfunction!(sample_token_id_f32le, module)?)?;
    module.add_function(wrap_pyfunction!(sample_token_decision_f32le, module)?)?;
    Ok(())
}
