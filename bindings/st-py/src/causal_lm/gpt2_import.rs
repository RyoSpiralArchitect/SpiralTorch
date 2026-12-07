//! Python transport for pinned native range import. No file bytes cross the GIL.
use super::{checkpoint_error, error, limit, session_input, PyNativeCausalLm};
use pyo3::exceptions::{PyInterruptedError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};
use st_nn::causal_lm::{
    CausalLmGpt2ImportProgress, CausalLmLimits, CausalLmResult, NativeCausalLm,
};
use st_nn::weights::{WeightLoadError, WeightLoadLimits};
use std::path::PathBuf;

#[pyclass(name = "CausalLmGpt2ImportProgress", module = "spiraltorch", frozen)]
pub(super) struct PyGpt2ImportProgress(CausalLmGpt2ImportProgress);

#[pymethods]
impl PyGpt2ImportProgress {
    #[getter]
    fn phase(&self) -> &'static str {
        self.0.phase.as_str()
    }

    #[getter]
    fn bytes_read(&self) -> usize {
        self.0.bytes_read
    }

    #[getter]
    fn total_bytes(&self) -> usize {
        self.0.total_bytes
    }

    #[getter]
    fn tensors_prepared(&self) -> usize {
        self.0.tensors_prepared
    }

    #[getter]
    fn total_tensors(&self) -> Option<usize> {
        self.0.total_tensors
    }
}

pub(super) fn model_limits(
    max_parameter_elements: Option<&Bound<'_, PyAny>>,
    max_activation_elements: Option<&Bound<'_, PyAny>>,
    max_attention_pairs: Option<&Bound<'_, PyAny>>,
    max_logit_elements: Option<&Bound<'_, PyAny>>,
    max_training_checkpoint_elements: Option<&Bound<'_, PyAny>>,
) -> PyResult<CausalLmLimits> {
    let defaults = CausalLmLimits::default();
    Ok(CausalLmLimits {
        max_parameter_elements: limit(max_parameter_elements, defaults.max_parameter_elements)?,
        max_activation_elements: limit(max_activation_elements, defaults.max_activation_elements)?,
        max_attention_pairs: limit(max_attention_pairs, defaults.max_attention_pairs)?,
        max_logit_elements: limit(max_logit_elements, defaults.max_logit_elements)?,
        max_training_checkpoint_elements: limit(
            max_training_checkpoint_elements,
            defaults.max_training_checkpoint_elements,
        )?,
    })
}

fn notify(callback: Option<&Py<PyAny>>, report: CausalLmGpt2ImportProgress) -> CausalLmResult<()> {
    Python::attach(|py| {
        py.check_signals()?;
        let Some(callback) = callback else {
            return Ok(());
        };
        let value = callback
            .bind(py)
            .call1((Py::new(py, PyGpt2ImportProgress(report))?,))?;
        if value.is_none() {
            return Ok(());
        }
        let continued = value
            .cast::<PyBool>()
            .map_err(|_| PyTypeError::new_err("GPT-2 progress callback must return bool or None"))?
            .extract::<bool>()?;
        if continued {
            Ok(())
        } else {
            Err(PyInterruptedError::new_err("GPT-2 file import cancelled"))
        }
    })
    .map_err(Into::into)
}

fn import_error(e: Box<dyn std::error::Error + Send + Sync>) -> PyErr {
    let e = match e.downcast::<PyErr>() {
        Ok(original) => return *original,
        Err(other) => other,
    };
    match e.downcast::<WeightLoadError>() {
        Ok(domain) => match *domain {
            WeightLoadError::Io(io) => checkpoint_error(Box::new(io)),
            e => error(e),
        },
        Err(other) => checkpoint_error(other),
    }
}

pub(super) fn load(
    py: Python<'_>,
    config_json: &Bound<'_, PyString>,
    weights: PathBuf,
    expected_archive_id: &Bound<'_, PyAny>,
    progress: Option<&Bound<'_, PyAny>>,
    max_file_bytes: Option<&Bound<'_, PyAny>>,
    limits: CausalLmLimits,
) -> PyResult<PyNativeCausalLm> {
    let pin = session_input::pin(expected_archive_id)?;
    let config = session_input::text_bytes(config_json, 131_072)?;
    let archive_defaults = WeightLoadLimits::default();
    let archive_limits = WeightLoadLimits {
        max_file_bytes: limit(max_file_bytes, archive_defaults.max_file_bytes)?,
        ..archive_defaults
    };
    let callback = progress
        .map(|f| {
            if f.is_callable() {
                Ok(f.clone().unbind())
            } else {
                Err(PyTypeError::new_err(
                    "GPT-2 progress must be callable or None",
                ))
            }
        })
        .transpose()?;
    let raw = config.as_bytes();
    py.detach(move || {
        NativeCausalLm::from_gpt2_file_observed(
            raw,
            weights,
            &pin,
            limits,
            archive_limits,
            |report| notify(callback.as_ref(), report),
        )
    })
    .map(|inner| PyNativeCausalLm { inner })
    .map_err(import_error)
}
