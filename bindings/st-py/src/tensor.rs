use pyo3::exceptions::{
    PyAttributeError, PyBufferError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyAny, PyByteArray, PyBytes, PyDict, PyList, PyMemoryView, PyModule, PyString, PyTuple,
};
use pyo3::wrap_pyfunction;
use pyo3::IntoPyObjectExt;
use pyo3::{Bound, PyRef, PyRefMut};
#[cfg(feature = "hip")]
use st_backend_hip as hip_backend;
use st_core::backend::device_caps::BackendKind;
#[cfg(feature = "wgpu")]
use st_core::backend::runtime_probe::backend_runtime_ready;
use st_core::backend::runtime_probe::resolve_backend;
use st_tensor::dlpack::{
    call_managed_deleter, call_versioned_deleter, DlpackCopyPolicy, DlpackExportOptions,
    DlpackProtocol, ManagedTensor, DLPACK_CAPSULE_NAME, DLPACK_VERSIONED_CAPSULE_NAME,
    USED_DLPACK_CAPSULE_NAME, USED_DLPACK_VERSIONED_CAPSULE_NAME,
};
use st_tensor::{
    backend::cpu_dense, AttentionBackend, CrossEntropyConfig, HardmaxBackend, Layout,
    MatmulBackend, SoftmaxBackend, Tensor, TensorError,
};
use std::sync::Arc;
use tracing::warn;

pub(crate) fn crossed_token_ids(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<[usize; 2]> {
    if a.is_instance_of::<pyo3::types::PyBool>() || b.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(
            "crossed role token IDs must be integers, not bool",
        ));
    }
    Ok([a.extract()?, b.extract()?])
}

pub(crate) fn crossed_role_report(
    py: Python<'_>,
    tensor: &Tensor,
    ids: [usize; 2],
) -> PyResult<Py<PyAny>> {
    let r = py
        .detach(|| tensor.crossed_role_contrast(ids))
        .map_err(tensor_err_to_py)?;
    crate::json::json_to_py(
        py,
        &serde_json::to_value(r).map_err(|e| PyValueError::new_err(e.to_string()))?,
    )
}

pub(crate) fn parse_row_indices(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    value
        .try_iter()?
        .map(|item| {
            let item = item?;
            if item.is_instance_of::<pyo3::types::PyBool>() {
                return Err(PyTypeError::new_err(
                    "row indices must be integers, not bool",
                ));
            }
            item.extract::<usize>()
        })
        .collect()
}

fn parse_row_index_backend(value: &str) -> PyResult<st_tensor::TensorUtilBackend> {
    match value {
        "cpu" => Ok(st_tensor::TensorUtilBackend::Cpu),
        "auto" => Ok(st_tensor::TensorUtilBackend::Auto),
        "wgpu" => Ok(st_tensor::TensorUtilBackend::GpuWgpu),
        _ => Err(PyValueError::new_err(
            "row indexing backend must be cpu, auto, or wgpu",
        )),
    }
}

pub(crate) fn f32le_bytes<'py>(py: Python<'py>, values: &[f32]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, std::mem::size_of_val(values), |out| {
        for (word, value) in out.chunks_exact_mut(4).zip(values) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    })
}

pub(crate) fn parse_cross_entropy_config(
    reduction: &str,
    ignore_index: i64,
    label_smoothing: f64,
) -> PyResult<CrossEntropyConfig> {
    let config = CrossEntropyConfig {
        reduction: reduction.parse().map_err(tensor_err_to_py)?,
        ignore_index,
        label_smoothing,
    };
    config.validate().map_err(tensor_err_to_py)?;
    Ok(config)
}

fn resolve_mps_matmul_backend() -> MatmulBackend {
    match resolve_backend(BackendKind::Mps).effective_backend {
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                MatmulBackend::GpuWgpu
            }
            #[cfg(not(feature = "wgpu"))]
            {
                MatmulBackend::CpuFaer
            }
        }
        _ => MatmulBackend::CpuFaer,
    }
}

fn resolve_mps_softmax_backend() -> SoftmaxBackend {
    match resolve_backend(BackendKind::Mps).effective_backend {
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                SoftmaxBackend::GpuWgpu
            }
            #[cfg(not(feature = "wgpu"))]
            {
                SoftmaxBackend::Cpu
            }
        }
        _ => SoftmaxBackend::Cpu,
    }
}

fn resolve_mps_hardmax_backend() -> HardmaxBackend {
    match resolve_backend(BackendKind::Mps).effective_backend {
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                HardmaxBackend::GpuWgpu
            }
            #[cfg(not(feature = "wgpu"))]
            {
                HardmaxBackend::Cpu
            }
        }
        _ => HardmaxBackend::Cpu,
    }
}

fn resolve_mps_attention_backend() -> AttentionBackend {
    match resolve_backend(BackendKind::Mps).effective_backend {
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                AttentionBackend::GpuWgpu
            }
            #[cfg(not(feature = "wgpu"))]
            {
                AttentionBackend::Cpu
            }
        }
        _ => AttentionBackend::Cpu,
    }
}

fn parse_backend(label: Option<&str>) -> MatmulBackend {
    match label.unwrap_or("auto") {
        "auto" => MatmulBackend::Auto,
        "faer" => MatmulBackend::CpuFaer,
        "cpu" => MatmulBackend::CpuFaer,
        "simd" => MatmulBackend::CpuSimd,
        "cpu-simd" => MatmulBackend::CpuSimd,
        "naive" => MatmulBackend::CpuNaive,
        "mps" => resolve_mps_matmul_backend(),
        #[cfg(feature = "wgpu")]
        "wgpu" => MatmulBackend::GpuWgpu,
        #[cfg(feature = "hip")]
        "hip" => MatmulBackend::GpuHip,
        other => {
            warn!(
                backend = other,
                "unknown backend label, falling back to auto"
            );
            MatmulBackend::Auto
        }
    }
}

fn parse_softmax_backend(label: Option<&str>) -> SoftmaxBackend {
    match label.unwrap_or("auto") {
        "auto" => SoftmaxBackend::Auto,
        "cpu" => SoftmaxBackend::Cpu,
        "mps" => resolve_mps_softmax_backend(),
        #[cfg(feature = "wgpu")]
        "wgpu" => SoftmaxBackend::GpuWgpu,
        other => {
            warn!(
                backend = other,
                "unknown softmax backend label, falling back to auto"
            );
            SoftmaxBackend::Auto
        }
    }
}

fn parse_hardmax_backend(label: Option<&str>) -> HardmaxBackend {
    match label.unwrap_or("auto") {
        "auto" => HardmaxBackend::Auto,
        "cpu" => HardmaxBackend::Cpu,
        "mps" => resolve_mps_hardmax_backend(),
        #[cfg(feature = "wgpu")]
        "wgpu" => HardmaxBackend::GpuWgpu,
        other => {
            warn!(
                backend = other,
                "unknown hardmax backend label, falling back to auto"
            );
            HardmaxBackend::Auto
        }
    }
}

fn parse_attention_backend(label: Option<&str>) -> AttentionBackend {
    match label.unwrap_or("auto") {
        "auto" => AttentionBackend::Auto,
        "cpu" => AttentionBackend::Cpu,
        "mps" => resolve_mps_attention_backend(),
        #[cfg(feature = "wgpu")]
        "wgpu" => AttentionBackend::GpuWgpu,
        other => {
            warn!(
                backend = other,
                "unknown attention backend label, falling back to auto",
            );
            AttentionBackend::Auto
        }
    }
}

#[derive(Default)]
struct TensorCtorDims {
    rows: Option<usize>,
    cols: Option<usize>,
}

enum TensorDataArg {
    Unspecified,
    ExplicitNone,
    Provided(Py<PyAny>),
}

impl TensorDataArg {
    fn is_set(&self) -> bool {
        !matches!(self, Self::Unspecified)
    }

    fn from_object(obj: &Bound<PyAny>) -> Self {
        if obj.is_none() {
            Self::ExplicitNone
        } else {
            Self::Provided(obj.clone().unbind())
        }
    }

    fn into_option(self) -> Option<Py<PyAny>> {
        match self {
            Self::Unspecified | Self::ExplicitNone => None,
            Self::Provided(obj) => Some(obj),
        }
    }
}

enum CollectContext {
    Data,
    Row,
}

impl CollectContext {
    fn type_error_message(&self) -> &'static str {
        match self {
            Self::Data => "Tensor data must be an iterable of floats or nested iterables",
            Self::Row => "Tensor rows must be sequences of numbers",
        }
    }
}

enum F32Input {
    Tensor(Tensor),
    Owned(Vec<f32>),
}

fn with_tensor_out(
    py: Python<'_>,
    cell: &Bound<'_, PyAny>,
    operation: impl FnOnce(&mut Tensor) -> PyResult<()> + Send,
) -> PyResult<PyTensor> {
    let mut destination = cell.extract::<PyRefMut<PyTensor>>()?;
    // Keep the Python borrow guard alive while only the Rust tensor crosses
    // detach. Concurrent/reentrant Python access must not alias this write.
    let tensor = &mut destination.inner;
    py.detach(move || operation(tensor))?;
    Ok(PyTensor::from_tensor(destination.inner.clone()))
}

#[pyclass(module = "spiraltorch", name = "CpuSimdPackedRhs", from_py_object)]
#[derive(Clone)]
pub struct PyCpuSimdPackedRhs {
    inner: usize,
    cols: usize,
    data: Arc<[f32]>,
}

impl PyCpuSimdPackedRhs {
    fn new(inner: usize, cols: usize, data: Vec<f32>) -> Self {
        Self {
            inner,
            cols,
            data: Arc::from(data.into_boxed_slice()),
        }
    }
}

#[pymethods]
impl PyCpuSimdPackedRhs {
    #[getter]
    fn inner(&self) -> usize {
        self.inner
    }

    #[getter]
    fn cols(&self) -> usize {
        self.cols
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.data.len())
    }

    fn tolist(&self) -> Vec<f32> {
        self.data.to_vec()
    }
}

fn borrow_f32_argument(any: &Bound<PyAny>) -> PyResult<Vec<f32>> {
    match F32Input::from_py(any)? {
        F32Input::Tensor(tensor) => Ok(tensor.data().to_vec()),
        F32Input::Owned(vec) => Ok(vec),
    }
}

#[pyclass(module = "spiraltorch", name = "Tensor", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: Tensor,
}

impl PyTensor {
    pub(crate) fn from_tensor(tensor: Tensor) -> Self {
        Self { inner: tensor }
    }

    #[cfg(test)]
    pub(crate) fn inner(&self) -> &Tensor {
        &self.inner
    }
}

fn ensure_dim_matches(slot: &mut Option<usize>, value: usize, label: &str) -> PyResult<()> {
    if let Some(existing) = slot {
        if *existing != value {
            return Err(PyValueError::new_err(format!(
                "Tensor {label} argument conflicts with shape: {existing} != {value}"
            )));
        }
    } else {
        *slot = Some(value);
    }
    Ok(())
}

fn object_repr(any: &Bound<PyAny>) -> String {
    any.repr()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "<object>".to_owned())
}

fn is_string_like(any: &Bound<PyAny>) -> bool {
    any.cast::<PyString>().is_ok()
        || any.cast::<PyBytes>().is_ok()
        || any.cast::<PyByteArray>().is_ok()
        || any.cast::<PyMemoryView>().is_ok()
}

fn is_sequence_like(any: &Bound<PyAny>) -> bool {
    if is_string_like(any) {
        return false;
    }
    unsafe { ffi::PySequence_Check(any.as_ptr()) == 1 }
}

fn collect_iterable(any: &Bound<PyAny>, context: CollectContext) -> PyResult<Vec<Py<PyAny>>> {
    if is_string_like(any) {
        return Err(PyTypeError::new_err(context.type_error_message()));
    }
    let iter = any
        .try_iter()
        .map_err(|_| PyTypeError::new_err(context.type_error_message()))?;
    let mut out = Vec::new();
    for item in iter {
        out.push(item?.unbind());
    }
    Ok(out)
}

fn coerce_index(_: Python<'_>, any: &Bound<PyAny>, label: &str) -> PyResult<usize> {
    let repr = object_repr(any);
    let int_obj = match any.call_method0("__int__") {
        Ok(obj) => obj,
        Err(_) => any.call_method0("__index__").map_err(|_| {
            PyTypeError::new_err(format!("Tensor {label} must be an integer, got {repr}"))
        })?,
    };
    let value: i128 = int_obj.extract().map_err(|_| {
        PyTypeError::new_err(format!("Tensor {label} must be an integer, got {repr}"))
    })?;
    if value < 0 {
        return Err(PyValueError::new_err(format!(
            "Tensor {label} must be non-negative, got {value}"
        )));
    }
    usize::try_from(value).map_err(|_| PyOverflowError::new_err("tensor dimension overflowed"))
}

fn coerce_shape(py: Python<'_>, any: &Bound<PyAny>, label: &str) -> PyResult<(usize, usize)> {
    if !is_sequence_like(any) {
        return Err(PyTypeError::new_err(format!(
            "Tensor {label} must be a sequence of two integers"
        )));
    }
    let mut collected = Vec::with_capacity(2);
    for item in any.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("Tensor {label} must be a sequence of two integers"))
    })? {
        collected.push(item?.unbind());
    }
    if collected.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "Tensor {label} must contain exactly two dimensions, got {}",
            collected.len()
        )));
    }
    let rows = coerce_index(py, collected[0].bind(py), "shape[0]")?;
    let cols = coerce_index(py, collected[1].bind(py), "shape[1]")?;
    Ok((rows, cols))
}

fn maybe_shape(py: Python<'_>, any: &Bound<PyAny>) -> PyResult<Option<(usize, usize)>> {
    if !is_sequence_like(any) {
        return Ok(None);
    }
    let mut collected = Vec::with_capacity(2);
    let iter = match any.try_iter() {
        Ok(iter) => iter,
        Err(_) => return Ok(None),
    };
    for item in iter {
        let obj = match item {
            Ok(obj) => obj,
            Err(_) => return Ok(None),
        };
        collected.push(obj.unbind());
    }
    if collected.len() != 2 {
        return Ok(None);
    }
    let rows = match coerce_index(py, collected[0].bind(py), "shape[0]") {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };
    let cols = match coerce_index(py, collected[1].bind(py), "shape[1]") {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };
    Ok(Some((rows, cols)))
}

fn normalize_row(py: Python<'_>, row: &Bound<PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(py_tensor) = row.extract::<PyRef<PyTensor>>() {
        let (rows, cols) = py_tensor.inner.shape();
        if rows > 1 {
            return Err(PyTypeError::new_err(
                "Tensor rows must be sequences of numbers",
            ));
        }
        let data = py_tensor.inner.data();
        let slice = if rows == 0 { &[][..] } else { &data[..cols] };
        return Ok(slice.to_vec());
    }

    if !is_sequence_like(row) && row.hasattr("tolist")? {
        let converted = row.call_method0("tolist")?;
        return normalize_row(py, &converted);
    }

    let items = collect_iterable(row, CollectContext::Row)?;
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        let value = item
            .bind(py)
            .extract::<f32>()
            .map_err(|_| PyTypeError::new_err("Tensor rows must be sequences of numbers"))?;
        values.push(value);
    }
    Ok(values)
}

fn is_row_container(any: &Bound<PyAny>) -> PyResult<bool> {
    if any.extract::<PyRef<PyTensor>>().is_ok() {
        return Ok(true);
    }
    if !is_sequence_like(any) && any.hasattr("tolist")? {
        let converted = any.call_method0("tolist")?;
        return is_row_container(&converted);
    }
    if is_sequence_like(any) {
        return Ok(true);
    }
    if is_string_like(any) {
        return Ok(false);
    }
    Ok(any.try_iter().is_ok())
}

fn flatten_tensor_data(py: Python<'_>, data: &Bound<PyAny>) -> PyResult<(usize, usize, Vec<f32>)> {
    if let Ok(py_tensor) = data.extract::<PyRef<PyTensor>>() {
        let (rows, cols) = py_tensor.inner.shape();
        return Ok((rows, cols, py_tensor.inner.data().to_vec()));
    }

    if !is_sequence_like(data) && data.hasattr("tolist")? {
        let converted = data.call_method0("tolist")?;
        return flatten_tensor_data(py, &converted);
    }

    let items = collect_iterable(data, CollectContext::Data)?;
    if items.is_empty() {
        return Ok((0, 0, Vec::new()));
    }

    let treat_as_rows = is_row_container(items[0].bind(py))?;
    if treat_as_rows {
        let mut cols: Option<usize> = None;
        let mut flat = Vec::new();
        for item in &items {
            let normalized = normalize_row(py, item.bind(py))?;
            if let Some(expected) = cols {
                if expected != normalized.len() {
                    return Err(PyValueError::new_err(
                        "Tensor rows must all share the same length",
                    ));
                }
            } else {
                cols = Some(normalized.len());
            }
            flat.extend(normalized);
        }
        let cols = cols.unwrap_or(0);
        let rows = flat.len().checked_div(cols).unwrap_or(items.len());
        Ok((rows, cols, flat))
    } else {
        let mut flat = Vec::with_capacity(items.len());
        for item in &items {
            let value = item.bind(py).extract::<f32>().map_err(|_| {
                PyTypeError::new_err(
                    "Tensor data must be an iterable of floats or nested iterables",
                )
            })?;
            flat.push(value);
        }
        Ok((1, flat.len(), flat))
    }
}

fn infer_missing_dimension(total: usize, known: usize, label: &str) -> PyResult<usize> {
    if known == 0 {
        if total != 0 {
            return Err(PyValueError::new_err(format!(
                "Tensor data of length {total} cannot fill ({known}) {label}"
            )));
        }
        return Ok(0);
    }
    if !total.is_multiple_of(known) {
        return Err(PyValueError::new_err(format!(
            "Tensor data of length {total} cannot fill ({known}) {label}"
        )));
    }
    Ok(total / known)
}

impl F32Input {
    fn from_py(any: &Bound<PyAny>) -> PyResult<Self> {
        if let Ok(py_tensor) = any.extract::<PyRef<PyTensor>>() {
            let tensor = py_tensor.inner.clone();
            return Ok(Self::Tensor(tensor));
        }

        if let Ok(list) = any.cast::<PyList>() {
            let mut owned = Vec::with_capacity(list.len());
            for item in list {
                owned.push(item.extract::<f32>()?);
            }
            return Ok(Self::Owned(owned));
        }

        if let Ok(vector) = any.extract::<Vec<f32>>() {
            return Ok(Self::Owned(vector));
        }

        Err(PyTypeError::new_err(
            "expected a PyTensor or iterable of floats",
        ))
    }
}

#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<PyTuple>,
        kwargs: Option<&Bound<PyDict>>,
    ) -> PyResult<Self> {
        let mut dims = TensorCtorDims::default();
        let mut data_kw = TensorDataArg::Unspecified;
        let mut shape_kw: Option<Py<PyAny>> = None;
        let mut rows_kw: Option<Py<PyAny>> = None;
        let mut cols_kw: Option<Py<PyAny>> = None;
        let mut backend_kw: Option<Py<PyAny>> = None;
        let mut unexpected = Vec::new();

        if let Some(kwargs) = kwargs {
            for (key, value) in kwargs.iter() {
                let key = key
                    .cast::<PyString>()
                    .map_err(|_| PyTypeError::new_err("Tensor() keyword names must be strings"))?;
                let label = key.to_string();
                match label.as_str() {
                    "data" => {
                        if data_kw.is_set() {
                            return Err(PyTypeError::new_err(
                                "Tensor() got multiple values for data",
                            ));
                        }
                        data_kw = TensorDataArg::from_object(&value);
                    }
                    "shape" => {
                        shape_kw = Some(value.unbind());
                    }
                    "rows" => {
                        rows_kw = Some(value.unbind());
                    }
                    "cols" => {
                        cols_kw = Some(value.unbind());
                    }
                    "backend" => {
                        backend_kw = Some(value.unbind());
                    }
                    other => unexpected.push(other.to_owned()),
                }
            }
        }

        if !unexpected.is_empty() {
            unexpected.sort();
            return Err(PyTypeError::new_err(format!(
                "Tensor() got unexpected keyword arguments: {}",
                unexpected.join(", ")
            )));
        }

        if let Some(shape_obj) = shape_kw {
            let shape_bound = shape_obj.bind(py);
            let (rows, cols) = coerce_shape(py, shape_bound, "shape")?;
            dims.rows = Some(rows);
            dims.cols = Some(cols);
        }

        if let Some(rows_obj) = rows_kw {
            let rows_bound = rows_obj.bind(py);
            let rows = coerce_index(py, rows_bound, "rows")?;
            ensure_dim_matches(&mut dims.rows, rows, "rows")?;
        }

        if let Some(cols_obj) = cols_kw {
            let cols_bound = cols_obj.bind(py);
            let cols = coerce_index(py, cols_bound, "cols")?;
            ensure_dim_matches(&mut dims.cols, cols, "cols")?;
        }

        let mut positional: Vec<Py<PyAny>> = args.iter().map(|item| item.unbind()).collect();

        match positional.len() {
            0 => {}
            1 => {
                let candidate = positional.pop().unwrap();
                let candidate_bound = candidate.bind(py);
                if dims.rows.is_none() && dims.cols.is_none() {
                    if let Some((rows, cols)) = maybe_shape(py, candidate_bound)? {
                        dims.rows = Some(rows);
                        dims.cols = Some(cols);
                    } else {
                        if data_kw.is_set() {
                            return Err(PyTypeError::new_err(
                                "Tensor() got multiple values for data",
                            ));
                        }
                        data_kw = TensorDataArg::from_object(candidate_bound);
                    }
                } else {
                    if data_kw.is_set() {
                        return Err(PyTypeError::new_err(
                            "Tensor() got multiple values for data",
                        ));
                    }
                    data_kw = TensorDataArg::from_object(candidate_bound);
                }
            }
            2 => {
                let second = positional.pop().unwrap();
                let first = positional.pop().unwrap();
                let first_bound = first.bind(py);
                if dims.rows.is_none() && dims.cols.is_none() {
                    if let Some((rows, cols)) = maybe_shape(py, first_bound)? {
                        dims.rows = Some(rows);
                        dims.cols = Some(cols);
                        if data_kw.is_set() {
                            return Err(PyTypeError::new_err(
                                "Tensor() got multiple values for data",
                            ));
                        }
                        data_kw = TensorDataArg::from_object(second.bind(py));
                    } else {
                        let inferred_rows = coerce_index(py, first_bound, "rows")?;
                        let inferred_cols = coerce_index(py, second.bind(py), "cols")?;
                        ensure_dim_matches(&mut dims.rows, inferred_rows, "rows")?;
                        ensure_dim_matches(&mut dims.cols, inferred_cols, "cols")?;
                    }
                } else {
                    let inferred_rows = coerce_index(py, first_bound, "rows")?;
                    ensure_dim_matches(&mut dims.rows, inferred_rows, "rows")?;
                    let inferred_cols = coerce_index(py, second.bind(py), "cols")?;
                    ensure_dim_matches(&mut dims.cols, inferred_cols, "cols")?;
                }
            }
            3 => {
                let third = positional.pop().unwrap();
                let second = positional.pop().unwrap();
                let first = positional.pop().unwrap();
                let rows_val = coerce_index(py, first.bind(py), "rows")?;
                ensure_dim_matches(&mut dims.rows, rows_val, "rows")?;
                let cols_val = coerce_index(py, second.bind(py), "cols")?;
                ensure_dim_matches(&mut dims.cols, cols_val, "cols")?;
                if data_kw.is_set() {
                    return Err(PyTypeError::new_err(
                        "Tensor() got multiple values for data",
                    ));
                }
                data_kw = TensorDataArg::from_object(third.bind(py));
            }
            n => {
                return Err(PyTypeError::new_err(format!(
                    "Tensor() takes at most 3 positional arguments but {n} were given",
                )));
            }
        }

        if let Some(obj) = backend_kw {
            let bound = obj.bind(py);
            if !bound.is_none() {
                let label: String = bound
                    .extract()
                    .map_err(|_| PyTypeError::new_err("backend must be a string or None"))?;
                if label != "numpy" && label != "python" {
                    return Err(PyValueError::new_err(
                        "backend must be 'numpy', 'python', or None",
                    ));
                }
                warn!(
                    backend = label.as_str(),
                    "Tensor constructor backend hint ignored; using default storage",
                );
            }
        }

        let tensor = if let Some(data_obj) = data_kw.into_option() {
            let data_bound = data_obj.bind(py);
            let (inferred_rows, inferred_cols, flat) = flatten_tensor_data(py, data_bound)?;
            let total = flat.len();

            let rows = match dims.rows {
                Some(rows) => rows,
                None => {
                    if let Some(cols) = dims.cols {
                        infer_missing_dimension(total, cols, "columns")?
                    } else {
                        inferred_rows
                    }
                }
            };

            let cols = match dims.cols {
                Some(cols) => cols,
                None => {
                    if let Some(rows) = dims.rows {
                        infer_missing_dimension(total, rows, "rows")?
                    } else {
                        inferred_cols
                    }
                }
            };

            if rows == 0 || cols == 0 {
                if total != 0 {
                    return Err(PyValueError::new_err(format!(
                        "Tensor shape ({rows}, {cols}) is incompatible with {total} data elements",
                    )));
                }
            } else if rows
                .checked_mul(cols)
                .ok_or_else(|| PyOverflowError::new_err("tensor dimensions overflowed"))?
                != total
            {
                return Err(PyValueError::new_err(format!(
                    "Tensor data of length {total} cannot be reshaped to ({rows}, {cols})",
                )));
            }

            Tensor::from_vec(rows, cols, flat).map_err(tensor_err_to_py)?
        } else {
            let (rows, cols) = match (dims.rows, dims.cols) {
                (Some(r), Some(c)) => (r, c),
                _ => {
                    return Err(PyTypeError::new_err(
                        "Tensor() requires a shape when data is omitted",
                    ));
                }
            };
            Tensor::zeros(rows, cols).map_err(tensor_err_to_py)?
        };

        Ok(Self { inner: tensor })
    }

    #[staticmethod]
    pub fn zeros(rows: usize, cols: usize) -> PyResult<Self> {
        let tensor = Tensor::zeros(rows, cols).map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    /// Sample from N(mean, std^2) to create a (rows x cols) tensor.
    #[staticmethod]
    #[pyo3(signature = (rows, cols, mean=0.0, std=1.0, seed=None))]
    pub fn randn(
        rows: usize,
        cols: usize,
        mean: f32,
        std: f32,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let tensor =
            Tensor::random_normal(rows, cols, mean, std, seed).map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    /// Sample from Uniform[min, max) to create a (rows x cols) tensor.
    #[staticmethod]
    #[pyo3(signature = (rows, cols, min=0.0, max=1.0, seed=None))]
    pub fn rand(rows: usize, cols: usize, min: f32, max: f32, seed: Option<u64>) -> PyResult<Self> {
        let tensor =
            Tensor::random_uniform(rows, cols, min, max, seed).map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    #[staticmethod]
    pub fn from_dlpack(py: Python<'_>, capsule: Py<PyAny>) -> PyResult<Self> {
        let capsule = capsule.bind(py);
        from_dlpack_impl(py, capsule)
    }

    pub fn to_dlpack(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_dlpack_impl(py, &self.inner)
    }

    /// Export shared CPU f32 storage, negotiating the legacy or DLPack 1.0 ABI.
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    pub fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<Py<PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(stream_obj) = stream {
            let stream = stream_obj.bind(py);
            if !stream.is_none() {
                let value: isize = stream
                    .extract()
                    .map_err(|_| PyValueError::new_err("CPU tensors expect stream=None or 0"))?;
                if value != 0 {
                    return Err(PyValueError::new_err("CPU tensors expect stream=None or 0"));
                }
            }
        }
        if dl_device.is_some_and(|device| device != self.__dlpack_device__()) {
            return Err(PyBufferError::new_err(
                "DLPack exports only support CPU device (1, 0)",
            ));
        }
        export_dlpack_impl(
            py,
            &self.inner,
            DlpackExportOptions {
                protocol: if max_version.is_some_and(|version| version >= (1, 0)) {
                    DlpackProtocol::Versioned
                } else {
                    DlpackProtocol::Legacy
                },
                copy: match copy {
                    Some(true) => DlpackCopyPolicy::Always,
                    Some(false) => DlpackCopyPolicy::Never,
                    None => DlpackCopyPolicy::IfNeeded,
                },
            },
        )
    }

    pub fn __dlpack_device__(&self) -> (i32, i32) {
        let device = self.inner.dlpack_device();
        (device.device_type, device.device_id)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.shape().0
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.shape().1
    }

    pub fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    /// Return an opaque token representing the underlying storage buffer.
    ///
    /// The token value is derived from the base pointer of the tensor's
    /// storage. It is stable for the lifetime of the allocation and changes
    /// whenever the tensor reallocates or is rebound to a different buffer.
    pub fn storage_token(&self) -> usize {
        self.inner.data().as_ptr() as usize
    }

    /// Isolate mutable aliases and expose read-only DLPack storage.
    pub fn snapshot(&self) -> Self {
        Self::from_tensor(self.inner.snapshot())
    }

    pub fn is_snapshot(&self) -> bool {
        self.inner.is_snapshot()
    }

    pub fn tolist(&self) -> Vec<Vec<f32>> {
        let (rows, cols) = self.inner.shape();
        let data = self.inner.data();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let start = r * cols;
            out.push(data[start..start + cols].to_vec());
        }
        out
    }

    /// Owned, row-major IEEE binary32 little-endian values with no shape header.
    fn to_f32le_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let row_major = self
            .inner
            .to_layout(st_tensor::Layout::RowMajor)
            .map_err(tensor_err_to_py)?;
        f32le_bytes(py, row_major.data())
    }

    #[pyo3(signature = (packed, *, out=None))]
    pub fn matmul_simd_prepacked(
        &self,
        packed: &PyCpuSimdPackedRhs,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        if !matches!(self.inner.layout(), Layout::RowMajor) {
            return Err(PyValueError::new_err(
                "cpu-simd matmul expects a row-major left-hand side tensor",
            ));
        }

        let (rows, inner) = self.inner.shape();
        if inner != packed.inner {
            return Err(PyValueError::new_err(format!(
                "lhs inner dimension {} does not match packed rhs inner {}",
                inner, packed.inner
            )));
        }

        let cols = packed.cols;
        let packed_buf = packed.data.clone();
        let lhs = self.inner.clone();

        if let Some(cell) = out {
            return with_tensor_out(py, cell, move |tensor| {
                if tensor.shape() != (rows, cols) {
                    return Err(PyValueError::new_err(format!(
                        "destination shape {:?} does not match ({}, {})",
                        tensor.shape(),
                        rows,
                        cols
                    )));
                }
                if !matches!(tensor.layout(), Layout::RowMajor) {
                    return Err(PyValueError::new_err(
                        "cpu-simd matmul expects a row-major destination tensor",
                    ));
                }
                cpu_dense::matmul_packed_into(
                    tensor.data_mut(),
                    lhs.data(),
                    packed_buf.as_ref(),
                    rows,
                    inner,
                    cols,
                )
                .map_err(PyRuntimeError::new_err)
            });
        }

        let mut dst_tensor = Tensor::zeros(rows, cols).map_err(tensor_err_to_py)?;
        py.detach(|| {
            cpu_dense::matmul_packed_into(
                dst_tensor.data_mut(),
                lhs.data(),
                packed_buf.as_ref(),
                rows,
                inner,
                cols,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

        Ok(PyTensor { inner: dst_tensor })
    }

    /// Pairwise row dot products (self @ other.T), using the native CPU wide accumulator.
    #[pyo3(signature = (other=None))]
    pub fn row_gram_wide(&self, other: Option<&PyTensor>, py: Python<'_>) -> PyResult<PyTensor> {
        let rhs = &other.unwrap_or(self).inner;
        let inner = py
            .detach(|| self.inner.row_gram_wide(rhs))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner })
    }

    /// Matrix multiply: self @ other
    #[pyo3(signature = (other, *, backend=None, out=None))]
    pub fn matmul(
        &self,
        other: &PyTensor,
        backend: Option<&str>,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_backend(backend);
        if let Some(cell) = out {
            return with_tensor_out(py, cell, |tensor| {
                self.inner
                    .matmul_into_with_backend(&other.inner, tensor, backend)
                    .map_err(tensor_err_to_py)
            });
        }

        let tensor = py
            .detach(|| self.inner.matmul_with_backend(&other.inner, backend))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Matrix multiply with bias and ReLU fusion.
    #[pyo3(signature = (other, bias, *, backend=None, out=None))]
    pub fn matmul_bias_relu(
        &self,
        other: &PyTensor,
        bias: &Bound<PyAny>,
        backend: Option<&str>,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_backend(backend);
        let bias = borrow_f32_argument(bias)?;

        if let Some(cell) = out {
            let slice = bias.as_slice();
            return with_tensor_out(py, cell, |tensor| {
                self.inner
                    .matmul_bias_relu_into_with_backend(&other.inner, slice, tensor, backend)
                    .map_err(tensor_err_to_py)
            });
        }

        let slice = bias.as_slice();
        let tensor = py
            .detach(|| {
                self.inner
                    .matmul_bias_relu_with_backend(&other.inner, slice, backend)
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Matrix multiply fused with bias addition and GELU activation.
    #[pyo3(signature = (other, bias, *, backend=None, out=None))]
    pub fn matmul_bias_gelu(
        &self,
        other: &PyTensor,
        bias: &Bound<PyAny>,
        backend: Option<&str>,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_backend(backend);
        let bias = borrow_f32_argument(bias)?;

        if let Some(cell) = out {
            return with_tensor_out(py, cell, |tensor| {
                *tensor = self
                    .inner
                    .matmul_bias_gelu_with_backend(&other.inner, bias.as_slice(), backend)
                    .map_err(tensor_err_to_py)?;
                Ok(())
            });
        }

        let slice = bias.as_slice();
        let tensor = py
            .detach(|| {
                self.inner
                    .matmul_bias_gelu_with_backend(&other.inner, slice, backend)
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Matrix multiply fused with bias, residual addition, and ReLU activation.
    #[pyo3(signature = (other, bias, residual, *, backend=None, out=None))]
    pub fn matmul_bias_add_relu(
        &self,
        other: &PyTensor,
        bias: &Bound<PyAny>,
        residual: &PyTensor,
        backend: Option<&str>,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_backend(backend);
        let bias = borrow_f32_argument(bias)?;

        if let Some(cell) = out {
            let slice = bias.as_slice();
            return with_tensor_out(py, cell, |tensor| {
                self.inner
                    .matmul_bias_add_relu_into_with_backend(
                        &other.inner,
                        slice,
                        &residual.inner,
                        tensor,
                        backend,
                    )
                    .map_err(tensor_err_to_py)
            });
        }

        let slice = bias.as_slice();
        let tensor = py
            .detach(|| {
                self.inner.matmul_bias_add_relu_with_backend(
                    &other.inner,
                    slice,
                    &residual.inner,
                    backend,
                )
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Matrix multiply fused with bias, residual addition, and GELU activation.
    #[pyo3(signature = (other, bias, residual, *, backend=None, out=None))]
    pub fn matmul_bias_add_gelu(
        &self,
        other: &PyTensor,
        bias: &Bound<PyAny>,
        residual: &PyTensor,
        backend: Option<&str>,
        out: Option<&Bound<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_backend(backend);
        let bias = borrow_f32_argument(bias)?;

        if let Some(cell) = out {
            return with_tensor_out(py, cell, |tensor| {
                *tensor = self
                    .inner
                    .matmul_bias_add_gelu_with_backend(
                        &other.inner,
                        bias.as_slice(),
                        &residual.inner,
                        backend,
                    )
                    .map_err(tensor_err_to_py)?;
                Ok(())
            });
        }

        let slice = bias.as_slice();
        let tensor = py
            .detach(|| {
                self.inner.matmul_bias_add_gelu_with_backend(
                    &other.inner,
                    slice,
                    &residual.inner,
                    backend,
                )
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Row-wise softmax with optional backend override.
    #[pyo3(signature = (*, backend=None))]
    pub fn row_softmax(&self, backend: Option<&str>, py: Python<'_>) -> PyResult<PyTensor> {
        let backend = parse_softmax_backend(backend);
        let tensor = py
            .detach(|| self.inner.row_softmax_with_backend(backend))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Stable CPU log-softmax with f64 row normalization.
    pub fn row_log_softmax(&self, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.row_log_softmax())
            .map(Self::from_tensor)
            .map_err(tensor_err_to_py)
    }

    /// Inspect the four raw rows AB/left, AB/right, BA/left, BA/right.
    pub fn crossed_role_contrast(
        &self,
        first_id: &Bound<'_, PyAny>,
        second_id: &Bound<'_, PyAny>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        crossed_role_report(py, &self.inner, crossed_token_ids(first_id, second_id)?)
    }

    /// VJP with respect to these logits, not an already normalized output.
    pub fn row_log_softmax_backward(&self, seed: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
        py.detach(|| self.inner.row_log_softmax_backward(&seed.inner))
            .map(Self::from_tensor)
            .map_err(tensor_err_to_py)
    }

    /// Integer-label logits loss; all-ignored mean batches are rejected.
    #[pyo3(signature = (labels, *, reduction="mean", ignore_index=-100, label_smoothing=0.0))]
    pub fn cross_entropy_with_logits(
        &self,
        labels: Vec<i64>,
        reduction: &str,
        ignore_index: i64,
        label_smoothing: f64,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let config = parse_cross_entropy_config(reduction, ignore_index, label_smoothing)?;
        py.detach(|| self.inner.cross_entropy_with_logits(&labels, config))
            .map(Self::from_tensor)
            .map_err(tensor_err_to_py)
    }

    #[pyo3(signature = (labels, seed, *, reduction="mean", ignore_index=-100, label_smoothing=0.0))]
    pub fn cross_entropy_with_logits_backward(
        &self,
        labels: Vec<i64>,
        seed: &PyTensor,
        reduction: &str,
        ignore_index: i64,
        label_smoothing: f64,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let config = parse_cross_entropy_config(reduction, ignore_index, label_smoothing)?;
        py.detach(|| {
            self.inner
                .cross_entropy_with_logits_backward(&labels, config, &seed.inner)
        })
        .map(Self::from_tensor)
        .map_err(tensor_err_to_py)
    }

    /// Row-wise softmax probabilities paired with hardmax mask.
    #[pyo3(signature = (*, backend=None))]
    pub fn row_softmax_hardmax(
        &self,
        backend: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<(PyTensor, PyTensor)> {
        let backend = parse_softmax_backend(backend);
        let (softmax, hardmax) = py
            .detach(|| self.inner.row_softmax_hardmax_with_backend(backend))
            .map_err(tensor_err_to_py)?;
        Ok((PyTensor { inner: softmax }, PyTensor { inner: hardmax }))
    }

    /// Row-wise softmax, hardmax, and spiral consensus payload.
    #[pyo3(signature = (*, backend=None))]
    pub fn row_softmax_hardmax_spiral(
        &self,
        backend: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor, Py<PyAny>)> {
        let backend = parse_softmax_backend(backend);
        let report = py
            .detach(|| self.inner.row_softmax_hardmax_spiral_with_backend(backend))
            .map_err(tensor_err_to_py)?;
        let (softmax, hardmax, spiral, metrics) = report.into_parts();
        let metrics_dict = PyDict::new(py);
        metrics_dict.set_item("phi", metrics.phi)?;
        metrics_dict.set_item("phi_conjugate", metrics.phi_conjugate)?;
        metrics_dict.set_item("phi_bias", metrics.phi_bias)?;
        metrics_dict.set_item("ramanujan_ratio", metrics.ramanujan_ratio)?;
        metrics_dict.set_item("ramanujan_delta", metrics.ramanujan_delta)?;
        metrics_dict.set_item("average_enrichment", metrics.average_enrichment)?;
        metrics_dict.set_item("mean_entropy", metrics.mean_entropy)?;
        metrics_dict.set_item("mean_hardmass", metrics.mean_hardmass)?;
        metrics_dict.set_item("spiral_coherence", metrics.spiral_coherence)?;
        Ok((
            PyTensor { inner: softmax },
            PyTensor { inner: hardmax },
            PyTensor { inner: spiral },
            metrics_dict.into_py_any(py)?,
        ))
    }

    /// Row-wise hardmax with optional backend override.
    #[pyo3(signature = (*, backend=None))]
    pub fn row_hardmax(&self, backend: Option<&str>, py: Python<'_>) -> PyResult<PyTensor> {
        let backend = parse_hardmax_backend(backend);
        let tensor = py
            .detach(|| self.inner.row_hardmax_with_backend(backend))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    #[pyo3(signature = (keys, values, *, contexts, sequence, scale, z_bias=None, attn_bias=None, backend=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_attention(
        &self,
        keys: &PyTensor,
        values: &PyTensor,
        contexts: usize,
        sequence: usize,
        scale: f32,
        z_bias: Option<&PyTensor>,
        attn_bias: Option<&PyTensor>,
        backend: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let backend = parse_attention_backend(backend);
        let tensor = py
            .detach(|| {
                self.inner.scaled_dot_attention_with_backend(
                    &keys.inner,
                    &values.inner,
                    contexts,
                    sequence,
                    scale,
                    z_bias.map(|tensor| &tensor.inner),
                    attn_bias.map(|tensor| &tensor.inner),
                    backend,
                )
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Exact row IDs; explicit WGPU requests never silently fall back.
    #[pyo3(signature = (indices, *, backend="cpu"))]
    pub fn gather_rows(
        &self,
        indices: &Bound<'_, PyAny>,
        backend: &str,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let indices = parse_row_indices(indices)?;
        let backend = parse_row_index_backend(backend)?;
        py.detach(|| self.inner.gather_rows_with_backend(&indices, backend))
            .map(Self::from_tensor)
            .map_err(tensor_err_to_py)
    }

    #[pyo3(signature = (indices, output_rows, *, backend="cpu"))]
    pub fn scatter_add_rows(
        &self,
        indices: &Bound<'_, PyAny>,
        output_rows: usize,
        backend: &str,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let indices = parse_row_indices(indices)?;
        let backend = parse_row_index_backend(backend)?;
        py.detach(|| {
            self.inner
                .scatter_add_rows_with_backend(&indices, output_rows, backend)
        })
        .map(Self::from_tensor)
        .map_err(tensor_err_to_py)
    }

    /// CPU normalized rows and inverse standard deviations, using centered f64 moments.
    #[pyo3(signature = (*, epsilon=1e-5))]
    pub fn layer_norm_stats(&self, epsilon: f32, py: Python<'_>) -> PyResult<(PyTensor, PyTensor)> {
        let (normalized, inverse_std) = py
            .detach(|| self.inner.layer_norm_stats(epsilon))
            .map_err(tensor_err_to_py)?;
        Ok((
            PyTensor::from_tensor(normalized),
            PyTensor::from_tensor(inverse_std),
        ))
    }

    /// CPU LayerNorm VJP; returns input, gamma and beta gradients without batch averaging.
    #[pyo3(signature = (gamma, upstream, *, epsilon=1e-5))]
    pub fn layer_norm_affine_backward(
        &self,
        gamma: &PyTensor,
        upstream: &PyTensor,
        epsilon: f32,
        py: Python<'_>,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let (input, gamma, beta) = py
            .detach(|| {
                self.inner
                    .layer_norm_affine_backward(&gamma.inner, &upstream.inner, epsilon)
            })
            .map_err(tensor_err_to_py)?;
        Ok((
            PyTensor::from_tensor(input),
            PyTensor::from_tensor(gamma),
            PyTensor::from_tensor(beta),
        ))
    }

    /// Layer normalisation with affine parameters.
    #[pyo3(signature = (gamma, beta, *, epsilon=1e-5))]
    pub fn layer_norm_affine(
        &self,
        gamma: &PyTensor,
        beta: &PyTensor,
        epsilon: f32,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let tensor = py
            .detach(|| {
                self.inner
                    .layer_norm_affine(&gamma.inner, &beta.inner, epsilon)
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Layer normalisation over `self + residual` with affine parameters.
    #[pyo3(signature = (residual, gamma, beta, *, epsilon=1e-5))]
    pub fn layer_norm_affine_add(
        &self,
        residual: &PyTensor,
        gamma: &PyTensor,
        beta: &PyTensor,
        epsilon: f32,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let tensor = py
            .detach(|| {
                self.inner.layer_norm_affine_add(
                    &residual.inner,
                    &gamma.inner,
                    &beta.inner,
                    epsilon,
                )
            })
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    /// Add (element-wise)
    pub fn add(&self, other: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
        let tensor = py
            .detach(|| self.inner.add(&other.inner))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    pub fn sub(&self, other: &PyTensor, py: Python<'_>) -> PyResult<Self> {
        let tensor = py
            .detach(|| self.inner.sub(&other.inner))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    pub fn scale(&self, value: f32, py: Python<'_>) -> PyResult<Self> {
        let tensor = py
            .detach(|| self.inner.scale(value))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    /// Element-wise multiply (Hadamard)
    pub fn hadamard(&self, other: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
        let tensor = py
            .detach(|| self.inner.hadamard(&other.inner))
            .map_err(tensor_err_to_py)?;
        Ok(PyTensor { inner: tensor })
    }

    #[pyo3(name = "add_scaled_")]
    pub fn add_scaled_inplace(
        &mut self,
        other: &PyTensor,
        scale: f32,
        py: Python<'_>,
    ) -> PyResult<()> {
        py.detach(|| self.inner.add_scaled(&other.inner, scale))
            .map_err(tensor_err_to_py)
    }

    pub fn add_row_inplace(&mut self, bias: Vec<f32>, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.add_row_inplace(&bias))
            .map_err(tensor_err_to_py)
    }

    /// Transpose
    pub fn transpose(&self, py: Python<'_>) -> PyResult<PyTensor> {
        let tensor = py.detach(|| self.inner.transpose());
        Ok(PyTensor { inner: tensor })
    }

    pub fn reshape(&self, rows: usize, cols: usize, py: Python<'_>) -> PyResult<Self> {
        let tensor = py
            .detach(|| self.inner.reshape(rows, cols))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    pub fn sum_axis0(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        py.detach(|| self.inner.try_sum_axis0())
            .map_err(tensor_err_to_py)
    }

    pub fn sum_axis1(&self) -> Vec<f32> {
        self.inner.sum_axis1()
    }

    pub fn squared_l2_norm(&self) -> f32 {
        self.inner.squared_l2_norm()
    }

    /// Legacy radial tanh map on every row. Use clip_to_poincare for boundary repair.
    pub fn project_to_poincare(&self, curvature: f32, py: Python<'_>) -> PyResult<Self> {
        let tensor = py
            .detach(|| self.inner.project_to_poincare(curvature))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }

    /// Return a CPU tensor with only boundary and exterior rows rescaled.
    pub fn clip_to_poincare(&self, curvature: f32, py: Python<'_>) -> PyResult<Self> {
        let inner = py
            .detach(|| self.inner.clip_to_poincare(curvature))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner })
    }

    /// Strict distances for corresponding rows, or from each row to one query.
    /// Uses the f64 metric in Poincare attention. Never silently clips a row.
    pub fn poincare_distances(
        &self,
        other: &PyTensor,
        curvature: f32,
        py: Python<'_>,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| self.inner.poincare_distances(&other.inner, curvature))
            .map_err(tensor_err_to_py)
    }

    /// Legacy single f32 estimate over flattened tensors. Distinct near points
    /// may round to zero. Use poincare_distances for strict per-row distances.
    pub fn hyperbolic_distance(
        &self,
        other: &PyTensor,
        curvature: f32,
        py: Python<'_>,
    ) -> PyResult<f32> {
        py.detach(|| self.inner.hyperbolic_distance(&other.inner, curvature))
            .map_err(tensor_err_to_py)
    }

    #[staticmethod]
    pub fn cat_rows(tensors: &Bound<PyList>, py: Python<'_>) -> PyResult<Self> {
        let mut owned: Vec<Tensor> = Vec::with_capacity(tensors.len());
        for item in tensors.iter() {
            let tensor: PyRef<PyTensor> = item.extract()?;
            owned.push(tensor.inner.clone());
        }
        let tensor = py
            .detach(|| Tensor::cat_rows(&owned))
            .map_err(tensor_err_to_py)?;
        Ok(Self { inner: tensor })
    }
}

#[pyfunction]
#[pyo3(name = "from_dlpack")]
fn tensor_from_dlpack(py: Python<'_>, capsule: Py<PyAny>) -> PyResult<PyTensor> {
    PyTensor::from_dlpack(py, capsule)
}

#[pyfunction]
#[pyo3(name = "to_dlpack")]
fn tensor_to_dlpack(py: Python<'_>, tensor: PyRef<PyTensor>) -> PyResult<Py<PyAny>> {
    tensor.to_dlpack(py)
}

#[pyfunction]
fn cpu_simd_prepack_rhs(py: Python<'_>, rhs: &PyTensor) -> PyResult<PyCpuSimdPackedRhs> {
    if !matches!(rhs.inner.layout(), Layout::RowMajor) {
        return Err(PyValueError::new_err(
            "cpu-simd prepack expects a row-major tensor",
        ));
    }

    let (inner, cols) = rhs.inner.shape();
    let packed = py
        .detach(|| cpu_dense::prepack_rhs(rhs.inner.data(), inner, cols))
        .map_err(PyRuntimeError::new_err)?;

    Ok(PyCpuSimdPackedRhs::new(inner, cols, packed))
}

#[pyfunction]
fn init_backend(label: &str) -> PyResult<bool> {
    match label {
        "mps" => Ok(matches!(
            resolve_backend(BackendKind::Mps).effective_backend,
            BackendKind::Cpu | BackendKind::Wgpu
        )),
        #[cfg(feature = "hip")]
        "hip" => hip_backend::init()
            .map(|_| true)
            .map_err(|err| PyRuntimeError::new_err(err.to_string())),
        #[cfg(not(feature = "hip"))]
        "hip" => Err(PyRuntimeError::new_err(
            "SpiralTorch was built without HIP support; rebuild with the 'hip' feature",
        )),
        "auto" | "cpu" | "faer" | "simd" | "cpu-simd" | "naive" => Ok(true),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(backend_runtime_ready(BackendKind::Wgpu)),
        #[cfg(not(feature = "wgpu"))]
        "wgpu" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "unknown backend label '{other}'"
        ))),
    }
}

#[cfg(feature = "wgpu")]
#[pyfunction]
fn describe_wgpu_softmax_variants(py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
    use st_tensor::backend::wgpu_dense;

    if !wgpu_dense::is_available() {
        return Ok(None);
    }

    let snapshot = match wgpu_dense::softmax_autotune_snapshot() {
        Some(entries) if !entries.is_empty() => entries,
        _ => return Ok(None),
    };

    let mut out = Vec::with_capacity(snapshot.len());
    for entry in snapshot {
        let dict = PyDict::new(py);
        dict.set_item("key", entry.key.as_str())?;
        dict.set_item("variant", entry.variant_name())?;
        dict.set_item("score_ms", entry.score_ms)?;
        dict.set_item("samples", entry.samples)?;
        if let Some(summary) = entry.telemetry() {
            let telemetry = PyDict::new(py);
            telemetry.set_item("avg_tflops", summary.avg_tflops)?;
            telemetry.set_item("avg_bandwidth_gbps", summary.avg_bandwidth_gbps)?;
            telemetry.set_item("avg_occupancy", summary.avg_occupancy)?;
            telemetry.set_item("regression_rate", summary.regression_rate)?;
            dict.set_item("telemetry", telemetry)?;
        }
        if let Some(zspace) = entry.zspace() {
            let zspace_dict = PyDict::new(py);
            zspace_dict.set_item("focus", zspace.focus)?;
            zspace_dict.set_item("spiral_flux", zspace.spiral_flux)?;
            zspace_dict.set_item("leech_enrichment", zspace.leech_enrichment)?;
            zspace_dict.set_item("ramanujan_ratio", zspace.ramanujan_ratio)?;
            zspace_dict.set_item("ramanujan_delta", zspace.ramanujan_delta)?;
            zspace_dict.set_item("ramanujan_iterations", zspace.ramanujan_iterations)?;
            let roundtable = PyDict::new(py);
            roundtable.set_item("above", zspace.roundtable.above)?;
            roundtable.set_item("here", zspace.roundtable.here)?;
            roundtable.set_item("beneath", zspace.roundtable.beneath)?;
            roundtable.set_item("drift", zspace.roundtable.drift)?;
            zspace_dict.set_item("roundtable", roundtable)?;
            let golden = PyDict::new(py);
            golden.set_item("ratio_bias", zspace.golden.ratio_bias)?;
            golden.set_item("angle_bias_deg", zspace.golden.angle_bias_deg)?;
            golden.set_item("cooperative_weight", zspace.golden.cooperative_weight)?;
            zspace_dict.set_item("golden", golden)?;
            if let Some(projection) = entry.projection() {
                let projection_dict = PyDict::new(py);
                projection_dict.set_item("focus", projection.focus)?;
                projection_dict.set_item("above", projection.above)?;
                projection_dict.set_item("here", projection.here)?;
                projection_dict.set_item("beneath", projection.beneath)?;
                projection_dict.set_item("swirl", projection.swirl)?;
                projection_dict.set_item("spiral_flux", projection.spiral_flux)?;
                projection_dict.set_item("leech_enrichment", projection.leech_enrichment)?;
                projection_dict.set_item("ramanujan_ratio", projection.ramanujan_ratio)?;
                projection_dict.set_item("ramanujan_delta", projection.ramanujan_delta)?;
                projection_dict
                    .set_item("ramanujan_iterations", projection.ramanujan_iterations)?;
                zspace_dict.set_item("projection", projection_dict)?;
            }
            dict.set_item("zspace", zspace_dict)?;
        }
        if let Some(bayesian) = entry.bayesian() {
            let bayes_dict = PyDict::new(py);
            bayes_dict.set_item("posterior_ms", bayesian.posterior_ms)?;
            bayes_dict.set_item("prior_ms", bayesian.prior_ms)?;
            bayes_dict.set_item("uplift_ms", bayesian.uplift_ms)?;
            bayes_dict.set_item("confidence", bayesian.confidence)?;
            bayes_dict.set_item("credible_low_ms", bayesian.credible_low_ms)?;
            bayes_dict.set_item("credible_high_ms", bayesian.credible_high_ms)?;
            dict.set_item("bayesian", bayes_dict)?;
        }
        if let Some(metropolis) = entry.metropolis() {
            let mtm_dict = PyDict::new(py);
            mtm_dict.set_item("acceptance", metropolis.acceptance)?;
            mtm_dict.set_item("expected_ms", metropolis.expected_ms)?;
            mtm_dict.set_item("tries", metropolis.tries)?;
            mtm_dict.set_item("proposal_focus", metropolis.proposal_focus)?;
            mtm_dict.set_item("proposal_flux", metropolis.proposal_flux)?;
            dict.set_item("metropolis", mtm_dict)?;
        }
        if let Some(anneal) = entry.anneal() {
            let anneal_dict = PyDict::new(py);
            anneal_dict.set_item("temperature", anneal.temperature)?;
            anneal_dict.set_item("annealed_ms", anneal.annealed_ms)?;
            anneal_dict.set_item("exploration_mass", anneal.exploration_mass)?;
            anneal_dict.set_item("entropy", anneal.entropy)?;
            anneal_dict.set_item("refreshes", anneal.refreshes)?;
            dict.set_item("anneal", anneal_dict)?;
        }
        if let Some(consensus) = entry.consensus() {
            let consensus_dict = PyDict::new(py);
            consensus_dict.set_item("consensus_ms", consensus.consensus_ms)?;
            consensus_dict.set_item("synergy", consensus.synergy)?;
            consensus_dict.set_item("z_bias", consensus.z_bias)?;
            consensus_dict.set_item("bayes_weight", consensus.bayes_weight)?;
            consensus_dict.set_item("metropolis_weight", consensus.metropolis_weight)?;
            consensus_dict.set_item("anneal_weight", consensus.anneal_weight)?;
            consensus_dict.set_item("harmony", consensus.harmony)?;
            dict.set_item("consensus", consensus_dict)?;
        }
        out.push(dict.unbind().into());
    }

    Ok(Some(out))
}

#[cfg(not(feature = "wgpu"))]
#[pyfunction]
fn describe_wgpu_softmax_variants(_py: Python<'_>) -> PyResult<Option<Vec<Py<PyAny>>>> {
    Ok(None)
}

pub(crate) fn register(py: Python<'_>, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyCpuSimdPackedRhs>()?;
    m.add_function(wrap_pyfunction!(tensor_from_dlpack, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_to_dlpack, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_simd_prepack_rhs, m)?)?;
    m.add_function(wrap_pyfunction!(init_backend, m)?)?;
    m.add_function(wrap_pyfunction!(describe_wgpu_softmax_variants, m)?)?;
    m.add("__doc__", "Tensor helpers and DLPack interop.")?;
    let _ = py;
    Ok(())
}

pub(crate) fn tensor_err_to_py(err: TensorError) -> PyErr {
    match err {
        TensorError::DlpackCopyRequired => PyBufferError::new_err(err.to_string()),
        TensorError::InvalidDimensions { .. }
        | TensorError::DataLength { .. }
        | TensorError::EmptyInput(_)
        | TensorError::NonScalarBackward { .. }
        | TensorError::NonHyperbolicCurvature { .. }
        | TensorError::NonPositiveTemperature { .. }
        | TensorError::NonPositiveLearningRate { .. }
        | TensorError::NonPositiveCoherence { .. }
        | TensorError::NonPositiveTension { .. }
        | TensorError::NonPositiveTolerance { .. }
        | TensorError::NonPositiveSaturation { .. }
        | TensorError::NonPositiveWeight { .. }
        | TensorError::NonFiniteValue { .. }
        | TensorError::PorosityOutOfRange { .. }
        | TensorError::InvalidValue { .. }
        | TensorError::ProbabilityProjectionInfeasible { .. }
        | TensorError::DlpackError { .. } => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

pub(crate) fn to_dlpack_impl(py: Python<'_>, tensor: &Tensor) -> PyResult<Py<PyAny>> {
    export_dlpack_impl(
        py,
        tensor,
        DlpackExportOptions {
            protocol: DlpackProtocol::Legacy,
            copy: DlpackCopyPolicy::IfNeeded,
        },
    )
}

fn export_dlpack_impl(
    py: Python<'_>,
    tensor: &Tensor,
    options: DlpackExportOptions,
) -> PyResult<Py<PyAny>> {
    let managed = tensor.export_dlpack(options).map_err(tensor_err_to_py)?;
    let name = match managed.protocol() {
        DlpackProtocol::Legacy => DLPACK_CAPSULE_NAME,
        DlpackProtocol::Versioned => DLPACK_VERSIONED_CAPSULE_NAME,
    };
    unsafe {
        extern "C" fn drop_capsule(ptr: *mut ffi::PyObject) {
            unsafe {
                if ffi::PyCapsule_IsValid(ptr, DLPACK_CAPSULE_NAME.as_ptr()) == 1 {
                    call_managed_deleter(
                        ffi::PyCapsule_GetPointer(ptr, DLPACK_CAPSULE_NAME.as_ptr()).cast(),
                    );
                } else if ffi::PyCapsule_IsValid(ptr, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr()) == 1 {
                    call_versioned_deleter(
                        ffi::PyCapsule_GetPointer(ptr, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr())
                            .cast(),
                    );
                }
            }
        }

        let capsule = ffi::PyCapsule_New(managed.as_ptr(), name.as_ptr(), Some(drop_capsule));
        if capsule.is_null() {
            return Err(PyErr::fetch(py));
        }
        // The Rust guard covers allocation failures; only the live capsule owns
        // the producer release obligation after this point.
        managed.into_raw();
        Ok(Bound::from_owned_ptr(py, capsule).unbind())
    }
}

pub(crate) fn tensor_to_torch(py: Python<'_>, tensor: &Tensor) -> PyResult<Py<PyAny>> {
    let capsule = to_dlpack_impl(py, tensor)?;
    let torch_dlpack = PyModule::import(py, "torch.utils.dlpack").map_err(|_| {
        PyValueError::new_err("import torch.utils.dlpack before requesting torch tensors")
    })?;
    let torch_tensor = torch_dlpack.call_method1("from_dlpack", (capsule,))?;
    Ok(torch_tensor.into())
}

fn from_dlpack_impl(py: Python<'_>, capsule: &Bound<PyAny>) -> PyResult<PyTensor> {
    let owned_capsule = ensure_dlpack_capsule(py, capsule)?;
    let capsule_ref = owned_capsule.bind(py);

    unsafe {
        let (name, used_name, protocol) =
            if ffi::PyCapsule_IsValid(capsule_ref.as_ptr(), DLPACK_CAPSULE_NAME.as_ptr()) == 1 {
                (
                    DLPACK_CAPSULE_NAME,
                    USED_DLPACK_CAPSULE_NAME,
                    DlpackProtocol::Legacy,
                )
            } else if ffi::PyCapsule_IsValid(
                capsule_ref.as_ptr(),
                DLPACK_VERSIONED_CAPSULE_NAME.as_ptr(),
            ) == 1
            {
                (
                    DLPACK_VERSIONED_CAPSULE_NAME,
                    USED_DLPACK_VERSIONED_CAPSULE_NAME,
                    DlpackProtocol::Versioned,
                )
            } else {
                return Err(PyValueError::new_err(
                    "expected an unconsumed DLPack capsule",
                ));
            };
        let managed_ptr = ffi::PyCapsule_GetPointer(capsule_ref.as_ptr(), name.as_ptr());
        if managed_ptr.is_null() {
            return Err(PyErr::fetch(py));
        }

        if ffi::PyCapsule_SetName(capsule_ref.as_ptr(), used_name.as_ptr()) != 0 {
            return Err(PyErr::fetch(py));
        }
        let owner = match protocol {
            DlpackProtocol::Legacy => ManagedTensor::from_legacy(managed_ptr.cast()),
            DlpackProtocol::Versioned => ManagedTensor::from_versioned(managed_ptr.cast()),
        }
        .map_err(tensor_err_to_py)?;
        if ffi::PyCapsule_SetDestructor(capsule_ref.as_ptr(), None) != 0 {
            return Err(PyErr::fetch(py));
        }

        let tensor = Tensor::from_managed_dlpack(owner).map_err(tensor_err_to_py)?;
        Ok(PyTensor::from_tensor(tensor))
    }
}

fn ensure_dlpack_capsule(py: Python<'_>, candidate: &Bound<PyAny>) -> PyResult<Py<PyAny>> {
    unsafe {
        if ffi::PyCapsule_CheckExact(candidate.as_ptr()) == 1 {
            return Ok(candidate.clone().unbind());
        }
    }

    let method = match candidate.getattr("__dlpack__") {
        Ok(method) => method,
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => {
            return Err(PyTypeError::new_err(
                "expected a DLPack capsule or object implementing __dlpack__",
            ));
        }
        Err(error) => return Err(error),
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("stream", py.None())?;
    kwargs.set_item("max_version", (1, 0))?;
    let capsule = match method.call((), Some(&kwargs)) {
        Ok(capsule) => capsule,
        Err(error) if rejects_max_version_keyword(py, &error) => {
            kwargs.del_item("max_version")?;
            method.call((), Some(&kwargs))?
        }
        Err(error) => return Err(error),
    };
    unsafe {
        if ffi::PyCapsule_CheckExact(capsule.as_ptr()) == 1 {
            return Ok(capsule.into());
        }
    }
    Err(PyTypeError::new_err(
        "__dlpack__ did not return a DLPack capsule",
    ))
}

fn rejects_max_version_keyword(py: Python<'_>, error: &PyErr) -> bool {
    // Older producers reject the new keyword at argument binding. Never retry
    // errors from inside a Python producer, which may already have done work.
    error.is_instance_of::<PyTypeError>(py)
        && error.traceback(py).is_none()
        && error.value(py).str().is_ok_and(|message| {
            message
                .to_string_lossy()
                .contains("unexpected keyword argument 'max_version'")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Once;

    fn ensure_python_initialized() {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            // The developer machine may have user-site packages that crash on import
            // (e.g. Metal-backed ML stacks). Disable user-site loading so embedded
            // Python stays reproducible in `cargo test`.
            std::env::set_var("PYTHONNOUSERSITE", "1");
            Python::initialize();
        });
    }

    #[test]
    fn tensor_out_guard_blocks_reentrant_and_concurrent_borrows() {
        ensure_python_initialized();
        Python::attach(|py| {
            let out = Py::new(py, PyTensor::zeros(1, 1).unwrap()).unwrap();
            let original_pointer = out.borrow(py).inner.data().as_ptr() as usize;
            let reentrant = out.clone_ref(py);
            let concurrent = out.clone_ref(py);
            let worker = std::thread::spawn(move || {
                Python::attach(|py| {
                    assert!(concurrent.try_borrow(py).is_err());
                    assert!(concurrent.try_borrow_mut(py).is_err());
                });
            });
            let result = with_tensor_out(py, out.bind(py).as_any(), move |tensor| {
                // The worker can acquire the GIL only after detach, when the
                // destination's exclusive borrow must already be installed.
                worker.join().unwrap();
                Python::attach(|py| {
                    assert!(reentrant.try_borrow(py).is_err());
                    assert!(reentrant.try_borrow_mut(py).is_err());
                });
                tensor.data_mut()[0] = 7.0;
                Ok(())
            })
            .unwrap();
            assert_eq!(out.borrow(py).inner.data(), &[7.0]);
            assert_eq!(result.inner.data(), &[7.0]);
            assert_eq!(
                out.borrow(py).inner.data().as_ptr() as usize,
                original_pointer
            );
            assert!(out.try_borrow_mut(py).is_ok());
        });
    }

    #[test]
    fn tensor_out_guard_releases_after_error_and_rejects_wrong_types() {
        ensure_python_initialized();
        Python::attach(|py| {
            let out = Py::new(py, PyTensor::zeros(1, 1).unwrap()).unwrap();
            let result = with_tensor_out(py, out.bind(py).as_any(), |_| {
                Err(PyValueError::new_err("synthetic operation failure"))
            });
            assert!(result.err().unwrap().is_instance_of::<PyValueError>(py));
            assert_eq!(out.borrow(py).inner.data(), &[0.0]);
            assert!(out.try_borrow_mut(py).is_ok());
            assert!(with_tensor_out(py, PyList::empty(py).as_any(), |_| {
                panic!("invalid out must be rejected before invoking the operation")
            })
            .is_err());
        });
    }

    #[test]
    fn dlpack_roundtrip_shares_buffer() {
        ensure_python_initialized();
        Python::attach(|py| {
            let tensor = PyTensor::from_tensor(
                Tensor::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            );
            let capsule = tensor.to_dlpack(py).unwrap();
            let restored = PyTensor::from_dlpack(py, capsule).unwrap();
            assert_eq!(
                tensor.inner().data().as_ptr(),
                restored.inner().data().as_ptr()
            );
        });
    }

    #[test]
    fn dlpack_device_reports_cpu() {
        ensure_python_initialized();
        Python::attach(|py| {
            let tensor = PyTensor::zeros(1, 1).unwrap();
            let device = tensor.__dlpack_device__();
            assert_eq!(device, (1, 0));
            let _ = py;
        });
    }

    #[test]
    fn mps_backend_labels_route_through_runtime_surrogate() {
        match resolve_backend(BackendKind::Mps).effective_backend {
            BackendKind::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    assert!(matches!(parse_backend(Some("mps")), MatmulBackend::GpuWgpu));
                    assert!(matches!(
                        parse_softmax_backend(Some("mps")),
                        SoftmaxBackend::GpuWgpu
                    ));
                    assert!(matches!(
                        parse_hardmax_backend(Some("mps")),
                        HardmaxBackend::GpuWgpu
                    ));
                    assert!(matches!(
                        parse_attention_backend(Some("mps")),
                        AttentionBackend::GpuWgpu
                    ));
                }
                #[cfg(not(feature = "wgpu"))]
                panic!("runtime probe selected wgpu without the wgpu feature");
            }
            _ => {
                assert!(matches!(parse_backend(Some("mps")), MatmulBackend::CpuFaer));
                assert!(matches!(
                    parse_softmax_backend(Some("mps")),
                    SoftmaxBackend::Cpu
                ));
                assert!(matches!(
                    parse_hardmax_backend(Some("mps")),
                    HardmaxBackend::Cpu
                ));
                assert!(matches!(
                    parse_attention_backend(Some("mps")),
                    AttentionBackend::Cpu
                ));
            }
        }
    }

    #[test]
    fn init_backend_reports_mps_surrogate_readiness() {
        assert!(init_backend("mps").unwrap());
    }

    #[cfg(not(feature = "wgpu"))]
    #[test]
    fn init_backend_reports_wgpu_unavailable_without_feature() {
        assert!(!init_backend("wgpu").unwrap());
    }
}
