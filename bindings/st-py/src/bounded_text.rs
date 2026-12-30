// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bound immutable Python text before abi3 materializes a full UTF-8 buffer.
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySlice, PyString};
pub(crate) fn text_bytes<'py>(
    s: &Bound<'py, PyString>,
    limit: usize,
    context: &'static str,
) -> PyResult<Bound<'py, PyBytes>> {
    let py = s.py();
    let ty = py.get_type::<PyString>();
    // Use the built-in descriptors, not arbitrary overrides on a str subclass.
    let n: usize = ty.call_method1("__len__", (s,))?.extract()?;
    let over = || pyo3::exceptions::PyValueError::new_err(format!("{context} exceeds byte budget"));
    if n > limit {
        return Err(over());
    }
    const CHUNK: usize = 16 * 1024;
    if n <= CHUNK.min(limit / 4) || ty.call_method1("isascii", (s,))?.extract::<bool>()? {
        return s.encode_utf8();
    }
    let chunk = |start: usize| {
        let slice = PySlice::new(py, start as isize, (start + CHUNK).min(n) as isize, 1);
        ty.call_method1("__getitem__", (s, slice))?
            .cast_into::<PyString>()?
            .encode_utf8()
    };
    let mut remaining = limit;
    for start in (0..n).step_by(CHUNK) {
        remaining = remaining
            .checked_sub(chunk(start)?.as_bytes().len())
            .ok_or_else(over)?;
    }
    // A single non-BMP character can make CPython reserve four bytes per code
    // point even in mostly ASCII text. Fill exactly the admitted UTF-8 length.
    PyBytes::new_with(py, limit - remaining, |out| {
        let mut offset = 0;
        for start in (0..n).step_by(CHUNK) {
            let part = chunk(start)?;
            let data = part.as_bytes();
            out[offset..offset + data.len()].copy_from_slice(data);
            offset += data.len();
        }
        Ok(())
    })
}
