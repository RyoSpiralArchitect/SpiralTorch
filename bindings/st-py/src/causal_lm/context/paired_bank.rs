use super::{dimension, error, gain_value, hidden_row, role_label, step_radius, PyKeyedReadout};
use pyo3::prelude::*;
use pyo3::types::PyString;
use st_nn::causal_lm::{
    admit_paired_role_bank, propose_paired_role_bank_step_with_route_policy as propose_bank_step,
    propose_paired_role_common_step_with_route_policy as propose_common_step,
    CausalLmBoundRoleRoutePolicy, CausalLmPairedRoleDirection, CausalLmPairedRoleStepOptions,
    CausalLmRoleBankPair, CausalLmRoleSite,
};

type OwnedPair = (Py<PyKeyedReadout>, Py<PyKeyedReadout>, [usize; 2]);

struct BankInputs {
    handles: Vec<OwnedPair>,
    shared: Vec<f32>,
    role: Vec<f32>,
}

impl BankInputs {
    fn extract(
        pairs: &Bound<'_, PyAny>,
        reference: usize,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let count = pairs.len()?;
        admit_paired_role_bank(count, reference).map_err(error)?;
        let mut handles = Vec::with_capacity(count);
        for i in 0..count {
            let item = pairs.get_item(i)?;
            if item.len()? != 4 {
                return Err(error(
                    "each paired role bank entry needs two readouts and two token IDs",
                ));
            }
            let first: Py<PyKeyedReadout> = item.get_item(0)?.extract()?;
            let second: Py<PyKeyedReadout> = item.get_item(1)?.extract()?;
            let ids = [
                dimension(&item.get_item(2)?)?,
                dimension(&item.get_item(3)?)?,
            ];
            handles.push((first, second, ids));
        }
        let width = handles[reference].0.get().0.width();
        Ok(Self {
            handles,
            shared: hidden_row(shared, width, "shared cue")?,
            role: hidden_row(role, width, "role cue")?,
        })
    }

    fn pairs(&self) -> Vec<CausalLmRoleBankPair<'_>> {
        self.handles
            .iter()
            .map(|(a, b, tokens)| CausalLmRoleBankPair {
                first: &a.get().0,
                second: &b.get().0,
                tokens: *tokens,
            })
            .collect()
    }
}

/// Propose a role update on one pair and guard both margins on every pair in the bank.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, primary_index, shared, role, gain, *, site, max_distance, direction="common".to_owned(), route_policy="bank_wide".to_owned()), text_signature="(pairs, primary_index, shared, role, gain, *, site, max_distance, direction='common', route_policy='bank_wide')")]
pub(super) fn propose_paired_role_bank_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    primary_index: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = super::extract_role_label)] direction: String,
    #[pyo3(from_py_with = super::extract_role_label)] route_policy: String,
) -> PyResult<Py<PyAny>> {
    let policy = CausalLmBoundRoleRoutePolicy::from_name(&route_policy).map_err(error)?;
    let primary_index = dimension(primary_index)?;
    let max_distance = step_radius(max_distance)?;
    let options = CausalLmPairedRoleStepOptions {
        site: CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?,
        direction: CausalLmPairedRoleDirection::from_name(&direction).map_err(error)?,
        gain: gain_value(gain)?,
        max_distance,
    };
    let bank = BankInputs::extract(pairs, primary_index, shared, role)?;
    let report = py
        .detach(|| {
            propose_bank_step(
                &bank.pairs(),
                primary_index,
                &bank.shared,
                &bank.role,
                options,
                policy,
            )
        })
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
}

/// Find a common ascent ray in the bank and verify it on the stored readout.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_distance, route_policy="bank_wide".to_owned()), text_signature="(pairs, shared, role, gain, *, site, max_distance, route_policy='bank_wide')")]
pub(super) fn propose_paired_role_common_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = super::extract_role_label)] route_policy: String,
) -> PyResult<Py<PyAny>> {
    let policy = CausalLmBoundRoleRoutePolicy::from_name(&route_policy).map_err(error)?;
    let cap = step_radius(max_distance)?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BankInputs::extract(pairs, 0, shared, role)?;
    let report = py
        .detach(|| {
            propose_common_step(
                &bank.pairs(),
                &bank.shared,
                &bank.role,
                gain,
                site,
                cap,
                policy,
            )
        })
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
}
