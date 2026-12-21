use super::{
    dimension, error, gain_value, hidden_row, limit, reject_bool, role_label, step_radius, tokens,
    PyNativeCausalLm,
};
use crate::causal_lm::{checkpoint_error, session_input};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use st_nn::causal_lm::delegation::{
    DelegateGainConstraint, DelegationDirection, DelegationFit, GainCalibrationObjective,
    NativeCausalLmSpanBypassReference,
};
use st_nn::causal_lm::{
    CausalLmBoundRoleNllUpdate, CausalLmSourcePlaneObjective, CausalLmSourcePlanePolicy,
    CausalLmSourcePlaneScope, CausalLmSourcePlaneUpdate, CausalLmSuffixMassSearch,
};

#[path = "span_command_gate.rs"]
mod command_gate;

fn nll_plan(value: &Bound<'_, PyAny>) -> PyResult<CausalLmBoundRoleNllPlan> {
    let bytes = session_input::payload_with_limit(value, CausalLmBoundRoleNllPlan::MAX_JSON_BYTES)?;
    CausalLmBoundRoleNllPlan::from_json(bytes.as_bytes()).map_err(error)
}

fn nll_cases(
    value: &Bound<'_, PyAny>,
    plan: &CausalLmBoundRoleNllPlan,
) -> PyResult<Vec<Py<PyPreparedBoundRoleContinuation>>> {
    let n = value.len()?;
    plan.admit_case_count(n).map_err(error)?;
    (0..n).map(|i| Ok(value.get_item(i)?.extract()?)).collect()
}

type DelegationCases = (
    Vec<Py<PyPreparedBoundRoleContinuation>>,
    Vec<Py<PySpanBypassReference>>,
);
fn delegation_cases(
    copies: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
) -> PyResult<DelegationCases> {
    let count = references.len()?;
    let total = count
        .checked_add(copies.len()?)
        .ok_or_else(|| error("too many delegation cases"))?;
    if count == 0 || total > NativeCausalLmBoundRoleArtifact::MAX_SOURCE_RADIUS_CASES {
        return Err(error("invalid delegation case count"));
    }
    let c = radius_cases(copies)?;
    let r = (0..count)
        .map(|i| {
            Ok(references
                .get_item(i)?
                .extract::<Py<PySpanBypassReference>>()?)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((c, r))
}

fn radius_cases(
    continuations: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<PyPreparedBoundRoleContinuation>>> {
    let n = continuations.len()?;
    if !(1..=NativeCausalLmBoundRoleArtifact::MAX_SOURCE_RADIUS_CASES).contains(&n) {
        return Err(error("invalid source radius case count"));
    }
    (0..n)
        .map(|i| Ok(continuations.get_item(i)?.extract()?))
        .collect()
}

fn crossed_cases(
    continuations: &Bound<'_, PyAny>,
    ab_positive: &Bound<'_, PyAny>,
) -> PyResult<([Py<PyPreparedBoundRoleContinuation>; 4], Vec<usize>)> {
    if continuations.len()? != 4 {
        return Err(error("expected four crossed first cases"));
    }
    let case = |i: usize| -> PyResult<_> {
        Ok(continuations
            .get_item(i)?
            .extract::<Py<PyPreparedBoundRoleContinuation>>()?)
    };
    let handles = [case(0)?, case(1)?, case(2)?, case(3)?];
    let n = handles[0].get().0.first_prompt_token_count();
    if ab_positive.len()? != n {
        return Err(error("expected complete crossed first reference prompt"));
    }
    Ok((handles, tokens(ab_positive, n)?))
}

fn nll_update(
    py: Python<'_>,
    update: CausalLmBoundRoleNllUpdate,
) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
    let report = crate::json::json_to_py(py, &serde_json::to_value(update.report).map_err(error)?)?;
    Ok((report, update.artifact.map(PyBoundRoleArtifact)))
}

fn source_update(
    py: Python<'_>,
    step: CausalLmSourcePlaneUpdate,
) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
    Ok((
        crate::json::json_to_py(py, &serde_json::to_value(step.report).map_err(error)?)?,
        step.artifact.map(PyBoundRoleArtifact),
    ))
}

fn source_forms(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let n = value.len()?;
    CausalLmSourcePlaneObjective::admit_form_count(n).map_err(error)?;
    tokens(value, n)
}
use st_nn::causal_lm::{
    admit_paired_role_bank, prepare_paired_bound_role_origin_with_route_policy as prepare_origin,
    propose_paired_bound_role_backtracked_step as propose_backtracked,
    propose_paired_bound_role_common_step as propose,
    propose_paired_bound_role_controlled_step as propose_controlled,
    propose_paired_bound_role_refined_step as propose_refined, CausalLmBoundRoleContinuationPlan,
    CausalLmBoundRoleGenerationConfig, CausalLmBoundRoleNllPlan, CausalLmBoundRolePair,
    CausalLmBoundRoleReleaseBankPlan, CausalLmBoundRoleReleasePlan, CausalLmBoundRoleRoutePolicy,
    CausalLmRoleBacktrackOptions, CausalLmRoleBinding, CausalLmRoleDirectionFallback,
    CausalLmRoleSite, CausalLmTokenCueRoute, NativeCausalLm, NativeCausalLmBoundRoleArtifact,
    NativeCausalLmBoundRoleGenerator, NativeCausalLmBoundRoleOrigin, NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleReadout, NativeCausalLmBoundRoleRecovery, NativeCausalLmContext,
    NativeCausalLmPreparedBoundRoleContinuation, NativeCausalLmPreparedBoundRoleReleaseBank,
    MAX_BOUND_ROLE_AXES, MAX_ROLE_RADIUS_TRIALS,
};
use st_nn::causal_lm::{
    CausalLmBoundRoleContentContrast, CausalLmBoundRoleObjective,
    NativeCausalLmPreparedBoundRoleMatch,
};
use st_nn::causal_lm::{
    CausalLmBoundRoleRelease, CausalLmDecisionBasis, CausalLmDecisionLandmarkPlan,
    CausalLmDecisionScope,
};
use std::path::PathBuf;

fn continuation_release(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<CausalLmBoundRoleRelease>> {
    value
        .map(|json| {
            let bytes = session_input::payload_with_limit(
                json,
                CausalLmBoundRoleContinuationPlan::MAX_RELEASE_JSON_BYTES,
            )?;
            CausalLmBoundRoleContinuationPlan::release_from_json(bytes.as_bytes()).map_err(error)
        })
        .transpose()
}

fn objective(
    rival: Option<&Bound<'_, PyAny>>,
    objective: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<CausalLmBoundRoleObjective>> {
    if rival.is_some() && objective.is_some() {
        return Err(error("pass only one bound role objective"));
    }
    if let Some(value) = objective {
        let bytes =
            session_input::payload_with_limit(value, CausalLmBoundRoleObjective::MAX_JSON_BYTES)?;
        return CausalLmBoundRoleObjective::from_json(bytes.as_bytes())
            .map(Some)
            .map_err(error);
    }
    rival
        .map(competition)
        .transpose()
        .map(|r| r.map(CausalLmBoundRoleObjective::Rival))
}

fn competition(value: &Bound<'_, PyAny>) -> PyResult<st_nn::causal_lm::RivalCrossEntropy> {
    let bytes =
        session_input::payload_with_limit(value, CausalLmBoundRoleNllPlan::MAX_COMPETITION_BYTES)?;
    CausalLmBoundRoleNllPlan::competition_from_json(bytes.as_bytes()).map_err(error)
}

#[pyclass(
    name = "NativeCausalLmBoundRoleReadout",
    module = "spiraltorch",
    frozen
)]
pub(in crate::causal_lm) struct PyBoundRoleReadout(NativeCausalLmBoundRoleReadout);

pub(in crate::causal_lm) fn role_binding(
    bind_positions: &Bound<'_, PyAny>,
    axes: &Bound<'_, PyAny>,
) -> PyResult<CausalLmRoleBinding> {
    let n = axes.len()?;
    if !(1..=MAX_BOUND_ROLE_AXES).contains(&n) || bind_positions.len()? != 2 {
        return Err(error("bound role needs two positions and 1..=8 axes"));
    }
    Ok(CausalLmRoleBinding {
        axes: tokens(axes, n)?,
        positions: [
            dimension(&bind_positions.get_item(0)?)?,
            dimension(&bind_positions.get_item(1)?)?,
        ],
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::causal_lm) fn prepare(
    model: &PyNativeCausalLm,
    py: Python<'_>,
    path: &Bound<'_, PyString>,
    prompt_ids: &Bound<'_, PyAny>,
    position: &Bound<'_, PyAny>,
    positive_id: &Bound<'_, PyAny>,
    negative_id: &Bound<'_, PyAny>,
    bind_positions: &Bound<'_, PyAny>,
    axes: &Bound<'_, PyAny>,
    max_cache_values: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBoundRoleReadout> {
    let label = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
    let path = std::str::from_utf8(label.as_bytes()).map_err(error)?;
    let binding = role_binding(bind_positions, axes)?;
    let route = CausalLmTokenCueRoute {
        position: dimension(position)?,
        positive_id: dimension(positive_id)?,
        negative_id: dimension(negative_id)?,
    };
    let cap = limit(
        max_cache_values,
        NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
    )?;
    let ids = model
        .inner
        .bound_role_readout_input_count(path, prompt_ids.len()?, cap, route, &binding)
        .map_err(error)?;
    let ids = tokens(prompt_ids, ids)?;
    py.detach(|| {
        model
            .inner
            .prepare_bound_role_readout(path, &ids, cap, route, binding)
    })
    .map(PyBoundRoleReadout)
    .map_err(error)
}

#[pyclass(name = "NativeCausalLmBoundRolePrefix", module = "spiraltorch", frozen)]
pub(in crate::causal_lm) struct PyBoundRolePrefix(NativeCausalLmBoundRolePrefix);

#[pyclass(
    name = "NativeCausalLmPositionedRoleProbe",
    module = "spiraltorch",
    frozen
)]
struct PyPositionedRoleProbe(st_nn::causal_lm::NativeCausalLmPositionedRoleProbe);

#[pymethods]
impl PyPositionedRoleProbe {
    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    fn role_logits(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
    ) -> PyResult<Vec<f32>> {
        let a = &artifact.0;
        py.detach(|| self.0.role_logits(a)).map_err(error)
    }
}

fn index_pair(v: &Bound<'_, PyAny>) -> PyResult<[usize; 2]> {
    if v.len()? != 2 {
        return Err(error("expected a pair of two indices"));
    }
    Ok([dimension(&v.get_item(0)?)?, dimension(&v.get_item(1)?)?])
}
#[pyclass(
    name = "NativeCausalLmSuffixKeySwapPair",
    module = "spiraltorch",
    frozen
)]
struct PySuffixKeySwapPair(std::sync::Arc<st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair>);
#[pymethods]
impl PySuffixKeySwapPair {
    #[getter]
    fn preparation_ids(&self) -> (String, String) {
        let [a, b] = self.0.preparation_ids();
        (a.to_owned(), b.to_owned())
    }

    fn role_logits(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let a = &artifact.0;
        let [left, right] = py.detach(|| self.0.role_logits(a)).map_err(error)?;
        Ok((left, right))
    }
}

/// Two next-token observations of one wire, in left/right order.
#[pyclass(
    name = "NativeCausalLmSuffixPositionPair",
    module = "spiraltorch",
    frozen
)]
struct PySuffixPositionPair(st_nn::causal_lm::NativeCausalLmSuffixPositionPair);

#[pymethods]
impl PySuffixPositionPair {
    #[getter]
    fn prompt_id(&self) -> &str {
        self.0.prompt_id()
    }

    fn role_logits(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let a = &artifact.0;
        let [left, right] = py.detach(|| self.0.role_logits(a)).map_err(error)?;
        Ok((left, right))
    }

    /// Inspect full-CE tap gradients (ascent sign) without training or changing the cursor.
    fn observe_credit(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
    ) -> PyResult<Py<PyAny>> {
        let a = &artifact.0;
        let credit = py.detach(|| self.0.observe_credit(a)).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(credit).map_err(error)?)
    }
}

pub(in crate::causal_lm) fn prepare_prefix(
    model: &PyNativeCausalLm,
    py: Python<'_>,
    path: &Bound<'_, PyString>,
    prompt_ids: &Bound<'_, PyAny>,
    bind_positions: &Bound<'_, PyAny>,
    axes: &Bound<'_, PyAny>,
    max_cache_values: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBoundRolePrefix> {
    let label = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
    let path = std::str::from_utf8(label.as_bytes()).map_err(error)?;
    let binding = role_binding(bind_positions, axes)?;
    let cap = limit(
        max_cache_values,
        NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
    )?;
    let ids = model
        .inner
        .bound_role_prefix_input_count(path, prompt_ids.len()?, cap, &binding)
        .map_err(error)?;
    let ids = tokens(prompt_ids, ids)?;
    py.detach(|| {
        model
            .inner
            .prepare_bound_role_prefix(path, &ids, cap, binding)
    })
    .map(PyBoundRolePrefix)
    .map_err(error)
}

#[pymethods]
impl PyBoundRolePrefix {
    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_count()
    }

    #[getter]
    fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[pyo3(signature=(suffix_ids, *, position))]
    fn bind_suffix_from_prefix_keys(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
    ) -> PyResult<PyBoundRoleReadout> {
        let pos = dimension(position)?;
        let n = suffix_ids.len()?;
        self.0.prefix_key_route(n, pos).map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.bind_suffix_from_prefix_keys(&ids, pos))
            .map(PyBoundRoleReadout)
            .map_err(error)
    }
    /// The route position is absolute in the combined prefix and suffix.
    #[pyo3(signature=(suffix_ids, *, position, positive_id, negative_id))]
    fn bind_suffix(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
    ) -> PyResult<PyBoundRoleReadout> {
        let route = CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?, route)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.bind_suffix(&ids, route))
            .map(PyBoundRoleReadout)
            .map_err(error)
    }

    #[pyo3(signature=(suffix_ids, position_ids, *, position, positive_id, negative_id))]
    fn probe_suffix_positions(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        position_ids: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
    ) -> PyResult<PyPositionedRoleProbe> {
        let route = CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?, route)
            .map_err(error)?;
        if position_ids.len()? != n {
            return Err(error("suffix requires one position per token"));
        }
        let ids = tokens(suffix_ids, n)?;
        let positions = tokens(position_ids, n)?;
        py.detach(|| self.0.probe_suffix_positions(&ids, &positions, route))
            .map(PyPositionedRoleProbe)
            .map_err(error)
    }

    #[pyo3(signature=(suffix_ids,key_offsets,value_slots,targets,*,position,positive_id,negative_id))]
    fn prepare_suffix_key_swap_pair(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        key_offsets: &Bound<'_, PyAny>,
        value_slots: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
    ) -> PyResult<PySuffixKeySwapPair> {
        let route = CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        let keys = index_pair(key_offsets)?;
        let slots = index_pair(value_slots)?;
        let targets = index_pair(targets)?;
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?, route)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            self.0
                .prepare_suffix_key_swap_pair(&ids, route, keys, slots, targets)
        })
        .map(|p| PySuffixKeySwapPair(std::sync::Arc::new(p)))
        .map_err(error)
    }
    #[pyo3(signature=(suffix_ids,value_slots,targets,*,position,positive_id,negative_id))]
    fn prepare_observed_suffix_key_swap_pair(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        value_slots: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
    ) -> PyResult<PySuffixKeySwapPair> {
        let route = CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        let slots = index_pair(value_slots)?;
        let targets = index_pair(targets)?;
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?, route)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            self.0
                .prepare_observed_suffix_key_swap_pair(&ids, route, slots, targets)
        })
        .map(|p| PySuffixKeySwapPair(std::sync::Arc::new(p)))
        .map_err(error)
    }
    #[pyo3(signature=(suffix_ids, left_positions, right_positions, target_id, *, position, positive_id, negative_id))]
    fn prepare_suffix_position_pair(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        left_positions: &Bound<'_, PyAny>,
        right_positions: &Bound<'_, PyAny>,
        target_id: &Bound<'_, PyAny>,
        position: &Bound<'_, PyAny>,
        positive_id: &Bound<'_, PyAny>,
        negative_id: &Bound<'_, PyAny>,
    ) -> PyResult<PySuffixPositionPair> {
        let route = CausalLmTokenCueRoute {
            position: dimension(position)?,
            positive_id: dimension(positive_id)?,
            negative_id: dimension(negative_id)?,
        };
        let target = dimension(target_id)?;
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?, route)
            .map_err(error)?;
        if left_positions.len()? != n || right_positions.len()? != n {
            return Err(error("both views require one position per token"));
        }
        let ids = tokens(suffix_ids, n)?;
        let left = tokens(left_positions, n)?;
        let right = tokens(right_positions, n)?;
        py.detach(|| {
            self.0
                .prepare_suffix_position_pair(&ids, &left, &right, route, target)
        })
        .map(PySuffixPositionPair)
        .map_err(error)
    }
}

#[pymethods]
impl PyBoundRoleReadout {
    fn observed_suffix_bound_keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let report = self.0.observed_suffix_bound_keys().map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
    fn prepare_continuation(
        &self,
        py: Python<'_>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<PyPreparedBoundRoleContinuation> {
        let bytes = session_input::payload_with_limit(
            plan_json,
            CausalLmBoundRoleContinuationPlan::MAX_JSON_BYTES,
        )?;
        let plan = CausalLmBoundRoleContinuationPlan::from_json(bytes.as_bytes()).map_err(error)?;
        py.detach(|| self.0.prepare_continuation(&plan))
            .map(PyPreparedBoundRoleContinuation)
            .map_err(error)
    }

    #[getter]
    fn width(&self) -> usize {
        self.0.width()
    }

    #[getter]
    fn role_values(&self) -> usize {
        self.0.role_values()
    }

    #[getter]
    fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }

    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = self
            .0
            .suffix_input_count(suffix_ids.len()?)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }

    /// Share the prepared decoder state with the observed positions reversed.
    fn reversed_binding(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.reversed_binding())
            .map(Self)
            .map_err(error)
    }

    /// Seal two companion slots from the cached origin; no future token IDs are accepted.
    #[pyo3(signature=(prompt_ids, positions, *, key_decision, apply_decision))]
    fn observe_companions(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        key_decision: &Bound<'_, PyAny>,
        apply_decision: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let positions = tokens(positions, 2)?;
        let key = dimension(key_decision)?;
        let apply = dimension(apply_decision)?;
        let ids = tokens(prompt_ids, self.0.token_count())?;
        py.detach(|| {
            self.0
                .observe_companions(&ids, [positions[0], positions[1]], key, apply)
        })
        .map(Self)
        .map_err(error)
    }

    #[pyo3(signature=(shared, role, gain, *, site))]
    fn role_logits(
        &self,
        py: Python<'_>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        site: &Bound<'_, PyString>,
    ) -> PyResult<Vec<f32>> {
        let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
        let gain = gain_value(gain)?;
        let b = hidden_row(shared, self.width(), "shared cue")?;
        let m = hidden_row(role, self.role_values(), "role matrix")?;
        py.detach(|| self.0.role_logits(&b, &m, gain, site))
            .map_err(error)
    }
}

#[pyclass(
    name = "NativeCausalLmPreparedBoundRoleContinuation",
    module = "spiraltorch",
    frozen
)]
struct PyPreparedBoundRoleContinuation(NativeCausalLmPreparedBoundRoleContinuation);

#[pyclass(
    name = "NativeCausalLmSpanBypassReference",
    module = "spiraltorch",
    frozen
)]
struct PySpanBypassReference(NativeCausalLmSpanBypassReference);

#[pymethods]
impl PySpanBypassReference {
    #[getter]
    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(py, &serde_json::to_value(self.0.report()).map_err(error)?)
    }
}

#[pymethods]
impl PyPreparedBoundRoleContinuation {
    #[getter]
    fn training_example_id(&self) -> &str {
        self.0.training_example_id()
    }

    #[getter]
    fn preparation_id(&self) -> &str {
        self.0.preparation_id()
    }

    #[getter]
    fn target_count(&self) -> usize {
        self.0.target_count()
    }

    #[pyo3(signature=(artifact, *, role_release_json=None, competition_json=None, objective_json=None))]
    fn score(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        role_release_json: Option<&Bound<'_, PyAny>>,
        competition_json: Option<&Bound<'_, PyAny>>,
        objective_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let release = continuation_release(role_release_json)?;
        let artifact = &artifact.0;
        let recipe = objective(competition_json, objective_json)?;
        let report = py
            .detach(|| self.0.score_with_objective(artifact, release, recipe))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Raw per-decision ascent gradients at the supplied role, without an optimizer step.
    #[pyo3(signature=(artifact, competition_json, *, role_release_json=None))]
    fn decision_gradient_components(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        competition_json: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let r = competition(competition_json)?;
        let release = continuation_release(role_release_json)?;
        let a = &artifact.0;
        let report = py
            .detach(|| self.0.decision_gradient_components(a, r, release))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Independent finite trials, not optimizer-admitted updates.
    #[pyo3(signature=(artifact, decision, competition_json, *, max_distance, role_release_json=None))]
    fn decision_gradient_trials<'py>(
        &self,
        py: Python<'py>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        competition_json: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let i = dimension(decision)?;
        let r = competition(competition_json)?;
        let release = continuation_release(role_release_json)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let a = &artifact.0;
        let Some(trials) = py
            .detach(|| self.0.decision_gradient_trials(a, i, r, release, d))
            .map_err(error)?
        else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        for (name, trial) in trials.into_named() {
            out.set_item(name, Py::new(py, PyBoundRoleArtifact(trial))?)?;
        }
        Ok(Some(out))
    }

    /// Train on a two-token continuation, protecting the ordinary update by default.
    #[pyo3(signature=(artifact, competition_json, *, max_distance, policy="baseline_protected", role_release_json=None))]
    fn propose_successor_credit(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        competition_json: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        policy: &str,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let r = competition(competition_json)?;
        let policy =
            st_nn::causal_lm::CausalLmSuccessorCreditPolicy::from_name(policy).map_err(error)?;
        let release = continuation_release(role_release_json)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let a = &artifact.0;
        let step = py
            .detach(|| self.0.propose_successor_credit(a, r, policy, release, d))
            .map_err(error)?;
        let report =
            crate::json::json_to_py(py, &serde_json::to_value(step.report).map_err(error)?)?;
        Ok((report, step.artifact.map(PyBoundRoleArtifact)))
    }

    /// Both witnesses can veto a source-protected step; neither supplies a gradient.
    #[pyo3(signature=(artifact, left, right, competition_json, *, max_distance, role_release_json=None))]
    fn propose_witnessed_successor_credit(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        left: PyRef<'_, PyPreparedBoundRoleContinuation>,
        right: PyRef<'_, PyPreparedBoundRoleContinuation>,
        competition_json: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let r = competition(competition_json)?;
        let release = continuation_release(role_release_json)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let (a, l, h) = (&artifact.0, &left.0, &right.0);
        let u = py
            .detach(|| {
                self.0
                    .propose_witnessed_successor_credit(a, [l, h], r, release, d)
            })
            .map_err(error)?;
        let report = crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?;
        Ok((report, u.artifact.map(PyBoundRoleArtifact)))
    }

    /// Propose two sequential, immutable steps. Only a completed doublet returns a final role.
    fn propose_role_doublet(
        &self,
        py: Python<'_>,
        other: PyRef<'_, PyPreparedBoundRoleContinuation>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        use st_nn::causal_lm::CausalLmRoleDoubletPlan as Plan;
        let bytes = session_input::payload_with_limit(plan_json, Plan::MAX_JSON_BYTES)?;
        let plan = Plan::from_json(bytes.as_bytes()).map_err(error)?;
        let (b, a) = (&other.0, &artifact.0);
        let u = py
            .detach(|| self.0.propose_role_doublet(b, a, &plan))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(PyBoundRoleArtifact),
        ))
    }

    #[pyo3(signature=(origin, trial, decision, *, role_release_json=None))]
    fn compare_decision_rivals(
        &self,
        py: Python<'_>,
        origin: PyRef<'_, PyBoundRoleArtifact>,
        trial: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let i = dimension(decision)?;
        let release = continuation_release(role_release_json)?;
        let (a, b) = (&origin.0, &trial.0);
        let report = py
            .detach(|| self.0.compare_decision_rivals(a, b, i, release))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    #[pyo3(signature=(artifact, decision, *, role_release_json=None))]
    fn decision_logits(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let i = dimension(decision)?;
        let release = continuation_release(role_release_json)?;
        let a = &artifact.0;
        py.detach(|| self.0.decision_logits(a, i, release))
            .map_err(error)
    }

    #[pyo3(signature=(artifact, decision, *, role_release_json=None))]
    fn score_decision(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let i = dimension(decision)?;
        let release = continuation_release(role_release_json)?;
        let a = &artifact.0;
        let report = py
            .detach(|| self.0.score_decision(a, i, release))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    #[pyo3(signature=(artifact, decision, *, max_distance, role_release_json=None))]
    fn propose_decision_landmark_step(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let i = dimension(decision)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let release = continuation_release(role_release_json)?;
        let a = &artifact.0;
        let step = py
            .detach(|| self.0.propose_decision_landmark_step(a, i, release, d))
            .map_err(error)?;
        let report =
            crate::json::json_to_py(py, &serde_json::to_value(step.report).map_err(error)?)?;
        Ok((report, step.artifact.map(PyBoundRoleArtifact)))
    }
    #[pyo3(signature=(artifact, forms, *, objective="full", role_release_json=None))]
    fn score_source_plane(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        forms: &Bound<'_, PyAny>,
        objective: &str,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let ids = source_forms(forms)?;
        let r = continuation_release(role_release_json)?;
        let o = CausalLmSourcePlaneObjective::from_name(objective).map_err(error)?;
        let a = &artifact.0;
        let score = py
            .detach(|| self.0.score_source_plane(a, &ids, o, r))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(score).map_err(error)?)
    }
    #[pyo3(signature=(artifact, forms, *, objective="full", max_distance, role_release_json=None))]
    fn propose_source_plane_step(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        forms: &Bound<'_, PyAny>,
        objective: &str,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let ids = source_forms(forms)?;
        let r = continuation_release(role_release_json)?;
        let o = CausalLmSourcePlaneObjective::from_name(objective).map_err(error)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let a = &artifact.0;
        let step = py
            .detach(|| self.0.propose_source_plane_step(a, &ids, o, r, d))
            .map_err(error)?;
        source_update(py, step)
    }
    #[pyo3(signature=(artifact, forms, *, max_distance, role_release_json=None))]
    fn propose_source_plane_alternatives<'py>(
        &self,
        py: Python<'py>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        forms: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ids = source_forms(forms)?;
        let release = continuation_release(role_release_json)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let a = &artifact.0;
        let steps = py
            .detach(|| {
                self.0
                    .propose_source_plane_alternatives(a, &ids, release, d)
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        for step in steps {
            out.set_item(
                step.report.before.objective.as_str(),
                source_update(py, step)?,
            )?;
        }
        Ok(out)
    }
    #[pyo3(signature=(other,artifact,decision,*,mix,role_release_json=None))]
    fn score_centered_decision_pair(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Self>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let i = dimension(decision)?;
        reject_bool(mix)?;
        let m = mix.extract()?;
        let r = continuation_release(role_release_json)?;
        let (b, a) = (&other.0, &artifact.0);
        let s = py
            .detach(|| self.0.score_centered_decision_pair(b, a, i, r, m))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(s).map_err(error)?)
    }
    #[pyo3(signature=(other,artifact,decision,*,mix,max_distance,role_release_json=None))]
    fn propose_centered_decision_pair(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Self>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        decision: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        role_release_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        let i = dimension(decision)?;
        reject_bool(mix)?;
        reject_bool(max_distance)?;
        let (m, d) = (mix.extract()?, max_distance.extract()?);
        let r = continuation_release(role_release_json)?;
        let (b, a) = (&other.0, &artifact.0);
        let s = py
            .detach(|| self.0.propose_centered_decision_pair(b, a, i, r, m, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(s.report).map_err(error)?)?,
            s.artifact.map(PyBoundRoleArtifact),
        ))
    }
}

type OwnedPair = (Py<PyBoundRoleReadout>, Py<PyBoundRoleReadout>, [usize; 2]);

struct BoundBankInputs {
    handles: Vec<OwnedPair>,
    shared: Vec<f32>,
    role: Vec<f32>,
}

impl BoundBankInputs {
    fn extract(
        pairs: &Bound<'_, PyAny>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        gradient_limit: Option<usize>,
    ) -> PyResult<Self> {
        let count = pairs.len()?;
        admit_paired_role_bank(count, 0).map_err(error)?;
        let mut handles = Vec::with_capacity(count);
        for i in 0..count {
            let row = pairs.get_item(i)?;
            if row.len()? != 4 {
                return Err(error(
                    "bound role bank entries need two readouts and two token IDs",
                ));
            }
            let a: Py<PyBoundRoleReadout> = row.get_item(0)?.extract()?;
            let b: Py<PyBoundRoleReadout> = row.get_item(1)?.extract()?;
            let ids = [dimension(&row.get_item(2)?)?, dimension(&row.get_item(3)?)?];
            handles.push((a, b, ids));
        }
        let p = handles[0].0.get();
        if let Some(limit) = gradient_limit {
            NativeCausalLmBoundRoleOrigin::admit_gradient_values(count, p.role_values(), limit)
                .map_err(error)?;
        }
        let shared = hidden_row(shared, p.width(), "shared cue")?;
        let role = hidden_row(role, p.role_values(), "role matrix")?;
        Ok(Self {
            handles,
            shared,
            role,
        })
    }

    fn pairs(&self) -> Vec<CausalLmBoundRolePair<'_>> {
        self.handles
            .iter()
            .map(|(a, b, ids)| CausalLmBoundRolePair {
                first: &a.get().0,
                second: &b.get().0,
                tokens: *ids,
            })
            .collect()
    }
}

fn backtrack_options(
    max_distance: &Bound<'_, PyAny>,
    max_trials: &Bound<'_, PyAny>,
) -> PyResult<CausalLmRoleBacktrackOptions> {
    reject_bool(max_distance)?;
    let options = CausalLmRoleBacktrackOptions {
        max_distance: max_distance.extract()?,
        max_trials: dimension(max_trials)?,
    };
    options.validate().map_err(error)?;
    Ok(options)
}

fn fallback_policy(
    kind: &Bound<'_, PyString>,
    budget: &Bound<'_, PyAny>,
    capture_vectors: bool,
) -> PyResult<CausalLmRoleDirectionFallback> {
    use CausalLmRoleDirectionFallback as Policy;
    let budget = dimension(budget)?;
    let fallback = match role_label(kind)?.as_str() {
        "none" if budget == 0 && !capture_vectors => Policy::None,
        "none" => {
            return Err(error(
                "no fallback requires budget zero and no vector capture",
            ))
        }
        "extend_search" if !capture_vectors => Policy::ExtendSearch {
            max_extra_steps: budget,
        },
        "extend_search" => return Err(error("vector capture requires refine_face")),
        "refine_face" => Policy::RefineFace {
            max_corrections: budget,
            capture_vectors,
        },
        _ => {
            return Err(error(
                "role fallback must be none, extend_search or refine_face",
            ))
        }
    };
    fallback.validate().map_err(error)?;
    Ok(fallback)
}

#[pyclass(
    name = "NativeCausalLmBoundRoleArtifact",
    module = "spiraltorch",
    frozen
)]
struct PyBoundRoleArtifact(NativeCausalLmBoundRoleArtifact);

#[pyclass(
    name = "NativeCausalLmPreparedBoundRoleMatch",
    module = "spiraltorch",
    frozen
)]
struct PyPreparedBoundRoleMatch(NativeCausalLmPreparedBoundRoleMatch);

#[pymethods]
impl PyPreparedBoundRoleMatch {
    #[getter]
    fn preparation_id(&self) -> &str {
        self.0.preparation_id()
    }

    #[pyo3(signature=(artifact, *, mix))]
    fn score(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        mix: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        reject_bool(mix)?;
        let m = mix.extract()?;
        let a = &artifact.0;
        let r = py.detach(|| self.0.score(a, m)).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }

    #[pyo3(signature=(artifact, *, mix, max_distance))]
    fn propose(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        mix: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        reject_bool(mix)?;
        reject_bool(max_distance)?;
        let (m, d) = (mix.extract()?, max_distance.extract()?);
        let a = &artifact.0;
        let r = py.detach(|| self.0.propose(a, m, d)).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(r.report).map_err(error)?)?,
            r.artifact.map(PyBoundRoleArtifact),
        ))
    }
}

#[pyclass(
    name = "NativeCausalLmPreparedBoundRoleReleaseBank",
    module = "spiraltorch",
    frozen
)]
struct PyPreparedReleaseBank(NativeCausalLmPreparedBoundRoleReleaseBank);

#[pymethods]
impl PyPreparedReleaseBank {
    #[getter]
    fn case_count(&self) -> usize {
        self.0.case_count()
    }

    #[pyo3(signature=(artifact, *, max_distance))]
    fn propose(
        &self,
        py: Python<'_>,
        artifact: PyRef<'_, PyBoundRoleArtifact>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<PyBoundRoleArtifact>)> {
        reject_bool(max_distance)?;
        let distance = max_distance.extract()?;
        let artifact = &artifact.0;
        let update = py
            .detach(|| self.0.propose(artifact, distance))
            .map_err(error)?;
        let report =
            crate::json::json_to_py(py, &serde_json::to_value(update.report).map_err(error)?)?;
        Ok((report, update.artifact.map(PyBoundRoleArtifact)))
    }
}

type SwapHandles = Vec<std::sync::Arc<st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair>>;
type SwapInputs = (f64, f64, Option<Vec<usize>>, SwapHandles);
fn key_swap_inputs(
    pairs: &Bound<'_, PyAny>,
    max_distance: &Bound<'_, PyAny>,
    strength: &Bound<'_, PyAny>,
    right_order: Option<&Bound<'_, PyAny>>,
) -> PyResult<SwapInputs> {
    reject_bool(max_distance)?;
    reject_bool(strength)?;
    let (d, s) = (max_distance.extract()?, strength.extract()?);
    let (order, hs) = swap_bank(pairs, right_order)?;
    Ok((d, s, order, hs))
}
fn swap_bank(
    pairs: &Bound<'_, PyAny>,
    right_order: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<Vec<usize>>, SwapHandles)> {
    let n = pairs.len()?;
    if !(1..=st_nn::causal_lm::NativeCausalLmSuffixKeySwapPair::MAX_PAIRS).contains(&n) {
        return Err(error("invalid key swap pair count"));
    }
    let order = right_order
        .map(|v| {
            if v.len()? != n {
                return Err(error("wrong right order length"));
            }
            tokens(v, n)
        })
        .transpose()?;
    let hs = (0..n)
        .map(|i| {
            let p = pairs.get_item(i)?.extract::<Py<PySuffixKeySwapPair>>()?;
            Ok(std::sync::Arc::clone(&p.get().0))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((order, hs))
}
#[pyclass(name = "NativeCausalLmSuffixCeTrack", module = "spiraltorch")]
struct PySuffixCeTrack(st_nn::causal_lm::NativeCausalLmSuffixCeTrack);
#[pymethods]
impl PySuffixCeTrack {
    #[getter]
    fn attempts(&self) -> u32 {
        self.0.attempts()
    }
    #[getter]
    fn committed_steps(&self) -> u32 {
        self.0.committed_steps()
    }
    #[getter]
    fn finished(&self) -> bool {
        self.0.finished()
    }
    #[getter]
    fn checkpoint_id(&self) -> &str {
        self.0.checkpoint_id()
    }
    fn student_artifact(&self) -> PyBoundRoleArtifact {
        PyBoundRoleArtifact(self.0.student().clone())
    }
    fn reference_artifact(&self) -> PyBoundRoleArtifact {
        PyBoundRoleArtifact(self.0.reference().clone())
    }
    fn advance(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = py.detach(|| self.0.advance()).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    fn replay_to_checkpoint(
        &mut self,
        py: Python<'_>,
        attempts: &Bound<'_, PyAny>,
        expected_id: &str,
    ) -> PyResult<()> {
        let n = u32::try_from(dimension(attempts)?).map_err(error)?;
        py.detach(|| self.0.replay_to_checkpoint(n, expected_id))
            .map_err(error)
    }
}
impl PyBoundRoleArtifact {
    fn key_swap_dispatch(
        &self,
        guarded: Option<CausalLmSuffixMassSearch>,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let (d, s, order, hs) = key_swap_inputs(pairs, max_distance, strength, right_order)?;
        let rows = hs.iter().map(std::sync::Arc::as_ref).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                if let Some(policy) = guarded {
                    self.0
                        .propose_suffix_mass_search_step(&rows, d, s, policy, order.as_deref())
                } else {
                    self.0
                        .propose_suffix_key_swap_step(&rows, d, s, order.as_deref())
                }
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
}

#[pymethods]
impl PyBoundRoleArtifact {
    /// Pair this selector head with a compatible span-output update. No selector is rewritten.
    fn bind_span_tap_update(
        &self,
        py: Python<'_>,
        updated: &Self,
    ) -> PyResult<PySpanTapDeployment> {
        py.detach(|| self.0.bind_span_tap_update(&updated.0))
            .map(PySpanTapDeployment)
            .map_err(error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(model,path,plan,*,boundary_id,max_prefix_tokens,max_query_tokens))]
    fn fit_span_key_selector(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_prefix_tokens: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanKeySelector> {
        use st_nn::causal_lm::{CausalLmSpanInventoryPolicy, CausalLmSpanKeyFitPlan};
        let site = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(site.as_bytes()).map_err(error)?;
        let data = session_input::payload_with_limit(plan, CausalLmSpanKeyFitPlan::MAX_BYTES)?;
        let policy = CausalLmSpanInventoryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_prefix_tokens: dimension(max_prefix_tokens)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let bytes = data.as_bytes();
        py.detach(|| {
            self.0.fit_span_key_selector(
                &model.inner,
                site,
                policy,
                &CausalLmSpanKeyFitPlan::from_json(bytes)?,
            )
        })
        .map(PySpanKeySelector)
        .map_err(error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(model,path,prefix_tokens,suffix_tokens,*,max_new_tokens,boundary_id,max_query_tokens))]
    fn span_query_cache_requirement(
        &self,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        prefix_tokens: &Bound<'_, PyAny>,
        suffix_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let label = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(label.as_bytes()).map_err(error)?;
        self.0
            .span_query_cache_requirement(
                &model.inner,
                site,
                dimension(prefix_tokens)?,
                dimension(suffix_tokens)?,
                dimension(max_new_tokens)?,
                st_nn::causal_lm::CausalLmSpanQueryPolicy {
                    boundary_id: dimension(boundary_id)?,
                    max_query_tokens: dimension(max_query_tokens)?,
                },
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(model,path,prefix_tokens,suffix_tokens,*,max_new_tokens,boundary_id,max_prefix_tokens,max_query_tokens))]
    fn span_inventory_cache_requirement(
        &self,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        prefix_tokens: &Bound<'_, PyAny>,
        suffix_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_prefix_tokens: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let label = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(label.as_bytes()).map_err(error)?;
        let policy = st_nn::causal_lm::CausalLmSpanInventoryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_prefix_tokens: dimension(max_prefix_tokens)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        self.0
            .span_inventory_cache_requirement(
                &model.inner,
                site,
                dimension(prefix_tokens)?,
                dimension(suffix_tokens)?,
                dimension(max_new_tokens)?,
                policy,
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(model,path,prefix_ids,*,boundary_id,max_prefix_tokens,max_query_tokens,max_cache_values=None))]
    fn prepare_span_inventory(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        prefix_ids: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_prefix_tokens: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySpanInventory> {
        let label = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(label.as_bytes()).map_err(error)?;
        let cap = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let policy = st_nn::causal_lm::CausalLmSpanInventoryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_prefix_tokens: dimension(max_prefix_tokens)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let n = self
            .0
            .span_inventory_input_count(&model.inner, site, prefix_ids.len()?, cap, policy)
            .map_err(error)?;
        let ids = tokens(prefix_ids, n)?;
        py.detach(|| {
            self.0
                .prepare_span_inventory(&model.inner, site, &ids, cap, policy)
        })
        .map(PySpanInventory)
        .map_err(error)
    }
    #[pyo3(signature=(inventory,suffix_ids,*,max_new_tokens))]
    fn inventory_query_generator(
        &self,
        py: Python<'_>,
        inventory: &PySpanInventory,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .inventory_query_input_count(&inventory.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.inventory_query_generator(&inventory.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
    #[pyo3(signature=(prefix, suffix_ids, *, boundary_id, max_query_tokens, max_new_tokens))]
    fn span_query_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        boundary_id: &Bound<'_, PyAny>,
        max_query_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let policy = st_nn::causal_lm::CausalLmSpanQueryPolicy {
            boundary_id: dimension(boundary_id)?,
            max_query_tokens: dimension(max_query_tokens)?,
        };
        let horizon = dimension(max_new_tokens)?;
        let n = self
            .0
            .span_query_input_count(&prefix.0, suffix_ids.len()?, policy, horizon)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            self.0
                .span_query_generator(&prefix.0, &ids, policy, horizon)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(low, high, low_ids, high_ids, *, low_target, high_target))]
    fn prepare_matched_contrast(
        &self,
        py: Python<'_>,
        low: PyRef<'_, PyBoundRoleReadout>,
        high: PyRef<'_, PyBoundRoleReadout>,
        low_ids: &Bound<'_, PyAny>,
        high_ids: &Bound<'_, PyAny>,
        low_target: &Bound<'_, PyAny>,
        high_target: &Bound<'_, PyAny>,
    ) -> PyResult<PyPreparedBoundRoleMatch> {
        let (a, b) = (&low.0, &high.0);
        let n = a.token_count();
        if n != b.token_count() || low_ids.len()? != n || high_ids.len()? != n {
            return Err(error("matched prefixes require equal admitted lengths"));
        }
        let t = [dimension(low_target)?, dimension(high_target)?];
        let (x, y) = (tokens(low_ids, n)?, tokens(high_ids, n)?);
        py.detach(|| self.0.prepare_matched_contrast(a, b, &x, &y, t))
            .map(PyPreparedBoundRoleMatch)
            .map_err(error)
    }

    fn role_distance_to(&self, py: Python<'_>, endpoint: PyRef<'_, Self>) -> PyResult<f64> {
        let other = &endpoint.0;
        py.detach(|| self.0.role_distance_to(other)).map_err(error)
    }

    #[pyo3(signature=(endpoint, *, max_distance))]
    fn role_toward(
        &self,
        py: Python<'_>,
        endpoint: PyRef<'_, Self>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(max_distance)?;
        let radius = max_distance.extract()?;
        let other = &endpoint.0;
        py.detach(|| self.0.role_toward(other, radius))
            .map(Self)
            .map_err(error)
    }

    fn with_decision_landmarks(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let bytes = session_input::payload_with_limit(
            plan_json,
            CausalLmDecisionLandmarkPlan::MAX_JSON_BYTES,
        )?;
        let plan = CausalLmDecisionLandmarkPlan::from_json(bytes.as_bytes()).map_err(error)?;
        let n = continuations.len()?;
        if !(2..=CausalLmDecisionLandmarkPlan::MAX_LANDMARKS).contains(&n) {
            return Err(error("need 2..=8 landmark continuations"));
        }
        let handles = (0..n)
            .map(|i| -> PyResult<Py<PyPreparedBoundRoleContinuation>> {
                Ok(continuations.get_item(i)?.extract()?)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        py.detach(|| self.0.with_decision_landmarks(&cases, plan))
            .map(Self)
            .map_err(error)
    }
    fn with_decision_landmark_policy(
        &self,
        py: Python<'_>,
        basis: &str,
        scope: &str,
    ) -> PyResult<Self> {
        let basis = CausalLmDecisionBasis::from_name(basis).map_err(error)?;
        let scope = CausalLmDecisionScope::from_name(scope).map_err(error)?;
        py.detach(|| self.0.with_decision_landmark_policy(basis, scope))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn source_plane_gains(&self) -> Option<(f32, f32)> {
        self.0.source_plane_gains().map(|[c, r]| (c, r))
    }
    #[getter]
    fn source_plane_scope(&self) -> Option<&'static str> {
        self.0
            .source_plane_scope()
            .map(CausalLmSourcePlaneScope::as_str)
    }
    fn with_source_plane_scale(&self, py: Python<'_>, factor: &Bound<'_, PyAny>) -> PyResult<Self> {
        reject_bool(factor)?;
        let v = factor.extract()?;
        py.detach(|| self.0.with_source_plane_scale(v))
            .map(Self)
            .map_err(error)
    }
    fn with_source_plane_scope(&self, py: Python<'_>, scope: &str) -> PyResult<Self> {
        let s = CausalLmSourcePlaneScope::from_name(scope).map_err(error)?;
        py.detach(|| self.0.with_source_plane_scope(s))
            .map(Self)
            .map_err(error)
    }
    fn with_source_plane_turn(&self, py: Python<'_>, turns: &Bound<'_, PyAny>) -> PyResult<Self> {
        reject_bool(turns)?;
        let turns = turns.extract::<f64>()?;
        py.detach(|| self.0.with_source_plane_turn(turns))
            .map(Self)
            .map_err(error)
    }
    fn with_source_plane(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.with_source_plane())
            .map(Self)
            .map_err(error)
    }
    fn with_source_plane_policy(&self, py: Python<'_>, policy: &str) -> PyResult<Self> {
        let p = CausalLmSourcePlanePolicy::from_name(policy).map_err(error)?;
        py.detach(|| self.0.with_source_plane_policy(p))
            .map(Self)
            .map_err(error)
    }
    fn without_source_plane(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_source_plane())
            .map(Self)
            .map_err(error)
    }
    fn with_centered_decision_residual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.with_centered_decision_residual())
            .map(Self)
            .map_err(error)
    }
    fn with_centered_decision_policy(&self, py: Python<'_>, policy: &str) -> PyResult<Self> {
        let policy =
            st_nn::causal_lm::CausalLmCenteredDecisionPolicy::from_name(policy).map_err(error)?;
        py.detach(|| self.0.with_centered_decision_policy(policy))
            .map(Self)
            .map_err(error)
    }
    fn without_centered_decision_residual(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_centered_decision_residual())
            .map(Self)
            .map_err(error)
    }
    fn without_decision_landmarks(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_decision_landmarks())
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(low, high, *, mode="contextual"))]
    fn with_prefix_rotation(
        &self,
        py: Python<'_>,
        low: PyRef<'_, PyBoundRoleReadout>,
        high: PyRef<'_, PyBoundRoleReadout>,
        mode: &str,
    ) -> PyResult<Self> {
        let (a, b) = (&low.0, &high.0);
        py.detach(|| self.0.with_prefix_rotation(a, b, mode))
            .map(Self)
            .map_err(error)
    }

    fn with_prefix_rotation_mode(&self, py: Python<'_>, mode: &str) -> PyResult<Self> {
        py.detach(|| self.0.with_prefix_rotation_mode(mode))
            .map(Self)
            .map_err(error)
    }

    fn without_prefix_rotation(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_prefix_rotation())
            .map(Self)
            .map_err(error)
    }

    fn with_prefix_cue_carrier(&self, py: Python<'_>, mode: &str) -> PyResult<Self> {
        let mode = st_nn::causal_lm::CausalLmPrefixCueCarrier::from_name(mode).map_err(error)?;
        py.detach(|| self.0.with_prefix_cue_carrier(mode))
            .map(Self)
            .map_err(error)
    }

    fn without_prefix_cue_carrier(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_prefix_cue_carrier())
            .map(Self)
            .map_err(error)
    }

    fn prefix_rotation_observation(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
    ) -> PyResult<(f64, f64, Vec<f32>)> {
        let view = &readout.0;
        py.detach(|| self.0.prefix_rotation_observation(view))
            .map_err(error)
    }

    fn with_companion_link(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
    ) -> PyResult<Self> {
        let view = &readout.0;
        py.detach(|| self.0.with_companion_link(view))
            .map(Self)
            .map_err(error)
    }

    fn without_companion_link(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_companion_link())
            .map(Self)
            .map_err(error)
    }

    /// Set or clear a bounded fixed contrast derived from two observed positions.
    #[pyo3(signature=(contrast_json=None))]
    fn with_content_contrast(
        &self,
        py: Python<'_>,
        contrast_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let data = contrast_json
            .map(|payload| {
                session_input::payload_with_limit(
                    payload,
                    CausalLmBoundRoleContentContrast::MAX_JSON_BYTES,
                )
            })
            .transpose()?;
        let bytes = data.as_ref().map(|payload| payload.as_bytes());
        py.detach(|| {
            let contrast = bytes
                .map(CausalLmBoundRoleContentContrast::from_json)
                .transpose()?;
            self.0.with_content_contrast(contrast)
        })
        .map(Self)
        .map_err(error)
    }

    /// Select the output scope of the fixed content term, not of the learned role.
    fn with_content_output_scope(
        &self,
        py: Python<'_>,
        scope: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let bytes = session_input::text_bytes(scope, 32)?;
        let scope = std::str::from_utf8(bytes.as_bytes()).map_err(error)?;
        py.detach(|| self.0.with_content_output_scope(scope))
            .map(Self)
            .map_err(error)
    }

    /// Scope the fixed contrast to observed IDs for the first N predictions, then use all IDs.
    fn with_observed_content_prefix(
        &self,
        py: Python<'_>,
        decisions: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let n = dimension(decisions)?;
        py.detach(|| self.0.with_observed_content_prefix(n))
            .map(Self)
            .map_err(error)
    }

    /// Read a two-column precision reference without running the vocabulary head.
    fn normalized_content_precision_json(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
    ) -> PyResult<String> {
        let readout = &readout.0;
        py.detach(|| {
            self.0
                .normalized_content_precision(readout)
                .and_then(|report| serde_json::to_string(&report).map_err(Into::into))
        })
        .map_err(error)
    }

    /// Freeze existing role parameters on prepared readouts without any labels or gradients.
    #[staticmethod]
    #[pyo3(signature=(readouts, shared, role, gain, *, site))]
    fn from_readouts(
        py: Python<'_>,
        readouts: &Bound<'_, PyAny>,
        shared: &Bound<'_, PyAny>,
        role: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
        site: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let count = readouts.len()?;
        NativeCausalLmBoundRoleArtifact::admit_readout_count(count).map_err(error)?;
        let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
        let gain = gain_value(gain)?;
        let handles = (0..count)
            .map(|i| -> PyResult<Py<PyBoundRoleReadout>> { Ok(readouts.get_item(i)?.extract()?) })
            .collect::<PyResult<Vec<_>>>()?;
        let first = handles[0].get();
        let shared = hidden_row(shared, first.width(), "shared cue")?;
        let role = hidden_row(role, first.role_values(), "frozen role matrix")?;
        let readouts: Vec<_> = handles.iter().map(|r| &r.get().0).collect();
        py.detach(|| {
            NativeCausalLmBoundRoleArtifact::from_readouts(&readouts, &shared, &role, gain, site)
        })
        .map(Self)
        .map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature=(payload, *, expected_id))]
    fn from_json(
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let expected_id = session_input::pin(expected_id)?;
        let data = session_input::payload_with_limit(
            payload,
            NativeCausalLmBoundRoleArtifact::MAX_PAYLOAD_BYTES,
        )?;
        let bytes = data.as_bytes();
        py.detach(|| NativeCausalLmBoundRoleArtifact::from_json(bytes, &expected_id))
            .map(Self)
            .map_err(error)
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.to_json()).map_err(error)
    }

    #[getter]
    fn artifact_id(&self) -> &str {
        self.0.artifact_id()
    }

    #[getter]
    fn role_parameters(&self) -> Vec<f32> {
        self.0.role_parameters().to_vec()
    }

    /// Check a prepared origin without projecting logits or advancing the cache.
    fn validate_origin(&self, readout: PyRef<'_, PyBoundRoleReadout>) -> PyResult<()> {
        self.0.validate_origin(&readout.0).map_err(error)
    }

    fn role_logits(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
    ) -> PyResult<Vec<f32>> {
        let readout = &readout.0;
        py.detach(|| self.0.role_logits(readout)).map_err(error)
    }

    /// Unscaled scores on an already advanced readout; zero denotes the first prediction.
    fn role_logits_after(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
        completed_decisions: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let n = dimension(completed_decisions)?;
        let readout = &readout.0;
        py.detach(|| self.0.role_logits_after(readout, n))
            .map_err(error)
    }

    /// Guard a role-only update on two teacher-forced continuations.
    fn propose_release_step(
        &self,
        py: Python<'_>,
        first: PyRef<'_, PyBoundRoleReadout>,
        second: PyRef<'_, PyBoundRoleReadout>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let bytes = session_input::payload_with_limit(
            plan_json,
            CausalLmBoundRoleReleasePlan::MAX_JSON_BYTES,
        )?;
        let plan = CausalLmBoundRoleReleasePlan::from_json(bytes.as_bytes()).map_err(error)?;
        let (first, second) = (&first.0, &second.0);
        let update = py
            .detach(|| self.0.propose_release_step(first, second, &plan))
            .map_err(error)?;
        let report =
            crate::json::json_to_py(py, &serde_json::to_value(update.report).map_err(error)?)?;
        Ok((report, update.artifact.map(Self)))
    }

    #[pyo3(signature=(continuations, ab_positive, *, mix, max_distance))]
    fn propose_crossed_first_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        ab_positive: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(mix)?;
        reject_bool(max_distance)?;
        let (m, d) = (mix.extract()?, max_distance.extract()?);
        let (handles, prompt) = crossed_cases(continuations, ab_positive)?;
        let samples = handles.each_ref().map(|h| &h.get().0);
        let u = py
            .detach(|| self.0.propose_crossed_first_step(samples, &prompt, m, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }

    #[pyo3(signature=(continuations, ab_positive, *, mix, outside_policy, outside_weight, max_distance))]
    fn propose_crossed_first_outside_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        ab_positive: &Bound<'_, PyAny>,
        mix: &Bound<'_, PyAny>,
        outside_policy: &str,
        outside_weight: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        for v in [mix, outside_weight, max_distance] {
            reject_bool(v)?;
        }
        let (m, w, d) = (
            mix.extract()?,
            outside_weight.extract()?,
            max_distance.extract()?,
        );
        let policy =
            st_nn::causal_lm::OpenOutsidePressure::from_name(outside_policy).map_err(error)?;
        let (handles, prompt) = crossed_cases(continuations, ab_positive)?;
        let samples = handles.each_ref().map(|h| &h.get().0);
        let u = py
            .detach(|| {
                self.0
                    .propose_crossed_first_outside_step(samples, &prompt, m, policy, w, d)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }

    fn with_suffix_occurrence_contrast(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.with_suffix_occurrence_contrast())
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(key_offsets,value_slots,*,assignment="aligned",initialization="keep"))]
    fn with_suffix_key_value_readout(
        &self,
        py: Python<'_>,
        key_offsets: &Bound<'_, PyAny>,
        value_slots: &Bound<'_, PyAny>,
        assignment: &str,
        initialization: &str,
    ) -> PyResult<Self> {
        let keys = index_pair(key_offsets)?;
        let values = index_pair(value_slots)?;
        let mode = st_nn::causal_lm::CausalLmSuffixKeyValueAssignment::from_name(assignment)
            .map_err(error)?;
        let init = st_nn::causal_lm::CausalLmSuffixKeyValueInit::from_name(initialization)
            .map_err(error)?;
        py.detach(|| {
            self.0
                .with_suffix_key_value_readout_init(keys, values, mode, init)
        })
        .map(Self)
        .map_err(error)
    }
    #[pyo3(signature=(start_id, delimiter_id, max_tokens, *, follow=true))]
    fn with_suffix_value_spans(
        &self,
        py: Python<'_>,
        start_id: &Bound<'_, PyAny>,
        delimiter_id: &Bound<'_, PyAny>,
        max_tokens: &Bound<'_, PyAny>,
        follow: bool,
    ) -> PyResult<Self> {
        let (start_id, delimiter_id, max_tokens) = (
            dimension(start_id)?,
            dimension(delimiter_id)?,
            dimension(max_tokens)?,
        );
        py.detach(|| {
            self.0
                .with_suffix_value_spans(start_id, delimiter_id, max_tokens, follow)
        })
        .map(Self)
        .map_err(error)
    }
    fn without_suffix_value_spans(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_suffix_value_spans())
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(enabled=true))]
    fn with_span_prefix_keys(&self, py: Python<'_>, enabled: bool) -> PyResult<Self> {
        py.detach(|| self.0.with_span_prefix_keys(enabled))
            .map(Self)
            .map_err(error)
    }
    fn with_span_stop_phase(&self, py: Python<'_>, mode: &str) -> PyResult<Self> {
        py.detach(|| self.0.with_span_stop_phase(mode))
            .map(Self)
            .map_err(error)
    }
    fn without_span_stop_phase(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_span_stop_phase())
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn span_stop_phase(&self) -> Option<(&'static str, Vec<f32>)> {
        self.0.span_stop_phase().map(|(mode, w)| (mode, w.to_vec()))
    }
    #[pyo3(signature=(continuations, *, max_distance))]
    fn propose_span_stop_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_span_stop_step(&cases, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    fn with_span_successor_trust(
        &self,
        py: Python<'_>,
        feature: &str,
        marker: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let marker = dimension(marker)?;
        let anchors = index_pair(anchors)?;
        py.detach(|| self.0.with_span_successor_trust(feature, marker, anchors))
            .map(Self)
            .map_err(error)
    }
    fn with_span_successor_trust_transfer(
        &self,
        py: Python<'_>,
        feature: &str,
        marker: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        transfer: &str,
    ) -> PyResult<Self> {
        let marker = dimension(marker)?;
        let anchors = index_pair(anchors)?;
        py.detach(|| {
            self.0
                .with_span_successor_trust_transfer(feature, marker, anchors, transfer)
        })
        .map(Self)
        .map_err(error)
    }
    #[getter]
    fn span_successor_trust_policy(
        &self,
    ) -> Option<(&'static str, &'static str, usize, Vec<usize>)> {
        self.0
            .span_successor_trust_policy()
            .map(|(f, t, m, a)| (f, t, m, a.to_vec()))
    }
    fn without_span_successor_trust(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_span_successor_trust())
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn span_successor_trust_weights(&self) -> Option<Vec<f32>> {
        self.0.span_successor_trust_weights().map(|w| w.to_vec())
    }
    #[getter]
    fn span_successor_trust_window(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let window = self.0.span_successor_trust_window().map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(window).map_err(error)?)
    }
    fn with_span_successor_trust_midpoint(
        &self,
        py: Python<'_>,
        coordinate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(coordinate)?;
        let x = coordinate.extract::<f64>()?;
        py.detach(|| self.0.with_span_successor_trust_midpoint(x))
            .map(Self)
            .map_err(error)
    }
    fn observe_span_successor_trust(
        &self,
        py: Python<'_>,
        case: &PyPreparedBoundRoleContinuation,
        decision: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let i = dimension(decision)?;
        let r = py
            .detach(|| self.0.observe_span_successor_trust(&case.0, i))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    #[pyo3(signature=(continuations, *, max_distance))]
    fn propose_span_successor_trust_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_span_successor_trust_step(&cases, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(continuations, *, split_at, max_distance))]
    fn propose_partitioned_span_successor_trust_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        split_at: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let (at, d) = (dimension(split_at)?, max_distance.extract()?);
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .propose_partitioned_span_successor_trust_step(&cases, at, d)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(continuations, *, max_distance, max_trials, split_at=None))]
    fn propose_backtracked_span_successor_trust_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        max_trials: &Bound<'_, PyAny>,
        split_at: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let limit = dimension(max_trials)?;
        let at = split_at.map(dimension).transpose()?;
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .propose_backtracked_span_successor_trust_step(&cases, d, limit, at)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(prompt, *, horizon))]
    fn prepare_span_bypass_reference(
        &self,
        py: Python<'_>,
        prompt: &PyBoundRoleReadout,
        horizon: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanBypassReference> {
        let n = dimension(horizon)?;
        py.detach(|| self.0.prepare_span_bypass_reference(&prompt.0, n))
            .map(PySpanBypassReference)
            .map_err(error)
    }

    #[pyo3(signature=(copies,references,*,required_copy_margin,delegate_constraint="soft",objective="latent_mse"))]
    fn fit_span_gain_calibration(
        &self,
        py: Python<'_>,
        copies: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
        required_copy_margin: &Bound<'_, PyAny>,
        delegate_constraint: &str,
        objective: &str,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let constraint = DelegateGainConstraint::parse(delegate_constraint).map_err(error)?;
        let objective = GainCalibrationObjective::parse(objective).map_err(error)?;
        reject_bool(required_copy_margin)?;
        let gap = required_copy_margin.extract::<f64>()?;
        let (c, r) = delegation_cases(copies, references)?;
        let cs = c.iter().map(|c| &c.get().0).collect::<Vec<_>>();
        let rs = r.iter().map(|r| &r.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .fit_span_gain_calibration_with_objective(&cs, &rs, gap, constraint, objective)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(copies,references,*,fit,max_distance,max_trials,direction="loss_gradient"))]
    fn propose_span_delegation_step(
        &self,
        py: Python<'_>,
        copies: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
        fit: &str,
        max_distance: &Bound<'_, PyAny>,
        max_trials: &Bound<'_, PyAny>,
        direction: &str,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let direction = DelegationDirection::from_name(direction).map_err(error)?;
        let fit = DelegationFit::from_name(fit).map_err(error)?;
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let n = dimension(max_trials)?;
        let (c, r) = delegation_cases(copies, references)?;
        let cs = c.iter().map(|c| &c.get().0).collect::<Vec<_>>();
        let rs = r.iter().map(|v| &v.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .propose_span_delegation_step_with_direction(&cs, &rs, fit, d, n, direction)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    fn with_span_successor(&self, py: Python<'_>, mode: &str) -> PyResult<Self> {
        py.detach(|| self.0.with_span_successor(mode))
            .map(Self)
            .map_err(error)
    }
    fn without_span_successor(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_span_successor())
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn span_successor(&self) -> Option<(&'static str, f32)> {
        self.0.span_successor()
    }
    #[pyo3(signature=(continuations, *, max_distance))]
    fn propose_span_successor_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_span_successor_step(&cases, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(continuations, *, max_distance, fit="full_answer"))]
    fn propose_span_trajectory_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        fit: &str,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let fit = st_nn::causal_lm::CausalLmSpanFit::from_name(fit).map_err(error)?;
        let handles = radius_cases(continuations)?;
        let cases = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_span_trajectory_step(&cases, d, fit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    /// Change only declaration lookup. Keep learned weights and their original reference bits.
    fn with_observed_suffix_key_source(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.with_observed_suffix_key_source())
            .map(Self)
            .map_err(error)
    }
    fn without_suffix_key_value_readout(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_suffix_key_value_readout())
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(value_slots,*,assignment="aligned",initialization="keep"))]
    fn with_observed_suffix_key_value_readout(
        &self,
        py: Python<'_>,
        value_slots: &Bound<'_, PyAny>,
        assignment: &str,
        initialization: &str,
    ) -> PyResult<Self> {
        let slots = index_pair(value_slots)?;
        let mode = st_nn::causal_lm::CausalLmSuffixKeyValueAssignment::from_name(assignment)
            .map_err(error)?;
        let init = st_nn::causal_lm::CausalLmSuffixKeyValueInit::from_name(initialization)
            .map_err(error)?;
        py.detach(|| {
            self.0
                .with_observed_suffix_key_value_readout(slots, mode, init)
        })
        .map(Self)
        .map_err(error)
    }
    fn with_suffix_occurrence_order_control(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.with_suffix_occurrence_order_control())
            .map(Self)
            .map_err(error)
    }
    fn without_suffix_occurrence_contrast(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_suffix_occurrence_contrast())
            .map(Self)
            .map_err(error)
    }
    fn with_suffix_modulation(&self, py: Python<'_>, signal: &str) -> PyResult<Self> {
        let signal = st_nn::causal_lm::CausalLmSuffixSignal::from_name(signal).map_err(error)?;
        py.detach(|| self.0.with_suffix_modulation(signal))
            .map(Self)
            .map_err(error)
    }
    fn without_suffix_modulation(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_suffix_modulation())
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn suffix_modulation_weights(&self) -> Option<Vec<f32>> {
        self.0.suffix_modulation_weights().map(Vec::from)
    }
    fn with_suffix_readout(&self, py: Python<'_>, mode: &str, scope: &str) -> PyResult<Self> {
        let m = st_nn::causal_lm::CausalLmSuffixReadoutMode::from_name(mode).map_err(error)?;
        let s = CausalLmSourcePlaneScope::from_name(scope).map_err(error)?;
        py.detach(|| self.0.with_suffix_readout(m, s))
            .map(Self)
            .map_err(error)
    }
    fn without_suffix_readout(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.without_suffix_readout())
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn suffix_readout_weights(&self) -> Option<Vec<f32>> {
        self.0.suffix_readout_weights().map(Vec::from)
    }
    /// Diagnose physical-row selection at this parent without proposing a step.
    #[pyo3(signature=(pairs, *, right_order=None))]
    fn suffix_pairing_preflight(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (order, hs) = swap_bank(pairs, right_order)?;
        let rows = hs.iter().map(std::sync::Arc::as_ref).collect::<Vec<_>>();
        let report = py
            .detach(|| self.0.suffix_pairing_preflight(&rows, order.as_deref()))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
    /// Use both cached physical rows exactly once for a plain CE step.
    #[pyo3(signature=(pairs, *, max_distance))]
    fn propose_suffix_pair_ce_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let (_, hs) = swap_bank(pairs, None)?;
        let rows: Vec<_> = hs.iter().map(std::sync::Arc::as_ref).collect();
        let u = py
            .detach(|| self.0.propose_suffix_pair_ce_step(&rows, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    /// Propose a training-only update. With reduction="worst_excess" and strength=1,
    /// optimize two-value set NLL plus the worst header's conditional NLL.
    #[pyo3(signature=(pairs, *, max_distance, strength, reduction, right_order=None))]
    fn propose_suffix_pair_margin_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        reduction: &str,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let mode =
            st_nn::causal_lm::CausalLmSuffixPairReduction::from_name(reduction).map_err(error)?;
        let (d, s, order, hs) = key_swap_inputs(pairs, max_distance, strength, right_order)?;
        let rows = hs.iter().map(std::sync::Arc::as_ref).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .propose_suffix_pair_margin_step(&rows, d, s, mode, order.as_deref())
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(pairs, *, max_distance, strength, right_order=None))]
    fn propose_suffix_key_swap_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        self.key_swap_dispatch(None, py, pairs, max_distance, strength, right_order)
    }
    #[pyo3(signature=(pairs, *, max_distance, strength, right_order=None))]
    fn propose_suffix_mass_guard_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        self.key_swap_dispatch(
            Some(CausalLmSuffixMassSearch::Fixed),
            py,
            pairs,
            max_distance,
            strength,
            right_order,
        )
    }
    #[pyo3(signature=(pairs, *, max_distance, strength, search, right_order=None))]
    fn propose_suffix_mass_search_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        search: &str,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let policy = CausalLmSuffixMassSearch::from_name(search).map_err(error)?;
        self.key_swap_dispatch(Some(policy), py, pairs, max_distance, strength, right_order)
    }
    #[pyo3(signature=(pairs, *, max_distance))]
    fn propose_suffix_position_pair_step(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let n = pairs.len()?;
        if !(1..=st_nn::causal_lm::NativeCausalLmSuffixPositionPair::MAX_PAIRS).contains(&n) {
            return Err(error("invalid suffix position pair count"));
        }
        let handles = (0..n)
            .map(|i| Ok(pairs.get_item(i)?.extract::<Py<PySuffixPositionPair>>()?))
            .collect::<PyResult<Vec<_>>>()?;
        let rows = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_suffix_position_pair_step(&rows, d))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    /// Project full-CE credit, in Rust, between address and complementary taps.
    #[pyo3(signature=(pairs, *, max_distance, strength, gate, max_steps, right_order=None))]
    #[allow(clippy::too_many_arguments)]
    fn begin_suffix_ce_track(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
        gate: &str,
        max_steps: &Bound<'_, PyAny>,
        right_order: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySuffixCeTrack> {
        let g = st_nn::causal_lm::CausalLmSuffixCeGate::from_name(gate).map_err(error)?;
        let limit = u32::try_from(dimension(max_steps)?).map_err(error)?;
        let (d, s, order, hs) = key_swap_inputs(pairs, max_distance, strength, right_order)?;
        py.detach(|| {
            self.0
                .begin_suffix_ce_track(hs, d, s, g, limit, order.as_deref())
        })
        .map(PySuffixCeTrack)
        .map_err(error)
    }
    #[pyo3(signature=(continuations, *, max_distance, fit))]
    fn propose_suffix_address_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        fit: &str,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let radius = max_distance.extract()?;
        let fit = st_nn::causal_lm::CausalLmSuffixAddressFit::from_name(fit).map_err(error)?;
        let handles = radius_cases(continuations)?;
        let rows = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.propose_suffix_address_step(&rows, radius, fit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(continuations, *, max_distance, competition_json=None))]
    fn propose_suffix_readout_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_distance: &Bound<'_, PyAny>,
        competition_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let d = max_distance.extract()?;
        let recipe = competition_json.map(competition).transpose()?;
        let handles = radius_cases(continuations)?;
        let samples = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| {
                self.0
                    .propose_suffix_readout_step_with_competition(&samples, d, recipe)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[pyo3(signature=(continuations, *, max_scale, l2))]
    fn fit_source_plane_radius(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        max_scale: &Bound<'_, PyAny>,
        l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_scale)?;
        reject_bool(l2)?;
        let (cap, penalty) = (max_scale.extract()?, l2.extract()?);
        let handles = radius_cases(continuations)?;
        let samples = handles.iter().map(|h| &h.get().0).collect::<Vec<_>>();
        let u = py
            .detach(|| self.0.fit_source_plane_radius(&samples, cap, penalty))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }
    #[staticmethod]
    #[pyo3(signature=(groups, *, max_scale, l2))]
    fn fit_source_radius_cohort(
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        max_scale: &Bound<'_, PyAny>,
        l2: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Vec<Self>>)> {
        reject_bool(max_scale)?;
        reject_bool(l2)?;
        let (cap, penalty) = (max_scale.extract()?, l2.extract()?);
        let n = groups.len()?;
        if !(1..=NativeCausalLmBoundRoleArtifact::MAX_SOURCE_RADIUS_GROUPS).contains(&n) {
            return Err(error("invalid source radius cohort size"));
        }
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            let g = groups.get_item(i)?;
            if g.len()? != 2 {
                return Err(error(
                    "expected (parent, continuations) per radius cohort member",
                ));
            }
            handles.push((
                g.get_item(0)?.extract::<Py<Self>>()?,
                radius_cases(&g.get_item(1)?)?,
            ));
        }
        let rows: Vec<Vec<_>> = handles
            .iter()
            .map(|(_, cs)| cs.iter().map(|c| &c.get().0).collect())
            .collect();
        let borrowed: Vec<_> = handles
            .iter()
            .zip(&rows)
            .map(|((p, _), cs)| (&p.get().0, cs.as_slice()))
            .collect();
        let u = py
            .detach(|| {
                NativeCausalLmBoundRoleArtifact::fit_source_radius_cohort(&borrowed, cap, penalty)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifacts.map(|v| v.into_iter().map(Self).collect()),
        ))
    }
    #[pyo3(signature=(continuations, ab_positive, *, fit, max_distance))]
    fn propose_crossed_source_plane_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        ab_positive: &Bound<'_, PyAny>,
        fit: &str,
        max_distance: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        reject_bool(max_distance)?;
        let radius = max_distance.extract()?;
        let fit = st_nn::causal_lm::CausalLmCrossedPlaneFit::from_name(fit).map_err(error)?;
        let (handles, prompt) = crossed_cases(continuations, ab_positive)?;
        let samples = handles.each_ref().map(|h| &h.get().0);
        let u = py
            .detach(|| {
                self.0
                    .propose_crossed_source_plane_step(samples, &prompt, fit, radius)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            u.artifact.map(Self),
        ))
    }

    #[pyo3(signature=(continuations, plan_json, *, competition_json=None, objective_json=None))]
    fn propose_continuation_nll_step(
        &self,
        py: Python<'_>,
        continuations: &Bound<'_, PyAny>,
        plan_json: &Bound<'_, PyAny>,
        competition_json: Option<&Bound<'_, PyAny>>,
        objective_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Option<Self>)> {
        let plan = nll_plan(plan_json)?;
        let recipe = objective(competition_json, objective_json)?;
        let handles = nll_cases(continuations, &plan)?;
        let samples: Vec<_> = handles.iter().map(|h| &h.get().0).collect();
        let update = py
            .detach(|| {
                self.0
                    .propose_continuation_nll_with_objective(&samples, &plan, recipe)
            })
            .map_err(error)?;
        nll_update(py, update)
    }

    fn propose_continuation_nll_alternatives<'py>(
        &self,
        py: Python<'py>,
        continuations: &Bound<'_, PyAny>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let plan = nll_plan(plan_json)?;
        let handles = nll_cases(continuations, &plan)?;
        let samples: Vec<_> = handles.iter().map(|h| &h.get().0).collect();
        let alternatives = py
            .detach(|| {
                self.0
                    .propose_continuation_nll_alternatives(&samples, &plan)
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        for (name, u) in alternatives.into_named() {
            out.set_item(name, nll_update(py, u)?)?;
        }
        Ok(out)
    }

    fn prepare_release_bank(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        plan_json: &Bound<'_, PyAny>,
    ) -> PyResult<PyPreparedReleaseBank> {
        let bytes = session_input::payload_with_limit(
            plan_json,
            CausalLmBoundRoleReleaseBankPlan::MAX_JSON_BYTES,
        )?;
        let plan = CausalLmBoundRoleReleaseBankPlan::from_json(bytes.as_bytes()).map_err(error)?;
        let n = pairs.len()?;
        plan.admit_case_count(n).map_err(error)?;
        let mut handles: Vec<[Py<PyBoundRoleReadout>; 2]> = Vec::with_capacity(n);
        for i in 0..n {
            let pair = pairs.get_item(i)?;
            if pair.len()? != 2 {
                return Err(error("release bank expects two readouts per pair"));
            }
            handles.push([pair.get_item(0)?.extract()?, pair.get_item(1)?.extract()?]);
        }
        let views: Vec<_> = handles
            .iter()
            .map(|[a, b]| [&a.get().0, &b.get().0])
            .collect();
        py.detach(|| self.0.prepare_release_bank(&views, &plan))
            .map(PyPreparedReleaseBank)
            .map_err(error)
    }

    /// Open a label-free cached greedy cursor under this artifact.
    #[pyo3(signature=(readout, max_new_tokens, *, eos_token_ids=None))]
    fn greedy_generator(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
        max_new_tokens: &Bound<'_, PyAny>,
        eos_token_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyBoundRoleGenerator> {
        let max = dimension(max_new_tokens)?;
        NativeCausalLmBoundRoleGenerator::validate_length(max).map_err(error)?;
        let eos = match eos_token_ids {
            Some(values) => {
                let len = values.len()?;
                if len > NativeCausalLmBoundRoleGenerator::MAX_EOS_IDS {
                    return Err(error("too many bound role EOS IDs"));
                }
                tokens(values, len)?
            }
            None => Vec::new(),
        };
        let readout = &readout.0;
        py.detach(|| self.0.greedy_generator(readout, max, &eos))
            .map(PyBoundRoleGenerator)
            .map_err(error)
    }

    /// Use the native decoding policy with IDs verified against this readout's cached prompt.
    fn generator(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
        prompt_ids: &Bound<'_, PyAny>,
        config_json: &Bound<'_, PyAny>,
    ) -> PyResult<PyBoundRoleGenerator> {
        let bytes = session_input::payload_with_limit(
            config_json,
            CausalLmBoundRoleGenerationConfig::MAX_JSON_BYTES,
        )?;
        let cfg = CausalLmBoundRoleGenerationConfig::from_json(bytes.as_bytes()).map_err(error)?;
        let view = &readout.0;
        let n = self
            .0
            .generator_input_count(view, prompt_ids.len()?, &cfg)
            .map_err(error)?;
        let prompt = tokens(prompt_ids, n)?;
        py.detach(|| self.0.generator(view, prompt, cfg))
            .map(PyBoundRoleGenerator)
            .map_err(error)
    }

    /// Resume with the original prepared readout; configured decoding needs its exact IDs.
    #[pyo3(signature=(readout, payload, *, expected_id, prompt_ids=None))]
    fn restore_generator(
        &self,
        py: Python<'_>,
        readout: PyRef<'_, PyBoundRoleReadout>,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
        prompt_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyBoundRoleGenerator> {
        let pin = session_input::pin(expected_id)?;
        let payload = session_input::payload_with_limit(
            payload,
            NativeCausalLmBoundRoleGenerator::MAX_CHECKPOINT_BYTES,
        )?;
        let view = &readout.0;
        let bytes = payload.as_bytes();
        let prepared = py
            .detach(|| self.0.prepare_generator_restore(view, bytes, &pin))
            .map_err(error)?;
        let n = prepared.prompt_input_count();
        let ids = match prompt_ids {
            Some(ids) if ids.len()? == n => tokens(ids, n)?,
            None if n == 0 => Vec::new(),
            _ => {
                return Err(error(
                    "bound role restore prompt length differs from checkpoint mode",
                ))
            }
        };
        py.detach(|| prepared.restore(ids))
            .map(PyBoundRoleGenerator)
            .map_err(error)
    }
}

#[pyclass(name = "NativeCausalLmSpanInventory", module = "spiraltorch", frozen)]
struct PySpanInventory(st_nn::causal_lm::NativeCausalLmSpanInventory);
#[pymethods]
impl PySpanInventory {
    /// New view over the identical frozen prefix; the original stays uncached.
    fn with_marker_cache(&self, max_rows: usize) -> PyResult<Self> {
        self.0.with_marker_cache(max_rows).map(Self).map_err(error)
    }
    #[getter]
    fn marker_cache_report(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .marker_cache_report()
            .map_err(error)?
            .map(|r| crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?))
            .transpose()
    }
    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
}

#[pyclass(name = "NativeCausalLmSpanKeySelector", module = "spiraltorch", frozen)]
struct PySpanKeySelector(st_nn::causal_lm::NativeCausalLmSpanKeySelector);

#[pyclass(
    name = "NativeCausalLmSpanTapDeployment",
    module = "spiraltorch",
    frozen
)]
struct PySpanTapDeployment(st_nn::causal_lm::NativeCausalLmSpanTapDeployment);
#[pymethods]
impl PySpanTapDeployment {
    fn with_span_successor_trust_update(
        &self,
        py: Python<'_>,
        updated: &PyBoundRoleArtifact,
    ) -> PyResult<Self> {
        py.detach(|| self.0.with_span_successor_trust_update(&updated.0))
            .map(Self)
            .map_err(error)
    }
    fn with_span_successor_update(
        &self,
        py: Python<'_>,
        updated: &PyBoundRoleArtifact,
    ) -> PyResult<Self> {
        py.detach(|| self.0.with_span_successor_update(&updated.0))
            .map(Self)
            .map_err(error)
    }
    fn with_span_stop_update(
        &self,
        py: Python<'_>,
        updated: &PyBoundRoleArtifact,
    ) -> PyResult<Self> {
        py.detach(|| self.0.with_span_stop_update(&updated.0))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn source_head_id(&self) -> &str {
        self.0.source_head_id()
    }
    #[getter]
    fn readout_head_id(&self) -> &str {
        self.0.readout_head_id()
    }
    #[pyo3(signature=(selector,inventory,suffix_ids,*,max_new_tokens))]
    fn query_generator(
        &self,
        py: Python<'_>,
        selector: &PySpanKeySelector,
        inventory: &PySpanInventory,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .query_input_count(&selector.0, &inventory.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_generator(&selector.0, &inventory.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
    fn query_prepared(
        &self,
        py: Python<'_>,
        prepared: &PyPreparedPolarityQuery,
        selector: &PySpanKeySelector,
    ) -> PyResult<PySpanQueryGenerator> {
        py.detach(|| self.0.query_prepared(&prepared.0, &selector.0))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}

#[pymethods]
impl PySpanKeySelector {
    /// Prepare a single question for this frozen signed fit and its direct polarity controls.
    #[pyo3(signature=(head,inventory,suffix_ids,*,max_new_tokens))]
    fn prepare_polarity_query(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        inventory: &PySpanInventory,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PyPreparedPolarityQuery> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .polarity_query_input_count(&head.0, &inventory.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| {
            self.0
                .prepare_polarity_query(&head.0, &inventory.0, &ids, h)
        })
        .map(PyPreparedPolarityQuery)
        .map_err(error)
    }
    #[getter]
    fn rank_admission_report(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .rank_admission_report()
            .map(|r| crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?))
            .transpose()
    }
    fn with_rank_admission(&self, py: Python<'_>, trained: &Self) -> PyResult<Self> {
        py.detach(|| self.0.with_rank_admission(&trained.0))
            .map(Self)
            .map_err(error)
    }
    fn fit_rank_admission(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
        evidence: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::CausalLmSpanKeyFitPlan as Plan;
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        let mode = session_input::text_bytes(evidence, 16)?;
        let mode = std::str::from_utf8(mode.as_bytes()).map_err(error)?;
        let p = session_input::payload_with_limit(plan, Plan::MAX_BYTES)?;
        let raw = p.as_bytes();
        py.detach(|| {
            self.0
                .fit_rank_admission(&head.0, &model.inner, site, &Plan::from_json(raw)?, mode)
        })
        .map(Self)
        .map_err(error)
    }
    fn fit_scope_null_residual(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
        evidence: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::CausalLmSpanKeyFitPlan as Plan;
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        let mode = session_input::text_bytes(evidence, 16)?;
        let mode = std::str::from_utf8(mode.as_bytes()).map_err(error)?;
        let p = session_input::payload_with_limit(plan, Plan::MAX_BYTES)?;
        let raw = p.as_bytes();
        py.detach(|| {
            self.0.fit_scope_null_residual(
                &head.0,
                &model.inner,
                site,
                &Plan::from_json(raw)?,
                mode,
            )
        })
        .map(Self)
        .map_err(error)
    }
    fn fit_governor_support(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as Selector;
        let path = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(path.as_bytes()).map_err(error)?;
        let p = session_input::payload_with_limit(plan, Selector::MAX_SUPPORT_PLAN_BYTES)?;
        let raw = p.as_bytes();
        py.detach(|| {
            self.0
                .fit_governor_support(&head.0, &model.inner, site, raw)
        })
        .map(Self)
        .map_err(error)
    }
    fn with_governor_polarity_control(
        &self,
        py: Python<'_>,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as Selector;
        let p = session_input::payload_with_limit(request, Selector::MAX_POLARITY_CONTROL_BYTES)?;
        let raw = p.as_bytes();
        py.detach(|| self.0.with_governor_polarity_control(raw))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn polarity_source_selector_id(&self) -> Option<&str> {
        self.0.polarity_source_selector_id()
    }
    fn with_frozen_scope(&self, py: Python<'_>, scope: &Self) -> PyResult<Self> {
        py.detach(|| self.0.with_frozen_scope(&scope.0))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn source_scope_selector_id(&self) -> Option<&str> {
        self.0.source_scope_selector_id()
    }
    #[getter]
    fn eligibility_report(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .eligibility_report()
            .map(|r| crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?))
            .transpose()
    }
    fn with_scope_admission(&self, py: Python<'_>, policy: &Bound<'_, PyString>) -> PyResult<Self> {
        let raw = session_input::text_bytes(policy, 16)?;
        let name = std::str::from_utf8(raw.as_bytes()).map_err(error)?;
        py.detach(|| self.0.with_scope_admission(name))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn frozen_selector_id(&self) -> Option<&str> {
        self.0.frozen_selector_id()
    }
    fn scope_rival_geometry(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        use st_nn::causal_lm::CausalLmSpanRivalPlan as Plan;
        let site = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(site.as_bytes()).map_err(error)?;
        let data = session_input::payload_with_limit(plan, Plan::MAX_BYTES)?;
        let raw = data.as_bytes();
        let report = py
            .detach(|| {
                self.0
                    .scope_rival_geometry(&head.0, &model.inner, site, &Plan::from_json(raw)?)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
    fn fit_scope_residual(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        model: &PyNativeCausalLm,
        path: &Bound<'_, PyString>,
        plan: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::CausalLmSpanKeyResidualPlan as Plan;
        let site = session_input::text_bytes(path, NativeCausalLm::MAX_GEOMETRY_SITE_BYTES)?;
        let site = std::str::from_utf8(site.as_bytes()).map_err(error)?;
        let data = session_input::payload_with_limit(plan, Plan::MAX_BYTES)?;
        let raw = data.as_bytes();
        py.detach(|| {
            self.0
                .fit_scope_residual(&head.0, &model.inner, site, &Plan::from_json(raw)?)
        })
        .map(Self)
        .map_err(error)
    }
    #[getter]
    fn feature_source(&self) -> &'static str {
        self.0.feature_source()
    }

    #[getter]
    fn selector_id(&self) -> &str {
        self.0.selector_id()
    }
    #[getter]
    fn parent_id(&self) -> &str {
        self.0.parent_id()
    }
    #[getter]
    fn fit_report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(py, &serde_json::to_value(self.0.report()).map_err(error)?)
    }
    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.0.to_json()).map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(payload,*,expected_id))]
    fn from_json(
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        use st_nn::causal_lm::NativeCausalLmSpanKeySelector as Selector;
        let pin = session_input::pin(expected_id)?;
        let data = session_input::payload_with_limit(payload, Selector::MAX_BYTES)?;
        let bytes = data.as_bytes();
        py.detach(|| Selector::from_json(bytes, &pin))
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(head,inventory,suffix_ids,*,max_new_tokens))]
    fn query_generator(
        &self,
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        inventory: &PySpanInventory,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&head.0, &inventory.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_generator(&head.0, &inventory.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}

#[pyclass(
    name = "NativeCausalLmPreparedPolarityQuery",
    module = "spiraltorch",
    frozen
)]
struct PyPreparedPolarityQuery(st_nn::causal_lm::NativeCausalLmPreparedPolarityQuery);
#[pymethods]
impl PyPreparedPolarityQuery {
    #[getter]
    fn source_selector_id(&self) -> &str {
        self.0.source_selector_id()
    }
    #[getter]
    fn has_candidate_projection(&self) -> bool {
        self.0.has_candidate_projection()
    }
    fn query_generator(
        &self,
        py: Python<'_>,
        selector: &PySpanKeySelector,
    ) -> PyResult<PySpanQueryGenerator> {
        py.detach(|| self.0.query_generator(&selector.0))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}

#[pyclass(name = "NativeCausalLmSpanQueryGenerator", module = "spiraltorch")]
struct PySpanQueryGenerator(st_nn::causal_lm::NativeCausalLmSpanQueryGenerator);

#[pymethods]
impl PySpanQueryGenerator {
    #[getter]
    fn command_decision(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let decision = serde_json::to_value(self.0.command_decision()).map_err(error)?;
        crate::json::json_to_py(py, &decision)
    }
    fn successor_gain_crossover(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let target = dimension(target)?;
        let report = py
            .detach(|| self.0.successor_gain_crossover(target))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
    fn successor_logits_at_gain(
        &self,
        py: Python<'_>,
        gain: &Bound<'_, PyAny>,
    ) -> PyResult<Option<crate::tensor::PyTensor>> {
        reject_bool(gain)?;
        let g = gain.extract::<f64>()?;
        Ok(py
            .detach(|| self.0.successor_logits_at_gain(g))
            .map_err(error)?
            .map(crate::tensor::PyTensor::from_tensor))
    }
    #[getter]
    fn selection(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(
            py,
            &serde_json::to_value(self.0.selection()).map_err(error)?,
        )
    }
    #[getter]
    fn inventory(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(
            py,
            &serde_json::to_value(self.0.inventory()).map_err(error)?,
        )
    }
    #[getter]
    fn parent_id(&self) -> &str {
        self.0.parent_id()
    }
    #[getter]
    fn policy_id(&self) -> &str {
        self.0.policy_id()
    }
    #[getter]
    fn finish_reason(&self) -> Option<&'static str> {
        self.0.finish_reason()
    }
    #[getter]
    fn observation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(
            py,
            &serde_json::to_value(self.0.observation()).map_err(error)?,
        )
    }
    fn step_with_logits(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<(Py<PyAny>, crate::tensor::PyTensor)>> {
        py.detach(|| self.0.step_with_logits())
            .map_err(error)?
            .map(|(step, row)| {
                Ok((
                    crate::json::json_to_py(py, &serde_json::to_value(step).map_err(error)?)?,
                    crate::tensor::PyTensor::from_tensor(row),
                ))
            })
            .transpose()
    }
    fn step_token_id(&mut self, py: Python<'_>) -> PyResult<Option<usize>> {
        py.detach(|| self.0.step_token_id()).map_err(error)
    }
    fn advance_ids(&mut self, py: Python<'_>, count: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let count = dimension(count)?;
        py.detach(|| self.0.advance_ids(count)).map_err(error)
    }
}

#[pyclass(name = "NativeCausalLmBoundRoleGenerator", module = "spiraltorch")]
struct PyBoundRoleGenerator(NativeCausalLmBoundRoleGenerator);

#[pymethods]
impl PyBoundRoleGenerator {
    #[getter]
    fn artifact_id(&self) -> &str {
        self.0.artifact_id()
    }

    #[getter]
    fn generated_ids(&self) -> Vec<usize> {
        self.0.generated_ids().to_vec()
    }

    #[getter]
    fn evaluated_token_count(&self) -> usize {
        self.0.evaluated_token_count()
    }

    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }

    #[getter]
    fn finish_reason(&self) -> Option<&'static str> {
        self.0.finish_reason()
    }

    #[getter]
    fn finished(&self) -> bool {
        self.0.finished()
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match py.detach(|| self.0.step()).map_err(error)? {
            Some(row) => crate::json::json_to_py(py, &serde_json::to_value(row).map_err(error)?),
            None => Ok(py.None()),
        }
    }

    fn step_token_id(&mut self, py: Python<'_>) -> PyResult<Option<usize>> {
        py.detach(|| self.0.step_token_id()).map_err(error)
    }

    /// Return (step, SpiralTorch Tensor[1, vocabulary]) from the same decision.
    fn step_with_logits(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<(Py<PyAny>, crate::tensor::PyTensor)>> {
        py.detach(|| self.0.step_with_logits())
            .map_err(error)?
            .map(|(step, row)| {
                let step =
                    crate::json::json_to_py(py, &serde_json::to_value(step).map_err(error)?)?;
                Ok((step, crate::tensor::PyTensor::from_tensor(row)))
            })
            .transpose()
    }

    fn advance_ids(&mut self, py: Python<'_>, count: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let count = dimension(count)?;
        py.detach(|| self.0.advance_ids(count)).map_err(error)
    }

    /// Time the real IDs-only stages without exporting logits or changing the checkpoint.
    fn advance_ids_profiled(
        &mut self,
        py: Python<'_>,
        count: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let count = dimension(count)?;
        let profile = py
            .detach(|| {
                let origin = std::time::Instant::now();
                self.0
                    .advance_ids_profiled(count, || Ok(origin.elapsed().as_secs_f64() * 1000.))
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(profile).map_err(error)?)
    }

    fn checkpoint_with_id(&self, py: Python<'_>) -> PyResult<(String, String)> {
        py.detach(|| self.0.checkpoint_with_id()).map_err(error)
    }

    fn save_checkpoint_new<'py>(
        &self,
        py: Python<'py>,
        path: PathBuf,
    ) -> PyResult<Bound<'py, PyString>> {
        let staged = py
            .detach(|| self.0.prepare_checkpoint_save(path))
            .map_err(checkpoint_error)?;
        let pin = PyString::new(py, staged.checkpoint_id());
        py.detach(|| staged.publish()).map_err(checkpoint_error)?;
        Ok(pin)
    }

    fn advance_to_checkpoint_new<'py>(
        &mut self,
        py: Python<'py>,
        stop_after: &Bound<'_, PyAny>,
        path: PathBuf,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let stop = dimension(stop_after)?;
        let staged = py
            .detach(|| self.0.prepare_checkpoint_interval(stop, path))
            .map_err(checkpoint_error)?;
        let reports = staged
            .reports()
            .iter()
            .map(|row| crate::json::json_to_py(py, &serde_json::to_value(row).map_err(error)?))
            .collect::<PyResult<Vec<_>>>()?;
        let reports = PyList::new(py, reports)?.into_any();
        let pin = PyString::new(py, staged.checkpoint_id()).into_any();
        let output = PyTuple::new(py, [reports, pin])?;
        py.detach(|| staged.publish()).map_err(checkpoint_error)?;
        Ok(output)
    }
}

#[pyclass(name = "NativeCausalLmBoundRoleOrigin", module = "spiraltorch", frozen)]
struct PyBoundRoleOrigin(NativeCausalLmBoundRoleOrigin);

#[pymethods]
impl PyBoundRoleOrigin {
    #[getter]
    fn pair_count(&self) -> usize {
        self.0.pair_count()
    }

    #[getter]
    fn gradient_values(&self) -> usize {
        self.0.gradient_values()
    }

    fn freeze_role(
        &self,
        py: Python<'_>,
        role: &Bound<'_, PyAny>,
    ) -> PyResult<PyBoundRoleArtifact> {
        let role = hidden_row(role, self.0.role_values(), "frozen role matrix")?;
        py.detach(|| self.0.freeze_role(&role))
            .map(PyBoundRoleArtifact)
            .map_err(error)
    }

    #[getter]
    fn route_policy(&self) -> &'static str {
        self.0.route_policy().as_str()
    }

    #[getter]
    fn first_search(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::json::json_to_py(
            py,
            &serde_json::to_value(self.0.first_search()).map_err(error)?,
        )
    }

    /// Resolve a policy once before trying any radii.
    #[pyo3(signature=(*, fallback, fallback_budget, capture_vectors=false))]
    fn prepare_recovery(
        &self,
        py: Python<'_>,
        fallback: &Bound<'_, PyString>,
        fallback_budget: &Bound<'_, PyAny>,
        capture_vectors: bool,
    ) -> PyResult<PyBoundRoleRecovery> {
        let fallback = fallback_policy(fallback, fallback_budget, capture_vectors)?;
        py.detach(|| self.0.prepare_recovery(fallback))
            .map(PyBoundRoleRecovery)
            .map_err(error)
    }

    #[pyo3(signature=(*, max_distance, max_trials, fallback, fallback_budget, capture_vectors=false))]
    fn propose(
        &self,
        py: Python<'_>,
        max_distance: &Bound<'_, PyAny>,
        max_trials: &Bound<'_, PyAny>,
        fallback: &Bound<'_, PyString>,
        fallback_budget: &Bound<'_, PyAny>,
        capture_vectors: bool,
    ) -> PyResult<Py<PyAny>> {
        let options = backtrack_options(max_distance, max_trials)?;
        let fallback = fallback_policy(fallback, fallback_budget, capture_vectors)?;
        let report = py
            .detach(|| self.0.propose(options, fallback))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
}

#[pyclass(
    name = "NativeCausalLmBoundRoleRecovery",
    module = "spiraltorch",
    frozen
)]
struct PyBoundRoleRecovery(NativeCausalLmBoundRoleRecovery);

#[pymethods]
impl PyBoundRoleRecovery {
    fn freeze_role(
        &self,
        py: Python<'_>,
        role: &Bound<'_, PyAny>,
    ) -> PyResult<PyBoundRoleArtifact> {
        let role = hidden_row(role, self.0.role_values(), "frozen role matrix")?;
        py.detach(|| self.0.freeze_role(&role))
            .map(PyBoundRoleArtifact)
            .map_err(error)
    }

    #[getter]
    fn route_policy(&self) -> &'static str {
        self.0.route_policy().as_str()
    }

    /// Guard a new rounded step on the stored direction without searching again.
    #[pyo3(signature=(*, max_distance, max_trials))]
    fn propose(
        &self,
        py: Python<'_>,
        max_distance: &Bound<'_, PyAny>,
        max_trials: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let options = backtrack_options(max_distance, max_trials)?;
        let report = py.detach(|| self.0.propose(options)).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    /// Score a decreasing list of radii, selecting the best guarded candidate by worst gain.
    fn select_radius(&self, py: Python<'_>, radii: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let count = radii.len()?;
        if !(1..=MAX_ROLE_RADIUS_TRIALS).contains(&count) {
            return Err(error(format!(
                "role radius selection needs 1..={MAX_ROLE_RADIUS_TRIALS} radii"
            )));
        }
        let mut values = Vec::with_capacity(count);
        for i in 0..count {
            let value = radii.get_item(i)?;
            reject_bool(&value)?;
            values.push(value.extract::<f64>()?);
        }
        let report = py.detach(|| self.0.select_radius(&values)).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }
}

/// Retain one supervised origin and initial search for repeated guarded proposals.
/// Pair-local routes may use a different marker selector in each compatible pair.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_gradient_values=None, route_policy="bank_wide".to_owned()), text_signature="(pairs, shared, role, gain, *, site, max_gradient_values=None, route_policy='bank_wide')")]
fn prepare_paired_bound_role_origin(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_gradient_values: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = super::extract_role_label)] route_policy: String,
) -> PyResult<PyBoundRoleOrigin> {
    let policy = CausalLmBoundRoleRoutePolicy::from_name(&route_policy).map_err(error)?;
    let cap = limit(
        max_gradient_values,
        NativeCausalLmBoundRoleOrigin::DEFAULT_MAX_GRADIENT_VALUES,
    )?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BoundBankInputs::extract(pairs, shared, role, Some(cap))?;
    py.detach(|| {
        prepare_origin(
            &bank.pairs(),
            &bank.shared,
            &bank.role,
            gain,
            site,
            cap,
            policy,
        )
    })
    .map(PyBoundRoleOrigin)
    .map_err(error)
}

#[pyfunction]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_distance))]
fn propose_paired_bound_role_common_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cap = step_radius(max_distance)?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BoundBankInputs::extract(pairs, shared, role, None)?;
    let report = py
        .detach(|| propose(&bank.pairs(), &bank.shared, &bank.role, gain, site, cap))
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
}

/// Guard a bounded sequence of halvings along one common direction.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_distance, max_trials))]
fn propose_paired_bound_role_backtracked_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
    max_trials: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let options = backtrack_options(max_distance, max_trials)?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BoundBankInputs::extract(pairs, shared, role, None)?;
    let report = py
        .detach(|| {
            propose_backtracked(&bank.pairs(), &bank.shared, &bank.role, gain, site, options)
        })
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
}

/// Check a bounded corrective face on a direction refusal, then retain the usual guard.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_distance, max_trials, capture_vectors=false))]
fn propose_paired_bound_role_refined_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
    max_trials: &Bound<'_, PyAny>,
    capture_vectors: bool,
) -> PyResult<Py<PyAny>> {
    let options = backtrack_options(max_distance, max_trials)?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BoundBankInputs::extract(pairs, shared, role, None)?;
    let record = py
        .detach(|| {
            propose_refined(
                &bank.pairs(),
                &bank.shared,
                &bank.role,
                gain,
                site,
                options,
                capture_vectors,
            )
        })
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(record).map_err(error)?)
}

/// Compare continued search and bounded face correction under one measured guard.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(pairs, shared, role, gain, *, site, max_distance, max_trials, fallback, fallback_budget, capture_vectors=false))]
fn propose_paired_bound_role_controlled_step(
    py: Python<'_>,
    pairs: &Bound<'_, PyAny>,
    shared: &Bound<'_, PyAny>,
    role: &Bound<'_, PyAny>,
    gain: &Bound<'_, PyAny>,
    site: &Bound<'_, PyString>,
    max_distance: &Bound<'_, PyAny>,
    max_trials: &Bound<'_, PyAny>,
    fallback: &Bound<'_, PyString>,
    fallback_budget: &Bound<'_, PyAny>,
    capture_vectors: bool,
) -> PyResult<Py<PyAny>> {
    let options = backtrack_options(max_distance, max_trials)?;
    let fallback = fallback_policy(fallback, fallback_budget, capture_vectors)?;
    let site = CausalLmRoleSite::from_name(&role_label(site)?).map_err(error)?;
    let gain = gain_value(gain)?;
    let bank = BoundBankInputs::extract(pairs, shared, role, None)?;
    let record = py
        .detach(|| {
            propose_controlled(
                &bank.pairs(),
                &bank.shared,
                &bank.role,
                gain,
                site,
                options,
                fallback,
            )
        })
        .map_err(error)?;
    crate::json::json_to_py(py, &serde_json::to_value(record).map_err(error)?)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBoundRoleArtifact>()?;
    module.add_class::<PyPreparedBoundRoleMatch>()?;
    module.add_class::<PyPreparedBoundRoleContinuation>()?;
    module.add_class::<PySpanBypassReference>()?;
    module.add_class::<PyPreparedReleaseBank>()?;
    module.add_class::<PyBoundRoleGenerator>()?;
    module.add_class::<PySpanQueryGenerator>()?;
    module.add_class::<command_gate::PySpanCommandGate>()?;
    module.add_class::<command_gate::PySpanCommandFit>()?;
    module.add_class::<command_gate::PySpanCommandRiskFit>()?;
    module.add_class::<command_gate::PySpanDelegateFit>()?;
    module.add_class::<command_gate::PySpanDelegateResponse>()?;
    module.add_class::<command_gate::PySpanResponseRoute>()?;
    module.add_class::<command_gate::PyInstructionPairFit>()?;
    module.add_class::<command_gate::PyInstructionCandidateScan>()?;
    module.add_class::<command_gate::PyProjectedOnsetFit>()?;
    module.add_class::<command_gate::PyProjectedStopFit>()?;
    module.add_class::<command_gate::PyProjectedContinuationFit>()?;
    module.add_class::<command_gate::PySpanFieldReader>()?;
    module.add_class::<command_gate::PySpanResponseRouteFit>()?;
    module.add_class::<PyPreparedPolarityQuery>()?;
    module.add_class::<PySpanTapDeployment>()?;
    module.add_class::<PySpanInventory>()?;
    module.add_class::<PySpanKeySelector>()?;
    module.add_class::<PyBoundRolePrefix>()?;
    module.add_class::<PyPositionedRoleProbe>()?;
    module.add_class::<PySuffixPositionPair>()?;
    module.add_class::<PySuffixKeySwapPair>()?;
    module.add_class::<PySuffixCeTrack>()?;
    module.add_class::<PyBoundRoleReadout>()?;
    module.add_class::<PyBoundRoleOrigin>()?;
    module.add_class::<PyBoundRoleRecovery>()?;
    module.add_function(wrap_pyfunction!(prepare_paired_bound_role_origin, module)?)?;
    module.add_function(wrap_pyfunction!(
        propose_paired_bound_role_common_step,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        propose_paired_bound_role_backtracked_step,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        propose_paired_bound_role_refined_step,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        propose_paired_bound_role_controlled_step,
        module
    )?)?;
    Ok(())
}
