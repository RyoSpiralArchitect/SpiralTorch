use super::*;
use st_nn::causal_lm::span_response_route::NativeCausalLmProjectedOnsetFit as OnsetFit;
use st_nn::causal_lm::span_response_route::{
    NativeCausalLmInstructionCandidateScan as Scan, NativeCausalLmSpanResponseRoute as Route,
    NativeCausalLmSpanResponseRouteFit as Fit,
};

#[pyclass(
    name = "NativeCausalLmProjectedContinuationFit",
    module = "spiraltorch"
)]
pub(crate) struct PyProjectedContinuationFit(
    st_nn::causal_lm::span_response_route::NativeCausalLmProjectedContinuationFit,
);
#[pymethods]
impl PyProjectedContinuationFit {
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        py.detach(|| self.0.add_answer(&prefix.0, &s, &t))
            .map_err(error)
    }
    fn propose(&self, py: Python<'_>, mode: &str) -> PyResult<Py<PyAny>> {
        let mode =
            st_nn::causal_lm::span_response_route::CausalLmProjectedContinuationMode::parse(mode)
                .map_err(error)?;
        let r = py.detach(|| self.0.propose(mode)).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
}

#[pyclass(name = "NativeCausalLmProjectedStopFit", module = "spiraltorch")]
pub(crate) struct PyProjectedStopFit(
    st_nn::causal_lm::span_response_route::NativeCausalLmProjectedStopFit,
);
#[pymethods]
impl PyProjectedStopFit {
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        py.detach(|| self.0.add_answer(&prefix.0, &s, &t))
            .map_err(error)
    }
    fn propose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = py.detach(|| self.0.propose()).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
}

#[pyclass(name = "NativeCausalLmProjectedOnsetFit", module = "spiraltorch")]
pub(crate) struct PyProjectedOnsetFit(OnsetFit);
#[pymethods]
impl PyProjectedOnsetFit {
    fn add_first(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?)
            .map_err(error)?;
        let target = dimension(target)?;
        let s = tokens(suffix_ids, n)?;
        py.detach(|| self.0.add_first(&prefix.0, &s, target))
            .map_err(error)
    }
    fn propose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = py.detach(|| self.0.propose()).map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
}

#[pyclass(
    name = "NativeCausalLmInstructionCandidateScan",
    module = "spiraltorch"
)]
pub(crate) struct PyInstructionCandidateScan(Scan);
#[pymethods]
impl PyInstructionCandidateScan {
    fn refresh(&mut self, py: Python<'_>, fit: &PyInstructionPairFit) -> PyResult<usize> {
        py.detach(|| self.0.refresh(&fit.0)).map_err(error)
    }

    fn consider(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let n = tail.len()?;
        self.0.input_count(&prefix.0, n).map_err(error)?;
        let ids = tokens(tail, n)?;
        py.detach(|| self.0.consider(&prefix.0, &ids))
            .map_err(error)
    }

    fn ranking(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let r = py.detach(|| self.0.ranking());
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
}

#[pyclass(name = "NativeCausalLmInstructionPairFit", module = "spiraltorch")]
pub(crate) struct PyInstructionPairFit(
    pub(super) st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit,
);
#[pymethods]
impl PyInstructionPairFit {
    fn optimal_candidate_scan(
        &self,
        py: Python<'_>,
        objective: &str,
    ) -> PyResult<PyInstructionCandidateScan> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        py.detach(|| self.0.optimal_candidate_scan(kind))
            .map(PyInstructionCandidateScan)
            .map_err(error)
    }

    fn candidate_scan(
        &self,
        py: Python<'_>,
        objective: &str,
    ) -> PyResult<PyInstructionCandidateScan> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        py.detach(|| self.0.candidate_scan(kind))
            .map(PyInstructionCandidateScan)
            .map_err(error)
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<(String, String)> {
        py.detach(|| self.0.checkpoint_with_id()).map_err(error)
    }

    #[pyo3(signature=(payload, *, expected_id))]
    fn restore_checkpoint(
        &mut self,
        py: Python<'_>,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<()> {
        use st_nn::causal_lm::span_response_route::NativeCausalLmInstructionPairFit as PairFit;
        let raw = session_input::text_bytes(payload, PairFit::MAX_CHECKPOINT_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let bytes = raw.as_bytes();
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        py.detach(|| self.0.restore_checkpoint(bytes, id))
            .map_err(error)
    }

    fn choice_pair_cache_values(
        &self,
        prefix: &PyBoundRolePrefix,
        tail_tokens: &Bound<'_, PyAny>,
        first_tokens: &Bound<'_, PyAny>,
        second_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        self.0
            .choice_pair_cache_values(
                &prefix.0,
                dimension(tail_tokens)?,
                dimension(first_tokens)?,
                dimension(second_tokens)?,
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(prefix,tail,answer_a,answer_b,*,first_choice,second_choice,max_pair_cache_values))]
    fn add_shared_choice_pair(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        answer_a: &Bound<'_, PyAny>,
        answer_b: &Bound<'_, PyAny>,
        first_choice: &Bound<'_, PyAny>,
        second_choice: &Bound<'_, PyAny>,
        max_pair_cache_values: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.collect_choice(
            py,
            prefix,
            tail,
            [answer_a, answer_b],
            [dimension(first_choice)?, dimension(second_choice)?],
            Some(dimension(max_pair_cache_values)?),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(prefix,tail,answer_a,answer_b,*,first_choice,second_choice))]
    fn add_choice_pair(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        answer_a: &Bound<'_, PyAny>,
        answer_b: &Bound<'_, PyAny>,
        first_choice: &Bound<'_, PyAny>,
        second_choice: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.collect_choice(
            py,
            prefix,
            tail,
            [answer_a, answer_b],
            [dimension(first_choice)?, dimension(second_choice)?],
            None,
        )
    }
    fn add_pair(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        first_targets: &Bound<'_, PyAny>,
        second_targets: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (n, a, b) = (tail.len()?, first_targets.len()?, second_targets.len()?);
        self.0.input_counts(&prefix.0, n, a, b).map_err(error)?;
        let (tail, first, second) = (
            tokens(tail, n)?,
            tokens(first_targets, a)?,
            tokens(second_targets, b)?,
        );
        let r = py
            .detach(|| self.0.add_pair(&prefix.0, &tail, &first, &second))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    fn propose_step(
        &self,
        py: Python<'_>,
        objective: &str,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        self.select_step(py, objective, None)
    }
    fn propose_cross_fit_step(
        &self,
        py: Python<'_>,
        objective: &str,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        let result = py
            .detach(|| self.0.propose_cross_fit_step(kind))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(result.report).map_err(error)?)?,
            PySpanResponseRoute(result.route),
        ))
    }

    #[pyo3(signature=(objective, *, radius_ticks))]
    fn pair_holdout(
        &self,
        py: Python<'_>,
        objective: &str,
        radius_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        let radius = dimension(radius_ticks)?;
        let r = py
            .detach(|| self.0.pair_holdout(kind, radius))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    #[pyo3(signature=(objective, *, radius_ticks))]
    fn propose_stable_step(
        &self,
        py: Python<'_>,
        objective: &str,
        radius_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        self.select_step(py, objective, Some(dimension(radius_ticks)?))
    }
}
impl PyInstructionPairFit {
    fn select_step(
        &self,
        py: Python<'_>,
        objective: &str,
        radius: Option<usize>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        let kind = st_nn::causal_lm::span_response_route::InstructionObjective::parse(objective)
            .map_err(error)?;
        let r = py
            .detach(|| match radius {
                Some(r) => self.0.propose_stable_step(kind, r),
                None => self.0.propose_step(kind),
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(r.report).map_err(error)?)?,
            PySpanResponseRoute(r.route),
        ))
    }
}
impl PyInstructionPairFit {
    fn collect_choice(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        tail: &Bound<'_, PyAny>,
        [a, b]: [&Bound<'_, PyAny>; 2],
        choice: [usize; 2],
        cap: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let (n, i, j) = (tail.len()?, a.len()?, b.len()?);
        match cap {
            Some(c) => self
                .0
                .shared_choice_input_counts(&prefix.0, n, i, j, choice, c),
            None => self.0.choice_input_counts(&prefix.0, n, i, j, choice),
        }
        .map_err(error)?;
        let (tail, a, b) = (tokens(tail, n)?, tokens(a, i)?, tokens(b, j)?);
        let result = py
            .detach(|| match cap {
                Some(c) => self
                    .0
                    .add_shared_choice_pair(&prefix.0, &tail, &a, &b, choice, c),
                None => self.0.add_choice_pair(&prefix.0, &tail, &a, &b, choice),
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(result).map_err(error)?)
    }
}
#[pyclass(name = "NativeCausalLmSpanResponseRouteFit", module = "spiraltorch")]
pub(crate) struct PySpanResponseRouteFit(pub(super) Fit);
#[pymethods]
impl PySpanResponseRouteFit {
    fn enable_value_contrast(&mut self) -> PyResult<()> {
        self.0.enable_value_contrast().map_err(error)
    }
    #[pyo3(signature=(model,*,max_norm))]
    fn propose_value_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let u = py
            .detach(|| self.0.propose_value_step(&model.inner, limit))
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
    #[pyo3(signature=(model,*,max_norm,command_error_ticks,evidence_error_ticks))]
    fn propose_value_reliability_step(
        &self,
        py: Python<'_>,
        model: &PyNativeCausalLm,
        max_norm: &Bound<'_, PyAny>,
        command_error_ticks: &Bound<'_, PyAny>,
        evidence_error_ticks: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        reject_bool(max_norm)?;
        let limit = max_norm.extract()?;
        let bounds = reliability(command_error_ticks, evidence_error_ticks)?;
        let u = py
            .detach(|| {
                self.0
                    .propose_value_reliability_step(&model.inner, limit, bounds)
            })
            .map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
    fn add_answer(
        &mut self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.input_counts(&prefix.0, n, k).map_err(error)
        })?;
        let a = py
            .detach(|| self.0.add_answer(&prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn propose_step(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, PySpanResponseRoute)> {
        let u = py.detach(|| self.0.propose_step()).map_err(error)?;
        Ok((
            crate::json::json_to_py(py, &serde_json::to_value(u.report).map_err(error)?)?,
            PySpanResponseRoute(u.route),
        ))
    }
}
#[pyclass(
    name = "NativeCausalLmSpanResponseRoute",
    module = "spiraltorch",
    frozen
)]
pub(crate) struct PySpanResponseRoute(pub(super) Route);
#[pymethods]
impl PySpanResponseRoute {
    #[pyo3(signature=(stop,ticks,*,expected_id))]
    fn projected_continuation_fit(
        &self,
        stop: &Bound<'_, PyString>,
        ticks: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<PyProjectedContinuationFit> {
        let raw = session_input::text_bytes(stop, Route::MAX_STOP_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let n = ticks.len()?;
        if n > OnsetFit::MAX_GRID {
            return Err(error("too many continuation weights"));
        }
        let grid = tokens(ticks, n)?
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        self.0
            .projected_continuation_fit(raw.as_bytes(), id, &grid)
            .map(PyProjectedContinuationFit)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,recipe,*,expected_id,max_new_tokens))]
    fn projected_continuation_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let raw = session_input::text_bytes(recipe, Route::MAX_CONTINUATION_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let s = tokens(suffix_ids, n)?;
        let bytes = raw.as_bytes();
        py.detach(|| {
            self.0
                .projected_continuation_generator(&prefix.0, &s, h, bytes, id)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,target_ids,recipe,*,expected_id))]
    fn projected_continuation_teacher(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Py<PyAny>> {
        let raw = session_input::text_bytes(recipe, Route::MAX_CONTINUATION_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(error)
        })?;
        let bytes = raw.as_bytes();
        let a = py
            .detach(|| {
                self.0
                    .projected_continuation_teacher(&prefix.0, &s, &t, bytes, id)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }

    #[pyo3(signature=(onset,ticks,*,expected_id))]
    fn projected_stop_fit(
        &self,
        onset: &Bound<'_, PyString>,
        ticks: &Bound<'_, PyAny>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<PyProjectedStopFit> {
        let raw = session_input::text_bytes(onset, Route::MAX_ONSET_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let n = ticks.len()?;
        if n > OnsetFit::MAX_GRID {
            return Err(error("too many stop weights"));
        }
        let grid = tokens(ticks, n)?
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        self.0
            .projected_stop_fit(raw.as_bytes(), id, &grid)
            .map(PyProjectedStopFit)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,recipe,*,expected_id,max_new_tokens))]
    fn projected_stop_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let raw = session_input::text_bytes(recipe, Route::MAX_STOP_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let s = tokens(suffix_ids, n)?;
        let bytes = raw.as_bytes();
        py.detach(|| self.0.projected_stop_generator(&prefix.0, &s, h, bytes, id))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,target_ids,recipe,*,expected_id))]
    fn projected_stop_teacher(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Py<PyAny>> {
        let raw = session_input::text_bytes(recipe, Route::MAX_STOP_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(error)
        })?;
        let bytes = raw.as_bytes();
        let a = py
            .detach(|| self.0.projected_stop_teacher(&prefix.0, &s, &t, bytes, id))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn projected_onset_fit(&self, ticks: &Bound<'_, PyAny>) -> PyResult<PyProjectedOnsetFit> {
        let n = ticks.len()?;
        if n > OnsetFit::MAX_GRID {
            return Err(error("too many onset weights"));
        }
        let grid = tokens(ticks, n)?
            .into_iter()
            .map(u16::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        self.0
            .projected_onset_fit(&grid)
            .map(PyProjectedOnsetFit)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,recipe,*,expected_id,max_new_tokens))]
    fn projected_onset_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let raw = session_input::text_bytes(recipe, Route::MAX_ONSET_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let s = tokens(suffix_ids, n)?;
        let bytes = raw.as_bytes();
        py.detach(|| {
            self.0
                .projected_onset_generator(&prefix.0, &s, h, bytes, id)
        })
        .map(PySpanQueryGenerator)
        .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,target_ids,recipe,*,expected_id))]
    fn projected_onset_teacher(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
        recipe: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Py<PyAny>> {
        let raw = session_input::text_bytes(recipe, Route::MAX_ONSET_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(error)
        })?;
        let bytes = raw.as_bytes();
        let a = py
            .detach(|| self.0.projected_onset_teacher(&prefix.0, &s, &t, bytes, id))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn shared_teacher_answer(
        &self,
        py: Python<'_>,
        other: &PySpanResponseRoute,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0
                .shared_teacher_counts(&other.0, &prefix.0, n, k)
                .map_err(error)
        })?;
        let a = py
            .detach(|| self.0.shared_teacher_answer(&other.0, &prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    fn teacher_answer(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        target_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (s, t) = teacher_ids(suffix_ids, target_ids, |n, k| {
            self.0.teacher_counts(&prefix.0, n, k).map_err(error)
        })?;
        let a = py
            .detach(|| self.0.teacher_answer(&prefix.0, &s, &t))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(a).map_err(error)?)
    }
    #[staticmethod]
    #[pyo3(signature=(head,gate,response,payload,*,expected_id))]
    fn from_json(
        py: Python<'_>,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        response: &PySpanDelegateResponse,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Route::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        let bytes = raw.as_bytes();
        py.detach(|| Route::from_json(&head.0, &gate.0, &response.0, bytes, id))
            .map(Self)
            .map_err(error)
    }
    #[staticmethod]
    #[pyo3(signature=(model,head,gate,response,payload,*,expected_id))]
    fn from_model_json(
        py: Python<'_>,
        model: &PyNativeCausalLm,
        head: &PyBoundRoleArtifact,
        gate: &PySpanCommandGate,
        response: &PySpanDelegateResponse,
        payload: &Bound<'_, PyString>,
        expected_id: &Bound<'_, PyString>,
    ) -> PyResult<Self> {
        let raw = session_input::text_bytes(payload, Route::MAX_JSON_BYTES)?;
        let pin = session_input::text_bytes(expected_id, 71)?;
        let bytes = raw.as_bytes();
        let id = std::str::from_utf8(pin.as_bytes()).map_err(error)?;
        py.detach(|| Route::from_model_json(&model.inner, &head.0, &gate.0, &response.0, bytes, id))
            .map(Self)
            .map_err(error)
    }
    #[getter]
    fn artifact_id(&self) -> &str {
        self.0.artifact_id()
    }
    fn to_json(&self) -> PyResult<String> {
        self.0.to_json().map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_tokens,*,max_new_tokens))]
    fn comparison_cache_budget(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_tokens: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let b = self
            .0
            .comparison_cache_budget(
                &prefix.0,
                dimension(suffix_tokens)?,
                dimension(max_new_tokens)?,
            )
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(b).map_err(error)?)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens,max_pair_cache_values,hash_logits=false))]
    fn compare_response(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
        max_pair_cache_values: &Bound<'_, PyAny>,
        hash_logits: bool,
    ) -> PyResult<Py<PyAny>> {
        let h = dimension(max_new_tokens)?;
        let cap = dimension(max_pair_cache_values)?;
        let n = suffix_ids.len()?;
        self.0
            .admit_comparison(&prefix.0, n, h, cap, hash_logits)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        let r = py
            .detach(|| {
                self.0
                    .compare_response(&prefix.0, &ids, h, cap, hash_logits)
            })
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(r).map_err(error)?)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens))]
    fn query_without_response(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let h = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, h)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_without_response(&prefix.0, &ids, h))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
    #[pyo3(signature=(prefix,suffix_ids,*,max_new_tokens))]
    fn query_generator(
        &self,
        py: Python<'_>,
        prefix: &PyBoundRolePrefix,
        suffix_ids: &Bound<'_, PyAny>,
        max_new_tokens: &Bound<'_, PyAny>,
    ) -> PyResult<PySpanQueryGenerator> {
        let horizon = dimension(max_new_tokens)?;
        let n = self
            .0
            .input_count(&prefix.0, suffix_ids.len()?, horizon)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.query_generator(&prefix.0, &ids, horizon))
            .map(PySpanQueryGenerator)
            .map_err(error)
    }
}
