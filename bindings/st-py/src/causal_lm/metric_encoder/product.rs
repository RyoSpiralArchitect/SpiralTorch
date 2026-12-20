// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_nn::causal_lm::{MetricProduct, MetricProductContext};

#[pyclass(name = "MetricProduct", module = "spiraltorch.nn", frozen)]
pub(super) struct PyProduct(pub(super) MetricProduct);
#[pyclass(name = "MetricProductContext", module = "spiraltorch.nn", frozen)]
pub(super) struct PyProductContext(MetricProductContext);
#[pyclass(name = "ProductMetricChoice", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricChoice(st_nn::causal_lm::ProductMetricChoice);
#[pyclass(name = "ProductMetricFit", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricFit(st_nn::causal_lm::ProductMetricFit);
#[pyclass(name = "ProjectivePlaneProbe", module = "spiraltorch.nn", frozen)]
pub(super) struct PyPlaneProbe(st_nn::causal_lm::ProjectivePlaneProbe);
#[pyclass(name = "ProjectivePlaneChoice", module = "spiraltorch.nn", frozen)]
pub(super) struct PyPlaneChoice(st_nn::causal_lm::ProjectivePlaneChoice);
#[pyclass(name = "ProjectiveTangentStep", module = "spiraltorch.nn", frozen)]
pub(super) struct PyTangentStep(st_nn::causal_lm::ProjectiveTangentStep);

struct PolicyInputs {
    ids: Vec<usize>,
    shape: [usize; 2],
    labels: Option<Vec<i64>>,
    factor: usize,
    steps: usize,
    rates: [f64; 2],
}

impl PyProduct {
    #[allow(clippy::too_many_arguments)]
    fn policy_inputs(
        &self,
        budgeted: bool,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        steps: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PolicyInputs> {
        let shape = super::shape(shape)?;
        let (factor, steps) = (dimension(factor)?, dimension(steps)?);
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let admit = if budgeted {
            MetricProduct::metric_budget_input_count
        } else {
            MetricProduct::metric_fit_input_count
        };
        let n = admit(&self.0, shape, labels.is_some(), factor, steps, rates).map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        Ok(PolicyInputs {
            ids,
            shape,
            labels,
            factor,
            steps,
            rates,
        })
    }
}

#[pyclass(name = "ProductMetricAlignment", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricAlignment(st_nn::causal_lm::ProductMetricAlignment);

#[pymethods]
impl PyMetricAlignment {
    #[getter]
    fn chart(&self) -> PyEncoder {
        PyEncoder(self.0.chart.clone())
    }
    #[getter]
    fn applied(&self) -> bool {
        self.0.applied
    }
    #[getter]
    fn protected_rank(&self) -> usize {
        self.0.protected_rank
    }
    #[getter]
    fn paired_tokens(&self) -> usize {
        self.0.paired_tokens
    }
    #[getter]
    fn before_squared(&self) -> f64 {
        self.0.before_squared
    }
    #[getter]
    fn proposal_squared(&self) -> f64 {
        self.0.proposal_squared
    }
    #[getter]
    fn anchor_drift(&self) -> f64 {
        self.0.anchor_drift
    }
}

#[pyclass(name = "ProductMetricRecall", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricRecall(st_nn::causal_lm::ProductMetricRecall);

#[pymethods]
impl PyMetricRecall {
    #[getter]
    fn left(&self) -> PyEncoder {
        PyEncoder(self.0.left.clone())
    }
    #[getter]
    fn right(&self) -> PyEncoder {
        PyEncoder(self.0.right.clone())
    }
    #[getter]
    fn source(&self) -> &'static str {
        self.0.source.key()
    }
    #[getter]
    fn nearest_squared(&self) -> Option<f64> {
        self.0.nearest_squared
    }
    #[getter]
    fn rival_squared(&self) -> Option<f64> {
        self.0.rival_squared
    }
}

#[pyclass(name = "ProductMetricRefinement", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricRefinement(st_nn::causal_lm::ProductMetricRefinement);

#[pymethods]
impl PyMetricRefinement {
    #[getter]
    fn initial_loss(&self) -> f32 {
        self.0.initial_loss
    }
    #[getter]
    fn final_loss(&self) -> f32 {
        self.0.final_loss()
    }
    #[getter]
    fn applied_steps(&self) -> usize {
        self.0.applied_steps
    }
    #[getter]
    fn committed_margin(&self) -> Option<f64> {
        self.0.committed_margin
    }
    #[getter]
    fn bank(&self) -> PyMetricBank {
        PyMetricBank(self.0.bank.clone())
    }
    #[getter]
    fn metric(&self) -> &'static str {
        self.0.metric.key()
    }
    #[getter]
    fn before(&self) -> f32 {
        self.0.before
    }
    #[getter]
    fn proposal(&self) -> f32 {
        self.0.proposal
    }
    #[getter]
    fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[getter]
    fn protected_rank(&self) -> usize {
        self.0.protected_rank
    }
    #[getter]
    fn anchor_drift(&self) -> f64 {
        self.0.anchor_drift
    }
    #[getter]
    fn trials(&self) -> usize {
        self.0.trials
    }
    #[getter]
    fn radii_tried(&self) -> usize {
        self.0.radii_tried
    }
    #[getter]
    fn applied_margin_scope(&self) -> Option<&'static str> {
        self.0.applied_margin_scope
    }
    #[getter]
    fn applied_radius(&self) -> f64 {
        self.0.applied_radius
    }
    #[getter]
    fn rank_rejections(&self) -> usize {
        self.0.rank_rejections
    }
    #[getter]
    fn retained_margin(&self) -> Option<f64> {
        self.0.retained_margin
    }
    #[getter]
    fn reference_rank(&self) -> Option<usize> {
        self.0.reference_rank
    }
    #[getter]
    fn visible_fraction(&self) -> Option<f64> {
        self.0.visible_fraction
    }
    #[getter]
    fn unseen_norm(&self) -> Option<f64> {
        self.0.unseen_norm
    }
    #[getter]
    fn visibility_rejections(&self) -> usize {
        self.0.visibility_rejections
    }
    #[getter]
    fn margin_gradient_norm(&self) -> Option<f64> {
        self.0.margin_gradient_norm
    }
    #[getter]
    fn margin_cosine(&self) -> Option<f64> {
        self.0.margin_cosine
    }
    #[getter]
    fn margin_conflicts(&self) -> Option<usize> {
        self.0.margin_conflicts
    }
    #[getter]
    fn applied(&self) -> bool {
        self.0.applied
    }
}

fn ranked_update(
    radius: &Bound<'_, PyAny>,
    retain: &Bound<'_, PyAny>,
    max_unseen_norm: Option<&Bound<'_, PyAny>>,
    margin_steering: Option<&Bound<'_, PyAny>>,
    margin_scope: &str,
) -> PyResult<st_nn::causal_lm::RankedChartUpdate> {
    st_nn::causal_lm::RankedChartStep {
        radius: number(radius)?,
        retain: number(retain)?,
        max_unseen_norm: max_unseen_norm.map(number).transpose()?,
        margin_steering: margin_steering.map(number).transpose()?.unwrap_or(0.0),
    }
    .with_margin_scope(margin_scope)
    .map_err(error)
}

#[pyclass(name = "RankedChartSession", module = "spiraltorch.nn", frozen)]
pub(super) struct PyRankedSession(st_nn::causal_lm::RankedChartSession);

#[pymethods]
impl PyRankedSession {
    #[getter]
    fn bank(&self) -> PyMetricBank {
        PyMetricBank(self.0.bank().clone())
    }
    #[getter]
    fn last(&self) -> Option<PyMetricRefinement> {
        self.0.last().cloned().map(PyMetricRefinement)
    }
    #[getter]
    fn applied_steps(&self) -> usize {
        self.0.applied_steps()
    }
    #[getter]
    fn remaining_steps(&self) -> usize {
        self.0.remaining_steps()
    }
    #[getter]
    fn committed_margin(&self) -> f64 {
        self.0.committed_margin()
    }

    /// Return a new branch after one batch. Inspect last.applied before continuing.
    fn advance(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let shape = super::shape(shape)?;
        let ids = tokens(windows, self.0.batch_input_count(shape).map_err(error)?)?;
        py.detach(|| self.0.advance(&ids, shape))
            .map(Self)
            .map_err(error)
    }
}

#[pyclass(name = "ProductMetricBank", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricBank(st_nn::causal_lm::ProductMetricBank);

#[pymethods]
impl PyMetricBank {
    /// Includes learned suffix IDs. Keep the digest independently.
    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.0.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }

    /// Return a new bank; the empty template remains reusable.
    fn restore_checkpoint(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let pin = session_input::pin(expected_id)?;
        let raw = payload.as_bytes();
        py.detach(|| self.0.restore_checkpoint(raw, &pin))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn factor(&self) -> usize {
        self.0.factor()
    }
    #[getter]
    fn suffix_len(&self) -> usize {
        self.0.suffix_len()
    }
    #[getter]
    fn separate_gates(&self) -> bool {
        self.0.separate_gates()
    }
    #[getter]
    fn contexts(&self) -> usize {
        self.0.contexts()
    }
    #[getter]
    fn refinements(&self) -> usize {
        self.0.refinements()
    }
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps()
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn metrics(&self) -> Vec<&'static str> {
        self.0.metrics().iter().map(|m| m.key()).collect()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses().to_vec()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected()
    }

    /// Return the two encoders for the observed prompt, without a training label.
    fn recall(&self, prompt_ids: &Bound<'_, PyAny>) -> PyResult<(PyEncoder, PyEncoder)> {
        let n = self
            .0
            .prompt_input_count(prompt_ids.len()?)
            .map_err(error)?;
        self.0
            .recall(&tokens(prompt_ids, n)?)
            .map(|(a, b)| (PyEncoder(a), PyEncoder(b)))
            .map_err(error)
    }

    /// Cache one recalled expert. The snapshot does not reroute on append.
    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyProductContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let n = self
            .0
            .prefill_count(prompt_ids.len()?, budget)
            .map_err(error)?;
        let ids = tokens(prompt_ids, n)?;
        py.detach(|| self.0.prefill(ids, budget))
            .map(PyProductContext)
            .map_err(error)
    }

    /// Align flat alias suffixes with registered keys without updating the bank or decoder.
    #[pyo3(signature=(chart,aliases,anchors,*,ridge))]
    fn align_chart(
        &self,
        py: Python<'_>,
        chart: &PyEncoder,
        aliases: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        ridge: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricAlignment> {
        let ridge = number(ridge)?;
        let n = aliases.len()?;
        self.0.check_alignment(&chart.0, n, ridge).map_err(error)?;
        if anchors.len()? != n {
            return Err(error("alias and anchor lengths must match"));
        }
        let a = tokens(aliases, n)?;
        let b = tokens(anchors, n)?;
        py.detach(|| self.0.align_chart(&chart.0, &a, &b, ridge))
            .map(PyMetricAlignment)
            .map_err(error)
    }

    /// Align two disjoint sets of unseen suffixes without naming a target key.
    #[pyo3(signature=(chart,first,second,*,ridge))]
    fn align_views(
        &self,
        py: Python<'_>,
        chart: &PyEncoder,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        ridge: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricAlignment> {
        let ridge = number(ridge)?;
        let n = first.len()?;
        self.0
            .check_view_alignment(&chart.0, n, ridge)
            .map_err(error)?;
        if second.len()? != n {
            return Err(error("view lengths must match"));
        }
        let a = tokens(first, n)?;
        let b = tokens(second, n)?;
        py.detach(|| self.0.align_views(&chart.0, &a, &b, ridge))
            .map(PyMetricAlignment)
            .map_err(error)
    }

    /// Search an explicit chart on an exact miss. Both thresholds use mean squared units.
    #[pyo3(signature=(prompt_ids,chart,*,max_squared,min_gap))]
    fn recall_nearby(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        chart: &PyEncoder,
        max_squared: &Bound<'_, PyAny>,
        min_gap: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricRecall> {
        let n = self
            .0
            .prompt_input_count(prompt_ids.len()?)
            .map_err(error)?;
        let ids = tokens(prompt_ids, n)?;
        let (limit, gap) = (number(max_squared)?, number(min_gap)?);
        py.detach(|| self.0.recall_nearby(&ids, &chart.0, limit, gap))
            .map(PyMetricRecall)
            .map_err(error)
    }

    /// Train the registered metric's attention slopes at a frozen gate.
    #[pyo3(signature=(windows,shape,*,radius))]
    fn refine_chart(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricRefinement> {
        let shape = super::shape(shape)?;
        let radius = number(radius)?;
        let n = self
            .0
            .refinement_input_count(shape, radius)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        py.detach(|| self.0.refine_chart(&ids, shape, radius))
            .map(PyMetricRefinement)
            .map_err(error)
    }

    /// Project out the current expert's feature rows on the unlabeled anchors.
    #[pyo3(signature=(windows,shape,anchors,anchor_shape,*,radius))]
    fn refine_chart_protected(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        anchor_shape: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricRefinement> {
        let shape = super::shape(shape)?;
        let anchor_shape = super::shape(anchor_shape)?;
        let radius = number(radius)?;
        let [n, k] = self
            .0
            .protected_refinement_counts(shape, anchor_shape, radius)
            .map_err(error)?;
        if windows.len()? != n || anchors.len()? != k {
            return Err(error("wrong training or protected chart length"));
        }
        let ids = tokens(windows, n)?;
        let anchors = tokens(anchors, k)?;
        py.detach(|| {
            self.0
                .refine_chart_protected(&ids, shape, &anchors, anchor_shape, radius)
        })
        .map(PyMetricRefinement)
        .map_err(error)
    }

    /// Pin original rank gaps across changing batches on one registered expert.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(prompts,prompt_shape,*,radius,retain,anchors=None,anchor_shape=None,max_unseen_norm=None,margin_steering=None,margin_scope="mean"))]
    fn ranked_chart_session(
        &self,
        py: Python<'_>,
        prompts: &Bound<'_, PyAny>,
        prompt_shape: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        retain: &Bound<'_, PyAny>,
        anchors: Option<&Bound<'_, PyAny>>,
        anchor_shape: Option<&Bound<'_, PyAny>>,
        max_unseen_norm: Option<&Bound<'_, PyAny>>,
        margin_steering: Option<&Bound<'_, PyAny>>,
        margin_scope: &str,
    ) -> PyResult<PyRankedSession> {
        let refs = super::shape(prompt_shape)?;
        let dims = anchor_shape.map(super::shape).transpose()?;
        if anchors.is_some() != dims.is_some() {
            return Err(error("supply anchors and anchor_shape together"));
        }
        let step = ranked_update(
            radius,
            retain,
            max_unseen_norm,
            margin_steering,
            margin_scope,
        )?;
        let [r, k] = self
            .0
            .ranked_session_counts(refs, dims, step)
            .map_err(error)?;
        if prompts.len()? != r || anchors.map(|v| v.len()).transpose()?.unwrap_or(0) != k {
            return Err(error("wrong rank reference or anchor length"));
        }
        let prompts = tokens(prompts, r)?;
        let anchors = anchors.map(|v| tokens(v, k)).transpose()?;
        py.detach(|| {
            self.0
                .ranked_chart_session((&prompts, refs), anchors.as_deref().zip(dims), step)
        })
        .map(PyRankedSession)
        .map_err(error)
    }

    /// Keep a strict next-token winner on each exact-recall reference prompt.
    /// Optionally limit rounded slope motion outside the reference feature span.
    /// With positive steering, margin_scope="per_prompt" uses individual
    /// gap directions instead of the mean. "paired" compares both rounded
    /// endpoints at each radius before deciding whether to shrink the step.
    /// max_steps (1..16, default 1) keeps the original gaps until the first
    /// rejection. applied_steps and committed_margin describe the returned bank.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(windows,shape,prompts,prompt_shape,*,radius,retain,anchors=None,anchor_shape=None,max_unseen_norm=None,margin_steering=None,margin_scope="mean",max_steps=None))]
    fn refine_chart_ranked(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        prompts: &Bound<'_, PyAny>,
        prompt_shape: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        retain: &Bound<'_, PyAny>,
        anchors: Option<&Bound<'_, PyAny>>,
        anchor_shape: Option<&Bound<'_, PyAny>>,
        max_unseen_norm: Option<&Bound<'_, PyAny>>,
        margin_steering: Option<&Bound<'_, PyAny>>,
        margin_scope: &str,
        max_steps: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyMetricRefinement> {
        let max_steps = limit(max_steps, 1)?;
        let shape = super::shape(shape)?;
        let refs = super::shape(prompt_shape)?;
        let dims = anchor_shape.map(super::shape).transpose()?;
        if anchors.is_some() != dims.is_some() {
            return Err(error("supply anchors and anchor_shape together"));
        }
        let step = ranked_update(
            radius,
            retain,
            max_unseen_norm,
            margin_steering,
            margin_scope,
        )?;
        let [n, r, k] = self
            .0
            .ranked_series_counts(shape, refs, dims, step, max_steps)
            .map_err(error)?;
        if windows.len()? != n
            || prompts.len()? != r
            || anchors.map(|v| v.len()).transpose()?.unwrap_or(0) != k
        {
            return Err(error("wrong training, rank reference or anchor length"));
        }
        let ids = tokens(windows, n)?;
        let prompts = tokens(prompts, r)?;
        let anchors = anchors.map(|v| tokens(v, k)).transpose()?;
        py.detach(|| {
            self.0.refine_chart_ranked_steps(
                &ids,
                shape,
                (&prompts, refs),
                anchors.as_deref().zip(dims),
                step,
                max_steps,
            )
        })
        .map(PyMetricRefinement)
        .map_err(error)
    }

    /// Score only the last token of each row. Group prompts by suffix.
    #[pyo3(signature=(windows,shape,*,intercept_rate,slope_rate))]
    fn step(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let shape = super::shape(shape)?;
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let n = self.0.step_input_count(shape, rates).map_err(error)?;
        let ids = tokens(windows, n)?;
        py.detach(|| self.0.step(&ids, shape, rates))
            .map(Self)
            .map_err(error)
    }
}

#[pyclass(name = "ProductMetricTracker", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricTracker(st_nn::causal_lm::ProductMetricTracker);

#[pymethods]
impl PyMetricTracker {
    #[getter]
    fn left(&self) -> PyEncoder {
        PyEncoder(self.0.left().clone())
    }
    #[getter]
    fn right(&self) -> PyEncoder {
        PyEncoder(self.0.right().clone())
    }
    #[getter]
    fn factor(&self) -> usize {
        self.0.factor()
    }
    #[getter]
    fn switch_cost(&self) -> f64 {
        self.0.switch_cost()
    }
    #[getter]
    fn metrics(&self) -> Vec<&'static str> {
        self.0.metrics().iter().map(|m| m.key()).collect()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses().to_vec()
    }
    #[getter]
    fn credit(&self) -> Vec<f64> {
        self.0.credit().to_vec()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected()
    }
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps()
    }
    #[getter]
    fn switches(&self) -> usize {
        self.0.switches()
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens()
    }

    /// Compare at the incoming gate and train the selected policy once.
    #[pyo3(signature=(windows,shape,*,intercept_rate,slope_rate,labels=None))]
    fn step(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let shape = super::shape(shape)?;
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let n = self
            .0
            .step_input_count(shape, labels.is_some(), rates)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| self.0.step(&ids, shape, labels.as_deref(), rates))
            .map(Self)
            .map_err(error)
    }
}

#[pyclass(name = "ProductMetricBudget", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricBudget(st_nn::causal_lm::ProductMetricBudget);

#[pymethods]
impl PyMetricBudget {
    #[getter]
    fn search(&self) -> PyMetricRace {
        PyMetricRace(self.0.search.clone())
    }
    #[getter]
    fn left(&self) -> PyEncoder {
        PyEncoder(self.0.left.clone())
    }
    #[getter]
    fn right(&self) -> PyEncoder {
        PyEncoder(self.0.right().clone())
    }
    #[getter]
    fn horizons(&self) -> Vec<usize> {
        self.0.horizons.clone()
    }
    #[getter]
    fn continuation(&self) -> Vec<f32> {
        self.0.continuation.clone()
    }
    #[getter]
    fn reused_endpoint(&self) -> bool {
        self.0.reused_endpoint
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

#[pyclass(name = "ProductMetricRace", module = "spiraltorch.nn", frozen)]
pub(super) struct PyMetricRace(st_nn::causal_lm::ProductMetricRace);

#[pymethods]
impl PyMetricRace {
    #[getter]
    fn left(&self) -> PyEncoder {
        PyEncoder(self.0.left.clone())
    }
    #[getter]
    fn right(&self) -> PyEncoder {
        PyEncoder(self.0.right.clone())
    }
    #[getter]
    fn metrics(&self) -> Vec<&'static str> {
        self.0.metrics.iter().map(|m| m.key()).collect()
    }
    #[getter]
    fn updates(&self) -> Vec<usize> {
        self.0.updates.clone()
    }
    #[getter]
    fn trace(&self) -> Vec<f32> {
        self.0.trace.clone()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

#[pymethods]
impl PyMetricFit {
    #[getter]
    fn left(&self) -> PyEncoder {
        PyEncoder(self.0.left.clone())
    }
    #[getter]
    fn right(&self) -> PyEncoder {
        PyEncoder(self.0.right.clone())
    }
    #[getter]
    fn metrics(&self) -> Vec<&'static str> {
        self.0.metrics.iter().map(|m| m.key()).collect()
    }
    #[getter]
    fn trace(&self) -> Vec<f32> {
        self.0.trace.clone()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected
    }
    #[getter]
    fn steps(&self) -> usize {
        self.0.steps
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

#[pymethods]
impl PyMetricChoice {
    #[getter]
    fn encoder(&self) -> PyEncoder {
        PyEncoder(self.0.encoder.clone())
    }
    #[getter]
    fn metrics(&self) -> Vec<&'static str> {
        self.0.metrics.iter().map(|m| m.key()).collect()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
}

#[pymethods]
impl PyTangentStep {
    #[getter]
    fn encoder(&self) -> PyEncoder {
        PyEncoder(self.0.encoder.clone())
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[getter]
    fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[getter]
    fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
    #[getter]
    fn lengths(&self) -> Vec<f64> {
        self.0.lengths.clone()
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[getter]
    fn selected(&self) -> usize {
        self.0.selected
    }
}

#[pymethods]
impl PyPlaneChoice {
    #[getter]
    fn axes(&self) -> (usize, usize) {
        self.0.axes.into()
    }
    #[getter]
    fn initial_gradient(&self) -> f32 {
        self.0.initial_gradient
    }
    #[getter]
    fn candidates(&self) -> usize {
        self.0.candidates
    }
    #[getter]
    fn probe(&self) -> Option<PyPlaneProbe> {
        self.0.probe.clone().map(PyPlaneProbe)
    }
}

#[pymethods]
impl PyPlaneProbe {
    #[getter]
    fn encoder(&self) -> PyEncoder {
        PyEncoder(self.0.encoder.clone())
    }
    #[getter]
    fn losses(&self) -> Vec<f32> {
        self.0.losses.to_vec()
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn angular_curvature(&self) -> f64 {
        self.0.angular_curvature
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.0.angle
    }
}

#[pymethods]
impl PyProduct {
    /// Return flat logits and [B,H,T,2] policy probabilities in a single pass.
    #[pyo3(signature=(ids,shape,*,last_only=true))]
    fn forward(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, last_only).map_err(error)?)?;
        py.detach(|| {
            self.0
                .forward(&ids, shape, last_only)
                .map(|r| (r.logits.data().to_vec(), r.weights))
        })
        .map_err(error)
    }
    /// Return left and right partials of one CE. Only the left owns the policy.
    #[pyo3(signature=(windows,shape,*,labels=None))]
    fn loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss)> {
        let shape = super::shape(shape)?;
        let n = self
            .0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| self.0.loss_gradients(&ids, shape, labels.as_deref()))
            .map(|(a, b)| (PyLoss(a), PyLoss(b)))
            .map_err(error)
    }

    /// Select a compatible distance on this batch. Both partials are for
    /// the winner. No SGD update or derivative through the discrete choice.
    #[pyo3(signature=(windows,shape,factor,*,labels=None))]
    fn select_metric_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, PyMetricChoice)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let n = self
            .0
            .metric_selection_input_count(shape, labels.is_some(), factor)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0
                .select_metric_gradients(&ids, shape, labels.as_deref(), factor)
        })
        .map(|(a, b, c)| (PyLoss(a), PyLoss(b), PyMetricChoice(c)))
        .map_err(error)
    }

    /// Train independent query policies on the same batch. Return both
    /// encoders after the winning steps; the original pair stays unchanged.
    #[pyo3(signature=(windows,shape,factor,steps,*,intercept_rate,slope_rate,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit_metric_policy(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        steps: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyMetricFit> {
        let p = self.policy_inputs(
            false,
            windows,
            shape,
            factor,
            steps,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        py.detach(|| {
            self.0.fit_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
        })
        .map(PyMetricFit)
        .map_err(error)
    }

    /// Begin exact suffix recall with shared or per-distance policies.
    fn policy_bank(
        &self,
        factor: &Bound<'_, PyAny>,
        suffix_len: &Bound<'_, PyAny>,
        separate_gates: bool,
    ) -> PyResult<PyMetricBank> {
        self.0
            .policy_bank(dimension(factor)?, dimension(suffix_len)?, separate_gates)
            .map(PyMetricBank)
            .map_err(error)
    }

    /// Begin a forkable stream with a nonnegative batch-mean CE switching cost.
    fn track_metric_policy(
        &self,
        factor: &Bound<'_, PyAny>,
        switch_cost: &Bound<'_, PyAny>,
    ) -> PyResult<PyMetricTracker> {
        self.0
            .track_metric_policy(dimension(factor)?, number(switch_cost)?)
            .map(PyMetricTracker)
            .map_err(error)
    }

    /// Share a total of K..=24 policy updates across K candidate distances.
    /// Search holds the decision snapshot. Left and right give the final model.
    #[pyo3(signature=(windows,shape,factor,budget,*,intercept_rate,slope_rate,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn budget_metric_policy(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        budget: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyMetricBudget> {
        let p = self.policy_inputs(
            true,
            windows,
            shape,
            factor,
            budget,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        py.detach(|| {
            self.0.budget_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
        })
        .map(PyMetricBudget)
        .map_err(error)
    }

    /// Drop uncompetitive policies before backward. Read updates for actual
    /// step counts; trace has updates[i] + 1 losses per candidate.
    #[pyo3(signature=(windows,shape,factor,steps,*,intercept_rate,slope_rate,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn race_metric_policy(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        steps: &Bound<'_, PyAny>,
        intercept_rate: &Bound<'_, PyAny>,
        slope_rate: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyMetricRace> {
        let p = self.policy_inputs(
            false,
            windows,
            shape,
            factor,
            steps,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        py.detach(|| {
            self.0.race_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
        })
        .map(PyMetricRace)
        .map_err(error)
    }

    /// Three forward scores, no gradients. Factor 0 is left, 1 is right.
    #[pyo3(signature=(windows,shape,factor,a,b,radius,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn probe_projective_plane(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPlaneProbe> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let axes = [dimension(a)?, dimension(b)?];
        let radius = number(radius)?;
        let n = self
            .0
            .plane_probe_input_count(shape, labels.is_some(), factor, axes, radius)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0
                .probe_projective_plane(&ids, shape, labels.as_deref(), factor, axes, radius)
        })
        .map(PyPlaneProbe)
        .map_err(error)
    }

    /// Return both partials and an optional trial. A turn is already
    /// reflected in both partials; do not apply it a second time.
    #[pyo3(signature=(windows,shape,factor,a,b,radius,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn adaptive_projective_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, Option<PyPlaneProbe>)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let axes = [dimension(a)?, dimension(b)?];
        let radius = number(radius)?;
        let n = self
            .0
            .plane_probe_input_count(shape, labels.is_some(), factor, axes, radius)
            .map_err(error)?;
        self.0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0.adaptive_projective_gradients(
                &ids,
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
        })
        .map(|(a, b, p)| (PyLoss(a), PyLoss(b), p.map(PyPlaneProbe)))
        .map_err(error)
    }

    /// Choose a canonical plane using only the training objective. Returns
    /// both fresh partials and a choice with the axes to use for angular SGD.
    #[pyo3(signature=(windows,shape,factor,radius,max_planes,*,labels=None))]
    #[allow(clippy::too_many_arguments)]
    fn select_projective_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        max_planes: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, PyPlaneChoice)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let radius = number(radius)?;
        let budget = dimension(max_planes)?;
        let n = self
            .0
            .plane_selection_input_count(shape, labels.is_some(), factor, radius, budget)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0.select_projective_gradients(
                &ids,
                shape,
                labels.as_deref(),
                factor,
                radius,
                budget,
            )
        })
        .map(|(a, b, choice)| (PyLoss(a), PyLoss(b), PyPlaneChoice(choice)))
        .map_err(error)
    }

    /// Search one horizontal ray on the training batch. Both returned
    /// partials already include the selected step. No policy update.
    #[pyo3(signature=(windows,shape,factor,radius,*,labels=None))]
    fn search_projective_tangent(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        factor: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyLoss, PyLoss, PyTangentStep)> {
        let shape = super::shape(shape)?;
        let factor = dimension(factor)?;
        let radius = number(radius)?;
        let n = self
            .0
            .tangent_search_input_count(shape, labels.is_some(), factor, radius)
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| {
            self.0
                .search_projective_tangent(&ids, shape, labels.as_deref(), factor, radius)
        })
        .map(|(a, b, step)| (PyLoss(a), PyLoss(b), PyTangentStep(step)))
        .map_err(error)
    }

    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyProductContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let ids = tokens(
            prompt_ids,
            self.0
                .prefill_count(prompt_ids.len()?, budget)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.prefill(ids, budget))
            .map(PyProductContext)
            .map_err(error)
    }
}

#[pymethods]
impl PyProductContext {
    #[getter]
    fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ids = tokens(
            suffix_ids,
            self.0
                .suffix_input_count(suffix_ids.len()?)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }
}
