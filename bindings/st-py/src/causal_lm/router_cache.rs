// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::channel_affine::sequence;
use st_nn::causal_lm::{NativeCausalLmContext, NativeCausalLmRouterContext};
use st_nn::query_mixture::MAX_VALUES;

/// Immutable KV cache with a frozen per-head query router.
#[pyclass(name = "ProjectedQueryContext", module = "spiraltorch.nn", frozen)]
pub(crate) struct PyRouterContext {
    inner: NativeCausalLmRouterContext,
}

impl PyRouterContext {
    pub(super) fn prefill(
        model: &NativeCausalLm,
        py: Python<'_>,
        layer: &Bound<'_, PyAny>,
        router: &PyMixture,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRouterContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let layer = dimension(layer)?;
        let n =
            NativeCausalLmRouterContext::prefill_input_count(model, layer, &router.inner, budget)
                .map_err(error)?;
        let prompt = tokens(prompt_ids, n)?;
        py.detach(|| NativeCausalLmRouterContext::new(model, layer, &router.inner, prompt, budget))
            .map(|inner| PyRouterContext { inner })
            .map_err(error)
    }

    fn extend(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        projection: &Bound<'_, PyAny>,
        metric: bool,
    ) -> PyResult<Self> {
        let n = ids.len()?;
        let plan = if metric {
            self.inner.metric_suffix(n)
        } else {
            self.inner.score_suffix(n)
        }
        .map_err(error)?;
        let ids = tokens(ids, n)?;
        let values = sequence(features, MAX_VALUES, plan.feature_len())?;
        let logits = sequence(projection, MAX_VALUES, plan.projection_len())?;
        py.detach(|| plan.forward(&ids, &values, logits))
            .map(|inner| Self { inner })
            .map_err(error)
    }
}

#[pymethods]
impl PyRouterContext {
    #[getter]
    fn token_count(&self) -> usize {
        self.inner.token_ids().len()
    }

    #[getter]
    fn cache_values(&self) -> usize {
        self.inner.cache_values()
    }

    #[getter]
    fn last_weights(&self) -> Vec<f32> {
        self.inner.last_weights().to_vec()
    }

    fn next_logits(&self) -> Vec<f32> {
        self.inner.logit_values().to_vec()
    }

    /// Fork with [Q,D] coordinates and unshifted [Q,H*2] projection.
    fn with_metric_suffix(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        coordinates: &Bound<'_, PyAny>,
        projection: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.extend(py, suffix_ids, coordinates, projection, true)
    }

    /// Fork with [H,Q,S,K] scores over all S keys and [Q,H*K] projection.
    fn with_score_suffix(
        &self,
        py: Python<'_>,
        suffix_ids: &Bound<'_, PyAny>,
        components: &Bound<'_, PyAny>,
        projection: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.extend(py, suffix_ids, components, projection, false)
    }
}
