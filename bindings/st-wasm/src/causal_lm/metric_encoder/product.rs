// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[wasm_bindgen]
pub struct MetricProduct(pub(super) lm::MetricProduct);
#[wasm_bindgen]
pub struct MetricProductContext(lm::MetricProductContext);

fn paired_suffixes(
    first: &Uint32Array,
    second: &Uint32Array,
) -> Result<(Uint32Array, usize), JsValue> {
    let limit = lm::ProductMetricBank::MAX_ALIGNMENT_TOKENS;
    let n = id_count(first, limit)?;
    if id_count(second, limit)? != n {
        return Err(js_error("paired suffix lengths must match"));
    }
    // Snapshot both views together before Rust allocations can detach either.
    Ok((menu_snapshot(first, n, second, n)?, n))
}

struct PolicyInputs {
    ids: Vec<usize>,
    shape: [usize; 2],
    labels: Option<Vec<i64>>,
    factor: usize,
    steps: usize,
    rates: [f64; 2],
}

impl MetricProduct {
    #[allow(clippy::too_many_arguments)]
    fn policy_inputs(
        &self,
        budgeted: bool,
        windows: &Uint32Array,
        batch: &JsValue,
        window_length: &JsValue,
        factor: &JsValue,
        steps: &JsValue,
        intercept_rate: &JsValue,
        slope_rate: &JsValue,
        labels: &JsValue,
    ) -> Result<PolicyInputs, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let steps = js_u32(steps, if budgeted { "budget" } else { "steps" })? as usize;
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let admit = if budgeted {
            lm::MetricProduct::metric_budget_input_count
        } else {
            lm::MetricProduct::metric_fit_input_count
        };
        if admit(&self.0, shape, labeled, factor, steps, rates).map_err(js_error)? != n {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        Ok(PolicyInputs {
            ids: snapshot_ids(windows),
            shape,
            labels,
            factor,
            steps,
            rates,
        })
    }
}

/// The returned chart is owned independently of this alignment result.
#[wasm_bindgen]
pub struct ProductMetricAlignment(lm::ProductMetricAlignment);

#[wasm_bindgen]
impl ProductMetricAlignment {
    #[wasm_bindgen(getter)]
    pub fn chart(&self) -> MetricEncoder {
        MetricEncoder(self.0.chart.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn applied(&self) -> bool {
        self.0.applied
    }
    #[wasm_bindgen(getter, js_name=protectedRank)]
    pub fn protected_rank(&self) -> usize {
        self.0.protected_rank
    }
    #[wasm_bindgen(getter, js_name=pairedTokens)]
    pub fn paired_tokens(&self) -> usize {
        self.0.paired_tokens
    }
    #[wasm_bindgen(getter, js_name=beforeSquared)]
    pub fn before_squared(&self) -> f64 {
        self.0.before_squared
    }
    #[wasm_bindgen(getter, js_name=proposalSquared)]
    pub fn proposal_squared(&self) -> f64 {
        self.0.proposal_squared
    }
    #[wasm_bindgen(getter, js_name=anchorDrift)]
    pub fn anchor_drift(&self) -> f64 {
        self.0.anchor_drift
    }
}

/// Free this result and each encoder obtained from it independently.
#[wasm_bindgen]
pub struct ProductMetricRecall(lm::ProductMetricRecall);

#[wasm_bindgen]
impl ProductMetricRecall {
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> MetricEncoder {
        MetricEncoder(self.0.left.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> MetricEncoder {
        MetricEncoder(self.0.right.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn source(&self) -> String {
        self.0.source.key().to_owned()
    }
    #[wasm_bindgen(getter, js_name=nearestSquared)]
    pub fn nearest_squared(&self) -> Option<f64> {
        self.0.nearest_squared
    }
    #[wasm_bindgen(getter, js_name=rivalSquared)]
    pub fn rival_squared(&self) -> Option<f64> {
        self.0.rival_squared
    }
}

/// Free this result and each bank obtained from it independently.
#[wasm_bindgen]
pub struct ProductMetricRefinement(lm::ProductMetricRefinement);

#[wasm_bindgen]
impl ProductMetricRefinement {
    #[wasm_bindgen(getter, js_name=initialLoss)]
    pub fn initial_loss(&self) -> f32 {
        self.0.initial_loss
    }
    #[wasm_bindgen(getter, js_name=finalLoss)]
    pub fn final_loss(&self) -> f32 {
        self.0.final_loss()
    }
    #[wasm_bindgen(getter, js_name=appliedSteps)]
    pub fn applied_steps(&self) -> usize {
        self.0.applied_steps
    }
    #[wasm_bindgen(getter, js_name=committedMargin)]
    pub fn committed_margin(&self) -> Option<f64> {
        self.0.committed_margin
    }
    #[wasm_bindgen(getter)]
    pub fn bank(&self) -> ProductMetricBank {
        ProductMetricBank(self.0.bank.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn metric(&self) -> String {
        self.0.metric.key().to_owned()
    }
    #[wasm_bindgen(getter)]
    pub fn before(&self) -> f32 {
        self.0.before
    }
    #[wasm_bindgen(getter)]
    pub fn proposal(&self) -> f32 {
        self.0.proposal
    }
    #[wasm_bindgen(getter, js_name=gradientNorm)]
    pub fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[wasm_bindgen(getter, js_name=protectedRank)]
    pub fn protected_rank(&self) -> usize {
        self.0.protected_rank
    }
    #[wasm_bindgen(getter, js_name=anchorDrift)]
    pub fn anchor_drift(&self) -> f64 {
        self.0.anchor_drift
    }
    #[wasm_bindgen(getter)]
    pub fn trials(&self) -> usize {
        self.0.trials
    }
    #[wasm_bindgen(getter, js_name=radiiTried)]
    pub fn radii_tried(&self) -> usize {
        self.0.radii_tried
    }
    #[wasm_bindgen(getter, js_name=appliedMarginScope, unchecked_return_type="'mean' | 'per_prompt' | undefined")]
    pub fn applied_margin_scope(&self) -> Option<String> {
        self.0.applied_margin_scope.map(str::to_owned)
    }
    #[wasm_bindgen(getter, js_name=appliedRadius)]
    pub fn applied_radius(&self) -> f64 {
        self.0.applied_radius
    }
    #[wasm_bindgen(getter, js_name=rankRejections)]
    pub fn rank_rejections(&self) -> usize {
        self.0.rank_rejections
    }
    #[wasm_bindgen(getter, js_name=retainedMargin)]
    pub fn retained_margin(&self) -> Option<f64> {
        self.0.retained_margin
    }
    #[wasm_bindgen(getter, js_name=referenceRank)]
    pub fn reference_rank(&self) -> Option<usize> {
        self.0.reference_rank
    }
    #[wasm_bindgen(getter, js_name=visibleFraction)]
    pub fn visible_fraction(&self) -> Option<f64> {
        self.0.visible_fraction
    }
    #[wasm_bindgen(getter, js_name=unseenNorm)]
    pub fn unseen_norm(&self) -> Option<f64> {
        self.0.unseen_norm
    }
    #[wasm_bindgen(getter, js_name=visibilityRejections)]
    pub fn visibility_rejections(&self) -> usize {
        self.0.visibility_rejections
    }
    #[wasm_bindgen(getter, js_name=marginGradientNorm)]
    pub fn margin_gradient_norm(&self) -> Option<f64> {
        self.0.margin_gradient_norm
    }
    #[wasm_bindgen(getter, js_name=marginCosine)]
    pub fn margin_cosine(&self) -> Option<f64> {
        self.0.margin_cosine
    }
    #[wasm_bindgen(getter, js_name=marginConflicts)]
    pub fn margin_conflicts(&self) -> Option<usize> {
        self.0.margin_conflicts
    }
    #[wasm_bindgen(getter)]
    pub fn applied(&self) -> bool {
        self.0.applied
    }
}

struct RankViews {
    prompts: Uint32Array,
    refs: [usize; 2],
    anchors: Option<Uint32Array>,
    dims: Option<[usize; 2]>,
    r: usize,
    k: usize,
    step: lm::RankedChartUpdate,
}

impl RankViews {
    #[allow(clippy::too_many_arguments)]
    fn pin(
        prompts: &Uint32Array,
        prompt_batch: &JsValue,
        prompt_length: &JsValue,
        radius: &JsValue,
        retain: &JsValue,
        anchors: &JsValue,
        anchor_batch: &JsValue,
        anchor_length: &JsValue,
        max_unseen_norm: &JsValue,
        margin_steering: &JsValue,
        margin_scope: &JsValue,
    ) -> Result<Self, JsValue> {
        let refs = dimensions(prompt_batch, prompt_length)?;
        let step = lm::RankedChartStep {
            radius: number(radius)?,
            retain: number(retain)?,
            max_unseen_norm: if max_unseen_norm.is_undefined() {
                None
            } else {
                Some(number(max_unseen_norm)?)
            },
            margin_steering: if margin_steering.is_undefined() {
                0.0
            } else {
                number(margin_steering)?
            },
        };
        let r = id_count(prompts, lm::ProductMetricBank::MAX_RANK_TOKENS)?;
        let prompts = stable_ids(prompts, r, &wasm_bindgen::memory())?;
        let (anchors, dims, k) = if !anchors.is_undefined() && !anchors.is_null() {
            use wasm_bindgen::JsCast;
            let dims = dimensions(anchor_batch, anchor_length)?;
            // id_count checks the intrinsic typed-array brand across realms.
            let a = anchors.unchecked_ref::<Uint32Array>();
            let k = id_count(a, lm::ProductMetricBank::MAX_ALIGNMENT_TOKENS)?;
            let a = stable_ids(a, k, &wasm_bindgen::memory())?;
            (Some(a), Some(dims), k)
        } else {
            if !anchor_batch.is_undefined() || !anchor_length.is_undefined() {
                return Err(js_error("anchor dimensions require anchors"));
            }
            (None, None, 0)
        };
        // Convert strings only after pinning all input views.
        let step = if margin_scope.is_undefined() {
            step.into()
        } else {
            use wasm_bindgen::JsCast;
            let key = bounded_json_string_from_js(
                margin_scope.unchecked_ref::<JsString>(),
                10,
                "margin scope",
            )?;
            step.with_margin_scope(&key).map_err(js_error)?
        };
        Ok(Self {
            prompts,
            refs,
            anchors,
            dims,
            r,
            k,
            step,
        })
    }
}

/// Each branch and each returned bank or report is an independent handle.
#[wasm_bindgen]
pub struct RankedChartSession(lm::RankedChartSession);

#[wasm_bindgen]
impl RankedChartSession {
    #[wasm_bindgen(getter)]
    pub fn bank(&self) -> ProductMetricBank {
        ProductMetricBank(self.0.bank().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn last(&self) -> Option<ProductMetricRefinement> {
        self.0.last().cloned().map(ProductMetricRefinement)
    }
    #[wasm_bindgen(getter, js_name=appliedSteps)]
    pub fn applied_steps(&self) -> usize {
        self.0.applied_steps()
    }
    #[wasm_bindgen(getter, js_name=remainingSteps)]
    pub fn remaining_steps(&self) -> usize {
        self.0.remaining_steps()
    }
    #[wasm_bindgen(getter, js_name=committedMargin)]
    pub fn committed_margin(&self) -> f64 {
        self.0.committed_margin()
    }
    pub fn advance(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
    ) -> Result<RankedChartSession, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let (windows, n) = pinned(windows)?;
        if n != self.0.batch_input_count(shape).map_err(js_error)? {
            return Err(js_error("wrong ranked session window length"));
        }
        self.0
            .advance(&snapshot_ids(windows), shape)
            .map(Self)
            .map_err(js_error)
    }
}

/// Free the returned encoders and each bank independently.
#[wasm_bindgen]
pub struct ProductMetricBank(lm::ProductMetricBank);

#[wasm_bindgen]
impl ProductMetricBank {
    /// The caller owns the checkpoint handle and each payload copy.
    #[wasm_bindgen]
    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }

    #[wasm_bindgen(js_name = restoreCheckpoint)]
    pub fn restore_checkpoint(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<ProductMetricBank, JsValue> {
        let raw = archive_snapshot(payload, lm::ProductMetricBank::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "metric bank checkpoint ID")?;
        self.0
            .restore_checkpoint(&raw.to_vec(), &pin)
            .map(ProductMetricBank)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter)]
    pub fn factor(&self) -> usize {
        self.0.factor()
    }
    #[wasm_bindgen(getter, js_name=suffixLen)]
    pub fn suffix_len(&self) -> usize {
        self.0.suffix_len()
    }
    #[wasm_bindgen(getter, js_name=separateGates)]
    pub fn separate_gates(&self) -> bool {
        self.0.separate_gates()
    }
    #[wasm_bindgen(getter)]
    pub fn contexts(&self) -> usize {
        self.0.contexts()
    }
    #[wasm_bindgen(getter)]
    pub fn refinements(&self) -> usize {
        self.0.refinements()
    }
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> usize {
        self.0.steps()
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> Vec<String> {
        self.0
            .metrics()
            .iter()
            .map(|m| m.key().to_owned())
            .collect()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected()
    }

    #[wasm_bindgen(unchecked_return_type = "[MetricEncoder, MetricEncoder]")]
    pub fn recall(&self, prompt: &Uint32Array) -> Result<js_sys::Array, JsValue> {
        let (prompt, n) = pinned(prompt)?;
        self.0.prompt_input_count(n).map_err(js_error)?;
        self.0
            .recall(&snapshot_ids(prompt))
            .map(|(a, b)| js_sys::Array::of2(&MetricEncoder(a).into(), &MetricEncoder(b).into()))
            .map_err(js_error)
    }

    /// Cache one recalled expert. The snapshot does not reroute on append.
    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<MetricProductContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (prompt, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(prompt), budget)
            .map(MetricProductContext)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=alignChart)]
    pub fn align_chart(
        &self,
        chart: &MetricEncoder,
        aliases: &Uint32Array,
        anchors: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] ridge: &JsValue,
    ) -> Result<ProductMetricAlignment, JsValue> {
        let ridge = number(ridge)?;
        let (both, n) = paired_suffixes(aliases, anchors)?;
        self.0
            .check_alignment(&chart.0, n, ridge)
            .map_err(js_error)?;
        let ids = snapshot_ids(both);
        self.0
            .align_chart(&chart.0, &ids[..n], &ids[n..], ridge)
            .map(ProductMetricAlignment)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=alignViews)]
    pub fn align_views(
        &self,
        chart: &MetricEncoder,
        first: &Uint32Array,
        second: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] ridge: &JsValue,
    ) -> Result<ProductMetricAlignment, JsValue> {
        let ridge = number(ridge)?;
        let (both, n) = paired_suffixes(first, second)?;
        self.0
            .check_view_alignment(&chart.0, n, ridge)
            .map_err(js_error)?;
        let ids = snapshot_ids(both);
        self.0
            .align_views(&chart.0, &ids[..n], &ids[n..], ridge)
            .map(ProductMetricAlignment)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=recallNearby)]
    pub fn recall_nearby(
        &self,
        prompt: &Uint32Array,
        chart: &MetricEncoder,
        #[wasm_bindgen(unchecked_param_type = "number")] max_squared: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] min_gap: &JsValue,
    ) -> Result<ProductMetricRecall, JsValue> {
        let limits = (number(max_squared)?, number(min_gap)?);
        let (prompt, n) = pinned(prompt)?;
        self.0.prompt_input_count(n).map_err(js_error)?;
        self.0
            .recall_nearby(&snapshot_ids(prompt), &chart.0, limits.0, limits.1)
            .map(ProductMetricRecall)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=refineChart)]
    pub fn refine_chart(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
    ) -> Result<ProductMetricRefinement, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let radius = number(radius)?;
        let (windows, n) = pinned(windows)?;
        if self
            .0
            .refinement_input_count(shape, radius)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong chart refinement window length"));
        }
        self.0
            .refine_chart(&snapshot_ids(windows), shape, radius)
            .map(ProductMetricRefinement)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=refineChartProtected)]
    pub fn refine_chart_protected(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        anchors: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] anchor_batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] anchor_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
    ) -> Result<ProductMetricRefinement, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let anchor_shape = dimensions(anchor_batch, anchor_length)?;
        let radius = number(radius)?;
        // Candidate admission can itself grow linear memory. Stabilize both
        // bounded views in JS first; fixed host arrays need no early copy.
        let (windows, n) = pinned(windows)?;
        let k = id_count(anchors, lm::ProductMetricBank::MAX_ALIGNMENT_TOKENS)?;
        let anchors = stable_ids(anchors, k, &wasm_bindgen::memory())?;
        let expected = self
            .0
            .protected_refinement_counts(shape, anchor_shape, radius)
            .map_err(js_error)?;
        if [n, k] != expected {
            return Err(js_error("wrong training or protected chart length"));
        }
        self.0
            .refine_chart_protected(
                &snapshot_ids(windows),
                shape,
                &snapshot_ids(anchors),
                anchor_shape,
                radius,
            )
            .map(ProductMetricRefinement)
            .map_err(js_error)
    }

    /// Pin original rank gaps across changing batches on one registered expert.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=rankedChartSession)]
    pub fn ranked_chart_session(
        &self,
        prompts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] prompt_batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] prompt_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] retain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Uint32Array | null")] anchors: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] anchor_batch: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] anchor_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_unseen_norm: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] margin_steering: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "'mean' | 'per_prompt' | 'paired'")]
        margin_scope: &JsValue,
    ) -> Result<RankedChartSession, JsValue> {
        let RankViews {
            prompts,
            refs,
            anchors,
            dims,
            r,
            k,
            step,
        } = RankViews::pin(
            prompts,
            prompt_batch,
            prompt_length,
            radius,
            retain,
            anchors,
            anchor_batch,
            anchor_length,
            max_unseen_norm,
            margin_steering,
            margin_scope,
        )?;
        if [r, k]
            != self
                .0
                .ranked_session_counts(refs, dims, step)
                .map_err(js_error)?
        {
            return Err(js_error("wrong rank reference or anchor length"));
        }
        let anchors = anchors.map(snapshot_ids);
        self.0
            .ranked_chart_session(
                (&snapshot_ids(prompts), refs),
                anchors.as_deref().zip(dims),
                step,
            )
            .map(RankedChartSession)
            .map_err(js_error)
    }

    /// Constrain decisions on unlabeled prompts; optional anchors constrain coordinates too.
    /// Hold the initial winning gaps fixed for up to maxSteps (default 1).
    /// The optional unseen limit bounds individual steps, not the series.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=refineChartRanked)]
    pub fn refine_chart_ranked(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        prompts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] prompt_batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] prompt_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] retain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Uint32Array | null")] anchors: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] anchor_batch: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] anchor_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_unseen_norm: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] margin_steering: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "'mean' | 'per_prompt' | 'paired'")]
        margin_scope: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] max_steps: &JsValue,
    ) -> Result<ProductMetricRefinement, JsValue> {
        let max_steps = if max_steps.is_undefined() {
            1
        } else {
            js_u32(max_steps, "maxSteps")? as usize
        };
        let shape = dimensions(batch, window_length)?;
        // Stabilize windows before the shared parser can allocate a Rust string.
        let (windows, n) = pinned(windows)?;
        let RankViews {
            prompts,
            refs,
            anchors,
            dims,
            r,
            k,
            step,
        } = RankViews::pin(
            prompts,
            prompt_batch,
            prompt_length,
            radius,
            retain,
            anchors,
            anchor_batch,
            anchor_length,
            max_unseen_norm,
            margin_steering,
            margin_scope,
        )?;
        let counts = self
            .0
            .ranked_series_counts(shape, refs, dims, step, max_steps)
            .map_err(js_error)?;
        if [n, r, k] != counts {
            return Err(js_error("wrong training, rank reference or anchor length"));
        }
        let anchors = anchors.map(snapshot_ids);
        self.0
            .refine_chart_ranked_steps(
                &snapshot_ids(windows),
                shape,
                (&snapshot_ids(prompts), refs),
                anchors.as_deref().zip(dims),
                step,
                max_steps,
            )
            .map(ProductMetricRefinement)
            .map_err(js_error)
    }

    pub fn step(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
    ) -> Result<ProductMetricBank, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let (windows, n) = pinned(windows)?;
        if self.0.step_input_count(shape, rates).map_err(js_error)? != n {
            return Err(js_error("wrong metric bank window length"));
        }
        self.0
            .step(&snapshot_ids(windows), shape, rates)
            .map(Self)
            .map_err(js_error)
    }
}

/// Each step returns a new handle. Free trackers and encoders independently.
#[wasm_bindgen]
pub struct ProductMetricTracker(lm::ProductMetricTracker);

#[wasm_bindgen]
impl ProductMetricTracker {
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> MetricEncoder {
        MetricEncoder(self.0.left().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> MetricEncoder {
        MetricEncoder(self.0.right().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn factor(&self) -> usize {
        self.0.factor()
    }
    #[wasm_bindgen(getter, js_name=switchCost)]
    pub fn switch_cost(&self) -> f64 {
        self.0.switch_cost()
    }
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> Vec<String> {
        self.0
            .metrics()
            .iter()
            .map(|m| m.key().to_owned())
            .collect()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn credit(&self) -> Vec<f64> {
        self.0.credit().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected()
    }
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> usize {
        self.0.steps()
    }
    #[wasm_bindgen(getter)]
    pub fn switches(&self) -> usize {
        self.0.switches()
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens()
    }

    pub fn step(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProductMetricTracker, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let rates = [number(intercept_rate)?, number(slope_rate)?];
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .step_input_count(shape, labeled, rates)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .step(&snapshot_ids(windows), shape, labels.as_deref(), rates)
            .map(Self)
            .map_err(js_error)
    }
}

/// The search and both encoders are independently owned handles.
#[wasm_bindgen]
pub struct ProductMetricBudget(lm::ProductMetricBudget);

#[wasm_bindgen]
impl ProductMetricBudget {
    #[wasm_bindgen(getter)]
    pub fn search(&self) -> ProductMetricRace {
        ProductMetricRace(self.0.search.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> MetricEncoder {
        MetricEncoder(self.0.left.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> MetricEncoder {
        MetricEncoder(self.0.right().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn horizons(&self) -> Vec<u32> {
        self.0.horizons.iter().map(|&n| n as u32).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn continuation(&self) -> Vec<f32> {
        self.0.continuation.clone()
    }
    #[wasm_bindgen(getter, js_name=reusedEndpoint)]
    pub fn reused_endpoint(&self) -> bool {
        self.0.reused_endpoint
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=backwardPasses)]
    pub fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

/// Free each returned encoder separately from the race.
#[wasm_bindgen]
pub struct ProductMetricRace(lm::ProductMetricRace);

#[wasm_bindgen]
impl ProductMetricRace {
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> MetricEncoder {
        MetricEncoder(self.0.left.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> MetricEncoder {
        MetricEncoder(self.0.right.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> Vec<String> {
        self.0.metrics.iter().map(|m| m.key().to_owned()).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn updates(&self) -> Vec<u32> {
        self.0.updates.iter().map(|&n| n as u32).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn trace(&self) -> Vec<f32> {
        self.0.trace.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=backwardPasses)]
    pub fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

/// Free each returned encoder separately from the fit.
#[wasm_bindgen]
pub struct ProductMetricFit(lm::ProductMetricFit);

#[wasm_bindgen]
impl ProductMetricFit {
    #[wasm_bindgen(getter)]
    pub fn left(&self) -> MetricEncoder {
        MetricEncoder(self.0.left.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn right(&self) -> MetricEncoder {
        MetricEncoder(self.0.right.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> Vec<String> {
        self.0.metrics.iter().map(|m| m.key().to_owned()).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn trace(&self) -> Vec<f32> {
        self.0.trace.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected
    }
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> usize {
        self.0.steps
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=backwardPasses)]
    pub fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
}

#[wasm_bindgen]
pub struct ProductMetricChoice(lm::ProductMetricChoice);

#[wasm_bindgen]
impl ProductMetricChoice {
    /// Each access returns a handle owned independently of the choice.
    #[wasm_bindgen(getter)]
    pub fn encoder(&self) -> MetricEncoder {
        MetricEncoder(self.0.encoder.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn metrics(&self) -> Vec<String> {
        self.0.metrics.iter().map(|m| m.key().to_owned()).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
}

#[wasm_bindgen]
pub struct ProjectivePlaneProbe(lm::ProjectivePlaneProbe);

#[wasm_bindgen]
pub struct ProjectivePlaneChoice(lm::ProjectivePlaneChoice);

#[wasm_bindgen]
pub struct ProjectiveTangentStep(lm::ProjectiveTangentStep);

#[wasm_bindgen]
impl ProjectiveTangentStep {
    /// Each access returns a new handle, owned independently of the step.
    #[wasm_bindgen(getter)]
    pub fn encoder(&self) -> MetricEncoder {
        MetricEncoder(self.0.encoder.clone())
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=gradientNorm)]
    pub fn gradient_norm(&self) -> f64 {
        self.0.gradient_norm
    }
    #[wasm_bindgen(getter, js_name=forwardPasses)]
    pub fn forward_passes(&self) -> usize {
        self.0.forward_passes()
    }
    #[wasm_bindgen(getter, js_name=backwardPasses)]
    pub fn backward_passes(&self) -> usize {
        self.0.backward_passes()
    }
    #[wasm_bindgen(getter)]
    pub fn lengths(&self) -> Vec<f64> {
        self.0.lengths.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn selected(&self) -> usize {
        self.0.selected
    }
}

#[wasm_bindgen]
impl ProjectivePlaneChoice {
    #[wasm_bindgen(getter)]
    pub fn axes(&self) -> Vec<u32> {
        self.0.axes.map(|v| v as u32).to_vec()
    }
    #[wasm_bindgen(getter, js_name=initialGradient)]
    pub fn initial_gradient(&self) -> f32 {
        self.0.initial_gradient
    }
    #[wasm_bindgen(getter)]
    pub fn candidates(&self) -> usize {
        self.0.candidates
    }
    /// Free this handle separately when present.
    #[wasm_bindgen(getter)]
    pub fn probe(&self) -> Option<ProjectivePlaneProbe> {
        self.0.probe.clone().map(ProjectivePlaneProbe)
    }
}

#[wasm_bindgen]
impl ProjectivePlaneProbe {
    /// Each access returns a new handle. Free it separately from the probe.
    #[wasm_bindgen(getter)]
    pub fn encoder(&self) -> MetricEncoder {
        MetricEncoder(self.0.encoder.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn losses(&self) -> Vec<f32> {
        self.0.losses.to_vec()
    }
    #[wasm_bindgen(getter, js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter, js_name=angularCurvature)]
    pub fn angular_curvature(&self) -> f64 {
        self.0.angular_curvature
    }
    #[wasm_bindgen(getter)]
    pub fn angle(&self) -> f64 {
        self.0.angle
    }
}

#[wasm_bindgen]
impl MetricProduct {
    pub fn forward(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let (ids, shape, last) = self.admit_read(ids, batch, steps, last_only)?;
        self.0
            .forward(&ids, shape, last)
            .map(QueryGeometryRead)
            .map_err(js_error)
    }

    fn admit_read(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        last_only: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], bool), JsValue> {
        let shape = dimensions(batch, steps)?;
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean lastOnly"))?;
        let (ids, n) = pinned(ids)?;
        if self.0.input_count(shape, last).map_err(js_error)? != n {
            return Err(js_error("wrong encoder input length"));
        }
        Ok((snapshot_ids(ids), shape, last))
    }

    /// Left and right partials of one CE. Free both independently.
    #[wasm_bindgen(js_name=lossGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss]")]
    pub fn loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self.0.loss_input_count(shape, labeled).map_err(js_error)? != n {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .loss_gradients(&snapshot_ids(windows), shape, labels.as_deref())
            .map(|(a, b)| {
                js_sys::Array::of2(&MetricEncoderLoss(a).into(), &MetricEncoderLoss(b).into())
            })
            .map_err(js_error)
    }

    /// Train each distance's policy independently. The selected encoders
    /// already include the winning branch's updates.
    #[wasm_bindgen(js_name=fitMetricPolicy)]
    #[allow(clippy::too_many_arguments)]
    pub fn fit_metric_policy(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProductMetricFit, JsValue> {
        let p = self.policy_inputs(
            false,
            windows,
            batch,
            window_length,
            factor,
            steps,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        self.0
            .fit_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
            .map(ProductMetricFit)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=policyBank)]
    pub fn policy_bank(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] suffix_len: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] separate_gates: &JsValue,
    ) -> Result<ProductMetricBank, JsValue> {
        let separate = separate_gates
            .as_bool()
            .ok_or_else(|| js_error("expected boolean separateGates"))?;
        self.0
            .policy_bank(
                js_u32(factor, "factor")? as usize,
                js_u32(suffix_len, "suffixLen")? as usize,
                separate,
            )
            .map(ProductMetricBank)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=trackMetricPolicy)]
    pub fn track_metric_policy(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] switch_cost: &JsValue,
    ) -> Result<ProductMetricTracker, JsValue> {
        self.0
            .track_metric_policy(js_u32(factor, "factor")? as usize, number(switch_cost)?)
            .map(ProductMetricTracker)
            .map_err(js_error)
    }

    /// Share a total of K..=24 policy updates across K candidate distances.
    /// Search holds the decision snapshot. Left and right give the final model.
    #[wasm_bindgen(js_name=budgetMetricPolicy)]
    #[allow(clippy::too_many_arguments)]
    pub fn budget_metric_policy(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] budget: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProductMetricBudget, JsValue> {
        let p = self.policy_inputs(
            true,
            windows,
            batch,
            window_length,
            factor,
            budget,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        self.0
            .budget_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
            .map(ProductMetricBudget)
            .map_err(js_error)
    }

    /// Drop uncompetitive policies before backward. Read updates for actual
    /// step counts; trace has updates[i] + 1 losses per candidate.
    #[wasm_bindgen(js_name=raceMetricPolicy)]
    #[allow(clippy::too_many_arguments)]
    pub fn race_metric_policy(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] intercept_rate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope_rate: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProductMetricRace, JsValue> {
        let p = self.policy_inputs(
            false,
            windows,
            batch,
            window_length,
            factor,
            steps,
            intercept_rate,
            slope_rate,
            labels,
        )?;
        self.0
            .race_metric_policy(
                &p.ids,
                p.shape,
                p.labels.as_deref(),
                p.factor,
                p.steps,
                p.rates,
            )
            .map(ProductMetricRace)
            .map_err(js_error)
    }

    /// Compare compatible distances and return both partials at the winner.
    /// No optimizer step. Free all three handles independently.
    #[wasm_bindgen(js_name=selectMetricGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProductMetricChoice]")]
    pub fn select_metric_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .metric_selection_input_count(shape, labeled, factor)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .select_metric_gradients(&snapshot_ids(windows), shape, labels.as_deref(), factor)
            .map(|(a, b, choice)| {
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &ProductMetricChoice(choice).into(),
                )
            })
            .map_err(js_error)
    }

    /// Three forward scores, no gradients. Factor 0 is left, 1 is right.
    #[wasm_bindgen(js_name=probeProjectivePlane)]
    #[allow(clippy::too_many_arguments)]
    pub fn probe_projective_plane(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<ProjectivePlaneProbe, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let axes = [js_u32(a, "a")? as usize, js_u32(b, "b")? as usize];
        let radius = number(radius)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_probe_input_count(shape, labeled, factor, axes, radius)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .probe_projective_plane(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
            .map(ProjectivePlaneProbe)
            .map_err(js_error)
    }

    /// Return owned partials and either null or an owned trial. A turn is
    /// already reflected in both partials. Free each non-null handle.
    #[wasm_bindgen(js_name=adaptiveProjectiveGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneProbe | null]")]
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_projective_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] a: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let axes = [js_u32(a, "a")? as usize, js_u32(b, "b")? as usize];
        let radius = number(radius)?;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_probe_input_count(shape, labeled, factor, axes, radius)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        self.0.loss_input_count(shape, labeled).map_err(js_error)?;
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .adaptive_projective_gradients(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                axes,
                radius,
            )
            .map(|(a, b, probe)| {
                let trial = probe.map_or(JsValue::NULL, |x| ProjectivePlaneProbe(x).into());
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &trial,
                )
            })
            .map_err(js_error)
    }

    /// Return owned partials at the chosen orientation and the selection.
    #[wasm_bindgen(js_name=selectProjectiveGradients, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectivePlaneChoice]")]
    #[allow(clippy::too_many_arguments)]
    pub fn select_projective_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_planes: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let radius = number(radius)?;
        let limit = js_u32(max_planes, "maxPlanes")? as usize;
        let (windows, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        if self
            .0
            .plane_selection_input_count(shape, labeled, factor, radius, limit)
            .map_err(js_error)?
            != n
        {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .select_projective_gradients(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                radius,
                limit,
            )
            .map(|(a, b, choice)| {
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &ProjectivePlaneChoice(choice).into(),
                )
            })
            .map_err(js_error)
    }

    /// The two owned partials include the selected rotation, not a policy update.
    #[wasm_bindgen(js_name=searchProjectiveTangent, unchecked_return_type="[MetricEncoderLoss, MetricEncoderLoss, ProjectiveTangentStep]")]
    pub fn search_projective_tangent(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] factor: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] radius: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let factor = js_u32(factor, "factor")? as usize;
        let radius = number(radius)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        let expected = self
            .0
            .tangent_search_input_count(shape, labeled, factor, radius)
            .map_err(js_error)?;
        let (windows, n) = pinned(windows)?;
        if expected != n {
            return Err(js_error("wrong encoder window length"));
        }
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .search_projective_tangent(
                &snapshot_ids(windows),
                shape,
                labels.as_deref(),
                factor,
                radius,
            )
            .map(|(a, b, step)| {
                js_sys::Array::of3(
                    &MetricEncoderLoss(a).into(),
                    &MetricEncoderLoss(b).into(),
                    &ProjectiveTangentStep(step).into(),
                )
            })
            .map_err(js_error)
    }

    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<MetricProductContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (prompt, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        self.0
            .prefill(snapshot_ids(prompt), budget)
            .map(MetricProductContext)
            .map_err(js_error)
    }
}
#[wasm_bindgen]
impl MetricProductContext {
    #[wasm_bindgen(getter,js_name=lastWeights)]
    pub fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }

    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(js_name=nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<MetricProductContext, JsValue> {
        let (ids, n) = pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }
}
