// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[wasm_bindgen]
pub struct QueryGeometryBlend(core_lm::QueryGeometryBlend);
#[wasm_bindgen]
pub struct QueryGeometryBlendLoss(core_lm::QueryGeometryBlendLoss);
#[wasm_bindgen]
pub struct QueryGeometryBlendContext(core_lm::QueryGeometryBlendContext);
#[wasm_bindgen]
pub struct QueryGeometryCalibration(core_lm::QueryGeometryCalibration);
#[wasm_bindgen]
pub struct QueryGeometryStability(core_lm::QueryGeometryStability);
#[wasm_bindgen]
pub struct QueryFrameAlignment(core_lm::QueryFrameAlignment);

#[wasm_bindgen]
pub struct QueryBindingCalibration(core_lm::QueryBindingCalibration);

#[wasm_bindgen]
pub struct QueryBindingReadout(core_lm::QueryBindingReadout);

#[wasm_bindgen(typescript_custom_section)]
const CUE_SUPPORT_TYPES: &'static str = r#"
export type QueryCueStatus = "eligible" | "no_projection" | "sparse_both" | "sparse_positive" | "sparse_negative" | "flat" | "inverted";
export interface QueryCueSupport {
    pooled: QueryCueStatus;
    lags: { lag: number; positives: number; negatives: number; status: QueryCueStatus }[];
}
"#;

// Keep direction views on the JS side until fit_mass has pinned IDs and targets.
// Both Vec allocation and copying a rule string can grow the module's memory.
enum MassMethod<'a> {
    Original,
    Guarded(bool),
    Adaptive,
    Excess,
    Record,
    CueResponse(&'a JsString),
    Alias(&'a JsString),
    Boundary(usize, &'a JsString),
    AdditiveDirection(Uint32Array),
    FusedDirection(Uint32Array),
    ConsensusDirection(Uint32Array),
    GuardedDirection(Uint32Array, Uint32Array, f64),
    NearbyDirection(Uint32Array, Uint32Array, f64),
    TransportedDirection(Uint32Array, Uint32Array, f64),
    QueryField(Uint32Array, Uint32Array, f64, &'a JsString),
}

fn direction_ids(pairs: &Uint32Array, width: usize) -> Result<Uint32Array, JsValue> {
    let (pairs, n) = pinned(pairs)?;
    if n > width * core_lm::QueryBindingReadout::MAX_RECORD_DIRECTIONS {
        return Err(js_error(match width {
            5 => "too many record direction sources",
            3 => "too many record direction triples",
            1 => "too many query field anchors",
            _ => "too many record direction pairs",
        }));
    }
    Ok(pairs)
}

impl QueryBindingReadout {
    fn select_sources(
        &self,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        rule: Option<&JsString>,
    ) -> Result<Vec<u32>, JsValue> {
        let sources = direction_ids(sources, 5)?;
        let contrasts = direction_ids(contrasts, 3)?;
        let rule = if let Some(rule) = rule {
            let longest = core_lm::QuerySourceRule::TangentAgreement.name();
            let label =
                bounded_json_string_from_js(rule, longest.len() as u64, "query source rule")?;
            core_lm::QuerySourceRule::from_name(&label).map_err(js_error)?
        } else {
            core_lm::QuerySourceRule::StrongTangent
        };
        let pairs = self
            .0
            .resolve_record_directions_with_rule(
                &snapshot_ids(sources),
                &snapshot_ids(contrasts),
                rule,
            )
            .map_err(js_error)?;
        Ok(pairs.into_iter().map(|v| v as u32).collect())
    }

    fn contrast_input(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        cue: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], usize), JsValue> {
        let shape = dimensions(batch, steps)?;
        let cue = js_u32(cue, "cue")? as usize;
        let (ids, n) = pinned(ids)?;
        if n != self
            .0
            .cue_contrast_input_count(shape, cue)
            .map_err(js_error)?
        {
            return Err(js_error("wrong cue contrast input length"));
        }
        Ok((snapshot_ids(ids), shape, cue))
    }

    fn cue_inputs(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        cue: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], usize), JsValue> {
        let shape = dimensions(batch, steps)?;
        let cue = js_u32(cue, "cue")? as usize;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape).map_err(js_error)? {
            return Err(js_error("wrong cue score input length"));
        }
        Ok((snapshot_ids(ids), shape, cue))
    }

    fn labeled_inputs(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        labels: &Uint32Array,
        cue: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], Vec<usize>, usize), JsValue> {
        let shape = dimensions(batch, steps)?;
        let cue = js_u32(cue, "cue")? as usize;
        let (ids, n) = pinned(ids)?;
        let (labels, l) = pinned(labels)?;
        if n != self.0.input_count(shape).map_err(js_error)? || l != shape[0] {
            return Err(js_error("expected one cue label per prompt"));
        }
        Ok((snapshot_ids(ids), shape, snapshot_ids(labels), cue))
    }

    fn fit_mass(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        targets: &Uint32Array,
        cue: &JsValue,
        method: MassMethod<'_>,
    ) -> Result<Self, JsValue> {
        let shape = dimensions(batch, steps)?;
        let cue = js_u32(cue, "cue")? as usize;
        let (ids, n) = pinned(ids)?;
        let (targets, labels) = pinned(targets)?;
        if n != self.0.input_count(shape).map_err(js_error)? || labels != shape[0] {
            return Err(js_error("expected one mass calibration target per prompt"));
        }
        let ids = snapshot_ids(ids);
        let targets = snapshot_ids(targets);
        match method {
            MassMethod::Guarded(match_cue) => self
                .0
                .calibrate_guarded_item_mass(&ids, shape, &targets, cue, match_cue),
            MassMethod::Original => self.0.calibrate_item_mass(&ids, shape, &targets, cue),
            MassMethod::Adaptive => self
                .0
                .calibrate_adaptive_item_mass(&ids, shape, &targets, cue),
            MassMethod::Record => self.0.calibrate_record_mass(&ids, shape, &targets, cue),
            MassMethod::CueResponse(kind) => {
                let label = bounded_json_string_from_js(kind, 14, "cue response")?;
                let kind = core_lm::QueryCueResponse::from_name(&label).map_err(js_error)?;
                self.0
                    .calibrate_cue_response(&ids, shape, &targets, cue, kind)
            }
            MassMethod::Alias(rule) => {
                let label = bounded_json_string_from_js(rule, 10, "record alias rule")?;
                let rule = core_lm::QueryRecordAlias::from_name(&label).map_err(js_error)?;
                self.0
                    .calibrate_record_aliases(&ids, shape, &targets, cue, rule)
            }
            MassMethod::Boundary(reject, rule) => {
                let longest = core_lm::QueryRecordBoundary::SignedGeometricMobius.name();
                let label = bounded_json_string_from_js(
                    rule,
                    longest.len() as u64,
                    "record boundary rule",
                )?;
                let rule = core_lm::QueryRecordBoundary::from_name(&label).map_err(js_error)?;
                self.0
                    .calibrate_record_boundary(&ids, shape, &targets, cue, reject, rule)
            }
            MassMethod::AdditiveDirection(pairs) => {
                self.0
                    .calibrate_record_direction(&ids, shape, &targets, cue, &snapshot_ids(pairs))
            }
            MassMethod::FusedDirection(pairs) => self.0.calibrate_fused_record_direction(
                &ids,
                shape,
                &targets,
                cue,
                &snapshot_ids(pairs),
            ),
            MassMethod::ConsensusDirection(triples) => self.0.calibrate_consensus_record_direction(
                &ids,
                shape,
                &targets,
                cue,
                &snapshot_ids(triples),
            ),
            MassMethod::QueryField(anchors, contrasts, turn, rule) => {
                let name = bounded_json_string_from_js(rule, 8, "query field rule")?;
                let rule = core_lm::QueryFieldRule::from_name(&name).map_err(js_error)?;
                self.0.calibrate_record_query_field(
                    &ids,
                    shape,
                    &targets,
                    cue,
                    &snapshot_ids(anchors),
                    &snapshot_ids(contrasts),
                    turn,
                    rule,
                )
            }
            MassMethod::TransportedDirection(sources, contrasts, turn) => {
                self.0.calibrate_transported_record_direction(
                    &ids,
                    shape,
                    &targets,
                    cue,
                    &snapshot_ids(sources),
                    &snapshot_ids(contrasts),
                    turn,
                )
            }
            MassMethod::NearbyDirection(sources, contrasts, turn) => {
                self.0.calibrate_nearby_record_direction(
                    &ids,
                    shape,
                    &targets,
                    cue,
                    &snapshot_ids(sources),
                    &snapshot_ids(contrasts),
                    turn,
                )
            }
            MassMethod::GuardedDirection(sources, contrasts, turn) => {
                self.0.calibrate_guarded_record_direction(
                    &ids,
                    shape,
                    &targets,
                    cue,
                    &snapshot_ids(sources),
                    &snapshot_ids(contrasts),
                    turn,
                )
            }
            MassMethod::Excess => self
                .0
                .calibrate_excess_item_mass(&ids, shape, &targets, cue),
        }
        .map(Self)
        .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryBindingReadout {
    #[wasm_bindgen(js_name=withCueSwap)]
    pub fn with_cue_swap(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] span: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.0
            .with_cue_swap(
                js_u32(start, "start")? as usize,
                js_u32(span, "span")? as usize,
            )
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=withCueSwapSite)]
    pub fn with_cue_swap_site(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] span: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] offset: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.0
            .with_cue_swap_site(
                js_u32(start, "start")? as usize,
                js_u32(span, "span")? as usize,
                js_u32(offset, "offset")? as usize,
            )
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=cueSites)]
    pub fn cue_sites(&self) -> Vec<u32> {
        self.0
            .cue_sites()
            .into_iter()
            .flatten()
            .map(|x| x as u32)
            .collect()
    }

    #[wasm_bindgen(getter, js_name=cueSwap)]
    pub fn cue_swap(&self) -> Vec<u32> {
        self.0
            .cue_swap()
            .into_iter()
            .flatten()
            .map(|x| x as u32)
            .collect()
    }

    #[wasm_bindgen(js_name=mineCueNegatives)]
    pub fn mine_cue_negatives(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let (ids, shape, cue) = self.contrast_input(ids, batch, steps, cue)?;
        self.0
            .mine_cue_negatives(&ids, shape, cue)
            .map(|tokens| tokens.into_iter().map(|t| t as u32).collect())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateCueContrast)]
    pub fn calibrate_cue_contrast(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, cue) = self.contrast_input(ids, batch, steps, cue)?;
        self.0
            .calibrate_cue_contrast(&ids, shape, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=hasCueCalibration)]
    pub fn has_cue_calibration(&self) -> bool {
        self.0.has_cue_calibration()
    }

    #[wasm_bindgen(getter, js_name=calibratedCueLags)]
    pub fn calibrated_cue_lags(&self) -> Vec<u32> {
        self.0
            .calibrated_cue_lags()
            .into_iter()
            .map(|lag| lag as u32)
            .collect()
    }

    #[wasm_bindgen(js_name=cueMatchLags)]
    pub fn cue_match_lags(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let (ids, shape, cue) = self.cue_inputs(ids, batch, steps, cue)?;
        self.0
            .cue_match_lags(&ids, shape, cue)
            .map(|lags| lags.into_iter().map(|lag| lag as u32).collect())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=cueContrastSupport, unchecked_return_type="QueryCueSupport")]
    pub fn cue_contrast_support(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let (ids, shape, cue) = self.contrast_input(ids, batch, steps, cue)?;
        let report = self
            .0
            .cue_contrast_support(&ids, shape, cue)
            .map_err(js_error)?;
        serde_wasm_bindgen::to_value(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=cueMatchSupport, unchecked_return_type="QueryCueSupport")]
    pub fn cue_match_support(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        let report = self
            .0
            .cue_match_support(&ids, shape, &labels, cue)
            .map_err(js_error)?;
        serde_wasm_bindgen::to_value(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateSharedCueContrast)]
    pub fn calibrate_shared_cue_contrast(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, cue) = self.contrast_input(ids, batch, steps, cue)?;
        self.0
            .calibrate_shared_cue_contrast(&ids, shape, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateSharedCueMatch)]
    pub fn calibrate_shared_cue_match(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        self.0
            .calibrate_shared_cue_match(&ids, shape, &labels, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateLaggedCueContrast)]
    pub fn calibrate_lagged_cue_contrast(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, cue) = self.contrast_input(ids, batch, steps, cue)?;
        self.0
            .calibrate_lagged_cue_contrast(&ids, shape, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateLaggedCueMatch)]
    pub fn calibrate_lagged_cue_match(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        self.0
            .calibrate_lagged_cue_match(&ids, shape, &labels, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateCueMatch)]
    pub fn calibrate_cue_match(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        self.0
            .calibrate_cue_match(&ids, shape, &labels, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=cueRouteWeight)]
    pub fn cue_route_weight(&self) -> Option<f32> {
        self.0.cue_route_weight()
    }

    #[wasm_bindgen(getter, js_name=cueRouteFields)]
    pub fn cue_route_fields(&self) -> Vec<u32> {
        self.0
            .cue_route_fields()
            .iter()
            .map(|&v| v as u32)
            .collect()
    }

    /// Fit a route over strictly increasing zero-based offsets within each record.
    #[wasm_bindgen(js_name=calibrateCueRouteFields)]
    pub fn calibrate_cue_route_fields(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        fields: &Uint32Array,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (fields, n) = pinned(fields)?;
        if n > core_lm::QueryBindingReadout::MAX_CUE_ROUTE_FIELDS {
            return Err(js_error("too many cue route fields"));
        }
        let fields = snapshot_ids(fields);
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        self.0
            .calibrate_cue_route_fields(&ids, shape, &labels, cue, &fields)
            .map(QueryBindingReadout)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibrateCueRoute)]
    pub fn calibrate_cue_route(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        labels: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let (ids, shape, labels, cue) = self.labeled_inputs(ids, batch, steps, labels, cue)?;
        self.0
            .calibrate_cue_route(&ids, shape, &labels, cue)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=recordContrastGain)]
    pub fn record_contrast_gain(&self) -> f32 {
        self.0.record_contrast_gain()
    }

    #[wasm_bindgen(getter, js_name=recordItemOffset)]
    pub fn record_item_offset(&self) -> Option<u32> {
        self.0.record_item_offset().map(|n| n as u32)
    }

    #[wasm_bindgen(js_name=calibrateRecordContrast)]
    pub fn calibrate_record_contrast(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] item_offset: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let offset = js_u32(item_offset, "item_offset")? as usize;
        let (ids, shape, targets, cue) = self.labeled_inputs(ids, batch, steps, targets, cue)?;
        self.0
            .calibrate_record_contrast(&ids, shape, &targets, cue, offset)
            .map(Self)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=cueMatchScores)]
    pub fn cue_match_scores(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let (ids, shape, cue) = self.cue_inputs(ids, batch, steps, cue)?;
        self.0.cue_match_scores(&ids, shape, cue).map_err(js_error)
    }

    #[wasm_bindgen(js_name=cueLiftWeights)]
    pub fn cue_lift_weights(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let (ids, shape, cue) = self.cue_inputs(ids, batch, steps, cue)?;
        self.0.cue_lift_weights(&ids, shape, cue).map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=usesCueExcess)]
    pub fn uses_cue_excess(&self) -> bool {
        self.0.uses_cue_excess()
    }

    #[wasm_bindgen(getter, js_name=usesCueMatch)]
    pub fn uses_cue_match(&self) -> bool {
        self.0.uses_cue_match()
    }
    #[wasm_bindgen(js_name=calibrateGuardedItemMass)]
    pub fn calibrate_guarded_item_mass(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] match_cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let match_cue = match_cue
            .as_bool()
            .ok_or_else(|| js_error("expected boolean matchCue"))?;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::Guarded(match_cue),
        )
    }

    #[wasm_bindgen(getter, js_name=itemMassGain)]
    pub fn item_mass_gain(&self) -> f32 {
        self.0.item_mass_gain()
    }
    #[wasm_bindgen(getter, js_name=itemMassMix)]
    pub fn item_mass_mix(&self) -> f32 {
        self.0.item_mass_mix()
    }

    #[wasm_bindgen(js_name=calibrateExcessItemMass)]
    pub fn calibrate_excess_item_mass(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(ids, batch, steps, targets, cue, MassMethod::Excess)
    }

    #[wasm_bindgen(getter, js_name=recordMassMix)]
    pub fn record_mass_mix(&self) -> f32 {
        self.0.record_mass_mix()
    }

    #[wasm_bindgen(getter, js_name=recordAliasRule, unchecked_return_type = "'mentioned' | 'pair_first' | undefined")]
    pub fn record_alias_rule(&self) -> Option<String> {
        self.0
            .record_alias_rule()
            .map(|rule| rule.name().to_owned())
    }

    #[wasm_bindgen(getter, js_name=recordAliasGain)]
    pub fn record_alias_gain(&self) -> f32 {
        self.0.record_alias_gain()
    }

    #[wasm_bindgen(js_name=calibrateRecordAliases)]
    pub fn calibrate_record_aliases(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "'mentioned' | 'pair_first'")] rule: &JsString,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(ids, batch, steps, targets, cue, MassMethod::Alias(rule))
    }

    #[wasm_bindgen(getter, js_name=recordBoundaryRule, unchecked_return_type = "'uniform' | 'radial' | 'reverse' | 'signed_linear' | 'signed_mobius' | 'signed_geometric_mobius' | undefined")]
    pub fn record_boundary_rule(&self) -> Option<String> {
        self.0
            .record_boundary_rule()
            .map(|rule| rule.name().to_owned())
    }

    #[wasm_bindgen(getter, js_name=recordBoundaryGain)]
    pub fn record_boundary_gain(&self) -> f32 {
        self.0.record_boundary_gain()
    }

    #[wasm_bindgen(getter, js_name=recordBoundaryReject)]
    pub fn record_boundary_reject(&self) -> Option<usize> {
        self.0.record_boundary_reject()
    }

    #[wasm_bindgen(getter, js_name=recordBoundaryPivot)]
    pub fn record_boundary_pivot(&self) -> Option<f32> {
        self.0.record_boundary_pivot()
    }

    #[wasm_bindgen(getter, js_name=recordDirectionGain)]
    pub fn record_direction_gain(&self) -> f32 {
        self.0.record_direction_gain()
    }

    #[wasm_bindgen(getter, js_name=usesFusedRecordDirection)]
    pub fn uses_fused_record_direction(&self) -> bool {
        self.0.uses_fused_record_direction()
    }

    #[wasm_bindgen(getter, js_name=recordDirectionPairs)]
    pub fn record_direction_pairs(&self) -> Vec<u32> {
        self.0
            .record_direction_pairs()
            .iter()
            .map(|&v| v as u32)
            .collect()
    }

    #[wasm_bindgen(getter, js_name=recordDirectionTriples)]
    pub fn record_direction_triples(&self) -> Vec<u32> {
        self.0
            .record_direction_triples()
            .iter()
            .map(|&v| v as u32)
            .collect()
    }

    #[wasm_bindgen(getter, js_name=recordQueryFieldAnchors)]
    pub fn record_query_field_anchors(&self) -> Vec<u32> {
        self.0
            .record_query_field_anchors()
            .iter()
            .map(|&v| v as u32)
            .collect()
    }

    #[wasm_bindgen(getter, js_name=recordQueryFieldContrasts)]
    pub fn record_query_field_contrasts(&self) -> Vec<u32> {
        self.0
            .record_query_field_contrasts()
            .iter()
            .map(|&v| v as u32)
            .collect()
    }

    #[wasm_bindgen(getter, js_name=recordQueryFieldRule, unchecked_return_type = "'ambient' | 'parallel' | undefined")]
    pub fn record_query_field_rule(&self) -> Option<String> {
        self.0
            .record_query_field_rule()
            .map(|r| r.name().to_owned())
    }

    #[wasm_bindgen(getter, js_name=recordQueryFieldMaxTurn)]
    pub fn record_query_field_max_turn(&self) -> Option<f64> {
        self.0.record_query_field_max_turn()
    }

    #[wasm_bindgen(getter, js_name=recordQueryFallbackGain)]
    pub fn record_query_fallback_gain(&self) -> Option<f32> {
        self.0.record_query_fallback_gain()
    }

    /// Only fill missing reference keys, never override a disagreement.
    #[wasm_bindgen(js_name=withRecordQueryFallback)]
    pub fn with_record_query_fallback(
        &self,
        field: &QueryBindingReadout,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.0
            .with_record_query_fallback(&field.0)
            .map(Self)
            .map_err(js_error)
    }

    /// Return supported (anchor, reference) pairs, excluding contrast anchors.
    #[wasm_bindgen(js_name=resolveRecordDirections)]
    pub fn resolve_record_directions(
        &self,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
    ) -> Result<Vec<u32>, JsValue> {
        self.select_sources(sources, contrasts, None)
    }

    /// Change the support vote only, leaving the deployed readout untouched.
    #[wasm_bindgen(js_name=resolveRecordDirectionsWithRule)]
    pub fn resolve_record_directions_with_rule(
        &self,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(
            unchecked_param_type = "'strong_tangent' | 'cosine' | 'paired_cosine' | 'chord_cosine' | 'tangent_cosine' | 'tangent_agreement'"
        )]
        rule: &JsString,
    ) -> Result<Vec<u32>, JsValue> {
        self.select_sources(sources, contrasts, Some(rule))
    }

    /// Require both tangent preferences to survive max_turn radians of relative drift.
    #[wasm_bindgen(js_name=resolveRecordDirectionsWithDrift)]
    pub fn resolve_record_directions_with_drift(
        &self,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_turn: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let angle = number(max_turn)?;
        let sources = direction_ids(sources, 5)?;
        let contrasts = direction_ids(contrasts, 3)?;
        let pairs = self
            .0
            .resolve_record_directions_with_drift(
                &snapshot_ids(sources),
                &snapshot_ids(contrasts),
                angle,
            )
            .map_err(js_error)?;
        Ok(pairs.into_iter().map(|v| v as u32).collect())
    }

    /// Fit a directional correction. The checkpoint includes the reference IDs.
    #[wasm_bindgen(js_name=calibrateRecordDirection)]
    pub fn calibrate_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::AdditiveDirection(direction_ids(pairs, 2)?),
        )
    }

    /// Share the rejection budget with the boundary. Checkpoints include the reference IDs.
    #[wasm_bindgen(js_name=calibrateFusedRecordDirection)]
    pub fn calibrate_fused_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::FusedDirection(direction_ids(pairs, 2)?),
        )
    }

    /// Fit a shared gain for selected references and unanimous local fallback.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateGuardedRecordDirection)]
    pub fn calibrate_guarded_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_turn: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let turn = number(max_turn)?;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::GuardedDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Limit fallback to the typical distance of known aliases per source pair.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateNearbyRecordDirection)]
    pub fn calibrate_nearby_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_turn: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let turn = number(max_turn)?;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::NearbyDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Require local references to agree with nearby transported alias directions.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateTransportedRecordDirection)]
    pub fn calibrate_transported_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        sources: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_turn: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let turn = number(max_turn)?;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::TransportedDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Compare the cue itself against a separate bank of labeled neighbors.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateRecordQueryField)]
    pub fn calibrate_record_query_field(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        anchors: &Uint32Array,
        contrasts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_turn: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "'ambient' | 'parallel'")] rule: &JsString,
    ) -> Result<QueryBindingReadout, JsValue> {
        let turn = number(max_turn)?;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::QueryField(
                direction_ids(anchors, 1)?,
                direction_ids(contrasts, 3)?,
                turn,
                rule,
            ),
        )
    }

    /// Require two agreeing references per anchor. Checkpoints include the reference IDs.
    #[wasm_bindgen(js_name=calibrateConsensusRecordDirection)]
    pub fn calibrate_consensus_record_direction(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        triples: &Uint32Array,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::ConsensusDirection(direction_ids(triples, 3)?),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateRecordBoundary)]
    pub fn calibrate_record_boundary(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] reject: &JsValue,
        #[wasm_bindgen(
            unchecked_param_type = "'uniform' | 'radial' | 'reverse' | 'signed_linear' | 'signed_mobius' | 'signed_geometric_mobius'"
        )]
        rule: &JsString,
    ) -> Result<QueryBindingReadout, JsValue> {
        let reject = js_u32(reject, "rejection token")? as usize;
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::Boundary(reject, rule),
        )
    }

    #[wasm_bindgen(js_name=readBatchSize)]
    pub fn read_batch_size(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] rows: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<usize, JsValue> {
        let [rows, steps] = dimensions(rows, steps)?;
        if !(1..=WINDOW_IDS).contains(&steps) {
            return Err(js_error("read length exceeds WASM input budget"));
        }
        self.0
            .read_batch_size(
                rows.min(WINDOW_IDS / steps),
                steps,
                js_u32(cue, "cue")? as usize,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(getter, js_name=cueResponse, unchecked_return_type = "'mobius' | 'clipped_linear' | undefined")]
    pub fn cue_response(&self) -> Option<String> {
        self.0.cue_response().map(|kind| kind.name().to_owned())
    }

    #[wasm_bindgen(getter, js_name=cueResponseMix)]
    pub fn cue_response_mix(&self) -> f32 {
        self.0.cue_response_mix()
    }

    #[wasm_bindgen(js_name=calibrateCueResponse)]
    pub fn calibrate_cue_response(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "'mobius' | 'clipped_linear'")] kind: &JsString,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(
            ids,
            batch,
            steps,
            targets,
            cue,
            MassMethod::CueResponse(kind),
        )
    }

    #[wasm_bindgen(js_name=calibrateRecordMass)]
    pub fn calibrate_record_mass(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(ids, batch, steps, targets, cue, MassMethod::Record)
    }

    #[wasm_bindgen(js_name=calibrateAdaptiveItemMass)]
    pub fn calibrate_adaptive_item_mass(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(ids, batch, steps, targets, cue, MassMethod::Adaptive)
    }

    #[wasm_bindgen(js_name=calibrateItemMass)]
    pub fn calibrate_item_mass(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        self.fit_mass(ids, batch, steps, targets, cue, MassMethod::Original)
    }

    #[wasm_bindgen(getter)]
    pub fn pairs(&self) -> Vec<u32> {
        self.0.pairs().iter().map(|&v| v as u32).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn offsets(&self) -> Vec<f32> {
        self.0.offsets().to_vec()
    }
    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }
    pub fn forward(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape).map_err(js_error)? {
            return Err(js_error("wrong binding readout input length"));
        }
        self.0
            .forward(&snapshot_ids(ids), shape, js_u32(cue, "cue")? as usize)
            .map(QueryGeometryRead)
            .map_err(js_error)
    }
    /// One read: logits, expert weights, effective cue weights and lags.
    #[wasm_bindgen(js_name=forwardWithCue, unchecked_return_type="[Float32Array, Float32Array, Float32Array, Uint32Array]")]
    pub fn forward_with_cue(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<js_sys::Array, JsValue> {
        let (ids, shape, cue) = self.cue_inputs(ids, batch, steps, cue)?;
        let (read, lift, lags) = self
            .0
            .forward_with_cue(&ids, shape, cue)
            .map_err(js_error)?;
        let lags: Vec<u32> = lags.into_iter().map(|lag| lag as u32).collect();
        let out = js_sys::Array::new();
        out.push(&js_sys::Float32Array::from(read.logits.data()));
        out.push(&js_sys::Float32Array::from(read.weights.as_slice()));
        out.push(&js_sys::Float32Array::from(lift.as_slice()));
        out.push(&Uint32Array::from(lags.as_slice()));
        Ok(out)
    }
    pub fn cached(
        &self,
        context: &QueryGeometryBlendContext,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        self.0
            .cached(&context.0, js_u32(cue, "cue")? as usize)
            .map(QueryGeometryRead)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct QueryBindingTransport(core_lm::QueryBindingTransport);

fn input_observations(
    rows: usize,
    size: usize,
    slot_ids: &Uint32Array,
    features: &JsValue,
) -> Result<(Vec<usize>, Vec<f32>), JsValue> {
    let (slots, n) = pinned(slot_ids)?;
    if n != 2 * rows {
        return Err(js_error("expected two slot token IDs per row"));
    }
    let features = crate::query_mixture::stable(features, size, &wasm_bindgen::memory())?;
    Ok((snapshot_ids(slots), features.to_vec()))
}

#[wasm_bindgen]
impl QueryBindingTransport {
    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> usize {
        self.0.rank()
    }
    #[wasm_bindgen(getter)]
    pub fn pairs(&self) -> Vec<u32> {
        self.0.pairs().iter().map(|&v| v as u32).collect()
    }

    pub fn alignments(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        slot_ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let size = self.0.feature_count(rows).map_err(js_error)?;
        let (slots, f) = input_observations(rows, size, slot_ids, features)?;
        self.0.alignments(rows, &slots, &f).map_err(js_error)
    }

    #[wasm_bindgen(js_name=orientFeatures)]
    pub fn orient_features(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        slot_ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] threshold: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let size = self.0.feature_count(rows).map_err(js_error)?;
        let (slots, f) = input_observations(rows, size, slot_ids, features)?;
        self.0
            .orient_features(rows, &slots, &f, number(threshold)?)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryBindingCalibration {
    #[wasm_bindgen(getter)]
    pub fn gain(&self) -> f64 {
        self.0.gain
    }
    #[wasm_bindgen(getter, js_name=informativeRows)]
    pub fn informative_rows(&self) -> usize {
        self.0.informative_rows
    }
    #[wasm_bindgen(getter)]
    pub fn weights(&self) -> Vec<f32> {
        self.0.weights.clone()
    }
}

#[wasm_bindgen]
impl QueryFrameAlignment {
    #[wasm_bindgen(getter)]
    pub fn ranks(&self) -> Vec<u32> {
        self.0.ranks().iter().map(|&r| r as u32).collect()
    }
    #[wasm_bindgen(getter, js_name=maxRelativeErrors)]
    pub fn max_relative_errors(&self) -> Vec<f64> {
        self.0.max_relative_errors().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn frame(&self) -> Option<Vec<f32>> {
        self.0.frame().map(<[f32]>::to_vec)
    }
    #[wasm_bindgen(js_name=transportPairBinding)]
    pub fn transport_pair_binding(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let w = crate::query_mixture::stable(
            weights,
            self.0.binding_weight_count(),
            &wasm_bindgen::memory(),
        )?;
        self.0.transport_pair_binding(&w.to_vec()).map_err(js_error)
    }
}

#[wasm_bindgen]
pub struct QueryPairRows {
    logits: Vec<f32>,
    signals: Vec<f32>,
    contrasts: Vec<f32>,
    binding_features: Vec<f32>,
}

#[wasm_bindgen]
impl QueryPairRows {
    #[wasm_bindgen(getter)]
    pub fn logits(&self) -> Vec<f32> {
        self.logits.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn signals(&self) -> Vec<f32> {
        self.signals.clone()
    }
    /// Empty for forwardPairRows, [batch, pair count] for forwardPairEvidence.
    #[wasm_bindgen(getter)]
    pub fn contrasts(&self) -> Vec<f32> {
        self.contrasts.clone()
    }

    /// Populated only by forwardPairBinding.
    #[wasm_bindgen(getter,js_name=bindingFeatures)]
    pub fn binding_features(&self) -> Vec<f32> {
        self.binding_features.clone()
    }
}

fn binding_positions(view: Uint32Array, n: usize) -> Result<[usize; 3], JsValue> {
    if n != 3 {
        return Err(js_error("expected cue and two candidate positions"));
    }
    snapshot_ids(view)
        .try_into()
        .map_err(|_| js_error("invalid positions"))
}

struct BindingInputs {
    logits: Vec<f32>,
    pairs: Vec<usize>,
    features: Vec<f32>,
}

fn swap_flag(swapped: &JsValue) -> Result<bool, JsValue> {
    swapped
        .as_bool()
        .ok_or_else(|| js_error("expected boolean swapped"))
}

#[wasm_bindgen]
impl QueryGeometryCalibration {
    #[wasm_bindgen(getter)]
    pub fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn risks(&self) -> Vec<f64> {
        self.0.risks().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn choices(&self) -> Vec<u32> {
        self.0.choices().iter().map(|&i| i as u32).collect()
    }
    #[wasm_bindgen(getter, js_name=bestExpert)]
    pub fn best_expert(&self) -> usize {
        self.0.best_expert()
    }
    #[wasm_bindgen(js_name=blockStability)]
    pub fn block_stability(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] pairs_per_block: &JsValue,
    ) -> Result<QueryGeometryStability, JsValue> {
        let size = js_u32(pairs_per_block, "pairsPerBlock")? as usize;
        self.0
            .block_stability(size)
            .map(QueryGeometryStability)
            .map_err(js_error)
    }
    pub fn selector(
        &self,
        #[wasm_bindgen(unchecked_param_type = "boolean")] swapped: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        Ok(QueryGeometryBlend(self.0.selector(swap_flag(swapped)?)))
    }
}

#[wasm_bindgen]
impl QueryGeometryStability {
    #[wasm_bindgen(getter)]
    pub fn blocks(&self) -> usize {
        self.0.blocks()
    }
    #[wasm_bindgen(getter)]
    pub fn agreements(&self) -> Vec<u32> {
        self.0.agreements().iter().map(|&i| i as u32).collect()
    }
    #[wasm_bindgen(getter)]
    pub fn choices(&self) -> Vec<u32> {
        self.0.choices().iter().map(|&i| i as u32).collect()
    }
    pub fn selector(
        &self,
        #[wasm_bindgen(unchecked_param_type = "boolean")] swapped: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        Ok(QueryGeometryBlend(self.0.selector(swap_flag(swapped)?)))
    }
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name=restoreQueryBlend)]
    pub fn restore_query_blend(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let raw = archive_snapshot(payload, core_lm::QueryGeometryBlend::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "query blend checkpoint ID")?;
        self.model
            .restore_query_blend(&raw.to_vec(), &pin)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryRouter {
    pub fn blend(
        &self,
        second: &QueryGeometryRouter,
        third: &QueryGeometryRouter,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let count = self.0.blend_parameter_count().map_err(js_error)?;
        let values =
            crate::query_mixture::stable_bounded(parameters, count, &wasm_bindgen::memory())?;
        if values.length() as usize != count {
            return Err(js_error("wrong query blend parameter count"));
        }
        self.0
            .blend(&second.0, &third.0, values.to_vec())
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
}

struct MatchedCalibration {
    ids: Vec<usize>,
    shape: [usize; 2],
    targets: Vec<usize>,
    pairs: Vec<usize>,
    cue: usize,
    params: Vec<f32>,
}

impl QueryGeometryBlend {
    #[allow(clippy::too_many_arguments)]
    fn calibration_rows(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        cue: &JsValue,
        parameters: &JsValue,
    ) -> Result<MatchedCalibration, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        let (targets, m) = pinned(targets)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? || m != shape[0] {
            return Err(js_error("wrong binding attention input or target length"));
        }
        let size = self.binding_attention_parameter_count()?;
        let params = crate::query_mixture::stable(parameters, size, &wasm_bindgen::memory())?;
        let pairs = self.mass_pairs(pairs)?;
        Ok(MatchedCalibration {
            ids: snapshot_ids(ids),
            shape,
            targets: snapshot_ids(targets),
            pairs,
            cue: js_u32(cue, "cue")? as usize,
            params: params.to_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_attention_impl(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        cue: &JsValue,
        matched: bool,
    ) -> Result<Vec<f32>, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        let (targets, m) = pinned(targets)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? || m != shape[0] {
            return Err(js_error("wrong binding attention input or target length"));
        }
        let pairs = self.mass_pairs(pairs)?;
        let fit = if matched {
            core_lm::QueryGeometryBlend::fit_matched_binding_attention
        } else {
            core_lm::QueryGeometryBlend::fit_binding_attention
        };
        fit(
            &self.0,
            &snapshot_ids(ids),
            shape,
            &snapshot_ids(targets),
            &pairs,
            js_u32(cue, "cue")? as usize,
        )
        .map_err(js_error)
    }

    fn discovery_inputs(
        &self,
        windows: &Uint32Array,
        batch: &JsValue,
        window_length: &JsValue,
        min_contexts: &JsValue,
    ) -> Result<(Vec<usize>, [usize; 2], usize), JsValue> {
        let shape = dimensions(batch, window_length)?;
        let min = js_u32(min_contexts, "minContexts")? as usize;
        let count = self
            .0
            .mass_discovery_input_count(shape, min)
            .map_err(js_error)?;
        let (ids, n) = pinned(windows)?;
        if n != count {
            return Err(js_error("wrong discovery window length"));
        }
        Ok((snapshot_ids(ids), shape, min))
    }
}

#[wasm_bindgen]
impl QueryGeometryBlend {
    #[wasm_bindgen(js_name=withValueAlignment)]
    pub fn with_value_alignment(
        &self,
        #[wasm_bindgen(
            unchecked_param_type = "'signed' | 'magnitude' | 'additive' | 'amplitude' | 'competition' | 'square' | 'radial_odd' | 'radial_even'"
        )]
        mode: &JsString,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let key = bounded_json_string_from_js(mode, 11, "value alignment mode")?;
        let mode = core_lm::QueryValueAlignment::parse(&key).map_err(js_error)?;
        self.0
            .with_value_alignment(mode)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withAmplitudeInteraction)]
    pub fn with_amplitude_interaction(
        &self,
        #[wasm_bindgen(unchecked_param_type = "boolean")] magnitude_only: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let magnitude = magnitude_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean magnitudeOnly"))?;
        self.0
            .with_amplitude_interaction(magnitude)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutAmplitudeInteraction)]
    pub fn without_amplitude_interaction(&self) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .without_amplitude_interaction()
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withAmplitudeProxy)]
    pub fn with_amplitude_proxy(
        &self,
        offset: f32,
        slope: f32,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .with_amplitude_proxy(offset, slope)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutValueAlignment)]
    pub fn without_value_alignment(&self) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .without_value_alignment()
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name=queryDirections)]
    pub fn query_directions(&self) -> Option<Vec<f32>> {
        self.0.query_directions().map(<[f32]>::to_vec)
    }
    #[wasm_bindgen(js_name=fitPairAlignment)]
    pub fn fit_pair_alignment(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] source: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] target: &JsValue,
    ) -> Result<QueryFrameAlignment, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (ids, count) = pinned(pairs)?;
        let n = self
            .0
            .binding_feature_count(rows, count)
            .map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let source = crate::query_mixture::stable(source, n, &memory)?;
        let target = crate::query_mixture::stable(target, n, &memory)?;
        self.0
            .fit_pair_alignment(rows, &snapshot_ids(ids), &source.to_vec(), &target.to_vec())
            .map(QueryFrameAlignment)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withQueryFrame)]
    pub fn with_query_frame(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] frame: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let n = self.0.binding_weight_count().map_err(js_error)?;
        let values = crate::query_mixture::stable(frame, n, &wasm_bindgen::memory())?;
        self.0
            .with_query_frame(&values.to_vec())
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=transportPairBinding)]
    pub fn transport_pair_binding(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] frame: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let n = self.0.binding_weight_count().map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let weights = crate::query_mixture::stable(weights, n, &memory)?;
        let frame = crate::query_mixture::stable(frame, n, &memory)?;
        self.0
            .transport_pair_binding(&weights.to_vec(), &frame.to_vec())
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withQueryDirections)]
    pub fn with_query_directions(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] directions: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let count = self.0.query_direction_count().map_err(js_error)?;
        let values =
            crate::query_mixture::stable_bounded(directions, count, &wasm_bindgen::memory())?;
        if values.length() as usize != count {
            return Err(js_error("wrong query direction count"));
        }
        self.0
            .with_query_directions(&values.to_vec())
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=fitQueryDirections)]
    pub fn fit_query_directions(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let mix = number(pair_mix)?;
        self.0.query_direction_count().map_err(js_error)?;
        let count = self
            .0
            .calibration_input_count(shape, mix)
            .map_err(js_error)?;
        let (ids, n) = pinned(windows)?;
        if n != count {
            return Err(js_error("wrong direction fit window length"));
        }
        self.0
            .fit_query_directions(&snapshot_ids(ids), shape, mix)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name=featureKind)]
    pub fn feature_kind(&self) -> String {
        self.0.feature_kind().to_owned()
    }
    #[wasm_bindgen(js_name=withKeyResidual)]
    pub fn with_key_residual(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] slopes: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] magnitude_only: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let magnitude = magnitude_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean magnitudeOnly"))?;
        let count = self.0.key_residual_count().map_err(js_error)?;
        let values = crate::query_mixture::stable_bounded(slopes, count, &wasm_bindgen::memory())?;
        if values.length() as usize != count {
            return Err(js_error("wrong key residual slope count"));
        }
        self.0
            .with_key_residual(&values.to_vec(), magnitude)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutKeyResidual)]
    pub fn without_key_residual(&self) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .without_key_residual()
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withQuadraticResidual)]
    pub fn with_quadratic_residual(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] slopes: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] radius_squared: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let square = radius_squared
            .as_bool()
            .ok_or_else(|| js_error("expected boolean radiusSquared"))?;
        let count = self.0.quadratic_residual_count().map_err(js_error)?;
        let values = crate::query_mixture::stable_bounded(slopes, count, &wasm_bindgen::memory())?;
        if values.length() as usize != count {
            return Err(js_error("wrong quadratic residual slope count"));
        }
        self.0
            .with_quadratic_residual(&values.to_vec(), square)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutQuadraticResidual)]
    pub fn without_quadratic_residual(&self) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .without_quadratic_residual()
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=withoutQueryBias)]
    pub fn without_query_bias(&self) -> QueryGeometryBlend {
        QueryGeometryBlend(self.0.without_query_bias())
    }
    #[wasm_bindgen(js_name=withKeyTilt)]
    pub fn with_key_tilt(&self) -> QueryGeometryBlend {
        QueryGeometryBlend(self.0.with_key_tilt())
    }
    #[wasm_bindgen(getter, js_name=queryAxis)]
    pub fn query_axis(&self) -> Option<u32> {
        self.0.query_axis().map(|axis| axis as u32)
    }
    #[wasm_bindgen(js_name=withQueryAxis)]
    pub fn with_query_axis(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] axis: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .with_query_axis(js_u32(axis, "axis")? as usize)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(getter, js_name=usesKeyTilt)]
    pub fn uses_key_tilt(&self) -> bool {
        self.0.uses_key_tilt()
    }
    #[wasm_bindgen(getter)]
    pub fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    pub fn checkpoint(&self) -> Result<QueryGeometryCheckpoint, JsValue> {
        let (bytes, pin) = self.0.checkpoint().map_err(js_error)?;
        Ok(QueryGeometryCheckpoint { bytes, pin })
    }
    pub fn forward(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        self.read(ids, batch, steps, last_only, core_lm::QueryBlendMode::Soft)
    }
    #[wasm_bindgen(js_name=forwardTop1)]
    pub fn forward_top1(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        self.read(ids, batch, steps, last_only, core_lm::QueryBlendMode::Top1)
    }
    #[wasm_bindgen(js_name=forwardKeyMargin)]
    pub fn forward_key_margin(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] last_only: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] retain: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let mode = core_lm::QueryBlendMode::key_margin(number(retain)?).map_err(js_error)?;
        self.read(ids, batch, steps, last_only, mode)
    }
    #[wasm_bindgen(js_name=lossGradients)]
    pub fn loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Int32Array | null")] labels: &JsValue,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let (ids, n) = pinned(windows)?;
        let labeled = !labels.is_null() && !labels.is_undefined();
        if n != self.0.loss_input_count(shape, labeled).map_err(js_error)? {
            return Err(js_error("wrong query blend window length"));
        }
        let labels = labeled.then(|| label_snapshot(labels, n)).transpose()?;
        let labels = labels.map(|v| v.to_vec().into_iter().map(i64::from).collect::<Vec<_>>());
        self.0
            .loss_gradients(&snapshot_ids(ids), shape, labels.as_deref())
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=expertContrastGradients)]
    pub fn expert_contrast_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] contrast_mix: &JsValue,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let pair = number(pair_mix)?;
        let contrast = number(contrast_mix)?;
        let ids = self.teaching_ids(windows, shape, pair, contrast)?;
        self.0
            .expert_contrast_gradients(&ids, shape, pair, contrast)
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=expertLogRiskGradients)]
    pub fn expert_log_risk_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] contrast_mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] offset: &JsValue,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let pair = number(pair_mix)?;
        let contrast = number(contrast_mix)?;
        let offset = number(offset)?;
        let ids = self.teaching_ids(windows, shape, pair, contrast)?;
        self.0
            .expert_log_risk_gradients(&ids, shape, pair, contrast, offset)
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=calibratePairs)]
    pub fn calibrate_pairs(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
    ) -> Result<QueryGeometryCalibration, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let mix = number(pair_mix)?;
        let count = self
            .0
            .calibration_input_count(shape, mix)
            .map_err(js_error)?;
        let (ids, n) = pinned(windows)?;
        if n != count {
            return Err(js_error("wrong calibration window length"));
        }
        self.0
            .calibrate_pairs(&snapshot_ids(ids), shape, mix)
            .map(QueryGeometryCalibration)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=discoverMassPairs)]
    pub fn discover_mass_pairs(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] min_contexts: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let (ids, shape, min) =
            self.discovery_inputs(windows, batch, window_length, min_contexts)?;
        let pairs = self
            .0
            .discover_mass_pairs(&ids, shape, min)
            .map_err(js_error)?;
        Ok(pairs.into_iter().map(|x| x as u32).collect())
    }
    #[wasm_bindgen(js_name=discoverControlledMassPairs)]
    pub fn discover_controlled_mass_pairs(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] min_contexts: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let (ids, shape, min) =
            self.discovery_inputs(windows, batch, window_length, min_contexts)?;
        let pairs = self
            .0
            .discover_controlled_mass_pairs(&ids, shape, min)
            .map_err(js_error)?;
        Ok(pairs.into_iter().map(|x| x as u32).collect())
    }
    #[wasm_bindgen(js_name=pairMassLogits)]
    pub fn pair_mass_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] reference: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] candidate: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<Vec<f32>, JsValue> {
        let n = self.0.pair_mass_logit_count(1).map_err(js_error)?;
        let reference =
            crate::query_mixture::stable_bounded(reference, n, &wasm_bindgen::memory())?;
        let candidate =
            crate::query_mixture::stable_bounded(candidate, n, &wasm_bindgen::memory())?;
        if reference.length() as usize != n || candidate.length() as usize != n {
            return Err(js_error("expected one row per logit input"));
        }
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .pair_mass_logits(&reference.to_vec(), &candidate.to_vec(), &pairs)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=composePairMassLogits)]
    pub fn compose_pair_mass_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] reference: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] first: &JsValue,
        first_pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] second: &JsValue,
        second_pairs: &Uint32Array,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let reference = crate::query_mixture::stable(reference, n, &memory)?;
        let first = crate::query_mixture::stable(first, n, &memory)?;
        let second = crate::query_mixture::stable(second, n, &memory)?;
        let (second_pairs, _) = pinned(second_pairs)?;
        let left = self.mass_pairs(first_pairs)?;
        let right = self.mass_pairs(&second_pairs)?;
        self.0
            .compose_pair_mass_logits(
                rows,
                &reference.to_vec(),
                &first.to_vec(),
                &left,
                &second.to_vec(),
                &right,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitSoftSwitchGate)]
    pub fn fit_soft_switch_gate(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] baseline: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] candidate: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let baseline = crate::query_mixture::stable(baseline, n, &memory)?;
        let candidate = crate::query_mixture::stable(candidate, n, &memory)?;
        let (targets, count) = pinned(targets)?;
        let (alternatives, other) = pinned(alternatives)?;
        if count != rows || other != rows {
            return Err(js_error("expected one target and one alternative per row"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        self.0
            .fit_soft_switch_gate(
                rows,
                &baseline.to_vec(),
                &candidate.to_vec(),
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=switchGateLogits)]
    pub fn switch_gate_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] baseline: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] candidate: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] threshold: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let baseline = crate::query_mixture::stable(baseline, n, &memory)?;
        let candidate = crate::query_mixture::stable(candidate, n, &memory)?;
        self.0
            .switch_gate_logits(
                rows,
                &baseline.to_vec(),
                &candidate.to_vec(),
                number(threshold)?,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitMatchedBindingPrior)]
    pub fn fit_matched_binding_prior(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] reference: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let reference = crate::query_mixture::stable(reference, n, &memory)?;
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let (targets, count) = pinned(targets)?;
        if count != rows {
            return Err(js_error("expected one target per row"));
        }
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .fit_matched_binding_prior(
                rows,
                &reference.to_vec(),
                &logits.to_vec(),
                &snapshot_ids(targets),
                &pairs,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingPriorLogits)]
    pub fn binding_prior_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] offsets: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let (pairs, count) = pinned(pairs)?;
        let offsets = crate::query_mixture::stable(offsets, count / 2, &memory)?;
        let pairs = self.mass_pairs(&pairs)?;
        self.0
            .binding_prior_logits(rows, &logits.to_vec(), &pairs, &offsets.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairScaleLogits)]
    pub fn pair_scale_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] between: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] within: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let pairs = self.mass_pairs(pairs)?;
        let scales = [number(between)?, number(within)?];
        self.0
            .pair_scale_logits(rows, &logits.to_vec(), &pairs, scales)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitPairScales)]
    pub fn fit_pair_scales(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] teacher_logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "boolean")] tied: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let teacher_logits = crate::query_mixture::stable(teacher_logits, n, &memory)?;
        let tied = tied
            .as_bool()
            .ok_or_else(|| js_error("expected boolean tied"))?;
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .fit_pair_scales(
                rows,
                &logits.to_vec(),
                &teacher_logits.to_vec(),
                &pairs,
                tied,
            )
            .map(|values| values.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=forwardPairRows)]
    pub fn forward_pair_rows(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
    ) -> Result<QueryPairRows, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? {
            return Err(js_error("wrong query blend input length"));
        }
        let (logits, signals) = self
            .0
            .forward_pair_rows(&snapshot_ids(ids), shape)
            .map_err(js_error)?;
        Ok(QueryPairRows {
            logits: logits.data().to_vec(),
            signals,
            contrasts: vec![],
            binding_features: vec![],
        })
    }

    #[wasm_bindgen(js_name=forwardPairEvidence)]
    pub fn forward_pair_evidence(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<QueryPairRows, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? {
            return Err(js_error("wrong query blend input length"));
        }
        let pairs = self.mass_pairs(pairs)?;
        let (z, signals, contrasts) = self
            .0
            .forward_pair_evidence(&snapshot_ids(ids), shape, &pairs)
            .map_err(js_error)?;
        Ok(QueryPairRows {
            logits: z.data().to_vec(),
            signals,
            contrasts,
            binding_features: vec![],
        })
    }

    #[wasm_bindgen(js_name=forwardPairBinding)]
    pub fn forward_pair_binding(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        pairs: &Uint32Array,
        positions: &Uint32Array,
    ) -> Result<QueryPairRows, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? {
            return Err(js_error("wrong query blend input length"));
        }
        let (positions, len) = pinned(positions)?;
        let pairs = self.mass_pairs(pairs)?;
        let positions = binding_positions(positions, len)?;
        let (z, signals, contrasts, binding_features) = self
            .0
            .forward_pair_binding(&snapshot_ids(ids), shape, &pairs, positions)
            .map_err(js_error)?;
        Ok(QueryPairRows {
            logits: z.data().to_vec(),
            signals,
            contrasts,
            binding_features,
        })
    }

    #[wasm_bindgen(js_name=fitPairBinding)]
    pub fn fit_pair_binding(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_pair_binding(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=calibratePairBinding)]
    pub fn calibrate_pair_binding(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<QueryBindingCalibration, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .calibrate_pair_binding(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
            )
            .map(QueryBindingCalibration)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingPairCommitments)]
    pub fn binding_pair_commitments(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .binding_pair_commitments(rows, &d.logits, &d.pairs, &d.features)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitPairBindingProfile)]
    pub fn fit_pair_binding_profile(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_pair_binding_profile(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=profiledBindingLogits)]
    pub fn profiled_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] gains: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(gains, 2)?.copy_to(&mut profile);
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .profiled_binding_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                profile,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=guardedBindingLogits)]
    pub fn guarded_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] gains: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] reference_gain: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let reference_gain = number(reference_gain)?;
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(gains, 2)?.copy_to(&mut profile);
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .guarded_binding_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                profile,
                reference_gain,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingSourceAffinityLogits)]
    pub fn binding_source_affinity_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] affinities: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let targets = crate::query_mixture::pivot_values(affinities, rows)?;
        let logits = crate::query_mixture::stable(logits, n, &wasm_bindgen::memory())?;
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .binding_source_affinity_logits(rows, &logits.to_vec(), &pairs, &targets.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=supportedBindingMixWeights)]
    pub fn supported_binding_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pooled: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] conditional: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] coordinates: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] anchors: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let coordinates = crate::query_mixture::pivot_values(coordinates, rows)?;
        let mut ends = [[0.; 2]; 3];
        for (src, dst) in [pooled, conditional, anchors].into_iter().zip(&mut ends) {
            crate::query_mixture::pivot_values(src, 2)?.copy_to(dst);
        }
        self.0
            .supported_binding_mix_weights(
                rows,
                &route.to_vec(),
                ends[0],
                ends[1],
                &coordinates.to_vec(),
                ends[2],
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitBindingInputTransport)]
    pub fn fit_binding_input_transport(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        pairs: &Uint32Array,
        slot_ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<QueryBindingTransport, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (ids, count) = pinned(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, count)
            .map_err(js_error)?;
        let (slots, f) = input_observations(rows, size, slot_ids, features)?;
        self.0
            .fit_binding_input_transport(rows, &snapshot_ids(ids), &slots, &f)
            .map(QueryBindingTransport)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingAttentionParameterCount)]
    pub fn binding_attention_parameter_count(&self) -> Result<usize, JsValue> {
        self.0.binding_attention_parameter_count().map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitBindingAttention)]
    pub fn fit_binding_attention(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        self.fit_attention_impl(ids, batch, steps, targets, pairs, cue, false)
    }

    #[wasm_bindgen(js_name=fitMatchedBindingAttention)]
    pub fn fit_matched_binding_attention(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        self.fit_attention_impl(ids, batch, steps, targets, pairs, cue, true)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateMatchedBindingAttention)]
    pub fn calibrate_matched_binding_attention(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let x = self.calibration_rows(ids, batch, steps, targets, pairs, cue, parameters)?;
        self.0
            .calibrate_matched_binding_attention(
                &x.ids, x.shape, &x.targets, &x.pairs, x.cue, &x.params,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=calibrateBindingReadout)]
    pub fn calibrate_binding_readout(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
    ) -> Result<QueryBindingReadout, JsValue> {
        let x = self.calibration_rows(ids, batch, steps, targets, pairs, cue, parameters)?;
        self.0
            .calibrate_binding_readout(&x.ids, x.shape, &x.targets, &x.pairs, x.cue, &x.params)
            .map(QueryBindingReadout)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=restoreBindingReadout)]
    pub fn restore_binding_readout(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] payload: &JsValue,
        expected_id: &JsString,
    ) -> Result<QueryBindingReadout, JsValue> {
        let raw = archive_snapshot(payload, core_lm::QueryBindingReadout::MAX_CHECKPOINT_BYTES)?;
        let pin = bounded_json_string_from_js(expected_id, 71, "binding readout checkpoint ID")?;
        self.0
            .restore_binding_readout(&raw.to_vec(), &pin)
            .map(QueryBindingReadout)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=forwardBindingAttention)]
    pub fn forward_binding_attention(
        &self,
        ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape, true).map_err(js_error)? {
            return Err(js_error("wrong binding attention input length"));
        }
        let size = self.binding_attention_parameter_count()?;
        let params = crate::query_mixture::stable(parameters, size, &wasm_bindgen::memory())?;
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .forward_binding_attention(
                &snapshot_ids(ids),
                shape,
                &pairs,
                js_u32(cue, "cue")? as usize,
                &params.to_vec(),
            )
            .map(QueryGeometryRead)
            .map_err(js_error)
    }

    /// Centered agreement with the input embeddings of [left, right] token IDs per row.
    #[wasm_bindgen(js_name=bindingInputAlignments)]
    pub fn binding_input_alignments(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        pairs: &Uint32Array,
        slot_ids: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (ids, count) = pinned(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, count)
            .map_err(js_error)?;
        let (slots, f) = input_observations(rows, size, slot_ids, features)?;
        self.0
            .binding_input_alignments(rows, &snapshot_ids(ids), &slots, &f)
            .map_err(js_error)
    }

    /// Half the projected item-support range per row, before binding.
    #[wasm_bindgen(js_name=bindingItemSpreads)]
    pub fn binding_item_spreads(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (ids, count) = pinned(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, count)
            .map_err(js_error)?;
        let features = crate::query_mixture::stable(features, size, &wasm_bindgen::memory())?;
        self.0
            .binding_item_spreads(rows, &snapshot_ids(ids), &features.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingSourceAffinities)]
    pub fn binding_source_affinities(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let logits = crate::query_mixture::stable(logits, n, &wasm_bindgen::memory())?;
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .binding_source_affinities(rows, &logits.to_vec(), &pairs)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=bindingCurveFactors)]
    pub fn binding_curve_factors(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] reference_gain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let t = self.curve_coordinates(rows, coordinates)?;
        let r = number(reference_gain)?;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .binding_curve_factors_on(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                r,
                t.map(|v| v.to_vec()).as_deref(),
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=selectBindingCurveGroups)]
    pub fn select_binding_curve_groups(
        #[wasm_bindgen(unchecked_param_type = "number")] rows: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] factors: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] known_rows: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] group_rows: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] budget: &JsValue,
    ) -> Result<Vec<u32>, JsValue> {
        let n = js_u32(rows, "rows")? as usize;
        if n > core_lm::QueryGeometryBlend::MAX_BINDING_DESIGN_ROWS {
            return Err(js_error("too many binding design rows"));
        }
        let known = js_u32(known_rows, "knownRows")? as usize;
        let group = js_u32(group_rows, "groupRows")? as usize;
        let budget = js_u32(budget, "budget")? as usize;
        let values = crate::query_mixture::pivot_values(factors, 2 * n)?;
        core_lm::QueryGeometryBlend::select_binding_curve_groups(
            &values.to_vec(),
            known,
            group,
            budget,
        )
        .map(|ids| ids.into_iter().map(|i| i as u32).collect())
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingPairConcordances)]
    pub fn binding_pair_concordances(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .binding_pair_concordances(rows, &d.logits, &d.pairs, &d.features, &weights.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitPairBindingConcordance)]
    pub fn fit_pair_binding_concordance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_pair_binding_concordance(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=concordantBindingLogits)]
    pub fn concordant_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] gains: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] reference_gain: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let reference_gain = if reference_gain.is_undefined() {
            None
        } else {
            Some(number(reference_gain)?)
        };
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(gains, 2)?.copy_to(&mut profile);
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .concordant_binding_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                profile,
                reference_gain,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitPairBindingOpposition)]
    pub fn fit_pair_binding_opposition(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] reference_gain: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let reference_gain = if reference_gain.is_undefined() {
            None
        } else {
            Some(number(reference_gain)?)
        };
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        let weights = weights.to_vec();
        let targets = snapshot_ids(targets);
        match reference_gain {
            Some(r) => self.0.fit_pair_binding_opposition_at(
                rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                r,
            ),
            None => self.0.fit_pair_binding_opposition(
                rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
            ),
        }
        .map(Vec::from)
        .map_err(js_error)
    }

    #[wasm_bindgen(js_name=oppositionBindingLogits)]
    pub fn opposition_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] gains: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(gains, 2)?.copy_to(&mut profile);
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .opposition_binding_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                profile,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitPairBindingCurve)]
    pub fn fit_pair_binding_curve(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] reference_gain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let reference_gain = if reference_gain.is_undefined() {
            None
        } else {
            Some(number(reference_gain)?)
        };
        let rows = js_u32(batch, "batch")? as usize;
        let t = self.curve_coordinates(rows, coordinates)?;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        let weights = weights.to_vec();
        let targets = snapshot_ids(targets);
        self.0
            .fit_pair_binding_curve_on(
                rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                reference_gain,
                t.map(|v| v.to_vec()).as_deref(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=curvedBindingLogits)]
    pub fn curved_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] gains: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] coordinates: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let t = self.curve_coordinates(rows, coordinates)?;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let mut profile = [0.; 3];
        crate::query_mixture::pivot_values(gains, 3)?.copy_to(&mut profile);
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .curved_binding_logits_on(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                profile,
                t.map(|v| v.to_vec()).as_deref(),
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitPairBindingMix)]
    pub fn fit_pair_binding_mix(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<f64, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_pair_binding_mix(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=mixedBindingLogits)]
    pub fn mixed_binding_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] second_weight: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let weight = number(second_weight)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .mixed_binding_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                weight,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitPairBindingRouter)]
    pub fn fit_pair_binding_router(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_pair_binding_router(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingRouter)]
    pub fn fit_soft_pair_binding_router(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_router(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingRetention)]
    pub fn fit_soft_pair_binding_retention(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pooled: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] conditional: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] levels: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let mut routers = [[0.; 2]; 2];
        crate::query_mixture::pivot_values(pooled, 2)?.copy_to(&mut routers[0]);
        crate::query_mixture::pivot_values(conditional, 2)?.copy_to(&mut routers[1]);
        let levels = crate::query_mixture::pivot_values(levels, rows)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_retention(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
                routers,
                &levels.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingSignedPath)]
    pub fn fit_soft_pair_binding_signed_path(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] positions: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] span: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        let positions = crate::query_mixture::pivot_values(positions, rows)?;
        let mut bounds = [0.; 2];
        crate::query_mixture::pivot_values(span, 2)?.copy_to(&mut bounds);
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_signed_path(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &start.to_vec(),
                &end.to_vec(),
                &positions.to_vec(),
                bounds,
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=signedBindingPathMixWeights)]
    pub fn signed_binding_path_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] positions: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] span: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] fractions: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        let positions = crate::query_mixture::pivot_values(positions, rows)?;
        let mut bounds = [0.; 2];
        crate::query_mixture::pivot_values(span, 2)?.copy_to(&mut bounds);
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(fractions, 2)?.copy_to(&mut profile);
        self.0
            .signed_binding_path_mix_weights(
                rows,
                &start.to_vec(),
                &end.to_vec(),
                &positions.to_vec(),
                bounds,
                profile,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingRadialPath)]
    pub fn fit_soft_pair_binding_radial_path(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] positions: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] span: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        let positions = crate::query_mixture::pivot_values(positions, rows)?;
        let mut bounds = [0.; 2];
        crate::query_mixture::pivot_values(span, 2)?.copy_to(&mut bounds);
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_radial_path(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &start.to_vec(),
                &end.to_vec(),
                &positions.to_vec(),
                bounds,
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=radialBindingPathMixWeights)]
    pub fn radial_binding_path_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] positions: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] span: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] fractions: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        let positions = crate::query_mixture::pivot_values(positions, rows)?;
        let mut bounds = [0.; 2];
        crate::query_mixture::pivot_values(span, 2)?.copy_to(&mut bounds);
        let mut profile = [0.; 2];
        crate::query_mixture::pivot_values(fractions, 2)?.copy_to(&mut profile);
        self.0
            .radial_binding_path_mix_weights(
                rows,
                &start.to_vec(),
                &end.to_vec(),
                &positions.to_vec(),
                bounds,
                profile,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingLift)]
    pub fn fit_soft_pair_binding_lift(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] exposure: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let exposure = crate::query_mixture::pivot_values(exposure, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_lift(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
                &exposure.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingPath)]
    pub fn fit_soft_pair_binding_path(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_path(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &start.to_vec(),
                &end.to_vec(),
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingFocusCoordinates)]
    pub fn binding_focus_coordinates(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] positions: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] span: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] slope: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let positions = crate::query_mixture::pivot_values(positions, rows)?;
        let mut bounds = [0.; 2];
        crate::query_mixture::pivot_values(span, 2)?.copy_to(&mut bounds);
        self.0
            .binding_focus_coordinates(rows, &positions.to_vec(), bounds, number(slope)?)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingPathMixWeights)]
    pub fn binding_path_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] start: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] end: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] fraction: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let start = crate::query_mixture::pivot_values(start, rows)?;
        let end = crate::query_mixture::pivot_values(end, rows)?;
        self.0
            .binding_path_mix_weights(rows, &start.to_vec(), &end.to_vec(), number(fraction)?)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitSoftPairBindingWidth)]
    pub fn fit_soft_pair_binding_width(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        alternatives: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] probabilities: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pooled: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] conditional: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] coordinates: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] knots: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] retention: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (alternatives, n) = pinned(alternatives)?;
        if n != rows {
            return Err(js_error("expected one alternative per prompt"));
        }
        let probabilities = crate::query_mixture::pivot_values(probabilities, rows)?;
        let mut routers = [[0.; 2]; 2];
        crate::query_mixture::pivot_values(pooled, 2)?.copy_to(&mut routers[0]);
        crate::query_mixture::pivot_values(conditional, 2)?.copy_to(&mut routers[1]);
        let mut anchors = [0.; 4];
        let mut keep = [0.; 2];
        crate::query_mixture::pivot_values(knots, 4)?.copy_to(&mut anchors);
        crate::query_mixture::pivot_values(retention, 2)?.copy_to(&mut keep);
        let coordinates = crate::query_mixture::pivot_values(coordinates, rows)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .fit_soft_pair_binding_width(
                rows,
                &d.logits,
                &snapshot_ids(targets),
                &snapshot_ids(alternatives),
                &probabilities.to_vec(),
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
                routers,
                &coordinates.to_vec(),
                anchors,
                keep,
            )
            .map(Vec::from)
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=anchoredBindingMixWeights)]
    pub fn anchored_binding_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pooled: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] conditional: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] coordinates: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] knots: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] retention: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] center_width: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let width = if center_width.is_undefined() {
            1.
        } else {
            number(center_width)?
        };
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let coordinates = crate::query_mixture::pivot_values(coordinates, rows)?;
        let mut knots_array = [0.; 4];
        crate::query_mixture::pivot_values(knots, 4)?.copy_to(&mut knots_array);
        let mut ends = [[0.; 2]; 3];
        for (src, dst) in [pooled, conditional, retention].into_iter().zip(&mut ends) {
            crate::query_mixture::pivot_values(src, 2)?.copy_to(dst);
        }
        self.0
            .anchored_binding_mix_weights_with_width(
                rows,
                &route.to_vec(),
                [ends[0], ends[1]],
                &coordinates.to_vec(),
                knots_array,
                ends[2],
                width,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=retainedBindingMixWeights)]
    pub fn retained_binding_mix_weights(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] pooled: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] conditional: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] levels: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] retention: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let levels = crate::query_mixture::pivot_values(levels, rows)?;
        let mut ends = [[0.; 2]; 3];
        for (src, dst) in [pooled, conditional, retention].into_iter().zip(&mut ends) {
            crate::query_mixture::pivot_values(src, 2)?.copy_to(dst);
        }
        self.0
            .retained_binding_mix_weights(
                rows,
                &route.to_vec(),
                [ends[0], ends[1]],
                &levels.to_vec(),
                ends[2],
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=liftedBindingMixLogits)]
    pub fn lifted_binding_mix_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] exposure: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] fraction: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let fraction = number(fraction)?;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let exposure = crate::query_mixture::pivot_values(exposure, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .lifted_binding_mix_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
                &exposure.to_vec(),
                fraction,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=routedBindingMixLogits)]
    pub fn routed_binding_mix_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] first: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] second: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] route: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] endpoints: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")] first_coordinates: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "Float64Array")]
        second_coordinates: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let mut weight = [0.; 2];
        crate::query_mixture::pivot_values(endpoints, 2)?.copy_to(&mut weight);
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let route = crate::query_mixture::pivot_values(route, rows)?;
        let x = self.curve_coordinates(rows, first_coordinates)?;
        let y = self.curve_coordinates(rows, second_coordinates)?;
        let mut curves = [[0.; 3]; 2];
        crate::query_mixture::pivot_values(first, 3)?.copy_to(&mut curves[0]);
        crate::query_mixture::pivot_values(second, 3)?.copy_to(&mut curves[1]);
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .routed_binding_mix_logits(
                rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights.to_vec(),
                curves,
                [
                    x.map(|v| v.to_vec()).as_deref(),
                    y.map(|v| v.to_vec()).as_deref(),
                ],
                &route.to_vec(),
                weight,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=bindingPairLogits)]
    pub fn binding_pair_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] features: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] weights: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let k = self.0.binding_weight_count().map_err(js_error)?;
        let weights = crate::query_mixture::stable(weights, k, &wasm_bindgen::memory())?;
        let d = self.binding_inputs(rows, logits, pairs, features)?;
        self.0
            .binding_pair_logits(rows, &d.logits, &d.pairs, &d.features, &weights.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitPairResidual)]
    pub fn fit_pair_residual(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] teacher: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
    ) -> Result<f64, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let teacher = crate::query_mixture::stable(teacher, n, &wasm_bindgen::memory())?;
        let input = self.residual_inputs(rows, logits, pairs, signals, contrasts)?;
        self.0
            .fit_pair_residual(
                rows,
                &input.logits,
                &teacher.to_vec(),
                &input.pairs,
                &input.signals,
                &input.contrasts,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairResidualLogits)]
    pub fn pair_residual_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let gain = number(gain)?;
        let input = self.residual_inputs(rows, logits, pairs, signals, contrasts)?;
        self.0
            .pair_residual_logits(
                rows,
                &input.logits,
                &input.pairs,
                &input.signals,
                &input.contrasts,
                gain,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitPairTempering)]
    pub fn fit_pair_tempering(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
    ) -> Result<f64, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let input = self.evidence_inputs(rows, logits, pairs, None, contrasts)?;
        self.0
            .fit_pair_tempering(
                rows,
                &input.logits,
                &snapshot_ids(targets),
                &input.pairs,
                &input.contrasts,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=temperedPairLogits)]
    pub fn tempered_pair_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] strength: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let strength = number(strength)?;
        let input = self.evidence_inputs(rows, logits, pairs, None, contrasts)?;
        self.0
            .tempered_pair_logits(
                rows,
                &input.logits,
                &input.pairs,
                &input.contrasts,
                strength,
            )
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=fitPairCoupling)]
    pub fn fit_pair_coupling(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        targets: &Uint32Array,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] anchors: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] interaction: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let interaction = interaction
            .as_bool()
            .ok_or_else(|| js_error("expected boolean interaction"))?;
        let (targets, n) = pinned(targets)?;
        if n != rows {
            return Err(js_error("expected one target per prompt"));
        }
        let anchors = crate::query_mixture::stable(anchors, rows, &wasm_bindgen::memory())?;
        let input = self.residual_inputs(rows, logits, pairs, signals, contrasts)?;
        self.0
            .fit_pair_coupling(
                rows,
                &input.logits,
                &snapshot_ids(targets),
                &input.pairs,
                &input.signals,
                &anchors.to_vec(),
                &input.contrasts,
                interaction,
            )
            .map(|w| w.to_vec())
            .map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=coupledPairLogits)]
    pub fn coupled_pair_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] anchors: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] contrasts: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] weights: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] interaction: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let interaction = interaction
            .as_bool()
            .ok_or_else(|| js_error("expected boolean interaction"))?;
        let anchors = crate::query_mixture::stable(anchors, rows, &wasm_bindgen::memory())?;
        let mut fitted = [0.; 4];
        crate::query_mixture::pivot_values(weights, 4)?.copy_to(&mut fitted);
        let input = self.residual_inputs(rows, logits, pairs, signals, contrasts)?;
        self.0
            .coupled_pair_logits(
                rows,
                &input.logits,
                &input.pairs,
                &input.signals,
                &anchors.to_vec(),
                &input.contrasts,
                fitted,
                interaction,
            )
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=fitRoutedPairScales)]
    pub fn fit_routed_pair_scales(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] teacher_logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        // Pin every view before copying the pair IDs can grow module memory.
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let teacher = crate::query_mixture::stable(teacher_logits, n, &memory)?;
        let signals = crate::query_mixture::stable(signals, rows, &memory)?;
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .fit_routed_pair_scales(
                rows,
                &logits.to_vec(),
                &teacher.to_vec(),
                &pairs,
                &signals.to_vec(),
            )
            .map(|s| s.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=routedPairLogits)]
    pub fn routed_pair_logits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] signals: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float64Array")] scales: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let signals = crate::query_mixture::stable(signals, rows, &memory)?;
        let fitted = crate::query_mixture::pivot_values(scales, 4)?;
        let pairs = self.mass_pairs(pairs)?;
        let mut scales = [0.; 4];
        fitted.copy_to(&mut scales);
        self.0
            .routed_pair_logits(rows, &logits.to_vec(), &pairs, &signals.to_vec(), scales)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairScaleGradients)]
    pub fn pair_scale_gradients(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] logits: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] teacher_logits: &JsValue,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] between: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] within: &JsValue,
    ) -> Result<Vec<f64>, JsValue> {
        let rows = js_u32(batch, "batch")? as usize;
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let teacher_logits = crate::query_mixture::stable(teacher_logits, n, &memory)?;
        let pairs = self.mass_pairs(pairs)?;
        let scales = [number(between)?, number(within)?];
        self.0
            .pair_scale_gradients(
                rows,
                &logits.to_vec(),
                &teacher_logits.to_vec(),
                &pairs,
                scales,
            )
            .map(|values| values.to_vec())
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=distillLossGradients)]
    pub fn distill_loss_gradients(
        &self,
        prompts: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] steps: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] teacher_logits: &JsValue,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, steps)?;
        let (count, n) = self.0.distill_input_counts(shape).map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let teacher_logits = crate::query_mixture::stable(teacher_logits, n, &memory)?;
        let (ids, size) = pinned(prompts)?;
        if size != count {
            return Err(js_error("wrong distillation prompt length"));
        }
        self.0
            .distill_loss_gradients(&snapshot_ids(ids), shape, &teacher_logits.to_vec())
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairedMassLossGradients)]
    pub fn paired_mass_loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] reference: &JsValue,
        pairs: &Uint32Array,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let mix = number(pair_mix)?;
        let (ids, n) = pinned(windows)?;
        if n != self
            .0
            .paired_loss_input_count(shape, mix)
            .map_err(js_error)?
        {
            return Err(js_error("wrong paired blend window length"));
        }
        let count = self.0.pair_mass_logit_count(shape[0]).map_err(js_error)?;
        let reference =
            crate::query_mixture::stable_bounded(reference, count, &wasm_bindgen::memory())?;
        if reference.length() as usize != count {
            return Err(js_error("expected one reference row per window"));
        }
        let pairs = self.mass_pairs(pairs)?;
        self.0
            .paired_mass_loss_gradients(&snapshot_ids(ids), shape, mix, &reference.to_vec(), &pairs)
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairedLossGradients)]
    pub fn paired_loss_gradients(
        &self,
        windows: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] batch: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] window_length: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] pair_mix: &JsValue,
    ) -> Result<QueryGeometryBlendLoss, JsValue> {
        let shape = dimensions(batch, window_length)?;
        let mix = number(pair_mix)?;
        let (ids, n) = pinned(windows)?;
        if n != self
            .0
            .paired_loss_input_count(shape, mix)
            .map_err(js_error)?
        {
            return Err(js_error("wrong paired blend window length"));
        }
        self.0
            .paired_loss_gradients(&snapshot_ids(ids), shape, mix)
            .map(QueryGeometryBlendLoss)
            .map_err(js_error)
    }
    pub fn prefill(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<QueryGeometryBlendContext, JsValue> {
        self.context(prompt, max_cache_values, core_lm::QueryBlendMode::Soft)
    }
    #[wasm_bindgen(js_name=prefillPair)]
    pub fn prefill_pair(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<QueryGeometryBlendContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (ids, n) = pinned(prompt)?;
        self.0.prefill_pair_count(n, budget).map_err(js_error)?;
        self.0
            .prefill_pair(snapshot_ids(ids), budget)
            .map(QueryGeometryBlendContext)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=prefillTop1)]
    pub fn prefill_top1(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<QueryGeometryBlendContext, JsValue> {
        self.context(prompt, max_cache_values, core_lm::QueryBlendMode::Top1)
    }
    #[wasm_bindgen(js_name=prefillKeyMargin)]
    pub fn prefill_key_margin(
        &self,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] retain: &JsValue,
    ) -> Result<QueryGeometryBlendContext, JsValue> {
        let mode = core_lm::QueryBlendMode::key_margin(number(retain)?).map_err(js_error)?;
        self.context(prompt, max_cache_values, mode)
    }
}

struct ResidualInputs {
    pairs: Vec<usize>,
    logits: Vec<f32>,
    signals: Vec<f32>,
    contrasts: Vec<f32>,
}

impl QueryGeometryBlend {
    // Pin optional coordinates before copying any aliased typed arrays.
    fn curve_coordinates(
        &self,
        rows: usize,
        coordinates: &JsValue,
    ) -> Result<Option<js_sys::Float64Array>, JsValue> {
        if coordinates.is_undefined() {
            return Ok(None);
        }
        self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        crate::query_mixture::pivot_values(coordinates, rows).map(Some)
    }

    fn binding_inputs(
        &self,
        rows: usize,
        logits: &JsValue,
        pairs: &Uint32Array,
        features: &JsValue,
    ) -> Result<BindingInputs, JsValue> {
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (ids, count) = pinned(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, count)
            .map_err(js_error)?;
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let features = crate::query_mixture::stable(features, size, &memory)?;
        Ok(BindingInputs {
            logits: logits.to_vec(),
            pairs: snapshot_ids(ids),
            features: features.to_vec(),
        })
    }

    fn residual_inputs(
        &self,
        rows: usize,
        logits: &JsValue,
        pairs: &Uint32Array,
        signals: &JsValue,
        contrasts: &JsValue,
    ) -> Result<ResidualInputs, JsValue> {
        self.evidence_inputs(rows, logits, pairs, Some(signals), contrasts)
    }

    fn evidence_inputs(
        &self,
        rows: usize,
        logits: &JsValue,
        pairs: &Uint32Array,
        signals: Option<&JsValue>,
        contrasts: &JsValue,
    ) -> Result<ResidualInputs, JsValue> {
        let n = self.0.pair_mass_logit_count(rows).map_err(js_error)?;
        let (ids, count) = pinned(pairs)?;
        if count == 0 || !count.is_multiple_of(2) || count > n / rows {
            return Err(js_error("expected ordered token pairs"));
        }
        // The admitted row count bounds every view. Snapshot aliases before
        // the first Rust allocation, which can detach module-memory views.
        let memory = wasm_bindgen::memory();
        let logits = crate::query_mixture::stable(logits, n, &memory)?;
        let signals = signals
            .map(|view| crate::query_mixture::stable(view, rows, &memory))
            .transpose()?;
        let contrasts = crate::query_mixture::stable(contrasts, rows * (count / 2), &memory)?;
        let pairs = snapshot_ids(ids);
        self.0.pair_contrast_count(rows, &pairs).map_err(js_error)?;
        Ok(ResidualInputs {
            pairs,
            logits: logits.to_vec(),
            signals: signals.map(|s| s.to_vec()).unwrap_or_default(),
            contrasts: contrasts.to_vec(),
        })
    }

    fn mass_pairs(&self, pairs: &Uint32Array) -> Result<Vec<usize>, JsValue> {
        let (ids, n) = pinned(pairs)?;
        if n > self.0.pair_mass_logit_count(1).map_err(js_error)? {
            return Err(js_error("too many vocabulary pair IDs"));
        }
        Ok(snapshot_ids(ids))
    }

    fn teaching_ids(
        &self,
        windows: &Uint32Array,
        shape: [usize; 2],
        pair: f64,
        contrast: f64,
    ) -> Result<Vec<usize>, JsValue> {
        let (ids, n) = pinned(windows)?;
        if n != self
            .0
            .expert_contrast_input_count(shape, pair, contrast)
            .map_err(js_error)?
        {
            return Err(js_error("wrong expert teaching window length"));
        }
        Ok(snapshot_ids(ids))
    }

    fn read(
        &self,
        ids: &Uint32Array,
        batch: &JsValue,
        steps: &JsValue,
        last_only: &JsValue,
        mode: core_lm::QueryBlendMode,
    ) -> Result<QueryGeometryRead, JsValue> {
        let shape = dimensions(batch, steps)?;
        let last = last_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean lastOnly"))?;
        let (ids, n) = pinned(ids)?;
        if n != self.0.input_count(shape, last).map_err(js_error)? {
            return Err(js_error("wrong query blend input length"));
        }
        let tokens = snapshot_ids(ids);
        let result = self.0.forward_with_mode(&tokens, shape, last, mode);
        result.map(QueryGeometryRead).map_err(js_error)
    }
    fn context(
        &self,
        prompt: &Uint32Array,
        max_cache_values: &JsValue,
        mode: core_lm::QueryBlendMode,
    ) -> Result<QueryGeometryBlendContext, JsValue> {
        let budget = cache_value_limit(max_cache_values)?;
        let (ids, n) = pinned(prompt)?;
        self.0.prefill_count(n, budget).map_err(js_error)?;
        let tokens = snapshot_ids(ids);
        let result = self.0.prefill_with_mode(tokens, budget, mode);
        result.map(QueryGeometryBlendContext).map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryBlendLoss {
    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> f32 {
        self.0.loss
    }
    #[wasm_bindgen(getter,js_name=targetTokens)]
    pub fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[wasm_bindgen(getter)]
    pub fn gradients(&self) -> Vec<f32> {
        self.0.gradients().to_vec()
    }
    #[wasm_bindgen(getter,js_name=featureMeanSquares)]
    pub fn feature_mean_squares(&self) -> Vec<f64> {
        self.0.feature_mean_squares().to_vec()
    }
    #[wasm_bindgen(getter, js_name=featureGram)]
    pub fn feature_gram(&self) -> Vec<f64> {
        self.0.feature_gram().to_vec()
    }
    #[wasm_bindgen(getter, js_name=expertPairRisks)]
    pub fn expert_pair_risks(&self) -> Option<Vec<f64>> {
        self.0.expert_pair_risks().map(<[f64]>::to_vec)
    }
    #[wasm_bindgen(js_name=stepGramAtDistance)]
    pub fn step_gram_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] damping: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_gram_at_distance(number(distance)?, number(damping)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepRmsAtDistance)]
    pub fn step_rms_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] damping: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_rms_at_distance(number(distance)?, number(damping)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepSlopeRmsAtDistance)]
    pub fn step_slope_rms_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] damping: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_slope_rms_at_distance(number(distance)?, number(damping)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepAmplitudeInteractionAtDistance)]
    pub fn step_amplitude_interaction_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_amplitude_interaction_at_distance(number(distance)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepQuadraticResidualAtDistance)]
    pub fn step_quadratic_residual_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_quadratic_residual_at_distance(number(distance)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepKeyResidualAtDistance)]
    pub fn step_key_residual_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        self.0
            .step_key_residual_at_distance(number(distance)?)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=stepAtDistance)]
    pub fn step_at_distance(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] distance: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "boolean")] intercepts_only: &JsValue,
    ) -> Result<QueryGeometryBlend, JsValue> {
        let locked = intercepts_only
            .as_bool()
            .ok_or_else(|| js_error("expected boolean interceptsOnly"))?;
        self.0
            .step_at_distance(number(distance)?, locked)
            .map(QueryGeometryBlend)
            .map_err(js_error)
    }
}

#[wasm_bindgen]
impl QueryGeometryBlendContext {
    #[wasm_bindgen(js_name=bindingAttention)]
    pub fn binding_attention(
        &self,
        pairs: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] cue: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "Float32Array")] parameters: &JsValue,
    ) -> Result<QueryGeometryRead, JsValue> {
        let (ids, n) = pinned(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(js_error("too many vocabulary pair IDs"));
        }
        let size = self
            .0
            .binding_attention_parameter_count()
            .map_err(js_error)?;
        let params = crate::query_mixture::stable(parameters, size, &wasm_bindgen::memory())?;
        self.0
            .binding_attention(
                &snapshot_ids(ids),
                js_u32(cue, "cue")? as usize,
                &params.to_vec(),
            )
            .map(QueryGeometryRead)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairBindingFeatures)]
    pub fn pair_binding_features(
        &self,
        pairs: &Uint32Array,
        positions: &Uint32Array,
    ) -> Result<Vec<f32>, JsValue> {
        let (ids, n) = pinned(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(js_error("too many vocabulary pair IDs"));
        }
        let (pos, len) = pinned(positions)?;
        self.0
            .pair_binding_features(&snapshot_ids(ids), binding_positions(pos, len)?)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairValueContrasts)]
    pub fn pair_value_contrasts(&self, pairs: &Uint32Array) -> Result<Vec<f32>, JsValue> {
        let (ids, n) = pinned(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(js_error("too many vocabulary pair IDs"));
        }
        self.0
            .pair_value_contrasts(&snapshot_ids(ids))
            .map_err(js_error)
    }

    #[wasm_bindgen(getter,js_name=pairSignal)]
    pub fn pair_signal(&self) -> Option<f32> {
        self.0.pair_signal()
    }
    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(getter,js_name=lastWeights)]
    pub fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }
    #[wasm_bindgen(js_name=nextLogits)]
    pub fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, ids: &Uint32Array) -> Result<QueryGeometryBlendContext, JsValue> {
        let (ids, n) = pinned(ids)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        self.0
            .with_suffix(&snapshot_ids(ids))
            .map(Self)
            .map_err(js_error)
    }
}
