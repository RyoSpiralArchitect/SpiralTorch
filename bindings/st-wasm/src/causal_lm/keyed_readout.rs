use super::*;
use st_nn::causal_lm::{
    CausalLmCueResponse, CausalLmPairedRoleDirection, CausalLmPairedRoleStepOptions,
    CausalLmRoleSite, CausalLmTokenCueRoute, NativeCausalLmKeyedReadout as CoreReadout,
};
use std::rc::Rc;

#[path = "paired_bank.rs"]
mod paired_bank;
pub use paired_bank::NativeCausalLmPairedRoleBank;

#[wasm_bindgen]
pub struct NativeCausalLmKeyedReadout(Rc<CoreReadout>);

pub(super) fn gain_value(v: &JsValue) -> Result<f32, JsValue> {
    v.as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite())
        .ok_or_else(|| js_error("gain must be a finite f32 number"))
}

fn cue_response(radius: &JsValue) -> Result<CausalLmCueResponse, JsValue> {
    if radius.is_undefined() || radius.is_null() {
        return Ok(CausalLmCueResponse::Coordinate);
    }
    radius
        .as_f64()
        .map(|radius| CausalLmCueResponse::Polarity { radius })
        .ok_or_else(|| js_error("polarity radius must be a number"))
}

fn role_vectors(
    b: &Float32Array,
    d: &Float32Array,
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>), JsValue> {
    // Both may view the module's linear memory; snapshot both before allocating inside it.
    let (b, d) = (cue_snapshot(b, width)?, cue_snapshot(d, width)?);
    Ok((b.to_vec(), d.to_vec()))
}

fn optional_number(v: &JsValue) -> Result<Option<f64>, JsValue> {
    if v.is_null() || v.is_undefined() {
        return Ok(None);
    }
    v.as_f64()
        .map(Some)
        .ok_or_else(|| js_error("anchor parameter must be a number"))
}

pub(super) fn role_site(site: &JsString) -> Result<CausalLmRoleSite, JsValue> {
    CausalLmRoleSite::from_name(&bounded_json_string_from_js(site, 16, "role site")?)
        .map_err(js_error)
}

fn step_distance(value: &JsValue) -> Result<f64, JsValue> {
    value
        .as_f64()
        .ok_or_else(|| js_error("maximum distance must be a number"))
}

fn paired_options(
    gain: &JsValue,
    site: &JsString,
    max_distance: &JsValue,
    direction: &JsString,
) -> Result<CausalLmPairedRoleStepOptions, JsValue> {
    let direction = bounded_json_string_from_js(
        direction,
        CausalLmPairedRoleDirection::MAX_NAME_BYTES as u64,
        "paired role direction",
    )?;
    Ok(CausalLmPairedRoleStepOptions {
        gain: gain_value(gain)?,
        site: role_site(site)?,
        max_distance: step_distance(max_distance)?,
        direction: CausalLmPairedRoleDirection::from_name(&direction).map_err(js_error)?,
    })
}

#[wasm_bindgen]
impl NativeCausalLm {
    #[wasm_bindgen(js_name=fitTokenCueAxisJson)]
    #[allow(clippy::too_many_arguments)]
    pub fn fit_token_cue_axis_json(
        &self,
        path: &JsString,
        flat: &Uint32Array,
        lengths: &Uint32Array,
        targets: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] position: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<String, JsValue> {
        let n = id_count(lengths, Decoder::MAX_CUE_AXIS_ROWS)?;
        let count = id_count(flat, Decoder::MAX_CUE_AXIS_IDS)?;
        if n < 2 || id_count(targets, Decoder::MAX_CUE_AXIS_ROWS)? != n {
            return Err(js_error(
                "cue axis needs one target per training prefix and at least two rows",
            ));
        }
        let options = st_nn::causal_lm::CausalLmCueAxisOptions {
            position: js_u32(position, "cue position")? as usize,
            gain: gain_value(gain)?,
            max_cache_values: cache_value_limit(max_cache_values)?,
        };
        // Snapshot all three JS arrays before growing linear memory for any of them.
        let (flat, lengths, targets) = (
            id_snapshot(flat, count)?,
            id_snapshot(lengths, n)?,
            id_snapshot(targets, n)?,
        );
        let path = geometry_site(path)?;
        let words = |v: Uint32Array| {
            v.to_vec()
                .into_iter()
                .map(|x| x as usize)
                .collect::<Vec<_>>()
        };
        let lengths = words(lengths);
        if self
            .model
            .cue_axis_input_count(&path, &lengths, options)
            .map_err(js_error)?
            != count
        {
            return Err(js_error("cue axis flat input differs from prefix lengths"));
        }
        let fit = self
            .model
            .fit_token_cue_axis(&path, &words(flat), &lengths, &words(targets), options)
            .map_err(js_error)?;
        serde_json::to_string(&fit).map_err(js_error)
    }

    #[wasm_bindgen(js_name=prepareKeyedReadout)]
    pub fn prepare_keyed_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
    ) -> Result<NativeCausalLmKeyedReadout, JsValue> {
        self.prepare_cue_readout(path, prompt, max_cache_values, None)
    }

    #[wasm_bindgen(js_name=prepareTokenRoutedReadout)]
    pub fn prepare_token_routed_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] max_cache_values: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] position: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] positive_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] negative_id: &JsValue,
    ) -> Result<NativeCausalLmKeyedReadout, JsValue> {
        let route = CausalLmTokenCueRoute {
            position: js_u32(position, "cue position")? as usize,
            positive_id: js_u32(positive_id, "positive anchor ID")? as usize,
            negative_id: js_u32(negative_id, "negative anchor ID")? as usize,
        };
        self.prepare_cue_readout(path, prompt, max_cache_values, Some(route))
    }
}

impl NativeCausalLm {
    fn prepare_cue_readout(
        &self,
        path: &JsString,
        prompt: &Uint32Array,
        max_cache_values: &JsValue,
        route: Option<CausalLmTokenCueRoute>,
    ) -> Result<NativeCausalLmKeyedReadout, JsValue> {
        let cap = cache_value_limit(max_cache_values)?;
        let n = id_count(prompt, WINDOW_IDS)?;
        // Site conversion can grow WASM memory. First own the bounded JS values.
        if n > cap {
            return Err(js_error("prompt exceeds keyed readout budget"));
        }
        let snapshot = id_snapshot(prompt, n)?;
        let path = geometry_site(path)?;
        match route {
            Some(r) => self
                .model
                .token_routed_readout_input_count(&path, n, cap, r),
            None => self.model.keyed_readout_input_count(&path, n, cap),
        }
        .map_err(js_error)?;
        let ids = snapshot
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        match route {
            Some(r) => self.model.prepare_token_routed_readout(&path, &ids, cap, r),
            None => self.model.prepare_keyed_readout(&path, &ids, cap),
        }
        .map(|r| NativeCausalLmKeyedReadout(Rc::new(r)))
        .map_err(js_error)
    }
}

#[wasm_bindgen]
impl NativeCausalLmKeyedReadout {
    #[wasm_bindgen(js_name=cueRouteJson)]
    pub fn cue_route_json(&self) -> Result<Option<String>, JsValue> {
        self.0
            .cue_route()
            .map(|r| serde_json::to_string(&r).map_err(js_error))
            .transpose()
    }
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.0.width()
    }
    #[wasm_bindgen(getter,js_name=tokenCount)]
    pub fn token_count(&self) -> usize {
        self.0.token_count()
    }
    #[wasm_bindgen(getter,js_name=cacheValues)]
    pub fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[wasm_bindgen(js_name=withSuffix)]
    pub fn with_suffix(&self, suffix: &Uint32Array) -> Result<Self, JsValue> {
        let n = id_count(suffix, WINDOW_IDS)?;
        let owned = id_snapshot(suffix, n)?;
        self.0.suffix_input_count(n).map_err(js_error)?;
        let ids = owned
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        self.0
            .with_suffix(&ids)
            .map(|r| Self(Rc::new(r)))
            .map_err(js_error)
    }
    pub fn logits(
        &self,
        cue: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] polarity_radius: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let g = gain_value(gain)?;
        let response = cue_response(polarity_radius)?;
        self.0.cue_multiplier(response).map_err(js_error)?;
        let q = cue_snapshot(cue, self.0.width())?.to_vec();
        self.0
            .logits_with_response(&q, g, response)
            .map_err(js_error)
    }
    #[wasm_bindgen(js_name=tokenNllGradientJson)]
    pub fn token_nll_gradient_json(
        &self,
        cue: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] polarity_radius: &JsValue,
    ) -> Result<String, JsValue> {
        let g = gain_value(gain)?;
        let id = js_u32(target_id, "target ID")? as usize;
        let response = cue_response(polarity_radius)?;
        self.0.cue_multiplier(response).map_err(js_error)?;
        let q = cue_snapshot(cue, self.0.width())?.to_vec();
        let report = self
            .0
            .token_nll_gradient_with_response(&q, id, g, response)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=roleCueLogits)]
    pub fn role_cue_logits(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
    ) -> Result<Vec<f32>, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        self.0
            .role_cue_logits(&b, &d, gain_value(gain)?)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=roleCueLogitsAt)]
    pub fn role_cue_logits_at(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
    ) -> Result<Vec<f32>, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let site = role_site(site)?;
        self.0
            .role_cue_logits_at(&b, &d, gain_value(gain)?, site)
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name=roleCueMarginGradientAtJson)]
    pub fn role_cue_margin_gradient_at_json(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] preferred_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
    ) -> Result<String, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let site = role_site(site)?;
        let ids = [
            js_u32(preferred_id, "preferred ID")? as usize,
            js_u32(alternative_id, "alternative ID")? as usize,
        ];
        let r = self
            .0
            .role_cue_margin_gradient_at(&b, &d, ids, gain_value(gain)?, site)
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }

    #[wasm_bindgen(js_name=normalizedRoleContrastJson)]
    pub fn normalized_role_contrast_json(
        &self,
        displacement: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] preferred_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative_id: &JsValue,
    ) -> Result<String, JsValue> {
        let ids = [
            js_u32(preferred_id, "preferred ID")? as usize,
            js_u32(alternative_id, "alternative ID")? as usize,
        ];
        let d = cue_snapshot(displacement, self.width())?.to_vec();
        let r = self.0.normalized_role_contrast(&d, ids).map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }

    #[wasm_bindgen(js_name=roleCueNllGradientJson)]
    pub fn role_cue_nll_gradient_json(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] target_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
    ) -> Result<String, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let r = self
            .0
            .role_cue_nll_gradient(
                &b,
                &d,
                js_u32(target_id, "target ID")? as usize,
                gain_value(gain)?,
            )
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }

    #[wasm_bindgen(js_name=proposePairedRoleStepJson)]
    #[allow(clippy::too_many_arguments)]
    pub fn propose_paired_role_step_json(
        &self,
        other: &NativeCausalLmKeyedReadout,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] first_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] second_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        direction: &JsString,
    ) -> Result<String, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let options = paired_options(gain, site, max_distance, direction)?;
        let ids = [
            js_u32(first_id, "first ID")? as usize,
            js_u32(second_id, "second ID")? as usize,
        ];
        let report = self
            .0
            .propose_paired_role_step(&other.0, &b, &d, ids, options)
            .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    #[wasm_bindgen(js_name=pairedRoleCueGradientJson)]
    #[allow(clippy::too_many_arguments)]
    pub fn paired_role_cue_gradient_json(
        &self,
        other: &NativeCausalLmKeyedReadout,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] first_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] second_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        objective: &JsString,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] reference_center: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] stiffness: &JsValue,
        #[wasm_bindgen(
            unchecked_optional_param_type = "\"history\" | \"residual\" | \"normalized\""
        )]
        site: &JsValue,
    ) -> Result<String, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let site = if site.is_undefined() {
            CausalLmRoleSite::History
        } else {
            let name = site
                .dyn_ref::<JsString>()
                .ok_or_else(|| js_error("role site must be a string"))?;
            role_site(name)?
        };
        let name = bounded_json_string_from_js(objective, 32, "paired objective")?;
        let obj = st_nn::causal_lm::CausalLmPairedGapObjective::from_fields(
            &name,
            optional_number(reference_center)?,
            optional_number(stiffness)?,
        )
        .map_err(js_error)?;
        let ids = [
            js_u32(first_id, "first ID")? as usize,
            js_u32(second_id, "second ID")? as usize,
        ];
        let r = self
            .0
            .paired_role_cue_gradient_at(&other.0, &b, &d, ids, gain_value(gain)?, obj, site)
            .map_err(js_error)?;
        serde_json::to_string(&r).map_err(js_error)
    }

    #[wasm_bindgen(js_name=proposeRoleCueMarginJson)]
    #[allow(clippy::too_many_arguments)]
    pub fn propose_role_cue_margin_json(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] preferred_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] alternative_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] target_margin: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<String, JsValue> {
        let (b, d) = role_vectors(shared, role, self.width())?;
        let ids = [
            js_u32(preferred_id, "preferred ID")? as usize,
            js_u32(alternative_id, "alternative ID")? as usize,
        ];
        let target = target_margin
            .as_f64()
            .ok_or_else(|| js_error("target margin must be a number"))?;
        let radius = max_distance
            .as_f64()
            .ok_or_else(|| js_error("maximum distance must be a number"))?;
        let proposal = self
            .0
            .propose_role_cue_margin(&b, &d, ids, gain_value(gain)?, target, radius)
            .map_err(js_error)?;
        serde_json::to_string(&proposal).map_err(js_error)
    }
}
