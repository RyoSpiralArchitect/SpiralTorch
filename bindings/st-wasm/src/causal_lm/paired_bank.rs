//! Retain immutable prefix handles; st-nn owns admission, search and vetoes.
use super::*;
use st_nn::causal_lm::{
    admit_paired_role_bank, propose_paired_role_bank_step_with_route_policy,
    propose_paired_role_common_step_with_route_policy, CausalLmBoundRoleRoutePolicy,
    CausalLmRoleBankPair,
};

struct Pair {
    first: Rc<CoreReadout>,
    second: Rc<CoreReadout>,
    tokens: [usize; 2],
}

impl Pair {
    fn view(&self) -> CausalLmRoleBankPair<'_> {
        CausalLmRoleBankPair {
            first: &self.first,
            second: &self.second,
            tokens: self.tokens,
        }
    }
}

#[wasm_bindgen]
#[derive(Default)]
pub struct NativeCausalLmPairedRoleBank {
    entries: Vec<Pair>,
    policy: CausalLmBoundRoleRoutePolicy,
}

impl NativeCausalLmPairedRoleBank {
    fn pairs(&self) -> Vec<CausalLmRoleBankPair<'_>> {
        self.entries.iter().map(Pair::view).collect()
    }

    fn vectors(
        &self,
        primary: usize,
        shared: &Float32Array,
        role: &Float32Array,
    ) -> Result<(Vec<f32>, Vec<f32>), JsValue> {
        admit_paired_role_bank(self.entries.len(), primary).map_err(js_error)?;
        // Snapshot both views before allocating a pair list or converting JS strings.
        role_vectors(shared, role, self.entries[primary].first.width())
    }
}

#[wasm_bindgen]
impl NativeCausalLmPairedRoleBank {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Choose selector scope once, before admitting any readouts.
    #[wasm_bindgen(js_name = withRoutePolicy)]
    pub fn with_route_policy(policy: &JsString) -> Result<NativeCausalLmPairedRoleBank, JsValue> {
        let name = bounded_json_string_from_js(policy, 32, "paired role route policy")?;
        Ok(Self {
            entries: Vec::new(),
            policy: CausalLmBoundRoleRoutePolicy::from_name(&name).map_err(js_error)?,
        })
    }

    #[wasm_bindgen(getter, js_name = routePolicy)]
    pub fn route_policy(&self) -> String {
        self.policy.as_str().to_owned()
    }

    #[wasm_bindgen(getter, js_name = pairCount)]
    pub fn pair_count(&self) -> usize {
        self.entries.len()
    }

    /// A failed append leaves the prior bank usable. The caller keeps both handles.
    pub fn add(
        &mut self,
        first: &NativeCausalLmKeyedReadout,
        second: &NativeCausalLmKeyedReadout,
        #[wasm_bindgen(unchecked_param_type = "number")] first_id: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] second_id: &JsValue,
    ) -> Result<(), JsValue> {
        admit_paired_role_bank(self.entries.len() + 1, 0).map_err(js_error)?;
        let tokens = [
            js_u32(first_id, "first ID")? as usize,
            js_u32(second_id, "second ID")? as usize,
        ];
        let next = CausalLmRoleBankPair {
            first: &first.0,
            second: &second.0,
            tokens,
        };
        // Admission is transitive through the first pair under either fixed policy.
        match self.entries.first() {
            Some(anchor) => CausalLmRoleBankPair::validate_bank_with_route_policy(
                &[anchor.view(), next],
                0,
                self.policy,
            ),
            None => CausalLmRoleBankPair::validate_bank_with_route_policy(&[next], 0, self.policy),
        }
        .map_err(js_error)?;
        self.entries.push(Pair {
            first: Rc::clone(&first.0),
            second: Rc::clone(&second.0),
            tokens,
        });
        Ok(())
    }

    /// Propose from one pair and protect the realized margins of every pair.
    #[wasm_bindgen(js_name = proposeStepJson)]
    #[allow(clippy::too_many_arguments)]
    pub fn propose_step_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number")] primary_index: &JsValue,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
        direction: &JsString,
    ) -> Result<String, JsValue> {
        let primary = js_u32(primary_index, "primary pair index")? as usize;
        let (b, d) = self.vectors(primary, shared, role)?;
        let options = paired_options(gain, site, max_distance, direction)?;
        let report = propose_paired_role_bank_step_with_route_policy(
            &self.pairs(),
            primary,
            &b,
            &d,
            options,
            self.policy,
        )
        .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }

    /// Search for one direction using all active lanes, without a primary pair.
    #[wasm_bindgen(js_name = proposeCommonStepJson)]
    pub fn propose_common_step_json(
        &self,
        shared: &Float32Array,
        role: &Float32Array,
        #[wasm_bindgen(unchecked_param_type = "number")] gain: &JsValue,
        site: &JsString,
        #[wasm_bindgen(unchecked_param_type = "number")] max_distance: &JsValue,
    ) -> Result<String, JsValue> {
        let (b, d) = self.vectors(0, shared, role)?;
        let report = propose_paired_role_common_step_with_route_policy(
            &self.pairs(),
            &b,
            &d,
            gain_value(gain)?,
            role_site(site)?,
            step_distance(max_distance)?,
            self.policy,
        )
        .map_err(js_error)?;
        serde_json::to_string(&report).map_err(js_error)
    }
}
