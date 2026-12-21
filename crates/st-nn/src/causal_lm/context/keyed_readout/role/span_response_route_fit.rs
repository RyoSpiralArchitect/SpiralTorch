//! Collect paired losses without attaching the response to malformed/unscored examples.
use super::*;
use crate::causal_lm::span_response_route::{
    CausalLmSpanResponseRouteAnswer, CausalLmSpanResponseRouteReport,
    CausalLmSpanResponseRouteUpdate, NativeCausalLmSpanResponseRoute,
    NativeCausalLmSpanResponseRouteFit,
};

use crate::causal_lm::{
    span_command::SpanValueReliability, span_response_route::CausalLmSpanValueResponseReport,
    CausalLmSpanCommandAxisUpdate, NativeCausalLm,
};

impl NativeCausalLmSpanResponseRouteFit {
    /// Opt in before collection. Retain signed value-token counts, never targets, for the axis.
    pub fn enable_value_contrast(&mut self) -> CausalLmResult<()> {
        self.risk.enable_value_contrast()
    }
    pub fn propose_value_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmSpanValueResponseReport>> {
        self.value_update(self.risk.propose_value_step(model, max_norm)?)
    }
    /// Robust selection changes the fitted gain, not the nominal deployment decision rule.
    pub fn propose_value_reliability_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
        bounds: SpanValueReliability,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmSpanValueResponseReport>> {
        self.value_update(
            self.risk
                .propose_value_reliability_step(model, max_norm, bounds)?,
        )
    }
    fn value_update(
        &self,
        u: CausalLmSpanCommandAxisUpdate,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmSpanValueResponseReport>> {
        let route = NativeCausalLmSpanResponseRoute::bind_value(
            &self.risk.head,
            &self.risk.gate,
            &self.response,
            self.risk.policy,
            u.gate,
        )?;
        if route.components().1.gate_id() != u.report.deployed_gate_id {
            return Err("inconsistent paired value gate".into());
        }
        Ok(CausalLmSpanResponseRouteUpdate {
            report: CausalLmSpanValueResponseReport {
                schema: "spiraltorch.paired_source_value_risk.v1",
                parent_response_id: self.response.artifact_id().into(),
                route_id: route.artifact_id().into(),
                axis: u.report,
            },
            route,
        })
    }
    pub fn input_counts(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        self.risk.input_counts(prefix, n, k)
    }
    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanResponseRouteAnswer> {
        let (branches, response_nll) =
            self.risk
                .collect_answer(prefix, suffix, targets, Some(&self.response))?;
        Ok(CausalLmSpanResponseRouteAnswer {
            branches,
            response_nll,
        })
    }
    /// Always return a complete pair. No gain means the zero-tick pair, not accidental base-only serving.
    pub fn propose_step(&self) -> CausalLmResult<CausalLmSpanResponseRouteUpdate> {
        let u = self.risk.propose_step()?;
        let route = NativeCausalLmSpanResponseRoute::bind(
            &self.risk.head,
            &self.risk.gate,
            &self.response,
            self.risk.policy,
            u.report.deployed_ticks,
        )?;
        if route.components().1.gate_id() != u.report.deployed_gate_id {
            return Err("inconsistent paired threshold".into());
        }
        let report = CausalLmSpanResponseRouteReport {
            schema: "spiraltorch.paired_response_risk.v1",
            parent_response_id: self.response.artifact_id().into(),
            route_id: route.artifact_id().into(),
            threshold: u.report,
        };
        Ok(CausalLmSpanResponseRouteUpdate { report, route })
    }
}
