//! Fit a direction using a smooth risk gradient, then test the actual hard routing loss.
use super::*;
use crate::causal_lm::span_command::{axis, declaration::Conditioning, value};
use crate::causal_lm::span_command::{
    SpanCommandMarginReport, SpanValueReliability, SpanValueReliabilityFitReport,
};
use std::collections::BTreeMap;
#[path = "span_command_margin_fit.rs"]
mod search;

#[derive(Debug, Serialize)]
pub struct CausalLmSpanCommandAxisReport {
    pub schema: &'static str,
    pub parent_gate_id: String,
    pub deployed_gate_id: String,
    pub head_id: String,
    pub policy: CausalLmSpanQueryPolicy,
    pub max_norm: f64,
    pub step_ticks: u16,
    pub deployed_norm: f64,
    pub max_fit_score_shift: f64,
    /// Zero for a value axis: its support consists of value tokens, not commands.
    pub support_commands: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support_value_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<SpanCommandMarginReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reliability: Option<SpanValueReliabilityFitReport>,
    pub partitions: usize,
    pub answers: usize,
    pub decisions: usize,
    pub helped: usize,
    pub hurt: usize,
    pub opened: usize,
    pub closed: usize,
    pub before_mean_nll: f64,
    pub deployed_mean_nll: f64,
    pub status: &'static str,
}

pub struct CausalLmSpanCommandAxisUpdate {
    pub report: CausalLmSpanCommandAxisReport,
    pub gate: Option<NativeCausalLmSpanCommandGate>,
}

#[cfg(test)]
fn first_change(score: f64, slope: f64, limit: u16) -> Option<u16> {
    search::first_change_at(score, slope, 0., limit)
}

impl NativeCausalLmSpanCommandRiskFit {
    /// Compare a zero-intercept embedding-direction update on the *same* captured
    /// losses as the scalar threshold fit. No decoder replay, prompt or gold at deployment.
    /// max_norm bounds the residual's L2 norm in normalized command-score units (0..=16).
    pub fn propose_direction_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        self.propose_axis_step(model, max_norm, Conditioning::Command, search::Window::None)
    }

    /// Fit the same protected direction and hard risk, with opposite residuals for
    /// the first and second uniquely declared source. No inference-time label is needed.
    pub fn propose_declaration_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        self.propose_axis_step(
            model,
            max_norm,
            Conditioning::ByDeclaration,
            search::Window::None,
        )
    }

    /// Learn a frozen-embedding direction for the addressed value relative to its competitor.
    /// Requires explicit feature capture before the first answer.
    pub fn propose_value_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        if !self.capture_values {
            return Err("value contrast capture was not enabled".into());
        }
        self.propose_axis_step(model, max_norm, Conditioning::ByValue, search::Window::None)
    }

    /// Keep nominal and worst-case paired answer loss no worse than the parent.
    /// At equal nominal loss prefer smaller worst-case loss, then the shortest step.
    /// Radius is 0..=1023 ticks of 1/1024 in normalized command score; not a logit margin.
    pub fn propose_value_margin_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
        margin_ticks: usize,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        if !self.capture_values || margin_ticks > 1023 {
            return Err("expected enabled value contrast and 0..=1023 score margin ticks".into());
        }
        self.propose_axis_step(
            model,
            max_norm,
            Conditioning::ByValue,
            search::Window::Additive(margin_ticks as u16),
        )
    }

    /// Guard two observable components independently: command score and effective value slope.
    /// This changes selection of the deployed gain, not the learned direction or inference recipe.
    pub fn propose_value_reliability_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
        bounds: SpanValueReliability,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        if !self.capture_values {
            return Err("value contrast capture was not enabled".into());
        }
        self.propose_axis_step(
            model,
            max_norm,
            Conditioning::ByValue,
            search::Window::Relative(bounds),
        )
    }

    fn propose_axis_step(
        &self,
        model: &NativeCausalLm,
        max_norm: f64,
        condition: Conditioning,
        window: search::Window,
    ) -> CausalLmResult<CausalLmSpanCommandAxisUpdate> {
        if self.cases.is_empty()
            || !(0. ..=16.).contains(&max_norm)
            || model.base_model_identity() != self.gate.base_id()
        {
            return Err("expected a nonempty command batch, its frozen model, and a finite direction norm in [0,16]".into());
        }
        let limit = (max_norm * TICK_SCALE).floor() as u16;
        // Negative gradient of sigma(s)*L_role+(1-sigma(s))*L_base, per answer.
        // A common 1/N factor cancels when the feasible direction is normalized.
        let features = self
            .cases
            .iter()
            .map(|c| -> CausalLmResult<Vec<(usize, f64)>> {
                let Some(s) = c.score else {
                    return Ok(Vec::new());
                };
                Ok(match condition {
                    Conditioning::ByValue => c
                        .values
                        .as_ref()
                        .ok_or("missing captured value contrast")?
                        .weighted(self.gate.value_leverage(s))
                        .collect(),
                    Conditioning::Command | Conditioning::ByDeclaration => {
                        let factor = if condition == Conditioning::ByDeclaration {
                            c.slot.ok_or("scored command lost its declaration")?.sign()
                        } else {
                            1.
                        };
                        vec![(c.command_id.ok_or("missing scored command")?, factor)]
                    }
                })
            })
            .collect::<CausalLmResult<Vec<_>>>()?;
        let mut groups = BTreeMap::<usize, Sum>::new();
        for (c, terms) in self.cases.iter().zip(&features) {
            if let (Some(s), Some(l)) = (c.score, c.role_nll) {
                let e = libm::exp(-s.abs());
                let benefit = (c.closed_nll - l) * (e / ((1. + e) * (1. + e)));
                for &(id, weight) in terms {
                    groups.entry(id).or_default().add(weight * benefit);
                }
            }
        }
        let credit = groups.into_iter().map(|(id, s)| (id, s.value())).collect();
        let v = if limit == 0 {
            None
        } else {
            axis::fit(&self.gate, model, &credit)?
        };
        let support = v.as_ref().map_or(0, |a| a.support_count());
        let mut slopes = vec![0.; self.cases.len()];
        if let Some(v) = &v {
            let mut projections = BTreeMap::new();
            for &id in credit.keys() {
                projections.insert(id, v.slope(model, id)?);
            }
            for (out, terms) in slopes.iter_mut().zip(&features) {
                *out = value::slope(terms.iter().copied(), |id| Ok(projections[&id]))?;
            }
        }
        let choice = search::choose(&self.cases, &slopes, limit, window);
        let winner = choice.ticks;
        let opens =
            |c: &Case, slope: f64, t| c.score.is_some_and(|s| axis::adjusted(s, slope, t) > 0.);
        let (mut opened, mut closed, mut helped, mut hurt) = (0, 0, 0, 0);
        for (c, &slope) in self.cases.iter().zip(&slopes) {
            let active = opens(c, slope, winner);
            opened += usize::from(active && !c.opens(0));
            closed += usize::from(!active && c.opens(0));
            let after = if active {
                c.role_nll.expect("scored command has a role loss")
            } else {
                c.closed_nll
            };
            helped += usize::from(after < c.nll(0));
            hurt += usize::from(after > c.nll(0));
        }
        let gate = if winner > 0 {
            Some(self.gate.with_axis(
                self.head.artifact_id(),
                self.policy,
                winner,
                v.ok_or("missing fitted axis")?,
                condition,
            )?)
        } else {
            None
        };
        let deployed_norm = f64::from(winner) / TICK_SCALE;
        let report = CausalLmSpanCommandAxisReport {
            schema: match condition {
                Conditioning::Command => "spiraltorch.command_axis_fit.v1",
                Conditioning::ByDeclaration => "spiraltorch.command_declaration_axis_fit.v1",
                Conditioning::ByValue if matches!(window, search::Window::Relative(_)) => {
                    "spiraltorch.source_component_reliability_fit.v1"
                }
                Conditioning::ByValue if matches!(window, search::Window::Additive(_)) => {
                    "spiraltorch.source_value_margin_fit.v1"
                }
                Conditioning::ByValue => "spiraltorch.source_value_axis_fit.v1",
            },
            parent_gate_id: self.gate.gate_id().into(),
            deployed_gate_id: gate.as_ref().unwrap_or(&self.gate).gate_id().into(),
            head_id: self.head.artifact_id().into(),
            policy: self.policy,
            max_norm,
            step_ticks: winner,
            deployed_norm,
            max_fit_score_shift: deployed_norm * slopes.iter().map(|s| s.abs()).fold(0., f64::max),
            support_commands: if condition == Conditioning::ByValue {
                0
            } else {
                support
            },
            support_value_tokens: (condition == Conditioning::ByValue).then_some(support),
            margin: choice.margin,
            reliability: choice.reliability,
            partitions: choice.partitions,
            answers: self.cases.len(),
            decisions: self.decisions,
            helped,
            hurt,
            opened,
            closed,
            before_mean_nll: choice.before,
            deployed_mean_nll: choice.best,
            status: if winner > 0 {
                "accepted"
            } else if limit == 0 {
                "zero_budget"
            } else if support == 0 {
                "no_direction"
            } else {
                "no_measured_gain"
            },
        };
        Ok(CausalLmSpanCommandAxisUpdate { report, gate })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn observed_partition_matches_strict_serving_score_on_both_sides_of_zero() {
        for (s, v) in [
            (0.5, -0.25),
            (-0.5, 0.25),
            (0., -1.),
            (0., 1.),
            (-0.5, 0.),
            (-0.3, 0.41),
            (0.3, -0.41),
        ] {
            for n in [0, 1, 2048, 2049, axis::MAX_TICKS] {
                assert_eq!(
                    first_change(s, v, n),
                    (1..=n).find(|&t| (axis::adjusted(s, v, t) > 0.) != (s > 0.))
                );
            }
        }
    }
}
