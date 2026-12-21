//! Orthogonal optimizer recipes; geometry designs keep their existing contracts.
use super::*;
use crate::resident::portable::recipe_scalar;
use serde::de::Error;
use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};

pub(super) const REQUEST_SCHEMA: &str = "spiraltorch.byte_corpus.request.v9";

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "kind")]
pub(super) enum Optimizer {
    #[serde(rename = "stateless_sgd.v1")]
    Sgd {},
    #[serde(rename = "adamw_zero_rate_freeze.v1")]
    AdamW {
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
        geometry_weight_decay: f32,
    },
}

// Internally tagged enums buffer numbers as f64 before visiting fields.
// Decode the original object instead so even a late "kind" keeps raw decimals.
pub(super) fn recipe_object<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> std::result::Result<T, D::Error> {
    let raw = <&serde_json::value::RawValue>::deserialize(d)?.get();
    if !raw.starts_with('{') {
        return Err(D::Error::custom("expected a training recipe object"));
    }
    serde_json::from_str(raw).map_err(D::Error::custom)
}

pub(super) fn present_scalar<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<f32>, D::Error> {
    recipe_scalar(d).map(Some)
}

pub(super) fn explicit_optimizer<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<Optimizer>, D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Fields {
        kind: String,
        #[serde(default, deserialize_with = "present_scalar")]
        beta1: Option<f32>,
        #[serde(default, deserialize_with = "present_scalar")]
        beta2: Option<f32>,
        #[serde(default, deserialize_with = "present_scalar")]
        epsilon: Option<f32>,
        #[serde(default, deserialize_with = "present_scalar")]
        weight_decay: Option<f32>,
        #[serde(default, deserialize_with = "present_scalar")]
        geometry_weight_decay: Option<f32>,
    }
    let f: Fields = recipe_object(d)?;
    Ok(Some(
        match (
            f.kind.as_str(),
            f.beta1,
            f.beta2,
            f.epsilon,
            f.weight_decay,
            f.geometry_weight_decay,
        ) {
            ("stateless_sgd.v1", None, None, None, None, None) => Optimizer::Sgd {},
            (
                "adamw_zero_rate_freeze.v1",
                Some(beta1),
                Some(beta2),
                Some(epsilon),
                Some(weight_decay),
                Some(geometry_weight_decay),
            ) => Optimizer::AdamW {
                beta1,
                beta2,
                epsilon,
                weight_decay,
                geometry_weight_decay,
            },
            _ => return Err(D::Error::custom("invalid optimizer kind or fields")),
        },
    ))
}

pub(super) fn explicit_design<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

impl Optimizer {
    pub(super) fn config(self) -> Result<Option<AdamWConfig>> {
        Ok(match self {
            Self::Sgd {} => None,
            Self::AdamW {
                beta1,
                beta2,
                epsilon,
                ..
            } => Some(AdamWConfig::new(beta1, beta2, epsilon)?),
        })
    }

    fn decay(self, name: &str) -> f32 {
        match self {
            Self::Sgd {} => 0.,
            Self::AdamW {
                weight_decay,
                geometry_weight_decay,
                ..
            } => {
                if name.starts_with("geometry.") {
                    geometry_weight_decay
                } else {
                    weight_decay
                }
            }
        }
    }

    #[cfg(feature = "wgpu")]
    pub(super) fn steps(self, case: &Case, rate: f32) -> Result<Vec<AdamWStep>> {
        case.parameters
            .iter()
            .map(|p| {
                Ok(AdamWStep::new(
                    if case.parameter_frozen(&p.name) {
                        0.
                    } else {
                        rate
                    },
                    self.decay(&p.name),
                )?)
            })
            .collect()
    }

    pub(super) fn validate_model(
        self,
        case: &Case,
        model: &ByteDecoderCheckpoint,
        cursor: u32,
    ) -> Result<()> {
        // Numeric equality alone permits a changed zero sign in the saved betas.
        let scalars = |c: AdamWConfig| [c.beta1(), c.beta2(), c.epsilon()];
        match (self.config()?, model.adamw_state()) {
            (None, None) => Ok(()),
            (Some(config), Some(state))
                if policy::same_bits(&scalars(config), &scalars(state.config))
                    && state.slots.len() == case.parameters.len() =>
            {
                for (slot, parameter) in state.slots.iter().zip(&case.parameters) {
                    let expected = if case.parameter_frozen(&parameter.name) {
                        0
                    } else {
                        cursor
                    };
                    if slot.steps != expected {
                        return Err(
                            "optimizer accepted clock differs from study/freeze policy".into()
                        );
                    }
                }
                Ok(())
            }
            _ => Err("checkpoint optimizer/configuration differs from request".into()),
        }
    }
}

impl Request {
    pub(super) fn design_schema(&self) -> &str {
        self.design_schema.as_deref().unwrap_or(&self.schema)
    }

    pub(super) fn optimizer(&self) -> Optimizer {
        self.optimizer.unwrap_or(Optimizer::Sgd {})
    }

    pub(super) fn initial_checkpoint(&self, case: &Case) -> Result<ByteDecoderCheckpoint> {
        let initial = plan(&self.config, case)?.initial_checkpoint();
        Ok(match self.optimizer().config()? {
            Some(config) => initial.with_zero_adamw(config)?,
            None => initial,
        })
    }
}

pub(super) fn validate_spec(r: &Request) -> Result<()> {
    if r.schema == REQUEST_SCHEMA || r.schema == clipping::REQUEST_SCHEMA {
        if r.optimizer.is_none()
            || !r.design_schema.as_deref().is_some_and(|s| {
                matches!(
                    s,
                    "spiraltorch.byte_corpus.request.v1"
                        | "spiraltorch.byte_corpus.request.v2"
                        | "spiraltorch.byte_corpus.request.v3"
                        | "spiraltorch.byte_corpus.request.v4"
                        | "spiraltorch.byte_corpus.request.v5"
                        | "spiraltorch.byte_corpus.request.v6"
                        | "spiraltorch.byte_corpus.request.v7"
                        | "spiraltorch.byte_corpus.request.v8"
                )
            })
        {
            return Err(
                "v9/v10 require an explicit optimizer and v1-v8 geometry design schema".into(),
            );
        }
    } else if r.optimizer.is_some() || r.design_schema.is_some() {
        return Err("optimizer/design metadata belongs to v9/v10 only".into());
    }
    if r.optimizer().config()?.is_some() {
        for name in ["backbone", "geometry.parameter"] {
            AdamWStep::new(r.rate, r.optimizer().decay(name))?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
