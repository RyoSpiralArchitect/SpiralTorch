use super::*;
use crate::geometry_artifact::{
    retention_chart, DampedPrefixTransportConfig, GeometryAdapterPlacement, GeometryAdapterPolicy,
    GeometryAdapterRecipe, GeometryAdapterRecord, GeometryAdapterTensor, GeometryAdapterTensorRole,
    GEOMETRY_ADAPTER_ARTIFACT_SCHEMA, MAX_ABS_RETENTION_LOGIT,
};

impl NativeCausalLm {
    pub const MAX_DAMPED_OPTIONS_BYTES: usize = 4096;

    /// Initialize a learnable, exponentially damped rotation of prefix features.
    /// Existing trainable artifacts are extended, not replaced; frozen artifacts
    /// and conflicting placements are refused. Base weights remain unchanged.
    pub fn with_damped_prefix_transport(
        &self,
        path: &str,
        config: DampedPrefixTransportConfig,
    ) -> CausalLmResult<Self> {
        self.attach_damped_transport(path, config, false)
    }

    /// Use the current row as a key-matching query without adding learned parameters.
    pub fn with_keyed_damped_prefix_transport(
        &self,
        path: &str,
        config: DampedPrefixTransportConfig,
    ) -> CausalLmResult<Self> {
        self.attach_damped_transport(path, config, true)
    }

    fn attach_damped_transport(
        &self,
        path: &str,
        config: DampedPrefixTransportConfig,
        keyed: bool,
    ) -> CausalLmResult<Self> {
        if !self.supports_geometry_site(path) {
            return Err("unsupported native geometry placement".into());
        }
        if !(config.retention > 0. && config.retention < 1.) {
            return Err("initial retention must be strictly between 0 and 1".into());
        }
        let logit = libm::log(config.retention) - libm::log1p(-config.retention);
        if logit.abs() > f64::from(MAX_ABS_RETENTION_LOGIT) {
            return Err("initial retention is outside the supported logit chart [-16, 16]".into());
        }
        let mut record = match self.geometry_artifact() {
            Some(artifact) if artifact.record().training => artifact.record().clone(),
            Some(_) => return Err("cannot append trainable transport to frozen geometry".into()),
            None => GeometryAdapterRecord {
                schema: GEOMETRY_ADAPTER_ARTIFACT_SCHEMA.into(),
                base_model_identity: self.base_model_identity().into(),
                policy: GeometryAdapterPolicy::FullPrefixF32NoCache,
                training: true,
                placements: Vec::new(),
            },
        };
        let features = self.config.width;
        let parameter = |name: &str, shape, values, requires_grad| GeometryAdapterTensor {
            name: name.into(),
            shape,
            values,
            requires_grad,
            role: GeometryAdapterTensorRole::Parameter,
        };
        record.placements.push(GeometryAdapterPlacement {
            path: path.into(),
            recipe: if keyed {
                GeometryAdapterRecipe::KeyedDampedPrefixTransport {
                    features,
                    strength: config.strength,
                    max_values: config.max_values,
                    rotation: config.rotation,
                }
            } else {
                GeometryAdapterRecipe::DampedPrefixTransport {
                    features,
                    strength: config.strength,
                    max_values: config.max_values,
                    rotation: config.rotation,
                }
            },
            training: true,
            tensors: vec![
                parameter(
                    "gate",
                    vec![features],
                    vec![config.initial_gate; features],
                    true,
                ),
                parameter("bias", vec![features], vec![0.; features], true),
                parameter(
                    "retention_logit",
                    vec![],
                    vec![logit as f32],
                    config.learnable_retention,
                ),
            ],
        });
        self.with_geometry(GeometryAdapterArtifact::create(record)?)
    }

    /// Same initializer and defaults for foreign callers. Unknown fields are refused.
    pub fn with_damped_prefix_transport_json(
        &self,
        path: &str,
        options: &[u8],
    ) -> CausalLmResult<Self> {
        self.attach_damped_transport_json(path, options, false)
    }

    pub fn with_keyed_damped_prefix_transport_json(
        &self,
        path: &str,
        options: &[u8],
    ) -> CausalLmResult<Self> {
        self.attach_damped_transport_json(path, options, true)
    }

    fn attach_damped_transport_json(
        &self,
        path: &str,
        options: &[u8],
        keyed: bool,
    ) -> CausalLmResult<Self> {
        if options.len() > Self::MAX_DAMPED_OPTIONS_BYTES {
            return Err("damped transport options exceed byte budget".into());
        }
        self.attach_damped_transport(path, serde_json::from_slice(options)?, keyed)
    }

    /// Effective retention after deserializing or updating the learned f32 logit.
    pub fn damped_prefix_transport_retention(&self, path: &str) -> CausalLmResult<f64> {
        let placement = self
            .geometry_artifact()
            .and_then(|artifact| artifact.record().placements.iter().find(|p| p.path == path))
            .filter(|p| {
                matches!(
                    p.recipe,
                    GeometryAdapterRecipe::DampedPrefixTransport { .. }
                        | GeometryAdapterRecipe::KeyedDampedPrefixTransport { .. }
                )
            })
            .ok_or("no damped prefix transport at this site")?;
        let logit = placement
            .tensors
            .iter()
            .find(|tensor| tensor.name == "retention_logit")
            .ok_or("missing damped transport retention logit")?;
        Ok(retention_chart(logit.values[0]).0)
    }
}
