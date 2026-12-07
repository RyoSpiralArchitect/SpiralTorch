// SPDX-License-Identifier: AGPL-3.0-or-later
//! The same normalization and adaptive temperature for decoding and differentiable reports.
use super::{
    require_derived_finite, stable_softmax, zspace_entropy, ZSpaceGenerationControlError as Error,
    ZSpaceSoftmaxConfig as Config, ZSpaceSoftmaxProjection, ZSPACE_SOFTMAX_ADJUST_MAX,
    ZSPACE_SOFTMAX_ADJUST_MIN,
};

struct Base {
    probabilities: Vec<f64>,
    temperature: f64,
    scale: f64,
    curvature_scale: f64,
}

fn base(logits: &[f64], config: Config) -> Result<Base, Error> {
    let temperature = require_derived_finite(
        "zspace_softmax_base_temperature",
        config.fixed_temperature(),
    )?;
    let curvature_scale =
        require_derived_finite("zspace_softmax_curvature_scale", config.curvature_scale())?;
    let scale = require_derived_finite("zspace_softmax_base_scale", curvature_scale / temperature)?;
    Ok(Base {
        probabilities: stable_softmax(logits, scale)?,
        temperature,
        scale,
        curvature_scale,
    })
}

struct Adjustment {
    temperature: f64,
    scale: f64,
    adaptive: bool,
    gradient: bool,
}

fn adjustment(base: &Base, config: Config, entropy: f64) -> Result<Adjustment, Error> {
    let mut temperature = base.temperature;
    let mut adaptive = false;
    let mut gradient = false;
    if let Some(target) = config.entropy_target {
        let delta = require_derived_finite("zspace_softmax_entropy_delta", target - entropy)?;
        if delta.abs() > config.entropy_tolerance {
            let raw = require_derived_finite(
                "zspace_softmax_temperature_adjust",
                1.0 + config.entropy_gain * delta,
            )?;
            let adjust = raw.clamp(ZSPACE_SOFTMAX_ADJUST_MIN, ZSPACE_SOFTMAX_ADJUST_MAX);
            let projected = require_derived_finite(
                "zspace_softmax_effective_temperature",
                base.temperature * adjust,
            )?;
            temperature = projected.clamp(config.min_temperature, config.max_temperature);
            adaptive = true;
            gradient = config.entropy_gain > 0.0
                && raw > ZSPACE_SOFTMAX_ADJUST_MIN
                && raw < ZSPACE_SOFTMAX_ADJUST_MAX
                && projected > config.min_temperature
                && projected < config.max_temperature;
        }
    }
    let scale = require_derived_finite("zspace_softmax_scale", base.curvature_scale / temperature)?;
    Ok(Adjustment {
        temperature,
        scale,
        adaptive,
        gradient,
    })
}

/// Sampling needs final probabilities, not two retained arrays or entropy for display.
/// Base entropy is still evaluated, in exactly its original order, if it determines temperature.
pub(in crate::inference) fn decoding_probabilities(
    logits: &[f64],
    config: Config,
) -> Result<(Vec<f64>, f64), Error> {
    let b = base(logits, config)?;
    if config.entropy_target.is_none() {
        return Ok((b.probabilities, b.temperature));
    }
    let a = adjustment(&b, config, zspace_entropy(&b.probabilities)?)?;
    let probs = if a.adaptive {
        stable_softmax(logits, a.scale)?
    } else {
        b.probabilities
    };
    Ok((probs, a.temperature))
}

pub fn project_zspace_softmax(
    logits: &[f64],
    config: Config,
) -> Result<ZSpaceSoftmaxProjection, Error> {
    let b = base(logits, config)?;
    let base_entropy = zspace_entropy(&b.probabilities)?;
    let a = adjustment(&b, config, base_entropy)?;
    let probabilities = if a.adaptive {
        stable_softmax(logits, a.scale)?
    } else {
        b.probabilities.clone()
    };
    let entropy = if a.adaptive {
        zspace_entropy(&probabilities)?
    } else {
        base_entropy
    };
    Ok(ZSpaceSoftmaxProjection {
        probabilities,
        base_probabilities: b.probabilities,
        entropy,
        base_entropy,
        effective_temperature: a.temperature,
        base_temperature: b.temperature,
        adaptive_temperature: a.adaptive,
        temperature_gradient_active: a.gradient,
        scale: a.scale,
        base_scale: b.scale,
    })
}
