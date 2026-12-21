//! Request-bound clipping, independent of the geometry design and optimizer.
use super::*;
use st_kernel_contracts::gradient_clip::GlobalNormClip;

pub(super) const REQUEST_SCHEMA: &str = "spiraltorch.byte_corpus.request.v10";

#[derive(Clone, Copy, Serialize)]
#[serde(tag = "kind")]
pub(super) enum GradientClip {
    #[serde(rename = "disabled.v1")]
    Disabled {},
    #[serde(rename = "active_global_l2.v1")]
    ActiveGlobalL2 { max_norm: f32 },
}

impl GradientClip {
    pub(super) fn clip(self) -> Result<Option<GlobalNormClip>> {
        Ok(match self {
            Self::Disabled {} => None,
            Self::ActiveGlobalL2 { max_norm } => Some(GlobalNormClip::new(max_norm)?),
        })
    }
}

pub(super) fn explicit_recipe<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<GradientClip>, D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Fields {
        kind: String,
        #[serde(default, deserialize_with = "optimizer::present_scalar")]
        max_norm: Option<f32>,
    }
    let fields: Fields = optimizer::recipe_object(d)?;
    Ok(Some(match (fields.kind.as_str(), fields.max_norm) {
        ("disabled.v1", None) => GradientClip::Disabled {},
        ("active_global_l2.v1", Some(max_norm)) => GradientClip::ActiveGlobalL2 { max_norm },
        _ => return Err(serde::de::Error::custom("invalid clipping kind or fields")),
    }))
}

impl Request {
    pub(super) fn gradient_clip_recipe(&self) -> GradientClip {
        self.gradient_clip.unwrap_or(GradientClip::Disabled {})
    }
}

pub(super) fn validate_spec(r: &Request) -> Result<()> {
    if r.schema == REQUEST_SCHEMA {
        if r.gradient_clip.is_none() {
            return Err("v10 requires an explicit gradient_clip recipe".into());
        }
    } else if r.gradient_clip.is_some() {
        return Err("gradient_clip metadata belongs to v10 only".into());
    }
    r.gradient_clip_recipe().clip()?;
    Ok(())
}

#[cfg(test)]
mod tests;
