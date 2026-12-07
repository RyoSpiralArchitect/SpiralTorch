//! A bounded, label-free prior transported from two observed binding slots.
use super::super::margin::{norm, rounded_step};
use super::{CausalLmResult, NativeCausalLmBoundRoleReadout};
use serde::{Deserialize, Serialize};

/// Coordinates used to compute the fixed displacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmBoundRoleContentSpace {
    FullWidth,
    BindingAxes,
}

/// Normalize the observed embedding difference to this radius, independently
/// of the learned role matrix. The existing signed route orients both terms.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CausalLmBoundRoleContentContrast {
    pub space: CausalLmBoundRoleContentSpace,
    pub radius: f64,
}

impl CausalLmBoundRoleContentContrast {
    pub const MAX_JSON_BYTES: usize = 512;
    pub const MAX_RADIUS: f64 = 8.;

    pub fn from_json(json: &[u8]) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES {
            return Err("bound role content contrast exceeds byte budget".into());
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input<'a> {
            space: CausalLmBoundRoleContentSpace,
            #[serde(borrow)]
            radius: &'a serde_json::value::RawValue,
        }
        let input: Input<'_> = serde_json::from_slice(json)?;
        // Parse the original numeric lexeme so Cargo's serde_json features
        // cannot change the radius bits (and therefore the artifact pin).
        let value = Self {
            space: input.space,
            radius: input.radius.get().parse()?,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(self) -> CausalLmResult<()> {
        if !(self.radius > 0. && self.radius <= Self::MAX_RADIUS) {
            return Err("bound role content contrast radius must be in (0, 8]".into());
        }
        Ok(())
    }

    pub(super) fn displacement(
        self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Vec<f32>> {
        self.displacement_for_tokens(readout, readout.bound_token_ids())
    }

    pub(super) fn displacement_for_tokens(
        self,
        readout: &NativeCausalLmBoundRoleReadout,
        tokens: [usize; 2],
    ) -> CausalLmResult<Vec<f32>> {
        let (keyed, binding) = readout.layout();
        let rows = keyed.model.token.gather_rows(&tokens)?;
        let (left, right) = rows.data().split_at(readout.width());
        let axes = match self.space {
            CausalLmBoundRoleContentSpace::FullWidth => None,
            CausalLmBoundRoleContentSpace::BindingAxes => Some(binding.axes.as_slice()),
        };
        let delta = embedding_difference(left, right, axes)?;
        let length = norm(delta.iter().copied());
        Ok(rounded_step(
            &vec![0.; delta.len()],
            &delta,
            length,
            self.radius,
            self.radius,
        ))
    }
}

// Hash the binary64 word rather than a decimal representation of the radius.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredContentContrast {
    space: CausalLmBoundRoleContentSpace,
    radius_bits: u64,
}

impl From<CausalLmBoundRoleContentContrast> for StoredContentContrast {
    fn from(value: CausalLmBoundRoleContentContrast) -> Self {
        Self {
            space: value.space,
            radius_bits: value.radius.to_bits(),
        }
    }
}

impl StoredContentContrast {
    pub(super) fn decode(self) -> CausalLmResult<CausalLmBoundRoleContentContrast> {
        let value = CausalLmBoundRoleContentContrast {
            space: self.space,
            radius: f64::from_bits(self.radius_bits),
        };
        value.validate()?;
        Ok(value)
    }
}

pub(crate) fn embedding_difference(
    left: &[f32],
    right: &[f32],
    axes: Option<&[usize]>,
) -> Result<Vec<f64>, &'static str> {
    if left.is_empty() || left.len() != right.len() {
        return Err("content contrast needs two equal nonempty embedding rows");
    }
    if left.iter().chain(right).any(|x| !x.is_finite()) {
        return Err("content contrast embeddings must be finite");
    }
    let difference = |i: usize| f64::from(left[i]) - f64::from(right[i]);
    if let Some(axes) = axes {
        if axes.is_empty()
            || axes
                .iter()
                .enumerate()
                .any(|(k, &j)| j >= left.len() || axes[..k].contains(&j))
        {
            return Err("content contrast needs distinct in-range binding axes");
        }
        let mut values = vec![0.; left.len()];
        for &i in axes {
            values[i] = difference(i);
        }
        Ok(values)
    } else {
        Ok((0..left.len()).map(difference).collect())
    }
}

pub(super) fn add_content_to_mix(mixed: &mut [f32], direction: &[f32]) -> CausalLmResult<()> {
    if mixed.len() != direction.len() {
        return Err("bound role and content contrast widths differ".into());
    }
    for (value, &delta) in mixed.iter_mut().zip(direction) {
        if delta != 0. {
            *value += delta;
        }
        if !value.is_finite() {
            return Err("bound role with content contrast exceeds finite f32".into());
        }
    }
    Ok(())
}
