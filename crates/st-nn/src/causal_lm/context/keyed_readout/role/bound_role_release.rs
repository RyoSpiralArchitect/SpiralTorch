use crate::causal_lm::CausalLmResult;
use serde::{Deserialize, Serialize};

/// Linearly release the mixed role displacement across generated decisions.
///
/// The first `hold_steps` decisions keep the original displacement. The next
/// `fade_steps` move toward `final_scale`, reaching it on the last fade
/// decision. The rest use that scale. The shared cue and history gain are
/// unchanged, even when the role scale reaches zero.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmBoundRoleRelease {
    pub hold_steps: usize,
    pub fade_steps: usize,
    pub final_scale: f64,
}

impl CausalLmBoundRoleRelease {
    pub(super) fn validate(self, budget: usize) -> CausalLmResult<()> {
        if self.fade_steps == 0
            || self
                .hold_steps
                .checked_add(self.fade_steps)
                .is_none_or(|end| end > budget)
        {
            return Err("bound role release needs a nonempty fade within max_new_tokens".into());
        }
        if !(0.0..=1.0).contains(&self.final_scale) {
            return Err("bound role release final_scale must be finite and within [0, 1]".into());
        }
        Ok(())
    }

    pub(super) fn scale(self, completed: usize) -> f32 {
        let Some(faded_before) = completed.checked_sub(self.hold_steps) else {
            return 1.0;
        };
        let fade_index = faded_before + 1;
        if fade_index >= self.fade_steps {
            return self.final_scale.abs() as f32;
        }
        let fraction = fade_index as f64 / self.fade_steps as f64;
        (1.0 + (self.final_scale - 1.0) * fraction) as f32
    }
}

/// Store the exact parameter, independently of JSON decimal parsing on resume.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredRelease {
    hold_steps: usize,
    fade_steps: usize,
    final_scale_bits: u64,
}

impl From<CausalLmBoundRoleRelease> for StoredRelease {
    fn from(release: CausalLmBoundRoleRelease) -> Self {
        Self {
            hold_steps: release.hold_steps,
            fade_steps: release.fade_steps,
            final_scale_bits: release.final_scale.to_bits(),
        }
    }
}

impl From<StoredRelease> for CausalLmBoundRoleRelease {
    fn from(release: StoredRelease) -> Self {
        Self {
            hold_steps: release.hold_steps,
            fade_steps: release.fade_steps,
            final_scale: f64::from_bits(release.final_scale_bits),
        }
    }
}

pub(super) fn scaled_role<'a>(
    mixed: &'a [f32],
    scale: Option<f32>,
    scratch: &'a mut Vec<f32>,
) -> CausalLmResult<&'a [f32]> {
    let Some(scale) = scale.filter(|&v| v != 1.0) else {
        return Ok(mixed);
    };
    if scratch.len() < mixed.len() {
        scratch.try_reserve_exact(mixed.len() - scratch.len())?;
        scratch.resize(mixed.len(), 0.0);
    }
    let out = &mut scratch[..mixed.len()];
    if scale == 0.0 {
        out.fill(0.0);
    } else {
        for (dest, &value) in out.iter_mut().zip(mixed) {
            *dest = value * scale;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_tail_is_applied_and_wire_preserves_bits() {
        let release = CausalLmBoundRoleRelease {
            hold_steps: 0,
            fade_steps: 3,
            final_scale: f64::from_bits(0x3fd0_0000_0000_0001),
        };
        release.validate(5).unwrap();
        assert_eq!(
            (0..5).map(|i| release.scale(i)).collect::<Vec<_>>(),
            [0.75, 0.5, 0.25, 0.25, 0.25]
        );
        let raw = serde_json::to_string(&StoredRelease::from(release)).unwrap();
        let decoded: StoredRelease = serde_json::from_str(&raw).unwrap();
        assert_eq!(
            CausalLmBoundRoleRelease::from(decoded)
                .final_scale
                .to_bits(),
            release.final_scale.to_bits()
        );
    }
}
