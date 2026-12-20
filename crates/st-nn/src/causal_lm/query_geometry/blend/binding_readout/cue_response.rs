// SPDX-License-Identifier: AGPL-3.0-or-later
//! Calibrate only the response to a cue, not its match score or record choice.
use super::{CausalLmResult, QueryBindingReadout, RESPONSE_MAGIC};

/// Two bounded maps with the same endpoints and slope at the origin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum QueryCueResponse {
    Mobius = 1,
    ClippedLinear = 2,
}

impl QueryCueResponse {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "mobius" => Ok(Self::Mobius),
            "clipped_linear" => Ok(Self::ClippedLinear),
            _ => Err("expected mobius or clipped_linear cue response".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mobius => "mobius",
            Self::ClippedLinear => "clipped_linear",
        }
    }

    // Transform the factor before multiplying. Reconstructing saturation
    // via (margin * c) * (1/c) loses monotonicity on the linear plateau.
    pub(super) fn transform(self, c: f64) -> f64 {
        match self {
            Self::Mobius => (2. * c / (1. + c * c)).min(1.),
            Self::ClippedLinear => (2. * c).min(1.),
        }
    }

    pub(in crate::causal_lm::query_geometry::blend) fn endpoints(
        self,
        margins: [f64; 2],
        gain: f64,
        cue: f64,
        feedback: f32,
    ) -> [f64; 2] {
        [cue, self.transform(cue)].map(|c| {
            let [a, b] = margins.map(|x| gain * (x * c));
            a + f64::from(feedback) * (b - a)
        })
    }

    pub(super) fn decode(bytes: &[u8]) -> CausalLmResult<(Option<(Self, f32)>, &[u8])> {
        let Some(rest) = bytes.strip_prefix(RESPONSE_MAGIC) else {
            return Ok((None, bytes));
        };
        let (header, body) = rest.split_at_checked(5).ok_or("truncated cue response")?;
        let kind = match header[0] {
            1 => Self::Mobius,
            2 => Self::ClippedLinear,
            _ => return Err("unknown cue response".into()),
        };
        let mix = f32::from_le_bytes(header[1..].try_into()?);
        if !(mix > 0. && mix <= 1.) {
            return Err("invalid cue response mix".into());
        }
        Ok((Some((kind, mix)), body))
    }
}

impl QueryBindingReadout {
    pub fn cue_response(&self) -> Option<QueryCueResponse> {
        self.cue_response.map(|(kind, _)| kind)
    }

    pub fn cue_response_mix(&self) -> f32 {
        self.cue_response.map_or(0., |(_, mix)| mix)
    }

    pub(super) fn check_cue_response(&self) -> CausalLmResult<()> {
        if !self.has_cue_calibration()
            || !self.uses_cue_match()
            || self.cue_response.is_some()
            || self.record_alias.is_some()
        {
            return Err("expected a calibrated cue lift without a fitted response".into());
        }
        Ok(())
    }

    /// Final fit on fresh mixed targets. Neither the projection used by
    /// record contrast nor the gain cap is refitted. An ineffective fit
    /// returns the original reader, including its rounding order.
    pub fn calibrate_cue_response(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        kind: QueryCueResponse,
    ) -> CausalLmResult<Self> {
        self.check_cue_response()?;
        self.fit_lift_segment(ids, shape, targets, cue, Some(kind))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_is_monotone_anchored_and_applied_to_the_mixed_lift_only() {
        for kind in [QueryCueResponse::Mobius, QueryCueResponse::ClippedLinear] {
            assert_eq!(QueryCueResponse::from_name(kind.name()).unwrap(), kind);
            let mut last = 0.;
            for i in 0..=1024 {
                let c = f64::from(i) / 1024.;
                let [prior, next] = kind.endpoints([0.25, 0.75], 8., c, 0.25);
                assert_eq!(prior, 3. * c);
                assert!((prior..=3.).contains(&next) && next >= last);
                if kind == QueryCueResponse::ClippedLinear && c >= 0.5 {
                    assert_eq!(next, 3.);
                }
                if i == 0 || i == 1024 {
                    assert_eq!(prior, next);
                }
                if i == 512 {
                    let expected = if kind == QueryCueResponse::Mobius {
                        2.4
                    } else {
                        3.
                    };
                    assert!((expected - next).abs() < 1e-12);
                }
                last = next;
            }
        }
        assert!(QueryCueResponse::from_name("linear").is_err());
    }
}
