// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{CausalLmResult, QueryGeometryConfig};
use st_kernel_contracts::{
    cosine::signed_cosine_rows,
    poincare::{metric_channel_rows, MetricChannels},
    signed_source::signed_source_rows,
};

/// Two causal scores mixed by the query gate, independent of its features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryScoreBasis {
    /// Attractive Poincare and tangent distances (default).
    Metric,
    /// Negative and positive bounded source coordinate.
    Axis(usize),
    /// Negative and positive squared bounded source norm.
    Energy,
    /// Positive and negative cosine of Q rows. Zero rows are neutral.
    SignedCosine,
    /// Negative and positive squared tangent distance on ball coordinates.
    SignedTangent,
    /// Negative and positive squared geodesic distance in the ball.
    SignedPoincare,
    /// Half the difference of squared distances to -source and source,
    /// and its negative. Orthogonal queries are neutral, self is not.
    OddPoincare,
    /// Odd Poincare only for earlier tokens. The diagonal keeps ordinary QK.
    OddPoincarePast,
}

/// Keep forward and joint QKV backward on the same pair kernel.
pub(super) enum PairKernel {
    Source,
    Cosine,
    Ball(MetricChannels),
}

impl QueryScoreBasis {
    /// Longest valid ASCII key: signed_poincare or axis: plus ten digits.
    pub const MAX_KEY_BYTES: usize = 15;

    /// Stable spelling shared with both binding clients.
    pub fn key(self) -> String {
        match self {
            Self::Metric => "metric",
            Self::Axis(i) => return format!("axis:{i}"),
            Self::Energy => "energy",
            Self::SignedCosine => "signed_cosine",
            Self::SignedTangent => "signed_tangent",
            Self::SignedPoincare => "signed_poincare",
            Self::OddPoincare => "odd_poincare",
            Self::OddPoincarePast => "odd_past",
        }
        .to_owned()
    }

    pub(super) fn kernel(self) -> PairKernel {
        PairKernel::Ball(match self {
            Self::Energy | Self::Axis(_) => return PairKernel::Source,
            Self::SignedCosine => return PairKernel::Cosine,
            Self::Metric => MetricChannels::Attractive,
            Self::SignedTangent => MetricChannels::SignedTangent,
            Self::SignedPoincare => MetricChannels::SignedPoincare,
            Self::OddPoincare => MetricChannels::OddPoincare,
            Self::OddPoincarePast => MetricChannels::OddPoincarePast,
        })
    }

    pub(super) fn scores(
        self,
        shape: [usize; 3],
        queries: usize,
        cfg: QueryGeometryConfig,
        sources: &[f32],
        pairs: &mut [f32],
    ) -> CausalLmResult<()> {
        let channels = match self.kernel() {
            PairKernel::Source => {
                signed_source_rows([shape[0], shape[1]], queries, sources, cfg.raw_gain, pairs)?;
                return Ok(());
            }
            PairKernel::Cosine => {
                signed_cosine_rows(shape, queries, sources, cfg.raw_gain, pairs)?;
                return Ok(());
            }
            PairKernel::Ball(channels) => channels,
        };
        metric_channel_rows(
            channels,
            shape,
            queries,
            cfg.curvature,
            sources,
            &[cfg.raw_gain],
            pairs,
        )?;
        Ok(())
    }
}

impl std::str::FromStr for QueryScoreBasis {
    type Err = &'static str;

    fn from_str(key: &str) -> Result<Self, Self::Err> {
        const INVALID: &str = "expected metric, axis:<index>, energy, signed_cosine, signed_tangent, signed_poincare, odd_poincare or odd_past";
        if key.len() > Self::MAX_KEY_BYTES {
            return Err(INVALID);
        }
        Ok(match key {
            "metric" => Self::Metric,
            "energy" => Self::Energy,
            "signed_cosine" => Self::SignedCosine,
            "signed_tangent" => Self::SignedTangent,
            "signed_poincare" => Self::SignedPoincare,
            "odd_poincare" => Self::OddPoincare,
            "odd_past" => Self::OddPoincarePast,
            _ => {
                let digits = key.strip_prefix("axis:").ok_or(INVALID)?;
                if digits.len() > 10
                    || digits.starts_with('+')
                    || (digits.starts_with('0') && digits.len() > 1)
                {
                    return Err(INVALID);
                }
                Self::Axis(digits.parse::<u32>().map_err(|_| INVALID)? as usize)
            }
        })
    }
}
