// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::sum::Sum;
use crate::z_rba::attention::{
    product_kernel_checked, ArdParameters, SimpleZFrame, ZIndex, ZMetricWeights,
};
use st_kernel_contracts::poincare::chart_squared_distance;

const MAX_VOLUME: usize = 1 << 24;
pub(super) const MAX_COEFFICIENTS: usize = 3 * 4096;
const MAX_FRAME: usize = 1 << 16;
const MAX_SYMBOLS: usize = 1 << 16;

fn wave_affinity(a: f64) -> f32 {
    // a >= 0. Keep distant pairs after tanh(a) itself would round to one.
    let tail = (-2. * a).exp();
    (4. * tail / (1. + tail).powi(2)) as f32
}

#[test]
fn distant_chart_affinity_retains_a_representable_tail() {
    let x = [
        f32::from_bits(1f32.to_bits() - 1),
        f32::from_bits(f32::EPSILON.sqrt().to_bits() - 1),
    ];
    let y = x.map(|v| -v);
    // At opposite points of equal radius r, sech^2(d/2) is
    // (1-r^2)^2 / (1+r^2)^2. Evaluate the margin before adding to one.
    let margin = 1. - f64::from(x[0]).powi(2) - f64::from(x[1]).powi(2);
    let expected = (margin / (2. - margin)).powi(2) as f32;
    assert!(margin > 0. && expected > 0.);
    let d2 = chart_squared_distance(&x, &y, -1.).unwrap();
    assert_eq!(wave_affinity(0.5 * d2.sqrt()), expected);
    assert_eq!(wave_affinity(0.), 1.);
    assert_eq!(wave_affinity(1000.), 0.);
}

// Do not let a short JSON array of tiny objects cause a full oversized
// dictionary allocation, or trust the foreign deserializer's size hint.
fn bounded_symbols<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Vec<CausalLmWaveSymbol>, D::Error> {
    use serde::de::{Error, SeqAccess, Visitor};
    use std::borrow::Cow;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Symbol<'a> {
        id: usize,
        #[serde(borrow)]
        text: Cow<'a, str>,
        index: [usize; 3],
    }

    struct Symbols;
    impl<'de> Visitor<'de> for Symbols {
        type Value = Vec<CausalLmWaveSymbol>;
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("bounded wave symbol array")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            let mut remaining = LanguageWaveEncoder::MAX_CAUSAL_BYTES;
            while let Some(s) = items.next_element::<Symbol<'de>>()? {
                if out.len() == MAX_SYMBOLS || s.text.is_empty() || s.text.len() > remaining {
                    return Err(A::Error::custom(
                        "wave dictionary count or text exceeds budget",
                    ));
                }
                remaining -= s.text.len();
                out.push(CausalLmWaveSymbol {
                    id: s.id,
                    text: s.text.into_owned(),
                    index: s.index,
                });
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Symbols)
}

/// A fixed piece for a model ID; not text supplied with a particular answer.
/// Indices are [band, sheet, echo] and must lie in the declared Z frame.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmWaveSymbol {
    pub id: usize,
    pub text: String,
    pub index: [usize; 3],
}

impl CausalLmWaveSymbol {
    fn position(&self) -> ZIndex {
        let [band, sheet, echo] = self.index;
        ZIndex { band, sheet, echo }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmWaveConfig {
    pub curvature: f32,
    pub temperature: f32,
    pub window: usize,
    pub frame: [usize; 3],
    /// Select wave, index and product independently. Disabled columns are
    /// absent in both the forward score and the differentiated feature map.
    pub active: [bool; 3],
    #[serde(deserialize_with = "bounded_symbols")]
    pub symbols: Vec<CausalLmWaveSymbol>,
}

impl CausalLmWaveConfig {
    pub const MAX_JSON_BYTES: usize = 8 << 20;

    pub fn from_json(json: &str) -> CausalLmResult<Self> {
        if json.len() > Self::MAX_JSON_BYTES || !json.trim_start().starts_with('{') {
            return Err("expected bounded wave configuration object".into());
        }
        Ok(serde_json::from_str(json)?)
    }

    fn uses_wave(&self) -> bool {
        self.active[0] || self.active[2]
    }

    pub(super) fn visit_symbols<'a>(
        &'a self,
        ids: &[usize],
        mut emit: impl FnMut(&'a CausalLmWaveSymbol),
    ) -> CausalLmResult<()> {
        let use_wave = self.uses_wave();
        let mut bytes = 0usize;
        for id in ids {
            let i = self
                .symbols
                .binary_search_by_key(id, |s| s.id)
                .map_err(|_| "missing wave symbol for input ID")?;
            let s = &self.symbols[i];
            bytes = bytes.saturating_add(s.text.len());
            if use_wave && bytes > LanguageWaveEncoder::MAX_CAUSAL_BYTES {
                return Err("expanded wave text exceeds budget".into());
            }
            emit(s);
        }
        Ok(())
    }

    pub(super) fn guard(&self) -> CausalLmResult<OpenCartesianTopos> {
        Ok(OpenCartesianTopos::new(
            self.curvature,
            1.0e-6,
            1.0e6,
            // Topos has an exclusive upper depth bound.
            LanguageWaveEncoder::MAX_CAUSAL_WINDOW + 1,
            MAX_VOLUME,
        )?)
    }

    pub(super) fn validate(&mut self, vocabulary: usize) -> CausalLmResult<()> {
        LanguageWaveEncoder::new(self.curvature, self.temperature)?;
        self.guard()?;
        if !(1..=LanguageWaveEncoder::MAX_CAUSAL_WINDOW).contains(&self.window)
            || self.frame.iter().any(|d| !(1..=MAX_FRAME).contains(d))
            || !(1..=vocabulary.min(MAX_SYMBOLS)).contains(&self.symbols.len())
        {
            return Err("invalid wave shape, frame or dictionary size".into());
        }
        self.symbols.sort_unstable_by_key(|s| s.id);
        let mut previous = None;
        let mut bytes = 0usize;
        for s in &self.symbols {
            bytes = bytes.saturating_add(s.text.len());
            if s.id >= vocabulary
                || Some(s.id) == previous
                || s.text.is_empty()
                || bytes > LanguageWaveEncoder::MAX_CAUSAL_BYTES
                || s.index.iter().zip(self.frame).any(|(&i, n)| i >= n)
            {
                return Err("invalid, duplicate or out-of-frame wave symbol".into());
            }
            previous = Some(s.id);
        }
        if serde_json::to_vec(self)?.len() > Self::MAX_JSON_BYTES {
            return Err("encoded wave configuration exceeds budget".into());
        }
        Ok(())
    }

    pub(super) fn check_weights(&self, weights: &Tensor) -> CausalLmResult<()> {
        for row in weights.data().chunks_exact(3) {
            chart_squared_distance(row, row, self.curvature)?;
            if row.iter().zip(self.active).any(|(&x, on)| !on && x != 0.) {
                return Err("disabled wave feature has a nonzero coefficient".into());
            }
        }
        Ok(())
    }
}

pub(super) struct Field {
    pub(super) bias: Tensor,
    pub(super) volume: usize,
    pub(super) features: Tensor,
}

impl NativeCausalLmWaveAttention {
    pub(super) fn admit_field(&self, [b, t]: [usize; 2]) -> CausalLmResult<()> {
        let h = self.weights.shape().0;
        let w = self.config.window;
        let points = if self.config.uses_wave() {
            product(
                &[b, t, w, w],
                LanguageWaveEncoder::MAX_CAUSAL_DFT_WORK,
                "wave DFT",
            )?;
            product(&[b, t, t, 2 * w], 1 << 26, "wave distance work")?;
            product(&[b, t, 2 * w], MAX_VOLUME, "wave coordinates")?
        } else {
            0
        };
        let pairs = product(&[b, t, t, 3 + h], MAX_VOLUME, "wave scores")?;
        if points + pairs + 3 * h > MAX_VOLUME {
            return Err("wave atlas exceeds volume budget".into());
        }
        Ok(())
    }

    // Shared accumulation order for forward, learning, and interventions.
    fn write_scores(
        coefficients: &Tensor,
        values: &[f32],
        bias: &mut [f32],
        [b, t]: [usize; 2],
        keep: [bool; 3],
    ) {
        let h = coefficients.shape().0;
        for batch in 0..b {
            for (head, weights) in coefficients.data().chunks_exact(3).enumerate() {
                for q in 0..t {
                    for k in 0..=q {
                        let at = 3 * ((batch * t + q) * t + k);
                        let mut dot = Sum::default();
                        for j in 0..3 {
                            if keep[j] {
                                dot.add(f64::from(weights[j]) * f64::from(values[at + j]));
                            }
                        }
                        bias[((batch * h + head) * t + q) * t + k] = dot.value() as f32;
                    }
                }
            }
        }
    }

    pub(super) fn reweight(
        &self,
        field: &mut Field,
        shape: [usize; 2],
        keep: [bool; 3],
    ) -> CausalLmResult<()> {
        self.reweight_with(field, shape, keep, &self.weights)
    }

    pub(super) fn reweight_with(
        &self,
        field: &mut Field,
        shape: [usize; 2],
        keep: [bool; 3],
        coefficients: &Tensor,
    ) -> CausalLmResult<()> {
        Self::write_scores(
            coefficients,
            field.features.data(),
            field.bias.data_mut(),
            shape,
            keep,
        );
        self.config
            .guard()?
            .guard_tensor("wave_ablation", &field.bias)?;
        Ok(())
    }

    pub(super) fn field(&self, ids: &[usize], [b, t]: [usize; 2]) -> CausalLmResult<Field> {
        let c = &self.config;
        let h = self.weights.shape().0;
        let guard = c.guard()?;
        let mut atlas = ToposAtlas::new(&guard);
        let use_wave = c.uses_wave();
        let use_index = c.active[1] || c.active[2];
        if use_wave {
            atlas.observe_depth(c.window)?;
        }
        atlas.guard_tensor("wave_coefficients", &self.weights)?;
        let mut symbols = Vec::with_capacity(ids.len());
        c.visit_symbols(ids, |s| symbols.push(s))?;
        let encoder = LanguageWaveEncoder::new(c.curvature, c.temperature)?;
        let [bands, sheets, echoes] = c.frame;
        let frame = SimpleZFrame::new(bands, sheets, echoes);
        let metric = ZMetricWeights::default();
        let ard = ArdParameters::default();
        let mut values = vec![0.; b * t * t * 3];
        let mut bias = vec![0.; b * h * t * t];
        // Recreate history at every batch boundary. The Z index belongs to
        // the attended slot (like pair_bias), not the lagged key projection.
        for (batch, row) in symbols.chunks_exact(t).enumerate() {
            let points = if use_wave {
                let pieces: Vec<_> = row.iter().map(|s| s.text.as_str()).collect();
                let points = encoder.encode_causal_pieces(&pieces, c.window)?;
                atlas.guard_tensor("wave_prefixes", &points)?;
                Some(points)
            } else {
                None
            };
            for q in 0..t {
                for k in 0..=q {
                    let wave = if let Some(points) = &points {
                        let stride = c.window * 2;
                        let point = |i: usize| &points.data()[i * stride..(i + 1) * stride];
                        let d2 = chart_squared_distance(point(q), point(k), c.curvature)?;
                        // sech^2(sqrt(-curvature) * d / 2), without cosh overflow.
                        let a = 0.5 * (-f64::from(c.curvature) * d2).sqrt();
                        wave_affinity(a)
                    } else {
                        0.
                    };
                    let index = if use_index {
                        product_kernel_checked(
                            &frame,
                            &metric,
                            &row[q].position(),
                            &row[k].position(),
                            &ard,
                        )?
                    } else {
                        0.
                    };
                    let features = [wave, index, wave * index];
                    let at = 3 * ((batch * t + q) * t + k);
                    for j in 0..3 {
                        if c.active[j] {
                            values[at + j] = features[j];
                        }
                    }
                }
            }
        }
        Self::write_scores(&self.weights, &values, &mut bias, [b, t], c.active);
        let features = Tensor::from_vec(b * t * t, 3, values)?;
        let bias = Tensor::from_vec(b * h * t, t, bias)?;
        atlas.guard_tensor("wave_features", &features)?;
        atlas.guard_tensor("wave_scores", &bias)?;
        Ok(Field {
            bias,
            features,
            volume: atlas.visited_volume(),
        })
    }
}
