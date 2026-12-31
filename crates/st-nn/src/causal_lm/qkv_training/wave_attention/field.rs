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
    shape: [usize; 2],
    first_query: usize,
}

struct ScoredRows {
    bias: Tensor,
    volume: usize,
    points: Option<Tensor>,
}

impl CausalLmWaveConfig {
    /// Persistent coordinate count; the score tape is transient.
    pub(super) fn admit_rows(
        &self,
        h: usize,
        [b, t]: [usize; 2],
        rows: usize,
    ) -> CausalLmResult<usize> {
        if rows == 0 || rows > t {
            return Err("invalid wave query rows".into());
        }
        let w = self.window;
        let points = if self.uses_wave() {
            product(
                &[b, rows, w, w],
                LanguageWaveEncoder::MAX_CAUSAL_DFT_WORK,
                "wave DFT",
            )?;
            product(&[b, rows, t, 2 * w], 1 << 26, "wave distance work")?;
            product(&[b, t, 2 * w], MAX_VOLUME, "wave coordinates")?
        } else {
            0
        };
        let pairs = product(&[b, rows, t, 3 + h], MAX_VOLUME, "wave scores")?;
        if points + pairs + 3 * h > MAX_VOLUME {
            return Err("wave atlas exceeds volume budget".into());
        }
        Ok(points)
    }
}

impl NativeCausalLmWaveAttention {
    pub(super) fn admit_field(&self, shape: [usize; 2]) -> CausalLmResult<()> {
        self.config
            .admit_rows(self.weights.shape().0, shape, shape[1])?;
        Ok(())
    }

    // Shared accumulation order for forward, learning, and interventions.
    fn write_score_row(
        coefficients: &Tensor,
        values: &[f32],
        bias: &mut [f32],
        head_stride: usize,
        keep: [bool; 3],
    ) {
        for (head, weights) in coefficients.data().chunks_exact(3).enumerate() {
            for (k, features) in values.chunks_exact(3).enumerate() {
                let mut dot = Sum::default();
                for j in 0..3 {
                    if keep[j] {
                        dot.add(f64::from(weights[j]) * f64::from(features[j]));
                    }
                }
                bias[head * head_stride + k] = dot.value() as f32;
            }
        }
    }

    pub(super) fn field(&self, ids: &[usize], shape: [usize; 2]) -> CausalLmResult<Field> {
        self.config.tape(&self.weights, ids, shape, 0, None)
    }
}

impl Field {
    /// Keep the score values everywhere; restrict only their derivative
    /// with respect to the three shared coefficients. The kernel consumes
    /// the feature tape separately from the forward and Q/K/V score bias.
    pub(super) fn restrict_credit(&mut self, rows: std::ops::Range<usize>) -> CausalLmResult<()> {
        let [b, t] = self.shape;
        if b != 1 || self.first_query != 0 || rows.is_empty() || rows.end > t {
            return Err("expected nonempty query rows inside one indexed prompt".into());
        }
        let stride = t * 3;
        let x = self.features.data_mut();
        x[..rows.start * stride].fill(0.);
        x[rows.end * stride..].fill(0.);
        Ok(())
    }

    // The feature tape and score rectangle have the same query origin.
    // Keeping it on the tape avoids treating suffix row 0 as position 0.
    pub(super) fn reweight(
        &mut self,
        config: &CausalLmWaveConfig,
        coefficients: &Tensor,
        keep: [bool; 3],
    ) -> CausalLmResult<()> {
        let [b, t] = self.shape;
        let rows = t - self.first_query;
        let h = coefficients.shape().0;
        let bias = self.bias.data_mut();
        for batch in 0..b {
            for i in 0..rows {
                let q = self.first_query + i;
                let start = 3 * (batch * rows + i) * t;
                NativeCausalLmWaveAttention::write_score_row(
                    coefficients,
                    &self.features.data()[start..start + 3 * (q + 1)],
                    &mut bias[(batch * h * rows + i) * t..],
                    rows * t,
                    keep,
                );
            }
        }
        config.guard()?.guard_tensor("wave_ablation", &self.bias)?;
        Ok(())
    }
}

impl CausalLmWaveConfig {
    pub(super) fn tape(
        &self,
        weights: &Tensor,
        ids: &[usize],
        shape: [usize; 2],
        first_query: usize,
        past: Option<&Tensor>,
    ) -> CausalLmResult<Field> {
        let mut tape = Vec::new();
        let scored = self.score_rows(weights, ids, shape, first_query, past, Some(&mut tape))?;
        let [b, t] = shape;
        Ok(Field {
            bias: scored.bias,
            features: Tensor::from_vec(b * (t - first_query) * t, 3, tape)?,
            volume: scored.volume,
            shape,
            first_query,
        })
    }

    pub(super) fn field_rows(
        &self,
        weights: &Tensor,
        ids: &[usize],
        [b, t]: [usize; 2],
        start: usize,
        past: Option<&Tensor>,
    ) -> CausalLmResult<(Tensor, Option<Tensor>)> {
        let scored = self.score_rows(weights, ids, [b, t], start, past, None)?;
        Ok((scored.bias, scored.points))
    }

    fn score_rows(
        &self,
        weights: &Tensor,
        ids: &[usize],
        [b, t]: [usize; 2],
        start: usize,
        past: Option<&Tensor>,
        mut tape: Option<&mut Vec<f32>>,
    ) -> CausalLmResult<ScoredRows> {
        let c = self;
        let h = weights.shape().0;
        let rows = t.saturating_sub(start);
        c.admit_rows(h, [b, t], rows)?;
        let expected = (c.uses_wave() && start != 0).then_some((start, 2 * c.window));
        if ids.len() != b * t || (start > 0 && b != 1) || past.map(Tensor::shape) != expected {
            return Err("incompatible wave prefix".into());
        }
        let guard = c.guard()?;
        let mut atlas = ToposAtlas::new(&guard);
        let use_wave = c.uses_wave();
        let use_index = c.active[1] || c.active[2];
        if use_wave {
            atlas.observe_depth(c.window)?;
        }
        atlas.guard_tensor("wave_coefficients", weights)?;
        let mut symbols = Vec::with_capacity(ids.len());
        c.visit_symbols(ids, |s| symbols.push(s))?;
        let encoder = LanguageWaveEncoder::new(c.curvature, c.temperature)?;
        let [bands, sheets, echoes] = c.frame;
        let frame = SimpleZFrame::new(bands, sheets, echoes);
        let metric = ZMetricWeights::default();
        let ard = ArdParameters::default();
        // Account for every row in the atlas, but only keep the full feature
        // tape when a backward pass or a later intervention will read it.
        if let Some(full) = &mut tape {
            full.reserve_exact(b * rows * t * 3);
        }
        let mut scratch = Tensor::zeros(t, 3)?;
        let mut bias = vec![0.; b * h * rows * t];
        let mut retained = None;
        // Recreate history at every batch boundary. The Z index belongs to
        // the attended slot (like pair_bias), not the lagged key projection.
        for (batch, row) in symbols.chunks_exact(t).enumerate() {
            let points = if use_wave {
                let pieces: Vec<_> = row.iter().map(|s| s.text.as_str()).collect();
                let new = encoder.encode_causal_suffix(&pieces, start, c.window)?;
                let points = if let Some(prefix) = past {
                    let mut joined = Vec::with_capacity(t * c.window * 2);
                    joined.extend_from_slice(prefix.data());
                    joined.extend_from_slice(new.data());
                    Tensor::from_vec(t, 2 * c.window, joined)?
                } else {
                    new
                };
                atlas.guard_tensor("wave_prefixes", &points)?;
                Some(points)
            } else {
                None
            };
            scratch.data_mut().fill(0.);
            for (i, q) in (start..t).enumerate() {
                let values = scratch.data_mut();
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
                    let at = 3 * k;
                    for j in 0..3 {
                        if c.active[j] {
                            values[at + j] = features[j];
                        }
                    }
                }
                atlas.guard_tensor("wave_features", &scratch)?;
                if let Some(full) = &mut tape {
                    full.extend_from_slice(scratch.data());
                }
                NativeCausalLmWaveAttention::write_score_row(
                    weights,
                    &scratch.data()[..3 * (q + 1)],
                    &mut bias[(batch * h * rows + i) * t..],
                    rows * t,
                    c.active,
                );
            }
            if b == 1 {
                retained = points;
            }
        }
        let bias = Tensor::from_vec(b * h * rows, t, bias)?;
        atlas.guard_tensor("wave_scores", &bias)?;
        Ok(ScoredRows {
            bias,
            volume: atlas.visited_volume(),
            points: retained,
        })
    }
}
