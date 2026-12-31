// SPDX-License-Identifier: AGPL-3.0-or-later
//! Column interventions on the current learner, not on the original QKV.
//! Full-prompt and fixed-history probes share one ablation and readout rule.
use super::*;
use st_core::telemetry::atlas::{AtlasFragment, AtlasFrame};
use st_kernel_contracts::fisher_rao::chart_distance;

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmWaveArm {
    /// Bit 0 = W, bit 1 = I, bit 2 = W * I (independent coefficient).
    pub mask: u8,
    pub contrast: CausalLmTokenContrast,
    pub target_rank: usize,
    pub target_nll: f64,
    pub fisher_rao_from_zero: f64,
    pub margin_from_zero: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmWaveAtlas {
    pub(super) layer: usize,
    pub(super) geometry_steps: u32,
    pub(super) qkv_steps: u32,
    pub(super) active: [bool; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed_prefix: Option<FixedPrefix>,
    /// Increasing mask order. First = no bias on probed rows; last = deployed.
    pub(super) arms: Vec<CausalLmWaveArm>,
    /// Mean marginal changes in target-minus-alternative logit over all
    /// six orders of enabling the three columns. Disabled columns contribute zero.
    pub(super) margin_contributions: [f64; 3],
}

#[derive(Clone, Debug, Serialize)]
struct FixedPrefix {
    tokens: usize,
    serving_id: String,
}

impl CausalLmWaveConfig {
    pub(super) fn atlas_arms(
        &self,
        model: &NativeCausalLm,
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<usize> {
        if model.config.vocabulary > 1 << 20 {
            return Err("wave atlas exceeds the distribution comparison budget".into());
        }
        model.check_contrast_candidates(target, alternative)?;
        let arms = 1usize << self.active.iter().filter(|&&b| b).count();
        model.logit_count(arms)?;
        Ok(arms)
    }
}

// Subtract all four logits before narrowing. A very large common target
// logit can hide a small but real change in the alternative's score.
fn add_change(
    sum: &mut LogitSum,
    after: CausalLmTokenContrast,
    before: CausalLmTokenContrast,
    times: f64,
) {
    for x in [
        after.target_logit,
        -after.alternative_logit,
        -before.target_logit,
        before.alternative_logit,
    ] {
        sum.add_token(1, [times * x]);
    }
}

fn contributions(arms: &[CausalLmWaveArm], active: usize) -> [f64; 3] {
    // At most eight masks. Disabled axes point at their reduced coalition,
    // so they cannot receive credit or trigger a duplicate forward pass.
    let mut scores = [arms[0].contrast; 8];
    for arm in arms {
        scores[usize::from(arm.mask)] = arm.contrast;
    }
    std::array::from_fn(|j| {
        let bit = 1 << j;
        if active & bit == 0 {
            return 0.;
        }
        let mut sum = LogitSum::default();
        for m in 0usize..8 {
            if m & bit == 0 {
                let times = if m.count_ones() == 1 { 1. } else { 2. };
                add_change(
                    &mut sum,
                    scores[(m | bit) & active],
                    scores[m & active],
                    times,
                );
            }
        }
        sum.answer_mean(6)
    })
}

impl NativeCausalLmWaveAttention {
    /// Charge the shared prefix once and the suffix and final readout once
    /// per subset, using the existing attention-pair and logit limits.
    pub fn atlas_input_count(
        &self,
        n: usize,
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<usize> {
        let m = &self.qkv.model;
        let arms = self.config.atlas_arms(m, target, alternative)?;
        let count = self.input_count([1, n], true)?;
        let layer = self.qkv.layer;
        let blocks = (m.config.layers - layer)
            .checked_mul(arms)
            .and_then(|suffix| layer.checked_add(suffix))
            .ok_or("wave atlas block count overflow")?;
        m.attention_pairs_through(
            [1, n],
            blocks,
            m.limits.max_attention_pairs,
            "wave atlas total attention pairs",
        )?;
        Ok(count)
    }

    /// Evaluate every subset of enabled *score columns* on one prompt.
    /// No rollout, sampled tokens, or updates. Neither candidate is appended.
    pub fn probe_atlas(
        &self,
        ids: &[usize],
        target: usize,
        alternative: usize,
    ) -> CausalLmResult<CausalLmWaveAtlas> {
        let n = self.atlas_input_count(ids.len(), target, alternative)?;
        let shape = [1, n];
        let layer = self.qkv.layer;
        let m = &self.qkv.model;
        let mut field = self.field(ids, shape)?;
        let prefix = m.forward_blocks(m.embed(ids, shape)?, shape, 0..layer)?;
        CausalLmWaveAtlas::observe(
            layer,
            self.geometry_steps,
            self.qkv.steps(),
            self.config.active,
            None,
            CausalLmWavePair {
                ids,
                target,
                alternative,
            },
            |keep| {
                field.reweight(&self.config, &self.weights, keep)?;
                let hidden = m.routed_suffix(
                    shape,
                    layer,
                    prefix.clone(),
                    decoder::PairBias::Fixed(Some(field.bias.data())),
                    None,
                )?;
                m.logits_from_hidden(hidden, shape, true)
            },
        )
    }
}

impl CausalLmWaveAtlas {
    pub(super) fn observe(
        layer: usize,
        geometry_steps: u32,
        qkv_steps: u32,
        columns: [bool; 3],
        prefix: Option<(usize, &str)>,
        CausalLmWavePair {
            ids,
            target,
            alternative,
        }: CausalLmWavePair<'_>,
        mut evaluate: impl FnMut([bool; 3]) -> CausalLmResult<Tensor>,
    ) -> CausalLmResult<Self> {
        let active = columns
            .iter()
            .enumerate()
            .fold(0usize, |bits, (i, &on)| bits | (usize::from(on) << i));
        let mut arms = Vec::with_capacity(1 << active.count_ones());
        let mut zero: Option<Tensor> = None;
        let mut baseline = None;
        for mask in 0usize..8 {
            if mask & !active != 0 {
                continue;
            }
            let keep = std::array::from_fn(|i| mask & (1 << i) != 0);
            let logits = evaluate(keep)?;
            let row = logits.data();
            let contrast = NativeCausalLm::contrast_row(row, ids.len(), target, alternative);
            let score = TargetClassScore::from_logits(row, target)?;
            let distance = match &zero {
                Some(first) => chart_distance(first.data(), row)?,
                None => 0.,
            };
            let baseline_contrast = *baseline.get_or_insert(contrast);
            arms.push(CausalLmWaveArm {
                mask: mask as u8,
                contrast,
                target_rank: score.target_rank,
                target_nll: score.nll,
                fisher_rao_from_zero: distance,
                margin_from_zero: guard::relative_gain(baseline_contrast, contrast, 0.),
            });
            if mask == 0 {
                zero = Some(logits);
            }
        }
        Ok(Self {
            layer,
            geometry_steps,
            qkv_steps,
            active: columns,
            fixed_prefix: prefix.map(|(tokens, id)| FixedPrefix {
                tokens,
                serving_id: id.into(),
            }),
            margin_contributions: contributions(&arms, active),
            arms,
        })
    }

    /// Some only when the history is held fixed across all interventions.
    /// The ID identifies the frozen forward map, not the text of the prompt.
    pub fn fixed_prefix(&self) -> Option<(usize, &str)> {
        self.fixed_prefix
            .as_ref()
            .map(|p| (p.tokens, p.serving_id.as_str()))
    }

    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn geometry_steps(&self) -> u32 {
        self.geometry_steps
    }
    pub fn qkv_steps(&self) -> u32 {
        self.qkv_steps
    }
    pub fn active(&self) -> [bool; 3] {
        self.active
    }
    /// Immutable to keep the deployed arm and the attribution table together.
    pub fn arms(&self) -> &[CausalLmWaveArm] {
        &self.arms
    }
    pub fn margin_contributions(&self) -> [f64; 3] {
        self.margin_contributions
    }

    /// A compact f32 projection for AtlasRoute. The report retains the
    /// individual f64 observations and exact token IDs outside telemetry.
    /// Supply relative time in f32 range, at least f32::EPSILON.
    pub fn to_frame(&self, timestamp: f64) -> CausalLmResult<AtlasFrame> {
        let ts = timestamp as f32;
        if !ts.is_finite() || timestamp < f64::from(f32::EPSILON) {
            return Err("wave atlas needs finite f32 time at or above f32::EPSILON".into());
        }
        let mut fragment = AtlasFragment::new();
        fragment.timestamp = Some(ts);
        let district = if self.fixed_prefix.is_some() {
            "wave_attention_suffix"
        } else {
            "wave_attention"
        };
        let mut add = |name: &str, x: f64| -> CausalLmResult<()> {
            let v = x as f32;
            if !v.is_finite() || (v == 0. && x != 0.) {
                return Err("wave atlas metric outside f32 range".into());
            }
            fragment.push_metric_with_district(format!("{district}.{name}"), v, district);
            Ok(())
        };
        let deployed = self.arms.last().ok_or("missing wave atlas observations")?;
        add("margin", deployed.contrast.target_minus_alternative)?;
        add("margin_delta", deployed.margin_from_zero)?;
        add("target_nll", deployed.target_nll)?;
        add("target_rank", deployed.target_rank as f64)?;
        add("fisher_rao", deployed.fisher_rao_from_zero)?;
        for (name, value) in ["wave", "index", "interaction"]
            .into_iter()
            .zip(self.margin_contributions)
        {
            add(&format!("contribution.{name}"), value)?;
        }
        fragment.push_note(format!(
            "wave attention layer={} geometry_steps={} qkv_steps={} mask={}",
            self.layer, self.geometry_steps, self.qkv_steps, deployed.mask,
        ));
        if let Some((n, id)) = self.fixed_prefix() {
            fragment.push_note(format!("fixed_prefix_tokens={n} serving_id={id}"));
        }
        AtlasFrame::from_fragment(fragment).ok_or_else(|| "invalid wave atlas frame".into())
    }

    /// The same metrics on clients without an AtlasRoute binding.
    pub fn frame_json(&self, timestamp: f64) -> CausalLmResult<String> {
        let frame = self.to_frame(timestamp)?;
        let metrics = frame
            .metrics
            .iter()
            .map(|m| {
                serde_json::json!({
                    "name": m.name, "district": m.district, "value": m.value,
                })
            })
            .collect::<Vec<_>>();
        Ok(serde_json::to_string(&serde_json::json!({
            "timestamp": frame.timestamp, "metrics": metrics, "notes": frame.notes,
        }))?)
    }
}

#[test]
fn atlas_attributes_the_small_residual_across_three_scales() {
    let high = 2.0_f32.powi(120);
    let mid = 2.0_f32.powi(60);
    for sign in [1.0_f32, -1.0] {
        let arms: Vec<_> = [0., mid, mid, sign]
            .into_iter()
            .enumerate()
            .map(|(i, alt)| CausalLmWaveArm {
                mask: i as u8,
                contrast: NativeCausalLm::contrast_row(&[high, alt], 1, 0, 1),
                target_rank: 1,
                target_nll: 0.,
                fisher_rao_from_zero: 0.,
                margin_from_zero: -f64::from(alt),
            })
            .collect();
        let scores = contributions(&arms, 0b011);
        let half = -0.5 * f64::from(sign);
        assert_eq!(scores, [half, half, 0.0]);
        assert_eq!(scores.iter().sum::<f64>(), arms[3].margin_from_zero);
    }
}
