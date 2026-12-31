// SPDX-License-Identifier: AGPL-3.0-or-later
//! Optional next-byte residual. Only explicit labelled observations can train it.
//! One sample always means one row, never a flattened batch or a UTF-8 string.
use super::{generation::greedy, Result, Tensor, ToposResonatorKernel};
use crate::causal_lm::CompensatedSum;
use crate::golden_barycenter::guarded_mean;
use crate::language::{DesireWeights, RepressionField};
use crate::{RankPlanner, RoundtableConfig, RoundtableSchedule};
use serde::{Deserialize, Serialize};
use st_core::backend::{
    device_caps::DeviceCaps,
    execution_plan::{AcceleratorFallback, ExecutionConfig},
};
use st_core::runtime::blackcat::bandit::LinTSArm;

mod checkpoint;
mod reward;

const VOCAB: usize = 256;
const DEPTH: usize = 8;
const GATES: usize = VOCAB + 1; // Last index is the window boundary, not a byte.
const FEATURES: usize = 5;
const GAINS: [f32; 3] = [1.0, 0.0, 2.0];

/// Independent controls for matched ablations. Turning everything off keeps
/// the trainable linear longest-suffix voter; use generate_greedy for the original LM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteCouncilConfig {
    pub roundtable: bool,
    pub golden: bool,
    pub desire: bool,
    pub topos: bool,
    pub blackcat: bool,
}

impl Default for ByteCouncilConfig {
    fn default() -> Self {
        Self {
            roundtable: true,
            golden: true,
            desire: true,
            topos: true,
            blackcat: true,
        }
    }
}

/// Byte IDs refer to the unmodified model and this council on exactly the same window.
#[derive(Clone, Debug, Serialize)]
pub struct ByteCouncilDecision {
    pub raw_byte: u8,
    pub selected_byte: u8,
    pub matched_bytes: usize,
    pub matches: usize,
    pub gain: f32,
    pub logits: Vec<f32>,
}

/// Pre-update scores, in nats. The base model is never updated here.
#[derive(Clone, Debug, Serialize)]
pub struct ByteCouncilUpdate {
    pub observations: u64,
    pub raw_byte: u8,
    pub selected_byte: u8,
    pub raw_nll: f64,
    pub selected_nll: f64,
    pub gain: f32,
    pub gate_step_l2: f64,
}

/// A bounded local adapter: 257 scalar gates and three BlackCat posteriors.
/// No prompts, targets, decoder references, random stream or global feedback.
#[derive(Clone, Debug)]
pub struct ByteCouncil {
    config: ByteCouncilConfig,
    schedule: RoundtableSchedule,
    resonator: ToposResonatorKernel,
    gates: [f32; GATES],
    arms: [LinTSArm; 3],
    observations: u64,
}

struct Vote {
    byte: usize,
    gate: usize,
    sensitivity: f32,
}

struct Panel {
    residual: Vec<f32>,
    votes: Vec<Vote>,
    context: [f64; FEATURES],
    depth: usize,
}

impl ByteCouncil {
    /// Check bounds before copying host language arrays into Rust.
    pub const MAX_WINDOW_BYTES: usize = 512;
    /// One score per possible next byte, in increasing byte ID order.
    pub const LOGIT_COUNT: usize = VOCAB;

    /// Use explicit CPU planning even when the logits came from WGPU.
    pub fn new(config: ByteCouncilConfig) -> Result<Self> {
        let planner = RankPlanner::with_execution_config(
            DeviceCaps::cpu(),
            ExecutionConfig::new(AcceleratorFallback::Forbid, 4096),
        )
        .without_runtime_hints();
        let schedule = RoundtableSchedule::new(
            &planner,
            1,
            VOCAB as u32,
            RoundtableConfig::default().with_top_k(2),
        );
        let arm = LinTSArm::try_new(FEATURES, 1.0)?;
        Ok(Self {
            config,
            schedule,
            resonator: ToposResonatorKernel::new(0.2, 1.0, 0.3, 4)?,
            gates: [0.25; GATES],
            arms: [arm.clone(), arm.clone(), arm],
            observations: 0,
        })
    }

    pub fn config(&self) -> ByteCouncilConfig {
        self.config
    }

    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// The suffix ends at the query. Candidate continuations must already be
    /// visible strictly before the next prediction. Ties vote, not last-wins.
    fn panel(&self, window: &[u8], raw: &[f32]) -> Result<Panel> {
        if !(1..=Self::MAX_WINDOW_BYTES).contains(&window.len()) {
            return Err("byte council requires 1..512 input bytes".into());
        }
        let best = greedy(raw)? as usize;
        let mut depth = 0;
        let mut sources = Vec::new();
        let mut local = vec![0.0; VOCAB];
        let mut frequency = vec![0.0; VOCAB];
        let mut transitions = 0;
        for (i, &byte) in window.iter().enumerate() {
            frequency[byte as usize] += 1.0 / window.len() as f32;
            let len = window[..i]
                .iter()
                .rev()
                .zip(window.iter().rev())
                .take(DEPTH)
                .take_while(|(a, b)| a == b)
                .count();
            if len == 0 {
                continue;
            }
            transitions += 1;
            local[byte as usize] += 1.0;
            if len > depth {
                sources.clear();
                depth = len;
            }
            if len == depth {
                let key = i.checked_sub(len + 1).map_or(VOCAB, |j| window[j] as usize);
                sources.push((byte as usize, key));
            }
        }
        for value in &mut local {
            *value /= transitions.max(1) as f32;
        }
        let mut longest = vec![0.0; VOCAB];
        let mut votes = Vec::with_capacity(sources.len());
        let weight = 1.0 / sources.len().max(1) as f32;
        for (byte, gate) in sources {
            let (output, derivative) = if self.config.topos {
                self.resonator.capture(1.0, self.gates[gate])?
            } else {
                (self.gates[gate], 1.0)
            };
            longest[byte] += output * weight;
            votes.push(Vote {
                byte,
                gate,
                sensitivity: derivative * weight,
            });
        }
        let context = [
            1.0,
            depth as f64 / DEPTH as f64,
            local[best] as f64,
            longest[best] as f64,
            frequency[best] as f64,
        ];
        let mut residual = if self.config.golden {
            let plan = self.schedule.above();
            let panels = [
                Tensor::from_vec(1, VOCAB, longest)?,
                Tensor::from_vec(1, VOCAB, local)?,
            ];
            let (mean, _, guard) = guarded_mean(&panels, plan.k, plan)?;
            for vote in &mut votes {
                vote.sensitivity *= (1.0 + guard) * 0.5;
            }
            mean.data().to_vec()
        } else {
            longest
        };
        if self.config.desire {
            let field = RepressionField::new(frequency)?;
            let weights = DesireWeights::new(0.0, 0.0, 0.0, 0.5);
            for (byte, score) in residual.iter_mut().enumerate() {
                *score -= weights.repression_cost(&field, byte);
            }
        }
        Ok(Panel {
            residual,
            votes,
            context,
            depth,
        })
    }

    fn decide(&self, panel: &Panel, raw: &[f32]) -> Result<ByteCouncilDecision> {
        // Full correction is the fixed control and the cold-start tie-break.
        let mut gain = GAINS[0];
        if self.config.blackcat {
            let mut best = f64::NEG_INFINITY;
            for (arm, level) in self.arms.iter().zip(GAINS) {
                let (score, _) = arm.try_posterior_projection(&panel.context)?;
                if score > best {
                    gain = level;
                    best = score;
                }
            }
        }
        let logits = panel.adjust(raw, gain);
        Ok(ByteCouncilDecision {
            raw_byte: greedy(raw)?,
            selected_byte: greedy(&logits)?,
            matched_bytes: panel.depth,
            matches: panel.votes.len(),
            gain,
            logits,
        })
    }

    /// Does not sample, update state or consult any other row in the batch.
    pub fn predict(&self, window: &[u8], logits: &[f32]) -> Result<ByteCouncilDecision> {
        self.decide(&self.panel(window, logits)?, logits)
    }

    /// Update on a single known continuation, never on a generated byte.
    /// All arms see the same pre-update panel. The gate objective always uses
    /// unit gain, even when the posterior has selected the no-op control.
    pub fn observe(
        &mut self,
        window: &[u8],
        logits: &[f32],
        target: u8,
    ) -> Result<ByteCouncilUpdate> {
        let panel = self.panel(window, logits)?;
        let decision = self.decide(&panel, logits)?;
        let target = target as usize;
        let (raw_nll, _) = loss(logits, target)?;
        let (selected_nll, _) = loss(&decision.logits, target)?;
        let mut next = self.clone();
        next.observations = next
            .observations
            .checked_add(1)
            .filter(|&n| n <= checkpoint::MAX_OBSERVATIONS)
            .ok_or("council observation limit")?;
        if self.config.blackcat {
            for (arm, gain) in next.arms.iter_mut().zip(GAINS) {
                let reward = log_probability_gain(logits, &panel.adjust(logits, gain), target)?;
                // The exact scalar is persisted in the posterior. Host libm
                // differences here can survive even a single observation.
                arm.try_update(&panel.context, libm::tanh(reward))?;
            }
        }
        let step = next.step_gates(&panel, &panel.adjust(logits, 1.0), target)?;
        let report = ByteCouncilUpdate {
            observations: next.observations,
            raw_byte: decision.raw_byte,
            selected_byte: decision.selected_byte,
            raw_nll,
            selected_nll,
            gain: decision.gain,
            gate_step_l2: step,
        };
        *self = next;
        Ok(report)
    }

    fn step_gates(&mut self, panel: &Panel, logits: &[f32], target: usize) -> Result<f64> {
        use st_core::ops::zspace_round::RoundtableBand;
        if panel.votes.is_empty() {
            return Ok(0.);
        }
        let terms = loss_terms(logits, target)?;
        let mut eighths = [8i32; VOCAB];
        if self.config.roundtable {
            let assignment = self.schedule.assignment(&terms.gradient)?;
            for (i, w) in eighths.iter_mut().enumerate() {
                *w = match assignment.band(i) {
                    RoundtableBand::Above => 8,
                    RoundtableBand::Here => 5,
                    RoundtableBand::Beneath => 2,
                }
            }
        }
        let mut grouped: [Vec<&Vote>; GATES] = std::array::from_fn(|_| Vec::new());
        for v in &panel.votes {
            grouped[v.gate].push(v);
        }
        let mut norm = 0.0;
        for (gate, votes) in self.gates.iter_mut().zip(grouped) {
            let Some(first) = votes.first() else { continue };
            // Multiplicity * band weight is exact in eighths. Subtract the
            // target coefficient from every class *before* weighting by p,
            // so shared target/competitor mass disappears symbolically.
            let slope = first.sensitivity;
            let mut weight = [0i32; VOCAB];
            for v in votes {
                debug_assert_eq!(v.sensitivity, slope);
                weight[v.byte] += eighths[v.byte];
            }
            let target_weight = weight[target];
            let mut sum = CompensatedSum::default();
            let mut mass = 0.;
            for (c, &p) in weight.iter_mut().zip(&terms.mass) {
                *c -= target_weight;
                let weighted = p * f64::from(*c);
                sum.add(weighted);
                mass += weighted.abs();
            }
            let step = f64::from(slope) / 16.;
            let mut next = f64::from(*gate) - step * (sum.value() / terms.total);
            let scale = f64::from(gate.abs()) + step.abs() * (mass / terms.total);
            if scale > 0. && next.abs() <= scale * 1e-6 {
                next = reward::gate_after_step(logits, terms.peak, *gate, slope, &weight)?;
            }
            if !next.is_finite() {
                return Err("non-finite byte council update".into());
            }
            let new = next.clamp(-1., 1.) as f32;
            norm += (f64::from(new) - f64::from(*gate)).powi(2);
            *gate = new;
        }
        Ok(norm.sqrt())
    }
}

impl Panel {
    fn adjust(&self, raw: &[f32], gain: f32) -> Vec<f32> {
        if gain == 0.0 {
            return raw.to_vec();
        }
        raw.iter()
            .zip(&self.residual)
            .map(|(&logit, offset)| logit + gain * offset)
            .collect()
    }
}

// log p_new(t) - log p_old(t) = -log E_old[exp(delta_i - delta_t)].
// Form the aligned shifts first. A rare target may have a finite absolute
// NLL so large that subtracting two f64 losses erases the entire reward.
fn log_probability_gain(raw: &[f32], adjusted: &[f32], target: usize) -> Result<f64> {
    let peak = f64::from(raw[greedy(raw)? as usize]);
    greedy(adjusted)?;
    // Keep both halves of the target shift until after subtracting the
    // competing shift. A rounded common offset can hide a lost advantage.
    let mut origin = CompensatedSum::default();
    origin.add(f64::from(raw[target]));
    origin.add(-f64::from(adjusted[target]));
    // Only the two partition sums are permutation invariant. Pair them by
    // rank after fixing the labelled shift so exchanged competitors cancel
    // before exponentiation instead of hiding a much smaller preference.
    let mut before_rank = raw.to_vec();
    let mut after_rank = adjusted.to_vec();
    before_rank.sort_unstable_by(f32::total_cmp);
    after_rank.sort_unstable_by(f32::total_cmp);
    // Scale numerator and denominator by the same exact power of two.
    // Cold terms may underflow individually before a representable sum.
    let scale = 2.0_f64.powi(96);
    let mut mass = CompensatedSum::default();
    let mut delta = CompensatedSum::default();
    let mut magnitude = 0.0;
    for (before, after) in before_rank.into_iter().zip(after_rank) {
        let exponent = f64::from(before) - peak;
        let weight = if exponent < -680.0 {
            libm::exp(exponent + 64.0) * (libm::exp(-64.0) * scale)
        } else {
            libm::exp(exponent) * scale
        };
        let mut relative = origin;
        relative.add(f64::from(after));
        relative.add(-f64::from(before));
        mass.add(weight);
        let shift = relative.value();
        if shift == 0.0 {
            continue;
        }
        let contribution = weight * libm::expm1(shift);
        magnitude += contribution.abs();
        delta.add(contribution);
    }
    // A small error in the rounded weights can reverse an arm's reward
    // when large contributions cancel. Replay only this ill-conditioned case.
    let ratio = if magnitude > 0.0 && delta.value().abs() <= 1e-5 * magnitude {
        reward::relative_mass_change(raw, adjusted, target, peak as f32)?
    } else {
        delta.value() / mass.value()
    };
    let gain = -libm::log1p(ratio);
    if !gain.is_finite() {
        return Err("non-finite byte council reward".into());
    }
    Ok(gain)
}

fn loss(logits: &[f32], target: usize) -> Result<(f64, Vec<f32>)> {
    let terms = loss_terms(logits, target)?;
    Ok((terms.nll, terms.gradient))
}

struct LossTerms {
    nll: f64,
    gradient: Vec<f32>,
    mass: Vec<f64>,
    total: f64,
    peak: f32,
}

// Subtract the maximum before doing any differences, including the target term.
fn loss_terms(logits: &[f32], target: usize) -> Result<LossTerms> {
    let peak_index = greedy(logits)? as usize;
    let peak = f64::from(logits[peak_index]);
    // Keep the leading unit mass out of the sum: 1 + tail may round to 1
    // while both the loss and the winning byte's gradient are still nonzero.
    let mut rest = CompensatedSum::default();
    let exp: Vec<_> = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if i == peak_index {
                1.0
            } else {
                let weight = libm::exp(f64::from(x) - peak);
                rest.add(weight);
                weight
            }
        })
        .collect();
    let mut tail = rest.value();
    if target == peak_index && tail < f64::MIN_POSITIVE * VOCAB as f64 {
        // Individual exp(-746) values underflow, but 255 of them still
        // carry a representable aggregate loss. Shift only this cold path;
        // the individual gradients are already below f32 range.
        const SHIFT: f64 = 64.0;
        let mut scaled = CompensatedSum::default();
        for (i, &x) in logits.iter().enumerate() {
            if i != peak_index {
                scaled.add(libm::exp((f64::from(x) - peak) + SHIFT));
            }
        }
        tail = scaled.value() * libm::exp(-SHIFT);
    }
    let total = 1.0 + tail;
    let nll = (peak - f64::from(logits[target])) + libm::log1p(tail);
    let gradient = exp
        .iter()
        .copied()
        .enumerate()
        .map(|(i, weight)| {
            if i != target {
                (weight / total) as f32
            } else if target == peak_index {
                (-tail / total) as f32
            } else {
                (weight / total - 1.0) as f32
            }
        })
        .collect();
    Ok(LossTerms {
        nll,
        gradient,
        mass: exp,
        total,
        peak: peak as f32,
    })
}

#[cfg(test)]
mod tests;
