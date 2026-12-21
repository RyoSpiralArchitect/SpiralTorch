//! Fit a direct successor on the same command-routed history used by inference.
use super::super::continuation::raw_score;
use super::*;
use crate::causal_lm::{span_crossover::shifted, sum::Sum};

pub struct NativeCausalLmSpanCommandFit {
    head: NativeCausalLmBoundRoleArtifact,
    gate: NativeCausalLmSpanCommandGate,
    policy: CausalLmSpanQueryPolicy,
    mode: SpanCommandMode,
    max_distance: f64,
    weights: [f32; 3],
    prompts: Vec<[u8; 32]>,
    losses: [Sum; 3],
    gradient: Sum,
    role_answers: usize,
    decisions: usize,
    moving: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanCommandFitAnswer {
    pub parent_id: String,
    pub policy_id: String,
    pub observation: CausalLmSpanQueryObservation,
    pub command: SpanCommandDecision,
    /// Greedy IDs under the actual teacher history, not a free generation.
    pub greedy_ids: Vec<usize>,
    pub nll: Vec<f64>,
    pub mean_logp_gradient: f64,
    pub moving_decisions: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSpanCommandFitReport {
    pub schema: &'static str,
    pub parent_id: String,
    pub deployed_id: String,
    pub gate_id: String,
    pub policy: CausalLmSpanQueryPolicy,
    pub mode: SpanCommandMode,
    pub answers: usize,
    pub role_answers: usize,
    pub decisions: usize,
    pub moving_decisions: usize,
    pub max_distance: f64,
    pub mean_logp_gradient: f64,
    pub parent_weight: f32,
    pub trial_weight: Option<f32>,
    pub deployed_weight: f32,
    /// Mean over answers of the mean full-vocabulary token NLL (including vetoes).
    pub before_mean_nll: f64,
    pub trial_mean_nll: Option<f64>,
    pub deployed_mean_nll: f64,
    pub status: &'static str,
}

pub struct CausalLmSpanCommandFitUpdate {
    pub report: CausalLmSpanCommandFitReport,
    pub artifact: Option<NativeCausalLmBoundRoleArtifact>,
}

fn endpoint(w: f32, distance: f64, dir: f64) -> f32 {
    let limit = f64::from(StoredSuffixReadout::LIMIT);
    let x = (f64::from(w) + dir * distance).clamp(-limit, limit) as f32;
    if !crate::causal_lm::context::keyed_readout::role::margin::inside(&[w], &[x], distance) {
        if x > w {
            x.next_down()
        } else {
            x.next_up()
        }
    } else {
        x
    }
}

struct Row {
    losses: [f64; 3],
    top: usize,
    grad: f64,
    moving: bool,
}

fn score(
    z: &mut [f32],
    target: usize,
    cols: [(usize, f64); 2],
    weights: [f32; 3],
) -> CausalLmResult<Row> {
    if target >= z.len()
        || z.iter().any(|v| !v.is_finite())
        || cols
            .iter()
            .any(|&(id, m)| id >= z.len() || !(0. ..=1.).contains(&m))
        || (cols[0].0 == cols[1].0 && cols.iter().all(|&(_, m)| m != 0.))
    {
        return Err("invalid command-fit row or successor basis".into());
    }
    let orig = cols.map(|(id, _)| z[id]);
    let moving = cols.iter().any(|&(_, m)| m != 0.);
    let mut out = Row {
        losses: [0.; 3],
        grad: 0.,
        top: 0,
        moving,
    };
    for (i, w) in weights.into_iter().enumerate() {
        if i > 0 && (!moving || w == weights[0]) {
            out.losses[i] = out.losses[0];
            continue;
        }
        for ((id, mass), base) in cols.into_iter().zip(orig) {
            if mass != 0. {
                z[id] = if w == 0. {
                    base
                } else {
                    shifted(base, f64::from(w), mass)
                };
                if !z[id].is_finite() {
                    return Err("nonfinite command-fit projection".into());
                }
            }
        }
        let r = raw_score(z, target);
        out.losses[i] = r.nll;
        if i == 0 {
            out.top = r.top;
            out.grad = cols
                .iter()
                .map(|&(id, m)| m * r.logp_at(z, target, id))
                .sum();
        }
    }
    Ok(out)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Stream supervised answers through the deployed gate. Only a single direct-logit
    /// coefficient may move; the frozen model, gate, geometry and all other terms stay fixed.
    pub fn command_successor_fit(
        &self,
        gate: &NativeCausalLmSpanCommandGate,
        policy: CausalLmSpanQueryPolicy,
        mode: SpanCommandMode,
        max_distance: f64,
    ) -> CausalLmResult<NativeCausalLmSpanCommandFit> {
        self.query_span(policy)?;
        let w = match self.span_successor() {
            Some(("addressed_logit" | "uniform_logit", w)) => w,
            _ => return Err("command fit requires a direct-logit successor".into()),
        };
        if gate.is_calibrated() {
            return Err("successor updates require the uncalibrated gate; a learned gate is pinned to its existing head".into());
        }
        if gate.base_id() != self.payload.runtime.base_model_identity
            || self
                .payload
                .suffix_readout
                .is_some_and(|s| s.successor_trust.is_some())
            || !(0. ..=f64::from(f32::MAX)).contains(&max_distance)
        {
            return Err("invalid command-fit base, gated successor, or distance".into());
        }
        Ok(NativeCausalLmSpanCommandFit {
            head: self.clone(),
            gate: gate.clone(),
            policy,
            mode,
            max_distance,
            weights: [
                w,
                endpoint(w, max_distance, -1.),
                endpoint(w, max_distance, 1.),
            ],
            prompts: Vec::new(),
            losses: [Sum::default(); 3],
            gradient: Sum::default(),
            role_answers: 0,
            decisions: 0,
            moving: 0,
        })
    }
}

pub(super) fn admit_counts(
    head: &NativeCausalLmBoundRoleArtifact,
    prefix: &NativeCausalLmBoundRolePrefix,
    policy: CausalLmSpanQueryPolicy,
    n: usize,
    k: usize,
    answers: usize,
    decisions: usize,
) -> CausalLmResult<()> {
    admit_counts_with_budget(
        head,
        prefix,
        policy,
        n,
        k,
        answers,
        decisions,
        NativeCausalLmSpanCommandFit::DEFAULT_VOCAB_SCORES,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn admit_counts_with_budget(
    head: &NativeCausalLmBoundRoleArtifact,
    prefix: &NativeCausalLmBoundRolePrefix,
    policy: CausalLmSpanQueryPolicy,
    n: usize,
    k: usize,
    answers: usize,
    decisions: usize,
    max_vocab_scores: usize,
) -> CausalLmResult<()> {
    head.admit_command_work(k, answers, decisions, max_vocab_scores)?;
    head.span_query_input_count(prefix, n, policy, k)?;
    Ok(())
}

impl NativeCausalLmBoundRoleArtifact {
    pub(in crate::causal_lm) fn admit_command_work(
        &self,
        k: usize,
        answers: usize,
        decisions: usize,
        max_vocab_scores: usize,
    ) -> CausalLmResult<()> {
        if !(1..=NativeCausalLmSpanCommandFit::MAX_ANSWER).contains(&k)
            || answers >= 128
            || decisions.checked_add(k).is_none_or(|d| {
                d > 512
                    || self
                        .payload
                        .runtime
                        .vocabulary
                        .checked_mul(d)
                        .is_none_or(|v| v > max_vocab_scores)
            })
        {
            return Err("command-fit answer or vocabulary work budget exceeded".into());
        }
        Ok(())
    }
}

pub(super) fn check_ids(
    head: &NativeCausalLmBoundRoleArtifact,
    policy: CausalLmSpanQueryPolicy,
    suffix: &[usize],
    targets: &[usize],
) -> CausalLmResult<()> {
    let (_, prior) = targets.split_last().ok_or("command-fit answer is empty")?;
    if suffix
        .iter()
        .chain(targets)
        .any(|&id| id >= head.payload.runtime.vocabulary)
        || prior.contains(&head.query_span(policy)?.delimiter)
    {
        return Err("invalid command-fit token or target after delimiter".into());
    }
    Ok(())
}

impl NativeCausalLmSpanCommandFit {
    pub const MAX_ANSWER: usize = 32;
    pub(crate) const DEFAULT_VOCAB_SCORES: usize = 1 << 22;
    /// Check sizes before a binding copies token IDs. No KV or vocabulary rows are retained between calls.
    pub fn input_counts(
        &self,
        prefix: &NativeCausalLmBoundRolePrefix,
        n: usize,
        k: usize,
    ) -> CausalLmResult<()> {
        admit_counts(
            &self.head,
            prefix,
            self.policy,
            n,
            k,
            self.prompts.len(),
            self.decisions,
        )
    }

    /// Targets are never used for routing or for their own readout. A failed answer
    /// contributes nothing. Out-of-source targets and truncated answers are valid.
    pub fn add_answer(
        &mut self,
        prefix: &NativeCausalLmBoundRolePrefix,
        suffix: &[usize],
        targets: &[usize],
    ) -> CausalLmResult<CausalLmSpanCommandFitAnswer> {
        let k = targets.len();
        self.input_counts(prefix, suffix.len(), k)?;
        check_ids(&self.head, self.policy, suffix, targets)?;
        let key = prefix.physical_query_digest(suffix);
        if self.prompts.contains(&key) {
            return Err("duplicate physical command-fit prompt".into());
        }
        let mut cur = self.head.command_query_generator(
            &self.gate,
            self.mode,
            prefix,
            suffix,
            self.policy,
            k,
        )?;
        let mut losses = [Sum::default(); 3];
        let mut grad = Sum::default();
        let mut moving = 0;
        let mut nll = Vec::with_capacity(k);
        let mut greedy_ids = Vec::with_capacity(k);
        for &id in targets {
            let (mut z, cols) = match &mut cur.cursor {
                Cursor::Located(g) => g.teacher_direct_row(id)?,
                Cursor::Base(b) => (b.teacher_row(id)?, [(0, 0.); 2]),
            };
            let s = score(z.data_mut(), id, cols, self.weights)?;
            for (sum, n) in losses.iter_mut().zip(s.losses) {
                sum.add(n);
            }
            grad.add(s.grad);
            moving += usize::from(s.moving);
            nll.push(s.losses[0]);
            greedy_ids.push(s.top);
        }
        let command = cur.command.ok_or("missing deployed command decision")?;
        self.prompts.try_reserve(1)?;
        self.prompts.push(key);
        for (sum, total) in self.losses.iter_mut().zip(losses) {
            sum.add(total.mean(k as u64));
        }
        let mean_logp_gradient = grad.mean(k as u64);
        self.gradient.add(mean_logp_gradient);
        self.decisions += k;
        self.role_answers += usize::from(command.allow_role);
        self.moving += moving;
        Ok(CausalLmSpanCommandFitAnswer {
            parent_id: cur.parent_id,
            policy_id: cur.policy_id,
            observation: cur.observation,
            command,
            nll,
            greedy_ids,
            mean_logp_gradient,
            moving_decisions: moving,
        })
    }

    /// Take the signed endpoint picked by the parent gradient, only on a strict
    /// decrease of measured NLL at the actual representable coefficient. No search.
    pub fn propose_step(&self) -> CausalLmResult<CausalLmSpanCommandFitUpdate> {
        let n = self.prompts.len() as u64;
        if n == 0 {
            return Err("command-fit batch is empty".into());
        }
        let grad = self.gradient.mean(n);
        let losses = self.losses.map(|s| s.mean(n));
        let w = self.weights[0];
        let i = if grad > 0. { 2 } else { 1 };
        let trial = self.moving != 0 && grad != 0. && w != self.weights[i];
        let accept = trial && losses[i] < losses[0];
        let artifact = if accept {
            let mut p = self.head.payload.clone();
            p.suffix_readout
                .as_mut()
                .and_then(|s| s.successor.as_mut())
                .ok_or("missing direct successor")?
                .set_weight(self.weights[i]);
            Some(NativeCausalLmBoundRoleArtifact::admit(p)?)
        } else {
            None
        };
        let parent_id = self.head.artifact_id().to_owned();
        let report = CausalLmSpanCommandFitReport {
            schema: "spiraltorch.command_successor_fit.v1",
            deployed_id: artifact
                .as_ref()
                .map_or(self.head.artifact_id(), |a| a.artifact_id())
                .to_owned(),
            parent_id,
            gate_id: self.gate.gate_id().to_owned(),
            policy: self.policy,
            mode: self.mode,
            answers: n as usize,
            role_answers: self.role_answers,
            decisions: self.decisions,
            moving_decisions: self.moving,
            max_distance: self.max_distance,
            mean_logp_gradient: grad,
            parent_weight: w,
            trial_weight: trial.then_some(self.weights[i]),
            deployed_weight: if accept { self.weights[i] } else { w },
            before_mean_nll: losses[0],
            trial_mean_nll: trial.then_some(losses[i]),
            deployed_mean_nll: if accept { losses[i] } else { losses[0] },
            status: if self.moving == 0 {
                "no_active_successor"
            } else if !trial {
                "stationary"
            } else if accept {
                "accepted"
            } else {
                "no_measured_gain"
            },
        };
        Ok(CausalLmSpanCommandFitUpdate { report, artifact })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn includes_outside_target_and_respects_exact_logit_rounding() {
        let row = [1., 2., -1.];
        let c = [(0, 0.75), (1, 0.25)];
        for id in [0, 1, 2] {
            let d = 1. / 1024.;
            let r = score(&mut row.clone(), id, c, [0., -d, d]).unwrap();
            assert!((r.grad - (r.losses[1] - r.losses[2]) / (2. * f64::from(d))).abs() < 1e-7);
            if id == 2 {
                assert!(r.grad < 0. && r.losses[1] < r.losses[0]);
            }
        }
        let same = score(&mut row.clone(), 0, [(0, 1.), (0, 0.)], [2., 0., 4.]).unwrap();
        assert_eq!(same.losses[0], raw_score(&[3., 2., -1.], 0).nll);
        assert_eq!(same.losses[1], raw_score(&row, 0).nll);
        let flat = score(&mut row.clone(), 2, [(0, 0.); 2], [4., 3., 5.]).unwrap();
        assert_eq!(flat.losses, [flat.losses[0]; 3]);
        assert_eq!(flat.grad, 0.);
        let saturated = score(&mut [50., 0.], 0, [(0, 1.), (0, 0.)], [0., -1., 1.]).unwrap();
        assert!(saturated.grad > 0. && saturated.losses[2] < saturated.losses[0]);
    }
    #[test]
    fn rounded_scalar_is_inside_the_requested_ball_and_limits() {
        let small = 2_f32.powi(-60);
        assert_eq!(endpoint(-small, 1., 1.), 1_f32.next_down());
        assert_eq!(endpoint(small, 1., -1.), (-1_f32).next_up());
        for w in [-64f32, -1., 0., 1., 64.] {
            for d in [0., 1e-48, 7e-8, 1., 63.99, 1e30] {
                for dir in [-1., 1.] {
                    let t = endpoint(w, d, dir);
                    assert!((f64::from(t) - f64::from(w)).abs() <= d);
                    assert!(t.abs() <= 64. && (f64::from(t) - f64::from(w)) * dir >= 0.);
                }
            }
        }
    }
}
