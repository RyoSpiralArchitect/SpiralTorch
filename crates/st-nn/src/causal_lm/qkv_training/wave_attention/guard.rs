// SPDX-License-Identifier: AGPL-3.0-or-later
//! One geometry-only proposal. Accept it only after reading both prompts
//! at the actual f32 endpoint. The control does not supply a gradient.
use super::*;
use st_kernel_contracts::fisher_rao::chart_distance;

#[derive(Clone, Copy, Debug)]
pub struct CausalLmWavePair<'a> {
    pub ids: &'a [usize],
    pub target: usize,
    pub alternative: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CausalLmWaveGuard<'a> {
    /// Nonempty, strictly increasing, zero-based attention head indices.
    pub heads: &'a [usize],
    pub geometry_rate: f32,
    /// Require a strictly positive gain even when the lower bound is zero.
    pub min_gain: f64,
    pub max_margin_drop: f64,
    /// Zero means all control logits must be bit-identical.
    pub max_fisher_rao: f64,
}

impl<'a> CausalLmWaveGuard<'a> {
    /// Validate numeric controls before narrowing a client's learning rate.
    pub fn checked(
        heads: &'a [usize],
        rate: f64,
        min_gain: f64,
        max_margin_drop: f64,
        max_fisher_rao: f64,
    ) -> CausalLmResult<Self> {
        let (geometry_rate, _) = NativeCausalLmWaveAttention::checked_controls(rate, 0., 0.)?;
        let guard = Self {
            heads,
            geometry_rate,
            min_gain,
            max_margin_drop,
            max_fisher_rao,
        };
        guard.validate(usize::MAX)?;
        Ok(guard)
    }

    fn validate(&self, count: usize) -> CausalLmResult<()> {
        if !(1..=count).contains(&self.heads.len())
            || self.heads.last().is_some_and(|&i| i >= count)
            || self.heads.windows(2).any(|s| s[0] >= s[1])
            || !self.geometry_rate.is_finite()
            || self.geometry_rate <= 0.
            || [self.min_gain, self.max_margin_drop, self.max_fisher_rao]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("invalid wave head selection or guard bounds".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmWaveDecision {
    pub accepted: bool,
    pub geometry_steps: u32,
    pub qkv_steps: u32,
    pub heads: Vec<usize>,
    /// Candidate scores are shown even for a rejected step.
    pub edit_before: CausalLmTokenContrast,
    pub edit_candidate: CausalLmTokenContrast,
    pub control_before: CausalLmTokenContrast,
    pub control_candidate: CausalLmTokenContrast,
    pub edit_gain: f64,
    pub control_change: f64,
    pub control_fisher_rao: f64,
    pub control_logits_identical: bool,
    pub edit_improved: bool,
    pub control_margin_kept: bool,
    pub control_order_kept: bool,
    pub control_greedy_kept: bool,
    pub control_distribution_kept: bool,
}

impl CausalLmWavePair<'_> {
    fn read(self, logits: &Tensor) -> CausalLmTokenContrast {
        NativeCausalLm::contrast_row(logits.data(), self.ids.len(), self.target, self.alternative)
    }
}

// Preserve the sign of a threshold comparison even if adding the two
// largest logits first would hide a smaller change. Use the same
// expansion as the margin in the public Atlas report.
pub(super) fn relative_gain(
    before: CausalLmTokenContrast,
    after: CausalLmTokenContrast,
    threshold: f64,
) -> f64 {
    let mut sum = LogitSum::default();
    for x in [
        after.target_logit,
        -after.alternative_logit,
        -before.target_logit,
        before.alternative_logit,
        -threshold,
    ] {
        sum.add(x);
    }
    sum.total()
}

#[test]
fn reported_delta_retains_a_term_smaller_than_half_an_ulp() {
    let read = |logits: [f32; 2]| NativeCausalLm::contrast_row(&logits, 1, 0, 1);
    let before = read([-2f32.powi(-110), 0.]);
    let after = read([1., -2f32.powi(-53)]);
    let next = 1f64.next_up();
    assert_eq!(relative_gain(before, after, 0.), next);
    assert_eq!(relative_gain(after, before, 0.), -next);
    assert!(relative_gain(before, after, next) < 0.);
    assert!(relative_gain(before, after, 1.) > 0.);
}

impl NativeCausalLmWaveAttention {
    pub fn head_count(&self) -> usize {
        self.weights.shape().0
    }

    /// Check combined *forward* budgets before forming the gradient. This
    /// counts the indexed objective and two deployment reads per prompt.
    pub(super) fn admit_guard(
        &self,
        edit: CausalLmWavePair<'_>,
        control: CausalLmWavePair<'_>,
        policy: CausalLmWaveGuard<'_>,
    ) -> CausalLmResult<()> {
        let m = &self.qkv.model;
        policy.validate(self.head_count())?;
        if m.config.vocabulary > 1 << 20 {
            return Err("wave guard exceeds distribution comparison budget".into());
        }
        self.indexed_input_count(edit.ids.len(), edit.target, edit.alternative)?;
        m.check_contrast_candidates(control.target, control.alternative)?;
        let mut left = m.limits.max_attention_pairs;
        for (pair, training) in [(edit, true), (control, false)] {
            let shape = [1, pair.ids.len()];
            self.input_count(shape, true)?;
            let blocks = m
                .config
                .layers
                .checked_mul(if training { 3 } else { 2 })
                .and_then(|n| n.checked_sub(self.qkv.layer))
                .ok_or("wave guard block count overflow")?;
            left -=
                m.attention_pairs_through(shape, blocks, left, "wave guard total attention pairs")?;
        }
        m.logit_count(5)?;
        // The edit builds its field before backpropagation. Check the
        // control now too, without retaining its symbols across the edit.
        self.config.visit_symbols(control.ids, |_| {})?;
        Ok(())
    }

    // The two scores differ only in the selected coefficients. Reuse
    // both the prefix entering this block and the causal feature field.
    fn read_proposal(
        &self,
        pair: CausalLmWavePair<'_>,
        next: &Tensor,
    ) -> CausalLmResult<(Tensor, Tensor)> {
        let m = &self.qkv.model;
        let layer = self.qkv.layer;
        let shape = [1, pair.ids.len()];
        let mut field = self.field(pair.ids, shape)?;
        let prefix = m.forward_blocks(m.embed(pair.ids, shape)?, shape, 0..layer)?;
        let score = |input, bias: &Tensor| {
            let hidden = m.routed_suffix(
                shape,
                layer,
                input,
                decoder::PairBias::Fixed(Some(bias.data())),
                None,
            )?;
            m.logits_from_hidden(hidden, shape, true)
        };
        let before = score(prefix.clone(), &field.bias)?;
        field.reweight(&self.config, next, self.config.active)?;
        let after = score(prefix, &field.bias)?;
        Ok((before, after))
    }

    /// One attempt. No parameter or optimizer state is changed unless all
    /// gates hold. A decision about these two contexts is not a guarantee
    /// on other contexts or on future sampled tokens.
    pub fn step_guarded_indexed(
        &mut self,
        edit: CausalLmWavePair<'_>,
        control: CausalLmWavePair<'_>,
        policy: CausalLmWaveGuard<'_>,
    ) -> CausalLmResult<CausalLmWaveDecision> {
        self.admit_guard(edit, control, policy)?;
        let g = self.indexed_gradients(edit.ids, edit.target, edit.alternative)?;
        self.apply_guarded_gradient(edit, control, policy, g)
    }

    pub(super) fn apply_guarded_gradient(
        &mut self,
        edit: CausalLmWavePair<'_>,
        control: CausalLmWavePair<'_>,
        policy: CausalLmWaveGuard<'_>,
        g: CausalLmWaveGradient,
    ) -> CausalLmResult<CausalLmWaveDecision> {
        let (clock, next) =
            self.geometry_proposal(&g.geometry, policy.geometry_rate, Some(policy.heads))?;
        let trained = g.contrast;
        drop(g);
        let (edit_before, edit_candidate) = {
            let (before, after) = self.read_proposal(edit, &next)?;
            (edit.read(&before), edit.read(&after))
        };
        if trained != Some(edit_before) {
            return Err("wave indexed gradient and deployed contrast disagree".into());
        }
        let (before, after) = self.read_proposal(control, &next)?;
        let decision = self.assess_proposal(
            policy,
            clock,
            [edit_before, edit_candidate],
            control,
            [&before, &after],
        )?;
        if decision.accepted {
            self.geometry_steps = clock;
            self.weights = next;
        }
        Ok(decision)
    }

    pub(super) fn assess_proposal(
        &self,
        policy: CausalLmWaveGuard<'_>,
        clock: u32,
        [edit_before, edit_candidate]: [CausalLmTokenContrast; 2],
        control: CausalLmWavePair<'_>,
        [before, after]: [&Tensor; 2],
    ) -> CausalLmResult<CausalLmWaveDecision> {
        let control_before = control.read(before);
        let control_candidate = control.read(after);
        let edit_gain = relative_gain(edit_before, edit_candidate, 0.);
        let control_change = relative_gain(control_before, control_candidate, 0.);
        let control_fisher_rao = chart_distance(before.data(), after.data())?;
        let control_logits_identical = before
            .data()
            .iter()
            .zip(after.data())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let edit_improved =
            edit_gain > 0. && relative_gain(edit_before, edit_candidate, policy.min_gain) >= 0.;
        let control_margin_kept =
            relative_gain(control_before, control_candidate, -policy.max_margin_drop) >= 0.;
        let order = |r: CausalLmTokenContrast| r.target_logit.partial_cmp(&r.alternative_logit);
        let control_order_kept = order(control_before) == order(control_candidate);
        let control_greedy_kept = control_before.greedy_id == control_candidate.greedy_id;
        let control_distribution_kept = if policy.max_fisher_rao == 0. {
            control_logits_identical
        } else {
            control_fisher_rao <= policy.max_fisher_rao
        };
        let accepted = edit_improved
            && control_margin_kept
            && control_order_kept
            && control_greedy_kept
            && control_distribution_kept;
        Ok(CausalLmWaveDecision {
            accepted,
            heads: policy.heads.to_vec(),
            geometry_steps: if accepted { clock } else { self.geometry_steps },
            qkv_steps: self.qkv.steps(),
            edit_before,
            edit_candidate,
            control_before,
            control_candidate,
            edit_gain,
            control_change,
            control_fisher_rao,
            control_logits_identical,
            edit_improved,
            control_margin_kept,
            control_order_kept,
            control_greedy_kept,
            control_distribution_kept,
        })
    }
}
