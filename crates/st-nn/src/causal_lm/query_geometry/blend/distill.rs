// SPDX-License-Identifier: AGPL-3.0-or-later
//! Last-prompt distillation through a single blend. The teacher is detached.
use super::*;
use st_tensor::Layout;

impl QueryGeometryBlend {
    /// Bound both input snapshots and the training tape before a binding copies data.
    pub fn distill_input_counts(&self, shape: [usize; 2]) -> CausalLmResult<(usize, usize)> {
        let ids = self.input_count(shape, true)?;
        let first = &self.experts[0];
        first
            .model
            .router_checkpoints(first.config.layer, shape, 1)?;
        Ok((ids, self.pair_mass_logit_count(shape[0])?))
    }

    /// Mean KL(teacher || student) over the last position of each full prompt.
    /// Supply detached raw logits [batch, vocabulary], not probabilities or
    /// answer IDs. Gradients affect only this blend's selector parameters.
    pub fn distill_loss_gradients(
        &self,
        prompts: &[usize],
        shape: [usize; 2],
        teacher_logits: &[f32],
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        let (ids, n) = self.distill_input_counts(shape)?;
        let vocab = self.experts[0].model.config.vocabulary;
        if prompts.len() != ids || prompts.iter().any(|&id| id >= vocab) {
            return Err("invalid distillation prompt IDs".into());
        }
        if teacher_logits.len() != n || !teacher_logits.iter().all(|x| x.is_finite()) {
            return Err("expected one finite teacher logit row per prompt".into());
        }
        let [rows, steps] = shape;
        // Unlike shifted CE, there is no answer column to remove. The custom
        // objective consumes the selected logits directly, never token labels.
        let window = PreparedCausalWindow {
            input: prompts.to_vec(),
            labels: Vec::new(),
            shape,
            window_shape: shape,
            target_tokens: rows,
            selected_rows: (steps > 1).then(|| (1..=rows).map(|r| r * steps - 1).collect()),
            objective: Default::default(),
            competition: None,
            repetition: None,
        };
        self.backward(window, BlendTarget::Teacher(teacher_logits))
    }
}

// Keep the peak separate: adding a log partition to a large offset can
// erase even log(2). Exclude exactly one peak to keep tiny tails in ln_1p.
fn normalizer(row: &[f32]) -> (f64, f64) {
    let mut peak = 0;
    for i in 1..row.len() {
        if row[i] > row[peak] {
            peak = i;
        }
    }
    let max = f64::from(row[peak]);
    let mut tail = sum::Sum::default();
    for (i, &value) in row.iter().enumerate() {
        if i != peak {
            tail.add((f64::from(value) - max).exp());
        }
    }
    (max, tail.value().ln_1p())
}

pub(super) fn loss_seed(student: &Tensor, teacher: &[f32]) -> CausalLmResult<(f32, Tensor)> {
    let (rows, cols) = student.shape();
    let student = student.to_layout(Layout::RowMajor)?;
    if teacher.len() != student.data().len() || !student.data().iter().all(|z| z.is_finite()) {
        return Err("invalid distillation logit rows".into());
    }
    let mut seed = Tensor::zeros(rows, cols)?;
    let mut total = sum::Sum::default();
    for ((s, t), out) in student
        .data()
        .chunks_exact(cols)
        .zip(teacher.chunks_exact(cols))
        .zip(seed.data_mut().chunks_exact_mut(cols))
    {
        let (sm, sz) = normalizer(s);
        let (tm, tz) = normalizer(t);
        for ((&x, &y), d) in s.iter().zip(t).zip(out) {
            let log_q = (f64::from(x) - sm) - sz;
            let log_p = (f64::from(y) - tm) - tz;
            let gap = log_p - log_q;
            // Sum p*log(p/q) + q - p, nonnegative per entry. Form q-p
            // using the larger probability, so saturated rows retain signal.
            let delta = if gap >= 0. {
                log_p.exp() * (-gap).exp_m1()
            } else {
                -log_q.exp() * gap.exp_m1()
            };
            total.add((log_p.exp() * gap + delta).max(0.));
            *d = (delta / rows as f64) as f32;
        }
    }
    let loss = (total.value() / rows as f64) as f32;
    if !loss.is_finite() {
        return Err("distillation loss overflow".into());
    }
    Ok((loss, seed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl_handles_ties_offsets_and_saturation() -> CausalLmResult<()> {
        let huge = Tensor::from_vec(1, 2, vec![f32::MAX; 2])?;
        let (loss, seed) = loss_seed(&huge, &[1., 1.])?;
        assert_eq!(loss, 0.);
        assert_eq!(seed.data(), &[0., 0.]);
        let (loss, seed) = loss_seed(&huge, &[1000., -1000.])?;
        assert_eq!(loss, std::f32::consts::LN_2);
        assert_eq!(seed.data(), &[-0.5, 0.5]);
        let saturated = Tensor::from_vec(1, 2, vec![50., 0.])?;
        let (loss, seed) = loss_seed(&saturated, &[100., 0.])?;
        assert!(loss > 0. && seed.data()[0] < 0.);
        assert_eq!(seed.data()[0], -seed.data()[1]);
        let opposite = Tensor::from_vec(1, 2, vec![f32::MAX, -f32::MAX])?;
        assert!(loss_seed(&opposite, &[-f32::MAX, f32::MAX]).is_err());
        Ok(())
    }
}
