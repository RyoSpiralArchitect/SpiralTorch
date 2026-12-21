// SPDX-License-Identifier: AGPL-3.0-or-later
//! Attenuate a frozen attention readout on trusted, disjoint cue pairs.
use super::*;

impl QueryGeometryBlend {
    /// Return a new head, keeping both maps and only shrinking the final gain.
    /// Use trusted matched rows separate from fitting and evaluation. Unless
    /// both aggregate losses improve over the unmodified blend on these rows,
    /// the returned gain is zero. This does not certify performance on new rows.
    pub fn calibrate_matched_binding_attention(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        self.calibrated_head(ids, shape, targets, pairs, cue, parameters, None)
    }

    /// Calibrate a matched head and its item offsets in one decoder pass.
    /// Use trusted, disjoint rows from the same model and ordered pair set
    /// as the fit. Neither the calibration labels nor prompts are retained.
    pub fn calibrate_binding_readout(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
    ) -> CausalLmResult<QueryBindingReadout> {
        if pairs.len() > MAX_VALUES {
            return Err("binding readout exceeds pair budget".into());
        }
        let mut offsets = vec![0.; pairs.len() / 2];
        let head = self.calibrated_head(
            ids,
            shape,
            targets,
            pairs,
            cue,
            parameters,
            Some(&mut offsets),
        )?;
        QueryBindingReadout::new(self, pairs.to_vec(), head, offsets)
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrated_head(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
        offsets: Option<&mut [f32]>,
    ) -> CausalLmResult<Vec<f32>> {
        self.check_attention_parameters(parameters)?;
        let items = self.matched_items(ids, shape, targets, pairs, cue)?;
        let (mut logits, features) = self.attention_batch(ids, shape, pairs, cue)?;
        let scan = self.attention_scan(shape, pairs, cue, &features)?;
        let mut head = parameters.to_vec();
        let (gain, maps) = head.split_last_mut().ok_or("missing attention gain")?;
        if *gain > 0. {
            let (_, support) = scan.attend(shape[0], maps);
            *gain =
                scan.trusted_gain(logits.data_mut(), targets, &items, &support, *gain, offsets)?;
        }
        Ok(head)
    }
}

impl Scan<'_> {
    fn trusted_gain(
        &self,
        logits: &mut [f32],
        targets: &[usize],
        items: &[[usize; 2]],
        support: &[f32],
        cap: f32,
        offsets: Option<&mut [f32]>,
    ) -> CausalLmResult<f32> {
        // Both ideal objectives are convex along the same frozen ray.
        // Stop at the first optimum, never reversing or enlarging the head.
        let masses = self.assignment_masses(logits, targets);
        let limit = self.assignment_gain(masses, items, support, cap);
        if limit == 0. {
            return Ok(0.);
        }
        let gain = self.token_gain(logits, targets, support, limit)?;
        if gain == 0. {
            return Ok(0.);
        }

        // Test the actual f32 read, not only the real-valued line search.
        // Reuse the calibration pass's private logit buffer; no decoder replay.
        let cols = self.queries.cols;
        let before = losses(cols, logits, targets)?;
        let pairs = self.queries.pairs;
        let prior = offsets.map(|out| (out, prior::direction(cols, logits, pairs)));
        self.apply_support(logits, support, gain)?;
        let after = losses(cols, logits, targets)?;
        if !improves(before, after) {
            return Ok(0.);
        }
        if let Some((out, d)) = prior {
            let fitted =
                prior::fit_accepted(cols, logits, targets, pairs, items, &d, [before, after])?;
            out.copy_from_slice(&fitted);
        }
        Ok(gain)
    }
}

pub(super) fn improves<const N: usize>(before: [f64; N], after: [f64; N]) -> bool {
    before
        .into_iter()
        .zip(after)
        .all(|(old, new)| old - new > 32. * f64::EPSILON * old)
}

pub(super) fn losses(cols: usize, logits: &[f32], targets: &[usize]) -> CausalLmResult<[f64; 2]> {
    let mut assignment = sum::Sum::default();
    let mut token = sum::Sum::default();
    for (z, &ids) in logits
        .chunks_exact(2 * cols)
        .zip(targets.as_chunks::<2>().0)
    {
        let d = margin(z, cols, ids);
        assignment.add((-d).max(0.) + (-d.abs()).exp().ln_1p());
        for (row, id) in z.chunks_exact(cols).zip(ids) {
            token.add(TargetClassScore::from_logits(row, id)?.nll);
        }
    }
    Ok([assignment.value(), token.value()])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan() -> Scan<'static> {
        Scan {
            queries: Binding {
                width: 1,
                dim: 1,
                cols: 6,
                pairs: &[[0, 1], [2, 3], [4, 5]],
                features: &[],
            },
            cues: &[],
            steps: 3,
            cue: 0,
        }
    }

    #[test]
    fn only_a_joint_improvement_can_activate_the_readout() -> CausalLmResult<()> {
        let scan = scan();
        let labels = [0, 2];
        let items = [[0, 1]];
        let assignment_only = [0.5, 0., 1.5, 0., 0.5, 1.5];
        let token_only = [0., 0.5, -1.5, 0.5, 0., -1.5];
        let logits = [0.; 12];
        for (s, switch) in [(assignment_only, true), (token_only, false)] {
            let a = scan.assignment_gain(scan.assignment_masses(&logits, &labels), &items, &s, 8.);
            let t = scan.token_gain(&logits, &labels, &s, 8.)?;
            assert_eq!(a > 0., switch);
            assert_eq!(t > 0., !switch);
            assert_eq!(
                scan.trusted_gain(&mut [0.; 12], &labels, &items, &s, 8., None)?,
                0.
            );
        }
        let support = [0.5, 0., 0., 0., 0.5, 0.];
        let mut high = [64.; 12];
        assert_eq!(
            scan.trusted_gain(&mut high, &labels, &items, &support, 1e-8, None)?,
            0.
        );
        assert_eq!(high, [64.; 12]);
        Ok(())
    }

    #[test]
    fn gain_stops_at_the_first_optimum_or_the_input_cap() -> CausalLmResult<()> {
        let scan = scan();
        // Token CE stops when exp(0.75 * g) = 2, while assignment CE
        // improves all the way to the cap.
        let support = [0.5, 0., 0.75, 0., 0.5, 0.75];
        for (cap, want) in [(8., 2f64.ln() / 0.75), (0.125, 0.125)] {
            let gain = scan.trusted_gain(&mut [0.; 12], &[0, 2], &[[0, 1]], &support, cap, None)?;
            assert!((f64::from(gain) - want).abs() < 1e-7);
        }
        // Three consistent and one contradictory assignment. For margin
        // slope 2 the assignment optimum is log(3)/2, before the token one.
        let s = [0.5, -0.5, 0., -0.5, 0.5, 0.].repeat(4);
        let labels = [0, 2, 0, 2, 0, 2, 2, 0];
        let items = [[0, 1], [0, 1], [0, 1], [1, 0]];
        let gain = scan.trusted_gain(&mut [0.; 48], &labels, &items, &s, 8., None)?;
        assert!((f64::from(gain) - 3f64.ln() / 2.).abs() < 1e-7);
        assert!(scan.token_gain(&[0.; 48], &labels, &s, 8.)? > gain);
        Ok(())
    }
}
