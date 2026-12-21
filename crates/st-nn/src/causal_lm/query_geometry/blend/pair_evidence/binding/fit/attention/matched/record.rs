// SPDX-License-Identifier: AGPL-3.0-or-later
//! Transfer odds between two mentioned items, never the rest of the vocabulary.
use super::calibration::{improves, losses};
use super::*;
mod alias;

type Items = [[usize; 2]; 2];

fn mentions(pairs: &[[usize; 2]], ids: &[usize], first: usize, span: usize) -> Option<Items> {
    let lookup = |id| pairs.iter().find(|p| p.contains(&id)).copied();
    let left = lookup(ids[first])?;
    let right = lookup(ids[first + span])?;
    (left != right).then_some([left, right])
}

fn transfer(row: &mut [f32], items: &Items, delta: f32, gain: f32) -> CausalLmResult<()> {
    if delta != 0. {
        shift_pairs(items, row, &[delta, -delta], 0.5 * f64::from(gain))?;
    }
    Ok(())
}

impl QueryBindingReadout {
    pub(in crate::causal_lm::query_geometry::blend) fn apply_record_contrast(
        &self,
        logits: &mut Tensor,
        ids: &[usize],
        offset: usize,
        deltas: &[f32],
        gain: f32,
    ) -> CausalLmResult<()> {
        let [start, span] = self.cue_swap().ok_or("missing record layout")?;
        let (rows, cols) = logits.shape();
        let pairs = self.pairs().as_chunks::<2>().0;
        for ((z, x), &delta) in logits
            .data_mut()
            .chunks_exact_mut(cols)
            .zip(ids.chunks_exact(ids.len() / rows))
            .zip(deltas)
        {
            // Missing or duplicate items at inference carry no usable contrast.
            if let Some(items) = mentions(pairs, x, start + offset, span) {
                transfer(z, &items, delta, gain)?;
            }
        }
        Ok(())
    }

    pub(in crate::causal_lm::query_geometry::blend) fn fit_record_gain(
        &self,
        logits: &mut Tensor,
        ids: &[usize],
        targets: &[usize],
        offset: usize,
        deltas: &[f32],
    ) -> CausalLmResult<f32> {
        let [start, span] = self.cue_swap().ok_or("missing record layout")?;
        let (rows, cols) = logits.shape();
        let pairs = self.pairs().as_chunks::<2>().0;
        let mut terms = Vec::with_capacity(2 * rows);
        for (((z, x), target), &delta) in logits
            .data()
            .chunks_exact(cols)
            .zip(ids.chunks_exact(ids.len() / rows))
            .zip(targets)
            .zip(deltas)
        {
            let items = mentions(pairs, x, start + offset, span)
                .ok_or("expected two distinct known items at the record offset")?;
            // With fixed mass on these four tokens the CE derivative depends
            // only on their two masses and the wrong-minus-right log odds.
            let d = if items[0].contains(target) {
                [0., -f64::from(delta)]
            } else if items[1].contains(target) {
                [f64::from(delta), 0.]
            } else {
                return Err("target not named in either record".into());
            };
            terms.extend(pair_masses(&items, z).zip(d));
        }
        let gain = solve(&terms, 2, 0., 8.) as f32;
        if gain == 0. {
            return Ok(0.);
        }
        let before = losses(cols, logits.data(), targets)?;
        self.apply_record_contrast(logits, ids, offset, deltas, gain)?;
        let after = losses(cols, logits.data(), targets)?;
        Ok(if improves(before, after) { gain } else { 0. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_can_reverse_a_mistake_without_touching_other_items() -> CausalLmResult<()> {
        let items = [[3, 5], [2, 0]];
        let original = [0.5, 1., 1., -0.5, 0., -1., 2.];
        let mut z = original;
        transfer(&mut z, &items, 0.75, 4.)?;
        assert!(z[3] > z[2]);
        for [a, b] in items {
            assert!(((z[a] - z[b]) - (original[a] - original[b])).abs() < 1e-6);
        }
        for i in [1, 4, 6] {
            assert_eq!(z[i], original[i]);
        }
        let mass = |v: &[f32]| v.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
        assert!((mass(&z) - mass(&original)).abs() < 1e-6);
        let mut reverse = original;
        transfer(&mut reverse, &[items[1], items[0]], -0.75, 4.)?;
        assert_eq!(z, reverse);
        transfer(&mut z, &items, 0., 8.)?;
        assert_eq!(z, reverse);
        assert!(transfer(&mut [1e10; 7], &items, 1., 8.).is_err());
        assert_eq!(mentions(&items, &[5, 0], 0, 1), Some(items));
        assert_eq!(mentions(&items, &[3, 5], 0, 1), None);
        assert_eq!(mentions(&items, &[3, 6], 0, 1), None);
        Ok(())
    }
}
