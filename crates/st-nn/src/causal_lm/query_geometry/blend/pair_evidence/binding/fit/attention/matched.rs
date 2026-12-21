// SPDX-License-Identifier: AGPL-3.0-or-later
//! Conditional likelihood of the observed assignment versus swapping two answers.
use super::*;
mod calibration;
mod prior;
mod record;

impl QueryGeometryBlend {
    /// Fit a binding head on adjacent pairs of prompts that differ only at
    /// the cue. Each row has one target token; the two targets must belong
    /// to different items. The returned head also works on single prefixes.
    pub fn fit_matched_binding_attention(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<Vec<f32>> {
        let items = self.matched_items(ids, shape, targets, pairs, cue)?;
        let (logits, features) = self.attention_batch(ids, shape, pairs, cue)?;
        let scan = self.attention_scan(shape, pairs, cue, &features)?;
        Ok(scan.fit_matched(logits.data(), targets, &items))
    }

    pub(in crate::causal_lm::query_geometry::blend) fn matched_items(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<Vec<[usize; 2]>> {
        let [rows, steps] = shape;
        self.scan_plan(shape, pairs, cue)?;
        if !rows.is_multiple_of(2)
            || ids.len() != self.input_count(shape, true)?
            || targets.len() != rows
        {
            return Err("expected complete pairs of prompts with one answer per row".into());
        }
        for pair in ids.chunks_exact(2 * steps) {
            let (left, right) = pair.split_at(steps);
            if left[cue] == right[cue]
                || left[..cue] != right[..cue]
                || left[cue + 1..] != right[cue + 1..]
            {
                return Err("matched prompts must differ only at the cue".into());
            }
        }
        matched_labels(targets, pairs.as_chunks::<2>().0)
    }
}

fn matched_labels(targets: &[usize], pairs: &[[usize; 2]]) -> CausalLmResult<Vec<[usize; 2]>> {
    let item = |id: &usize| {
        pairs
            .iter()
            .position(|p| p.contains(id))
            .ok_or("matched answer outside item pairs")
    };
    let mut items = Vec::with_capacity(targets.len() / 2);
    for [a, b] in targets.as_chunks::<2>().0 {
        let indices = [item(a)?, item(b)?];
        if indices[0] == indices[1] {
            return Err("matched answers must refer to different items".into());
        }
        items.push(indices);
    }
    Ok(items)
}

// The row normalizers and any item preference shared by both cues cancel.
// Subtract across rows first, in f64, including for the rounded support.
fn margin(rows: &[f32], cols: usize, [a, b]: [usize; 2]) -> f64 {
    let delta = |i: usize| f64::from(rows[i]) - f64::from(rows[cols + i]);
    delta(a) - delta(b)
}

impl Scan<'_> {
    fn assignment_masses(&self, logits: &[f32], targets: &[usize]) -> Vec<(f64, f64)> {
        let b = &self.queries;
        logits
            .chunks_exact(2 * b.cols)
            .zip(targets.as_chunks::<2>().0)
            .map(|(z, &ids)| {
                let d = margin(z, b.cols, ids);
                // Max-shifted masses of the observed and exchanged assignments.
                (d.min(0.).exp(), (-d).min(0.).exp())
            })
            .collect()
    }

    pub(super) fn fit_matched(
        &self,
        logits: &[f32],
        targets: &[usize],
        items: &[[usize; 2]],
    ) -> Vec<f32> {
        let masses = self.assignment_masses(logits, targets);
        let direction = self.map_direction(targets.len(), |r, weights| {
            let (correct, swapped) = masses[r / 2];
            let p = swapped / (correct + swapped);
            let pair = items[r / 2];
            weights.fill(0.);
            weights[pair[r % 2]] = p;
            weights[pair[1 - r % 2]] = -p;
        });
        let mut params: Vec<_> = direction.into_iter().map(|x| x as f32).collect();
        let (_, support) = self.attend(targets.len(), &params);
        params.push(self.assignment_gain(masses, items, &support, 8.));
        params
    }

    fn assignment_gain(
        &self,
        masses: Vec<(f64, f64)>,
        items: &[[usize; 2]],
        support: &[f32],
        cap: f32,
    ) -> f32 {
        let b = &self.queries;
        let mut terms = Vec::with_capacity(2 * items.len());
        for ((row, &pair), (correct, swapped)) in support
            .chunks_exact(2 * b.pairs.len())
            .zip(items)
            .zip(masses)
        {
            let delta = margin(row, b.pairs.len(), pair);
            terms.extend([(correct, 0.), (swapped, -delta)]);
        }
        solve(&terms, 2, 0., f64::from(cap)) as f32
    }
}
