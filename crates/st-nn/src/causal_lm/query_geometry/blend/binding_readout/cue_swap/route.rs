// SPDX-License-Identifier: AGPL-3.0-or-later
//! Select corresponding fields by context and token agreement. Only the
//! contextual projection of the selected field may authorize a lift.
use super::{CausalLmResult, CueProjections, CueSwap, QueryBindingReadout, RouteFields, Rule};

// Indices are serialized by STQBRO10. Keep the order and values stable.
pub(super) const WEIGHTS: [f32; 7] = [0., 1. / 64., 1. / 16., 0.25, 1., 4., 16.];

fn affinity(q: &[f32], x: &[f32]) -> f32 {
    let (mut dot, mut qq, mut xx) = (0., 0., 0.);
    for (&a, &b) in q.iter().zip(x) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        qq += a * a;
        xx += b * b;
    }
    if dot <= 0. {
        return 0.;
    }
    (dot * dot / (qq * xx)).min(1.) as f32
}

fn winner(
    scores: &[f32],
    lags: &[usize],
    lexical: &[f32],
    weight: f32,
    fields: impl Iterator<Item = usize>,
) -> (f32, usize) {
    let mut best = (0., 0);
    let mut rank = 0.;
    for (field, &word) in fields.zip(lexical) {
        let (q, lag) = (scores[field], lags[field]);
        if q == 0. {
            continue;
        }
        let value = f64::from(q) + f64::from(weight) * f64::from(word);
        if value > rank || (value == rank && lag < best.1) {
            best = (q, lag);
            rank = value;
        }
    }
    best
}

impl CueSwap {
    // Pooling retains a field lag, not a record index. Recompare the two
    // original spellings in that field for both contrast and corroboration.
    pub(in crate::causal_lm::query_geometry::blend::binding_readout) fn record_match<'a>(
        &self,
        row: &[usize],
        cue: usize,
        lag: usize,
        item: usize,
        word: impl Fn(usize) -> &'a [f32],
    ) -> Option<(usize, usize, f32)> {
        if lag == 0 {
            return None;
        }
        let field = (cue - lag - self.start) % self.span;
        if field == item {
            return None;
        }
        let first = self.start + field;
        let (left, right) = (row[first], row[first + self.span]);
        let q = word(row[cue]);
        Some((
            left,
            right,
            affinity(q, word(left)) - affinity(q, word(right)),
        ))
    }

    fn route_fields(&self) -> &[usize] {
        match &self.rule {
            Rule::Route(_, Some(fields)) => fields.offsets(),
            _ => &[],
        }
    }

    fn candidates(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        let fields = self.route_fields();
        let count = if fields.is_empty() {
            self.span
        } else {
            fields.len()
        };
        (0..count).map(move |i| if fields.is_empty() { i } else { fields[i] })
    }

    // All tokens have already passed the decoder's ID and shape checks.
    pub(super) fn lexical(
        &self,
        reader: &QueryBindingReadout,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> Vec<f32> {
        let model = &reader.blend.experts[0].model;
        let width = model.config.width;
        let table = model.token.data();
        let word = |id: usize| &table[id * width..(id + 1) * width];
        let mut result = Vec::with_capacity(shape[0] * self.candidates().len());
        for row in ids.chunks_exact(shape[1]) {
            let question = word(row[cue]);
            let (left, right) = row[self.start..self.end()].split_at(self.span);
            for i in self.candidates() {
                result.push(
                    affinity(question, word(left[i])).max(affinity(question, word(right[i]))),
                );
            }
        }
        result
    }

    pub(super) fn select(
        &self,
        fields: &CueProjections,
        lexical: &[f32],
        weight: f32,
    ) -> CueProjections {
        let (scores, lags) = fields
            .scores
            .chunks_exact(self.span)
            .zip(fields.lags.chunks_exact(self.span))
            .zip(lexical.chunks_exact(self.candidates().len()))
            .map(|((q, lag), word)| winner(q, lag, word, weight, self.candidates()))
            .unzip();
        CueProjections { scores, lags }
    }

    fn learn(
        &self,
        fields: &CueProjections,
        lexical: &[f32],
        labels: &[usize],
    ) -> (usize, CueProjections) {
        let mut best = None;
        for (index, weight) in WEIGHTS.into_iter().enumerate() {
            let selected = self.select(fields, lexical, weight);
            let (mut lo, mut hi) = (1_f64, 0_f64);
            for (&s, &label) in selected.scores.iter().zip(labels) {
                if label == 1 {
                    lo = lo.min(s.into());
                } else {
                    hi = hi.max(s.into());
                }
            }
            // Maximize worst-case separation; equal margins keep less lexical influence.
            let gap = lo - hi;
            if best.as_ref().is_none_or(|(g, _, _)| gap > *g) {
                best = Some((gap, index, selected));
            }
        }
        let (_, index, selected) = best.expect("nonempty route grid");
        (index, selected)
    }
}

impl QueryBindingReadout {
    pub(in crate::causal_lm::query_geometry::blend) fn record_deltas(
        &self,
        ids: &[usize],
        steps: usize,
        cue: usize,
        item: usize,
        matches: &CueProjections,
    ) -> CausalLmResult<Vec<f32>> {
        let swap = self.cue_swap.as_ref().ok_or("missing record layout")?;
        let model = &self.blend.experts[0].model;
        let width = model.config.width;
        let table = model.token.data();
        let word = |id: usize| &table[id * width..(id + 1) * width];
        Ok(ids
            .chunks_exact(steps)
            .zip(matches.scores.iter().zip(&matches.lags))
            .map(|(row, (&confidence, &lag))| {
                if confidence == 0. {
                    return 0.;
                }
                swap.record_match(row, cue, lag, item, word)
                    .map_or(0., |(_, _, delta)| confidence * delta)
            })
            .collect())
    }

    /// Lexical weight used to choose a field, not to scale its cue score.
    /// A learned zero is different from an unrestricted prefix scan.
    pub fn cue_route_weight(&self) -> Option<f32> {
        match self.cue_swap.as_ref()?.rule {
            Rule::Route(i, _) => Some(WEIGHTS[i]),
            _ => None,
        }
    }

    /// Eligible offsets in either record, empty unless explicitly constrained.
    pub fn cue_route_fields(&self) -> &[usize] {
        self.cue_swap.as_ref().map_or(&[], CueSwap::route_fields)
    }

    pub(in crate::causal_lm::query_geometry::blend::binding_readout) fn fit_route(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        labels: &[usize],
        cue: usize,
        offsets: Option<&[usize]>,
    ) -> CausalLmResult<(Self, CueProjections)> {
        let Some(mut swap) = self.cue_swap.clone() else {
            return Err("configure cue swap before learning a field route".into());
        };
        if !matches!(swap.rule, Rule::Prefix) || swap.span < 2 {
            return Err("cue route needs an unrestricted swap with at least two fields".into());
        }
        self.check_cue_swap(cue)?;
        let mut reader = self.clone();
        let eligible = offsets
            .map(|v| RouteFields::checked(v, swap.span))
            .transpose()?;
        swap.rule = Rule::Route(0, eligible.clone());
        reader.cue_swap = Some(swap.clone());
        let mut fields = reader
            .blend
            .cue_batch(ids, shape, &reader.pairs, cue, reader.cue_scope())?
            .projections;
        reader.pool_fields(ids, shape, cue, &mut fields, &swap)?;
        let lexical = swap.lexical(self, ids, shape, cue);
        let (index, selected) = swap.learn(&fields, &lexical, labels);
        swap.rule = Rule::Route(index, eligible);
        reader.cue_swap = Some(swap);
        Ok((reader, selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_evidence_only_breaks_competition_between_live_fields() {
        assert_eq!(affinity(&[0., 0.], &[1., 0.]), 0.);
        assert_eq!(affinity(&[1., 0.], &[-1., 0.]), 0.);
        assert_eq!(affinity(&[2., 0.], &[1., 0.]), 1.);
        assert_eq!(winner(&[0., 0.], &[0, 0], &[1., 1.], 16., 0..2), (0., 0));
        assert_eq!(winner(&[0., 0.5], &[0, 2], &[1., 0.], 16., 0..2), (0.5, 2));
        assert_eq!(winner(&[0.5, 0.5], &[4, 2], &[1., 1.], 0., 0..2), (0.5, 2));
    }

    #[test]
    fn sparse_candidates_exclude_the_dominant_distractor_before_learning() {
        let fields = RouteFields::checked(&[0, 2], 4).unwrap();
        let swap = CueSwap {
            start: 1,
            span: 4,
            rule: Rule::Route(0, Some(fields)),
        };
        let q = CueProjections {
            scores: vec![
                0.9, 1., 0.6, 0., 0.6, 1., 0.9, 0., 0.2, 1., 0.8, 0., 0.8, 1., 0.2, 0.,
            ],
            lags: [4, 3, 2, 0].repeat(4),
        };
        let words = [0., 1., 1., 0., 1., 0., 0., 1.];
        let context = swap.select(&q, &words, 0.);
        assert_eq!(context.lags, [4, 2, 2, 4]);
        assert_eq!(context.scores, [0.9, 0.9, 0.8, 0.8]);
        // Word agreement overrides 0.9 with 0.6 on positives but also
        // 0.8 with 0.2 on negatives, raising the worst-case gap to 0.4.
        let (index, selected) = swap.learn(&q, &words, &[1, 1, 0, 0]);
        assert_eq!(WEIGHTS[index], 1.);
        assert_eq!(selected.lags, [2, 4, 4, 2]);
        assert_eq!(selected.scores, [0.6, 0.6, 0.2, 0.2]);
        let none = CueProjections {
            scores: vec![0., 1., 0., 1.],
            lags: vec![0, 3, 0, 1],
        };
        let miss = swap.select(&none, &[1., 1.], 16.);
        assert_eq!(miss.scores, [0.]);
        assert_eq!(miss.lags, [0]);
    }

    #[test]
    fn labels_choose_a_weight_not_a_fixed_field() {
        let swap = CueSwap {
            start: 0,
            span: 2,
            rule: Rule::Route(0, None),
        };
        let fields = CueProjections {
            scores: vec![0.9, 0.6, 0.6, 0.9, 0.2, 0.8, 0.8, 0.2],
            lags: [4, 3].repeat(4),
        };
        let lexical = [1., 0., 0., 1., 1., 0., 0., 1.];
        let (index, selected) = swap.learn(&fields, &lexical, &[1, 1, 0, 0]);
        assert_eq!(WEIGHTS[index], 1.);
        assert_eq!(selected.lags, [4, 3, 4, 3]);
        assert_eq!(selected.scores, [0.9, 0.9, 0.2, 0.2]);
        let (zero, _) = swap.learn(&fields, &[0.; 8], &[1, 1, 0, 0]);
        assert_eq!(zero, 0);
    }
}
