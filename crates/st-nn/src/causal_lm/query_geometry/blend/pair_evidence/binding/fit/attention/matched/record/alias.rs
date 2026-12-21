// SPDX-License-Identifier: AGPL-3.0-or-later
//! Conditional spelling odds after all item-level transfers and lifts.
use super::*;

struct Layout<'a> {
    pairs: &'a [[usize; 2]],
    first: usize,
    span: usize,
    rule: QueryRecordAlias,
}

impl Layout<'_> {
    // Orient both pairs from the prompt alone. The target must never choose
    // which of the records or which spelling to promote.
    fn oriented(&self, x: &[usize]) -> Option<Items> {
        let mut items = mentions(self.pairs, x, self.first, self.span)?;
        if self.rule == QueryRecordAlias::Mentioned {
            for (p, pos) in items.iter_mut().zip([self.first, self.first + self.span]) {
                if p[1] == x[pos] {
                    p.swap(0, 1);
                }
            }
        }
        Some(items)
    }
}

fn tilt([a, b]: [f32; 2], gain: f32) -> CausalLmResult<[f32; 2]> {
    if gain == 0. {
        return Ok([a, b]);
    }
    let [x, y] = [a, b].map(f64::from);
    let next = pair_mass::project_pair([a, b], [x + f64::from(gain), y])?;
    // Check against this pair, not the whole vocabulary. A very small
    // absolute error in a rare pair may still destroy its conditional odds.
    let peak = x.max(y);
    let total = (-(x - y).abs()).exp().ln_1p();
    let gap = (x - y) + f64::from(gain);
    let tail = (-gap.abs()).exp();
    let [u, v] = next.map(|z| (f64::from(z) - peak - total).exp());
    let [p, q] = if gap >= 0. { [1., tail] } else { [tail, 1.] };
    let error = (u - p / (1. + tail)).abs() + (v - q / (1. + tail)).abs();
    if !error.is_finite() || error > 1e-5 {
        return Err("cannot preserve record alias probabilities in f32".into());
    }
    Ok(next)
}

fn apply(row: &mut [f32], items: Items, gain: f32) -> CausalLmResult<()> {
    for [i, j] in items {
        [row[i], row[j]] = tilt([row[i], row[j]], gain)?;
    }
    Ok(())
}

// The preferred token can only rise. Keep it strictly below a previously
// winning rejection, including after rounding the actual absolute logits.
fn limit(pair: [f32; 2], outside: f32, cap: f32) -> CausalLmResult<f32> {
    if cap == 0. || pair[0] >= outside || tilt(pair, cap)?[0] < outside {
        return Ok(cap);
    }
    let (mut lo, mut hi) = (0, cap.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if tilt(pair, f32::from_bits(mid))?[0] < outside {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(f32::from_bits(lo))
}

impl QueryBindingReadout {
    fn alias_layout(&self, rule: QueryRecordAlias) -> CausalLmResult<Layout<'_>> {
        let [start, span] = self.cue_swap().ok_or("missing record layout")?;
        let offset = self
            .record_item_offset()
            .ok_or("missing named item offset")?;
        Ok(Layout {
            pairs: self.pairs().as_chunks::<2>().0,
            first: start + offset,
            span,
            rule,
        })
    }

    pub(in crate::causal_lm::query_geometry::blend) fn named_spellings(
        &self,
        ids: &[usize],
    ) -> CausalLmResult<Option<[[usize; 2]; 2]>> {
        Ok(self
            .alias_layout(QueryRecordAlias::Mentioned)?
            .oriented(ids))
    }

    pub(in crate::causal_lm::query_geometry::blend) fn apply_record_aliases(
        &self,
        logits: &mut Tensor,
        ids: &[usize],
        rule: QueryRecordAlias,
        gain: f32,
    ) -> CausalLmResult<()> {
        let layout = self.alias_layout(rule)?;
        let (rows, cols) = logits.shape();
        for (row, x) in logits
            .data_mut()
            .chunks_exact_mut(cols)
            .zip(ids.chunks_exact(ids.len() / rows))
        {
            if let Some(items) = layout.oriented(x) {
                apply(row, items, gain)?;
            }
        }
        Ok(())
    }

    pub(in crate::causal_lm::query_geometry::blend) fn fit_record_alias_gain(
        &self,
        logits: &Tensor,
        ids: &[usize],
        targets: &[usize],
        rule: QueryRecordAlias,
    ) -> CausalLmResult<f32> {
        let layout = self.alias_layout(rule)?;
        let (rows, cols) = logits.shape();
        fit(&layout, logits.data(), cols, ids, ids.len() / rows, targets)
    }
}

fn fit(
    layout: &Layout<'_>,
    logits: &[f32],
    cols: usize,
    ids: &[usize],
    steps: usize,
    targets: &[usize],
) -> CausalLmResult<f32> {
    let rows = logits
        .chunks_exact(cols)
        .zip(ids.chunks_exact(steps))
        .zip(targets);
    let mut terms = Vec::new();
    let mut cap = 8.;
    let mut outside = false;
    let mut plans = Vec::with_capacity(targets.len());
    for ((row, x), &target) in rows.clone() {
        let items = layout
            .oriented(x)
            .ok_or("expected two distinct known record items")?;
        let named = items.iter().find(|p| p.contains(&target));
        let correct = row.iter().all(|&z| z <= row[target]);
        if let Some(&[i, j]) = named {
            // Fixed pair mass leaves just binary CE for a named target.
            // Center per pair; a dominant unrelated token must not erase it.
            let d = f64::from(row[i]) - f64::from(row[j]);
            let first = f64::from(u8::from(target == i));
            terms.extend([(d.min(0.).exp(), 1. - first), ((-d).min(0.).exp(), -first)]);
        } else {
            if layout.pairs.iter().any(|pair| pair.contains(&target)) {
                return Err("alias target belongs to an unmentioned item".into());
            }
            outside = true;
            if correct {
                for [i, j] in items {
                    cap = limit([row[i], row[j]], row[target], cap)?;
                }
            }
        }
        plans.push((items, correct || named.is_none()));
    }
    if !outside || terms.is_empty() {
        return Err("alias fit needs both named and non-item targets".into());
    }
    let gain = solve(&terms, 2, 0., f64::from(cap)) as f32;
    if gain == 0. {
        return Ok(0.);
    }
    let mut scratch = vec![0.; cols];
    let mut improvement = sum::Sum::default();
    for (((row, _), &target), (items, protect)) in rows.zip(plans) {
        scratch.copy_from_slice(row);
        apply(&mut scratch, items, gain)?;
        if protect && !same_winners(row, &scratch) {
            return Ok(0.);
        }
        improvement.add(
            TargetClassScore::from_logits(row, target)?.nll
                - TargetClassScore::from_logits(&scratch, target)?.nll,
        );
    }
    Ok(if improvement.value() > 1e-6 * targets.len() as f64 {
        gain
    } else {
        0.
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const PAIRS: [[usize; 2]; 3] = [[0, 1], [2, 3], [5, 6]];
    fn layout(rule: QueryRecordAlias) -> Layout<'static> {
        Layout {
            pairs: &PAIRS,
            first: 0,
            span: 1,
            rule,
        }
    }

    #[test]
    fn mention_order_changes_spelling_not_mass_or_other_items() -> CausalLmResult<()> {
        let map = layout(QueryRecordAlias::Mentioned);
        assert!(map.oriented(&[0, 1]).is_none());
        assert!(map.oriented(&[1, 4]).is_none());
        let src = [-2., -3., -101., -100., 5., 4., 3.];
        let mut row = src;
        let mut reversed = src;
        apply(&mut row, map.oriented(&[1, 2]).unwrap(), 3.)?;
        apply(&mut reversed, map.oriented(&[2, 1]).unwrap(), 3.)?;
        assert_eq!(row, reversed);
        assert_eq!(&row[4..], &src[4..]);
        assert!(row[1] > row[0] && row[2] > row[3]);
        for [i, j] in [[0, 1], [2, 3]] {
            let peak = f64::from(src[i].max(src[j]));
            let mass = |r: &[f32]| (f64::from(r[i]) - peak).exp() + (f64::from(r[j]) - peak).exp();
            assert!((mass(&src) - mass(&row)).abs() < 1e-5);
        }
        assert_eq!(tilt([1., 2.], 0.)?, [1., 2.]);
        assert!(tilt([f32::MAX; 2], 8.).is_err());
        Ok(())
    }

    #[test]
    fn conditional_fit_uses_only_training_spelling_and_keeps_rejections() -> CausalLmResult<()> {
        let data = [0., 0., -1., -1., 2., -2., -2.].repeat(5);
        let ids = [1, 2].repeat(5);
        let fit_rule = |rule, t: &[usize]| fit(&layout(rule), &data, 7, &ids, 2, t);
        let mention = QueryRecordAlias::Mentioned;
        let first = QueryRecordAlias::PairFirst;
        let labels = [1, 1, 1, 0, 4];
        let gain = fit_rule(mention, &labels)?;
        assert!((gain - 3_f32.ln()).abs() < 1e-6);
        assert_eq!(fit_rule(first, &labels)?, 0.);
        assert_eq!(fit_rule(mention, &[1, 1, 0, 0, 4])?, 0.);
        assert_eq!(fit_rule(mention, &[1, 1, 1, 1, 4])?, 8.);
        for bad in [[1, 1, 1, 1, 1], [4; 5], [5, 1, 1, 0, 4]] {
            assert!(fit_rule(mention, &bad).is_err());
        }
        let mut risk = data;
        risk[4 * 7 + 4] = 0.25;
        let cap = fit(&layout(mention), &risk, 7, &ids, 2, &labels)?;
        assert!(cap > 0. && cap < gain);
        assert!(tilt([0., 0.], cap)?[0] < 0.25);
        assert!(tilt([0., 0.], cap.next_up())?[0] >= 0.25);
        // Previously correct item shorthand must not be overwritten either.
        risk[3 * 7] = 0.1;
        risk[3 * 7 + 4] = -1.;
        assert_eq!(fit(&layout(mention), &risk, 7, &ids, 2, &labels)?, 0.);
        Ok(())
    }
}
