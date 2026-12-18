// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cue recurrence is independent of the item logits and the learned Q/K maps.
use super::*;
mod contrast;

impl Scan<'_> {
    pub(super) fn cue_matches(&self, scope: CueScope) -> CueProjections {
        let width = self.queries.width;
        let mut out = CueProjections::for_scope(self.cues.len() / width, scope);
        for (r, cue) in self.cues.chunks_exact(width).enumerate() {
            // The scan skips the cue, so the first 'cue' slots are the strict prefix.
            let prefix = self.sites(r).take(self.cue).map(|site| &site[..width]);
            out.append(cue, prefix, self.cue, scope);
        }
        out
    }
}

impl CueProjections {
    // The scan plan has already bounded rows * (steps - 1).
    fn for_scope(rows: usize, scope: CueScope) -> Self {
        let n = match scope {
            CueScope::Fields { span, .. } => rows * span,
            _ => rows,
        };
        Self {
            scores: Vec::with_capacity(n),
            lags: Vec::with_capacity(n),
        }
    }

    fn append<'a>(
        &mut self,
        cue: &[f32],
        prefix: impl Iterator<Item = &'a [f32]> + Clone,
        length: usize,
        scope: CueScope,
    ) {
        if let CueScope::Fields { start, span } = scope {
            // One pass over both blocks, no re-encoding per offset.
            let left = prefix.clone().skip(start).take(span);
            let right = prefix.skip(start + span);
            for (offset, (a, b)) in left.zip(right).enumerate() {
                let x = dot(cue, a);
                let y = dot(cue, b);
                let score = x.max(y).clamp(0., 1.).powi(2) as f32;
                let position = start + offset + if y >= x { span } else { 0 };
                self.scores.push(score);
                self.lags
                    .push(if score > 0. { length - position } else { 0 });
            }
        } else {
            let (score, lag) = strongest_projection(cue, prefix, scope);
            self.scores.push(score);
            self.lags.push(lag);
        }
    }
}

fn dot(cue: &[f32], prior: &[f32]) -> f64 {
    let mut projection = sum::Sum::default();
    for (&q, &x) in cue.iter().zip(prior) {
        projection.add(f64::from(q) * f64::from(x));
    }
    projection.value()
}

// Q coordinates have already been normalized per position (or are zero).
// Squared projection on the positive ray, not the unoriented line.
fn strongest_projection<'a>(
    cue: &[f32],
    prefix: impl Iterator<Item = &'a [f32]>,
    scope: CueScope,
) -> (f32, usize) {
    let mut best = 0_f64;
    let mut lag = 0;
    for (index, prior) in prefix.enumerate() {
        // Count intervening tokens even when they cannot supply evidence.
        lag += 1;
        if matches!(scope, CueScope::Sites(sites) if !sites.contains(&index)) {
            continue;
        }
        let similarity = dot(cue, prior);
        // Resolve an exact tie towards the most recent prefix position.
        if similarity >= best {
            best = similarity;
            lag = 1;
        }
    }
    let score = best.min(1.).powi(2) as f32;
    (score, if score > 0. { lag } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_positive_strict_prefix_projection_can_open_the_gate() {
        let pairs = [[0, 1], [2, 3]];
        // Two heads of size one. Q, K and two item supports per site.
        let features = [
            -1., 0., 1., 0., 1., 0., 0.6, 0.8, 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.,
        ];
        let mut scan = Scan {
            queries: Binding {
                width: 2,
                dim: 1,
                cols: 5,
                pairs: &pairs,
                features: &features,
            },
            cues: &[1., 0.],
            steps: 4,
            cue: 0,
        };
        assert_eq!(scan.cue_matches(CueScope::Prefix).scores, [0.]);
        assert_eq!(scan.cue_matches(CueScope::Prefix).lags, [0]);
        scan.cue = 1;
        assert_eq!(scan.cue_matches(CueScope::Prefix).scores, [0.]);
        assert_eq!(scan.cue_matches(CueScope::Prefix).lags, [0]);
        scan.cue = 2;
        assert!((scan.cue_matches(CueScope::Prefix).scores[0] - 0.36).abs() < 1e-6);
        assert_eq!(scan.cue_matches(CueScope::Prefix).lags, [1]);
        scan.cue = 3;
        assert_eq!(scan.cue_matches(CueScope::Prefix).scores, [1.]);
        scan.cues = &[0., 0.];
        assert_eq!(scan.cue_matches(CueScope::Prefix).scores, [0.]);
        assert_eq!(scan.cue_matches(CueScope::Prefix).lags, [0]);
    }

    #[test]
    fn field_bank_agrees_with_individual_scans_including_ties_and_vetoes() {
        let cue = [1., 0.];
        let flat = [1., 0., 0.6, 0.8, -1., 0., 0.6, 0.8, 0., 1., 1., 0.];
        let fields = CueScope::Fields { start: 1, span: 2 };
        let mut bank = CueProjections::for_scope(1, fields);
        bank.append(&cue, flat.chunks_exact(2), 6, fields);
        for offset in 0..2 {
            let fixed = CueScope::Sites([1 + offset, 3 + offset]);
            assert_eq!(
                strongest_projection(&cue, flat.chunks_exact(2), fixed),
                (bank.scores[offset], bank.lags[offset])
            );
        }
        assert_eq!(bank.lags, [3, 0]);
    }

    #[test]
    fn restricted_sites_ignore_better_matches_but_keep_token_distances() {
        let q = [1., 0.];
        let prefix = [0.6, 0.8, 1., 0., -1., 0., 0.6, 0.8, 1., 0.];
        let read = |sites| strongest_projection(&q, prefix.chunks_exact(2), CueScope::Sites(sites));
        assert_eq!(read([0, 2]), (0.36, 5));
        assert_eq!(read([0, 3]), (0.36, 2));
        assert_eq!(
            strongest_projection(
                &q,
                prefix[4..6].chunks_exact(2).cycle().take(2),
                CueScope::Sites([0, 1])
            ),
            (0., 0)
        );
    }

    #[test]
    fn lag_is_relative_and_ties_use_the_last_positive_match() {
        let q = [1., 0.];
        let prefix = [1., 0., 0., 1., 1., 0., 0., 1.];
        assert_eq!(
            strongest_projection(&q, prefix.chunks_exact(2), CueScope::Prefix),
            (1., 2)
        );
        assert_eq!(
            strongest_projection(&q, prefix[..6].chunks_exact(2), CueScope::Prefix),
            (1., 1)
        );
        assert_eq!(
            strongest_projection(
                &q,
                [f32::MIN_POSITIVE, 0.].chunks_exact(2),
                CueScope::Prefix
            ),
            (0., 0)
        );
    }
}
