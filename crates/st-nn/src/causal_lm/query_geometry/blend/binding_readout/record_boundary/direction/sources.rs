// SPDX-License-Identifier: AGPL-3.0-or-later
//! Select reference spellings from paired sources before fitting a readout.
//! Source IDs are opaque metadata, never token offsets or global trust scores.
mod drift;
mod locality;
mod metric;
mod plan;
mod transport;
use super::{CausalLmResult, QueryBindingReadout};
pub use metric::QuerySourceRule;
use plan::{Plan, Vote};
use std::collections::BTreeMap;
pub(super) use transport::queries::Index;
pub use transport::queries::QueryFieldRule;

const MIN_ANCHORS: usize = 3;

#[derive(Clone, Copy)]
enum Fallback {
    Omit,
    Consensus,
    Nearby,
    Transport(drift::AngularGuard),
}

// Keep support local to an unordered pair. The two optional filters
// need different evidence, neither of which belongs in a serving reader.
enum Evidence {
    Unrestricted,
    Radius(locality::Radius),
    Field(transport::Field),
}

impl Evidence {
    fn new(fallback: Fallback) -> Self {
        match fallback {
            Fallback::Omit | Fallback::Consensus => Self::Unrestricted,
            Fallback::Nearby => Self::Radius(locality::Radius::default()),
            Fallback::Transport(guard) => Self::Field(transport::Field::new(guard)),
        }
    }

    fn observe(&mut self, contrast: [usize; 3], anchor: &[f32], alias: &[f32]) {
        match self {
            Self::Unrestricted => {}
            Self::Radius(radius) => radius.observe_alias(anchor, alias),
            Self::Field(field) => field.push(contrast),
        }
    }

    fn accepts<'a>(&self, [o, a, b]: [usize; 3], word: &impl Fn(usize) -> &'a [f32]) -> bool {
        match self {
            Self::Unrestricted => true,
            Self::Radius(radius) => radius.contains(word(o), word(a), word(b)),
            Self::Field(field) => field.accepts(word(o), word(a), word(b), word),
        }
    }
}

trait SourceVote: Copy {
    fn winner(
        self,
        o: &[f32],
        a: &[f32],
        b: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> Option<usize>;
}

impl QueryBindingReadout {
    /// Resolve flat (anchor, ref A, source A, ref B, source B) groups using
    /// separate (anchor, known alias, known outsider) contrasts. Both lists
    /// must be sorted by unique anchor; each contrast names a supplied group.
    ///
    /// For each unordered source pair, require three or more distinct
    /// anchor IDs and unanimous strong opposition on both labels. Return flat
    /// (anchor, chosen reference) pairs only for non-contrast anchors with
    /// supported sources. Empty means abstain: keep the original boundary.
    /// Use disjoint rows for subsequent gain calibration and evaluation.
    pub fn resolve_record_directions(
        &self,
        sources: &[usize],
        contrasts: &[usize],
    ) -> CausalLmResult<Vec<usize>> {
        self.resolve_record_directions_with_rule(sources, contrasts, QuerySourceRule::StrongTangent)
    }

    /// Compare selection rules on identical source and contrast tables.
    /// Only support voting changes; the returned pairs have no implicit effect
    /// on the decoder or the subsequent choice of gain calibration.
    pub fn resolve_record_directions_with_rule(
        &self,
        sources: &[usize],
        contrasts: &[usize],
        rule: QuerySourceRule,
    ) -> CausalLmResult<Vec<usize>> {
        Ok(self
            .resolve_sources(sources, contrasts, rule, Fallback::Omit)?
            .pairs)
    }

    /// Keep a tangent-cosine vote only when both preferences survive a
    /// change of up to `max_turn` radians in each reference-to-label angle
    /// in the tangent plane. Zero recovers the unguarded tangent vote.
    /// The caller bounds relative angles, not the angles to the anchor.
    /// This does not guard against incorrect source IDs or swapped labels.
    pub fn resolve_record_directions_with_drift(
        &self,
        sources: &[usize],
        contrasts: &[usize],
        max_turn: f64,
    ) -> CausalLmResult<Vec<usize>> {
        Ok(self
            .resolve_sources(
                sources,
                contrasts,
                drift::AngularGuard::new(max_turn)?,
                Fallback::Omit,
            )?
            .pairs)
    }

    fn resolve_sources(
        &self,
        sources: &[usize],
        contrasts: &[usize],
        rule: impl SourceVote,
        fallback: Fallback,
    ) -> CausalLmResult<Plan> {
        let policy = self.direction_parent()?;
        let sources = groups::<5>(sources)?;
        let contrasts = groups::<3>(contrasts)?;
        let mut tokens = Vec::with_capacity(3 * sources.len() + 2 * contrasts.len());
        for &[anchor, a, sa, b, sb] in sources {
            if sa == sb || u32::try_from(sa.max(sb)).is_err() {
                return Err("expected two distinct u32 source IDs".into());
            }
            tokens.extend([anchor, a, b]);
        }
        for &[_, positive, negative] in contrasts {
            tokens.extend([positive, negative]);
        }
        self.check_direction_ids(tokens, policy.reject)?;
        let model = &self.blend.experts[0].model;
        let width = model.config.width;
        let table = model.token.data();
        plan(sources, contrasts, rule, fallback, |id| {
            &table[id * width..(id + 1) * width]
        })
    }
}

fn groups<const N: usize>(ids: &[usize]) -> CausalLmResult<&[[usize; N]]> {
    let (rows, rest) = ids.as_chunks::<N>();
    if !rest.is_empty()
        || !(1..=QueryBindingReadout::MAX_RECORD_DIRECTIONS).contains(&rows.len())
        || !rows.windows(2).all(|pair| pair[0][0] < pair[1][0])
    {
        return Err(
            "expected 1..256 complete source or contrast groups sorted by unique anchor".into(),
        );
    }
    Ok(rows)
}

fn plan<'a>(
    sources: &[[usize; 5]],
    contrasts: &[[usize; 3]],
    rule: impl SourceVote,
    fallback: Fallback,
    word: impl Fn(usize) -> &'a [f32],
) -> CausalLmResult<Plan> {
    let mut votes = BTreeMap::new();
    for &[anchor, positive, negative] in contrasts {
        let i = sources
            .binary_search_by_key(&anchor, |g| g[0])
            .map_err(|_| "contrast anchor missing from sources")?;
        let [_, a, sa, b, sb] = sources[i];
        let (o, a, b, p, n) = (
            word(anchor),
            word(a),
            word(b),
            word(positive),
            word(negative),
        );
        let winner = match rule.winner(o, a, b, p, n) {
            Some(index) => Vote::Source([sa, sb][index]),
            None if !matches!(fallback, Fallback::Omit) => Vote::uncertain(o, a, b, p, n),
            None => Vote::Veto,
        };
        // Only unanimous decisions survive (including unanimous Local).
        // Mixed votes veto this pair even if later votes form a majority.
        let (count, choice, evidence) = votes
            .entry((sa.min(sb), sa.max(sb)))
            .or_insert_with(|| (0, winner, Evidence::new(fallback)));
        *count += 1;
        if *choice != winner {
            *choice = Vote::Veto;
        }
        if *choice == Vote::Local {
            evidence.observe([anchor, positive, negative], o, p);
        }
    }

    let mut result = Plan::default();
    for &[anchor, a, sa, b, sb] in sources {
        if contrasts.binary_search_by_key(&anchor, |g| g[0]).is_ok() {
            continue;
        }
        if let Some(&(MIN_ANCHORS.., choice, ref evidence)) = votes.get(&(sa.min(sb), sa.max(sb))) {
            match choice {
                Vote::Source(id) => result.pairs.extend([anchor, if sa == id { a } else { b }]),
                Vote::Local if evidence.accepts([anchor, a, b], &word) => {
                    result.triples.extend([anchor, a.min(b), a.max(b)]);
                }
                Vote::Local | Vote::Veto => {}
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve<'a>(
        sources: &[[usize; 5]],
        contrasts: &[[usize; 3]],
        rule: impl SourceVote,
        word: impl Fn(usize) -> &'a [f32],
    ) -> CausalLmResult<Vec<usize>> {
        Ok(plan(sources, contrasts, rule, Fallback::Omit, word)?.pairs)
    }

    const POS: [f32; 2] = [4., 3.];
    const NEG: [f32; 2] = [4., -3.];
    const BASE: [f32; 2] = [1., 0.];

    // Distinct IDs with identical geometry to test the vote, not memorization.
    fn word(id: usize) -> &'static [f32] {
        match id % 5 {
            1 | 3 => &POS,
            2 | 4 => &NEG,
            _ => &BASE,
        }
    }

    #[test]
    fn source_decision_is_pair_local_and_invariant_to_order() -> CausalLmResult<()> {
        let sources = [
            [0, 1, 7, 2, 9],
            [5, 7, 9, 6, 7],
            [10, 11, 7, 12, 9],
            [15, 17, 7, 16, 8],
            [20, 21, 8, 22, 7],
            [25, 26, 8, 27, 7],
            [30, 31, 9, 32, 7],
            [35, 36, 8, 37, 7],
            [40, 41, 9, 42, 8],
        ];
        let support = [
            [0, 3, 4],
            [5, 8, 9],
            [10, 13, 14],
            [15, 18, 19],
            [20, 23, 24],
            [25, 28, 29],
        ];
        let expected = vec![30, 32, 35, 36];
        assert_eq!(
            resolve(&sources, &support, QuerySourceRule::StrongTangent, word)?,
            expected
        );
        let swapped = sources.map(|[k, a, x, b, y]| [k, b, y, a, x]);
        for rule in QuerySourceRule::ALL {
            assert_eq!(resolve(&swapped, &support, rule, word)?, expected);
            assert!(resolve(&sources, &support[..2], rule, word)?.is_empty());
            assert!(resolve(&sources, &[[90, 93, 94]], rule, word).is_err());
        }
        Ok(())
    }

    #[test]
    fn one_weak_or_dissenting_anchor_vetoes_even_after_three_votes() -> CausalLmResult<()> {
        let sources = [
            [0, 1, 7, 2, 9],
            [5, 6, 7, 7, 9],
            [10, 11, 7, 12, 9],
            [15, 16, 7, 17, 9],
            [20, 21, 7, 22, 9],
        ];
        let mut support = [[0, 3, 4], [5, 8, 9], [10, 13, 14], [15, 18, 19]];
        let rule = QuerySourceRule::StrongTangent;
        assert_eq!(resolve(&sources, &support, rule, word)?, vec![20, 21]);
        for pair in [[19, 18], [18, 28], [25, 19]] {
            support[3] = [15, pair[0], pair[1]];
            assert!(resolve(&sources, &support, rule, word)?.is_empty());
            // Keep the anchors sorted; put the disagreement first instead.
            support = [
                [0, pair[0] + 30, pair[1] + 30],
                [5, 8, 9],
                [10, 13, 14],
                [15, 18, 19],
            ];
            assert!(resolve(&sources, &support, rule, word)?.is_empty());
            support[0] = [0, 3, 4];
        }
        Ok(())
    }

    #[test]
    fn repeated_anchors_cannot_manufacture_support() {
        for ids in [
            &[][..],
            &[1, 2],
            &[0, 1, 2, 0, 3, 4],
            &[5, 6, 7, 0, 1, 2],
            &[0; 771],
        ] {
            assert!(groups::<3>(ids).is_err());
        }
        assert!(groups::<5>(&[0, 1, 7, 2, 9, 5, 6, 7, 7]).is_err());
    }
}
