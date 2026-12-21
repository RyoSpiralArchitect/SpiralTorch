// SPDX-License-Identifier: AGPL-3.0-or-later
//! Leave whole calibration blocks out without re-running the decoder.
use super::*;

/// A conservative selector and the support for the original ordered choices.
/// The calibration labels, features and per-fold selectors are not retained.
#[derive(Debug)]
pub struct QueryGeometryStability {
    blend: QueryGeometryBlend,
    choices: Vec<usize>,
    blocks: usize,
    agreements: Vec<usize>,
}

impl QueryGeometryStability {
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Number of omissions preserving both original expert IDs, per head.
    /// This does not measure threshold stability or predictive accuracy.
    pub fn agreements(&self) -> &[usize] {
        &self.agreements
    }

    /// Effective low/high IDs after falling back on non-unanimous heads.
    pub fn choices(&self) -> &[usize] {
        &self.choices
    }

    /// Swap only the surviving switches, using the original full-fit cut.
    pub fn selector(&self, swapped: bool) -> QueryGeometryBlend {
        selector(&self.blend, &self.choices, swapped)
    }
}

impl QueryGeometryCalibration {
    /// Retain switches only if every leave-one-block-out refit agrees on
    /// the ordered pair of experts. Blocks are consecutive, equally sized
    /// groups of pairs; e.g. two pairs for a four-question assignment.
    /// Every refit must retain at least four pairs.
    pub fn block_stability(
        &self,
        pairs_per_block: usize,
    ) -> CausalLmResult<QueryGeometryStability> {
        let pairs = self.risks.len() / 3;
        let heads = self.choices.len() / 2;
        let blocks = block_count(pairs, heads, pairs_per_block)?;
        let agreements = count_agreements(
            &self.features,
            &self.risks,
            &self.choices,
            pairs_per_block,
            blocks,
        );
        let mut blend = self.blend.clone();
        let mut choices = self.choices.clone();
        for (h, ids) in choices.chunks_exact_mut(2).enumerate() {
            if ids[0] != ids[1] && agreements[h] != blocks {
                ids.fill(self.best);
                Arc::make_mut(&mut blend.parameters)[6 * h..6 * h + 6]
                    .copy_from_slice(&constant(self.best));
            }
        }
        Ok(QueryGeometryStability {
            blend,
            choices,
            blocks,
            agreements,
        })
    }
}

fn block_count(pairs: usize, heads: usize, size: usize) -> CausalLmResult<usize> {
    if size == 0 || !pairs.is_multiple_of(size) || pairs.saturating_sub(size) < 4 {
        return Err("expected equal calibration blocks leaving at least four pairs".into());
    }
    let blocks = pairs / size;
    // Bound repeated work independently of the size of one decoder pass.
    product(&[pairs, blocks, heads], 1 << 24, "query stability work")?;
    Ok(blocks)
}

fn count_agreements(
    features: &[f32],
    risks: &[f64],
    choices: &[usize],
    size: usize,
    blocks: usize,
) -> Vec<usize> {
    let pairs = risks.len() / 3;
    let heads = choices.len() / 2;
    let mut keep = Vec::with_capacity(pairs - size);
    // Recalculate the fallback on each retained set in original summation order.
    let winners: Vec<_> = (0..blocks)
        .map(|omit| {
            keep.clear();
            keep.extend((0..pairs).filter(|i| i / size != omit));
            winner(risks, &keep)
        })
        .collect();
    let mut agreements = vec![0; heads];
    for (h, ids) in choices.chunks_exact(2).enumerate() {
        let x = pair_means(features, heads, h);
        // Filtering one stable sort preserves the tie order of each refit.
        let order = sorted(&x);
        for (omit, &(best, cost)) in winners.iter().enumerate() {
            keep.clear();
            keep.extend(order.iter().copied().filter(|i| i / size != omit));
            if split_ordered(&x, risks, best, cost, &keep).0 == ids {
                agreements[h] += 1;
            }
        }
    }
    agreements
}

#[test]
fn stability_keeps_tied_features_together_and_refits_the_fallback() {
    // Same risks, but only head zero has a reliable cut across all four blocks.
    let features: Vec<f32> = [
        [-1., -1.],
        [1., -1.],
        [-1., 1.],
        [1., 1.],
        [-1., -1.],
        [1., -1.],
        [-1., -1.],
        [1., 1.],
    ]
    .into_iter()
    .flat_map(|x| [x, x])
    .flatten()
    .collect();
    let risks = [0., 1., 2., 1., 0., 2.].repeat(4);
    assert_eq!(
        count_agreements(&features, &risks, &[0, 1, 0, 1], 2, 4),
        [4, 2]
    );
    // With no split, omitting the first block changes the global winner.
    let mut risks = [1., 0., 2.].repeat(8);
    risks[..6].copy_from_slice(&[0., 4., 5., 0., 4., 5.]);
    assert_eq!(count_agreements(&[0.; 16], &risks, &[0, 0], 2, 4), [3]);
}

#[test]
fn stability_rejects_incomplete_oversized_and_underpowered_blocks() {
    for size in [0, 3, 8, usize::MAX] {
        assert!(block_count(8, 3, size).is_err());
    }
    assert!(block_count(4, 3, 1).is_err());
    assert!(block_count(2048, 12, 1).is_err());
    assert_eq!(block_count(2048, 12, 4).unwrap(), 512);
}
