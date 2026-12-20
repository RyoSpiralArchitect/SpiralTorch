// SPDX-License-Identifier: AGPL-3.0-or-later
//! Limit consensus to the angular scale of known aliases, per source pair.
use super::super::tangent;
use super::{drift::AngularGuard, CausalLmResult, Fallback, QueryBindingReadout};

#[derive(Default)]
pub(super) struct Radius {
    samples: Vec<f64>,
}

impl Radius {
    pub(super) fn observe_alias(&mut self, o: &[f32], positive: &[f32]) {
        // Vote::uncertain already checked this tangent. Invalid samples must
        // never expand the admissible region.
        if let Some(t) = tangent(o, positive, positive) {
            let i = self.samples.partition_point(|&s| s < t.ref_sq);
            self.samples.insert(i, t.ref_sq);
        }
    }

    pub(super) fn contains(&self, o: &[f32], a: &[f32], b: &[f32]) -> bool {
        // Squared sine is monotonic on the open forward hemisphere.
        if self.samples.len() < super::MIN_ANCHORS {
            return false;
        }
        let limit = self.samples[(self.samples.len() - 1) / 2];
        tangent(o, a, b).is_some_and(|t| t.ref_sq <= limit && t.query_sq <= limit)
    }
}

impl QueryBindingReadout {
    /// Like `calibrate_guarded_record_direction`, except that both fallback
    /// references must lie within the lower median anchor-to-positive angle
    /// on this source pair's supports. Use representative known aliases.
    /// Decisively selected single references are unchanged. Only retained IDs
    /// enter the fit and checkpoint. Proximity does not establish identity.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_nearby_record_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        sources: &[usize],
        contrasts: &[usize],
        max_turn: f64,
    ) -> CausalLmResult<Self> {
        let guard = AngularGuard::new(max_turn)?;
        let (tokens, mode) = self
            .resolve_sources(sources, contrasts, guard, Fallback::Nearby)?
            .layout()?;
        self.fit_direction(ids, shape, targets, cue, &tokens, mode)
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan;
    use super::*;

    const O: [f32; 2] = [1., 0.];
    const CLOSE: [f32; 2] = [8., 1.];
    const MID: [f32; 2] = [4., 1.];
    const FAR: [f32; 2] = [2., 1.];
    const NEG: [f32; 2] = [2., -1.];

    #[test]
    fn lower_median_includes_boundary_and_checks_both_rays() {
        let mut r = Radius::default();
        for p in [FAR, CLOSE, MID, FAR] {
            r.observe_alias(&O, &p);
        }
        assert!(r.contains(&O, &CLOSE, &[8., 2.]));
        assert!(r.contains(&O, &[4., -1.], &MID));
        for v in [FAR, NEG, O, [0., 0.], [-8., 1.]] {
            assert!(!r.contains(&O, &v, &CLOSE));
            assert!(!r.contains(&O, &CLOSE, &v));
        }
    }

    #[test]
    fn radii_do_not_cross_pairs_or_block_decisive_sources() -> CausalLmResult<()> {
        let mut sources = Vec::new();
        let mut labels = Vec::new();
        for pair in 0..3 {
            for i in 0..4 {
                let k = 20 * pair + 5 * i;
                let other = pair + 1;
                sources.push(if i == 3 {
                    [k, k + 2, other, k + 1, 0]
                } else {
                    labels.push([k, k + 3, k + 4]);
                    [k, k + 1, 0, k + 2, other]
                });
            }
        }
        let guard = AngularGuard::new(0.008)?;
        let run = |fallback| {
            plan(&sources, &labels, guard, fallback, |id| match id % 5 {
                0 => &O,
                1 | 2 if id % 20 >= 15 => &FAR,
                2 if id >= 40 => &NEG,
                1 | 2 => &CLOSE,
                3 if (20..40).contains(&id) || id == 3 => &FAR,
                3 => &MID,
                _ => &NEG,
            })
        };
        let old = run(Fallback::Consensus)?;
        assert_eq!(old.triples, [15, 16, 17, 35, 36, 37]);
        let new = run(Fallback::Nearby)?;
        assert_eq!(new.triples, [35, 36, 37]);
        assert_eq!(new.pairs, [55, 56]);
        assert_eq!(new.pairs, old.pairs);
        Ok(())
    }
}
