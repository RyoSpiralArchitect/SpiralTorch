//! Candidate disagreement is measured on exact integer sets, not their convex hull.
use super::*;
use crate::causal_lm::span_response_route::margin;

pub(super) struct DecisionDomain {
    pub(super) all: bool,
    pub(super) nearest: i16,
    pub(super) cell: [i16; 2],
    pub(super) ranges: Vec<[i16; 2]>,
}

impl DecisionDomain {
    pub(super) fn from_fit(
        fit: &NativeCausalLmInstructionPairFit,
        objective: InstructionObjective,
        all: bool,
    ) -> Self {
        let n = fit.cases.len();
        if n == 0 {
            let cell = [-fit.limit, fit.limit];
            return Self {
                all,
                nearest: 0,
                cell,
                ranges: vec![cell],
            };
        }
        let mut ties = Vec::new();
        let best = optimum_and_ties(
            fit.cases.values().flat_map(|p| &p.rows),
            n,
            fit.limit,
            objective,
            all.then_some(&mut ties),
        );
        let cell = margin::select(&best.trial, best.winner, fit.limit, 0)
            .1
            .decision_interval;
        let ranges = if all {
            optimal_intervals(&best.trial, &ties, fit.limit)
        } else {
            vec![cell]
        };
        Self {
            all,
            nearest: best.winner,
            cell,
            ranges,
        }
    }
}

fn optimal_intervals(trial: &[i16], ties: &[i16], limit: i16) -> Vec<[i16; 2]> {
    // At most two command boundaries per labeled record. Join adjacent winning cells
    // but never put losing coefficients between tied optima back into the domain.
    let mut cells: Vec<_> = ties
        .iter()
        .map(|&t| margin::select(trial, t, limit, 0).1.decision_interval)
        .collect();
    cells.sort_unstable();
    let mut ranges = Vec::<[i16; 2]>::new();
    for [lo, hi] in cells {
        if let Some(last) = ranges.last_mut() {
            if i32::from(lo) == i32::from(last[1]) + 1 {
                last[1] = hi;
                continue;
            }
        }
        ranges.push([lo, hi]);
    }
    ranges
}

/// Two monotone decisions share one tick: three constant masks at most. Keep only the
/// integer boundaries, never the physical query, embedding, scores or teacher targets.
pub(super) struct JointBands([(i32, i32, usize); 3]);
impl JointBands {
    pub(super) fn new(bounds: [i16; 2], rows: [[f64; 3]; 2]) -> Self {
        let [lo, hi] = bounds.map(i32::from);
        let opens = |i: usize, t: i32| {
            let [s, a, cut] = rows[i];
            moved(s, a, t as i16) > cut
        };
        let mut breaks = [lo, hi + 1, hi + 1, hi + 1];
        for i in 0..2 {
            let init = opens(i, lo);
            if init != opens(i, hi) {
                let (mut l, mut h) = (lo + 1, hi);
                while l < h {
                    let m = l + (h - l) / 2;
                    if opens(i, m) == init {
                        l = m + 1;
                    } else {
                        h = m;
                    }
                }
                breaks[i + 1] = l;
            }
        }
        breaks.sort_unstable();
        let mut runs = [(0, 0, 0); 3];
        for (slot, w) in runs
            .iter_mut()
            .zip(breaks.windows(2))
            .filter(|(_, w)| w[0] < w[1])
        {
            *slot = (
                w[0],
                w[1],
                2 * usize::from(opens(0, w[0])) + usize::from(opens(1, w[0])),
            );
        }
        Self(runs)
    }

    pub(super) fn counts(&self, ranges: &[[i16; 2]]) -> [u32; 4] {
        let mut out = [0; 4];
        for &[lo, hi] in ranges {
            for &(a, b, mask) in &self.0 {
                out[mask] += (b.min(i32::from(hi) + 1) - a.max(i32::from(lo))).max(0) as u32;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_optima_can_have_a_hole_and_a_flat_loss_need_not_constrain_a_tick() {
        let row = |a, src, base, resp| Observation {
            precise: None,
            score: 0.,
            alignment: a,
            cut: 0.,
            source: src,
            ordinary: base,
            response: resp,
        };
        for limit in [0, 1, 7, 16384] {
            // Both open decisions are equally useful, but they cannot be open together.
            let rows = [row(-1., 0., 1., 0.), row(1., 0., 1., 0.)];
            for obj in [
                InstructionObjective::Ordinary,
                InstructionObjective::Response,
            ] {
                let mut ties = vec![];
                let opt = optimum_and_ties(rows.iter(), 1, limit, obj, Some(&mut ties));
                let regions = optimal_intervals(&opt.trial, &ties, limit);
                let disjoint = matches!(obj, InstructionObjective::Ordinary) && limit > 0;
                let expect = if disjoint {
                    vec![[-limit, -1], [1, limit]]
                } else {
                    vec![[-limit, limit]]
                };
                assert_eq!(regions, expect);
                let scores = [[0., -1., 0.], [0., 1., 0.]];
                let counts = JointBands::new([-limit, limit], scores).counts(&regions);
                assert_eq!(
                    counts,
                    [u32::from(!disjoint), limit as u32, limit as u32, 0]
                );
                assert_eq!(opt.winner, if disjoint { -1 } else { 0 });
            }
        }
        let one_up = f64::from_bits(1.0f64.to_bits() + 1);
        let rows = [row(-1., 0., one_up, 0.), row(1., 0., 1., 0.)];
        let mut ties = vec![];
        let opt = optimum_and_ties(
            rows.iter(),
            1,
            12,
            InstructionObjective::Ordinary,
            Some(&mut ties),
        );
        assert_eq!(optimal_intervals(&opt.trial, &ties, 12), vec![[-12, -1]]);
    }

    #[test]
    fn source_decision_histograms_clip_each_optimal_component_separately() {
        let rows = [[0.125, -1., 0.], [-0.03125, 1., 0.]];
        let bands = JointBands::new([-16384, 16384], rows);
        for ranges in [
            vec![[-16384, -16000], [-1, 0], [32, 32], [130, 16384]],
            vec![[-120, -31], [32, 128]],
            vec![[128, 130]],
        ] {
            let mut reference = [0; 4];
            for &[lo, hi] in &ranges {
                for t in lo..=hi {
                    let on = |i: usize| rows[i][0] + f64::from(t) / 1024. * rows[i][1] > rows[i][2];
                    reference[2 * usize::from(on(0)) + usize::from(on(1))] += 1;
                }
            }
            assert_eq!(bands.counts(&ranges), reference);
        }
    }
}
