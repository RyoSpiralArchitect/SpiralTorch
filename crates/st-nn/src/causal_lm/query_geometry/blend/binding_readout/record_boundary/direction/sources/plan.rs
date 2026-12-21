// SPDX-License-Identifier: AGPL-3.0-or-later
//! One gain for disjoint sets of selected and locally corroborated anchors.
use super::super::Mode;
use super::{drift::AngularGuard, CausalLmResult, Fallback, QueryBindingReadout, QuerySourceRule};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Vote {
    Source(usize),
    Local,
    Veto,
}

impl Vote {
    // Lack of viable tangents or indistinguishable labels is not uncertainty.
    pub(super) fn uncertain(o: &[f32], a: &[f32], b: &[f32], p: &[f32], n: &[f32]) -> Self {
        let metric = QuerySourceRule::TangentCosine;
        if metric.score(o, a, b).is_some()
            && metric
                .score(o, p, n)
                .is_some_and(|s| 1. - s > f64::from(f32::EPSILON))
        {
            Self::Local
        } else {
            Self::Veto
        }
    }
}

#[derive(Default)]
pub(super) struct Plan {
    pub(super) pairs: Vec<usize>,
    pub(super) triples: Vec<usize>,
}

impl Plan {
    pub(super) fn layout(mut self) -> CausalLmResult<(Vec<usize>, Mode)> {
        match (self.pairs.is_empty(), self.triples.is_empty()) {
            (true, true) => Err("no eligible anchors for guarded record direction".into()),
            (true, false) => Ok((self.triples, Mode::Consensus)),
            (false, true) => Ok((self.pairs, Mode::Fused)),
            (false, false) => {
                let pairs = self.pairs.len() / 2;
                self.pairs.extend(self.triples);
                Ok((self.pairs, Mode::Mixed { pairs }))
            }
        }
    }
}

impl QueryBindingReadout {
    /// Fit one shared-budget gain using the same tables and radians as
    /// `resolve_record_directions_with_drift`. Only opt in if both references
    /// may be consulted when all support anchors are inconclusive. Such a
    /// pair still requires local agreement at each query. A split vote,
    /// invalid geometry or insufficient support supplies no references.
    /// Errors if no deployment anchor qualifies. Checkpoints include the
    /// selected pairs and consensus triples, not the source labels.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_guarded_record_direction(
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
            .resolve_sources(sources, contrasts, guard, Fallback::Consensus)?
            .layout()?;
        self.fit_direction(ids, shape, targets, cue, &tokens, mode)
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan;
    use super::*;

    const O: [f32; 3] = [1., 0., 0.];
    const P: [f32; 3] = [1., 1., 0.];
    const N: [f32; 3] = [1., -1., 0.];
    const SIDE: [f32; 3] = [1., 0., 1.];

    #[test]
    fn only_unanimous_uncertainty_can_fall_back() -> CausalLmResult<()> {
        let sources = [
            [0, 1, 7, 2, 9],
            [5, 6, 9, 7, 7],
            [10, 11, 7, 12, 9],
            [15, 17, 7, 16, 9],
            [20, 21, 7, 22, 8],
        ];
        let labels = [[0, 3, 4], [5, 8, 9], [10, 13, 14]];
        let guard = AngularGuard::new(0.008)?;
        let run = |n: usize, first: [&'static [f32]; 4]| {
            plan(&sources, &labels[..n], guard, Fallback::Consensus, |id| {
                if (1..=4).contains(&id) {
                    return first[id - 1];
                }
                match id % 5 {
                    0 => &O,
                    3 => &P,
                    4 => &N,
                    _ => &SIDE,
                }
            })?
            .layout()
        };
        let weak = [&SIDE[..], &SIDE[..], &P[..], &N[..]];
        assert_eq!(run(3, weak)?, (vec![15, 16, 17], Mode::Consensus));
        assert!(run(2, weak).is_err());
        for first in [
            [&P[..], &N[..], &P[..], &N[..]],
            [&O, &SIDE, &P, &N],
            [&SIDE, &SIDE, &P, &P],
            [&SIDE, &SIDE, &O, &N],
        ] {
            assert!(run(3, first).is_err());
        }
        Ok(())
    }

    #[test]
    fn selecting_one_pair_does_not_authorize_another() -> CausalLmResult<()> {
        let sources = [
            [0, 1, 7, 2, 9],
            [5, 7, 9, 6, 7],
            [10, 11, 7, 12, 9],
            [15, 16, 8, 17, 7],
            [20, 21, 7, 22, 8],
            [25, 26, 7, 27, 8],
            [30, 32, 7, 31, 8],
            [35, 36, 9, 37, 7],
            [40, 41, 9, 42, 8],
        ];
        let labels = [
            [0, 3, 4],
            [5, 8, 9],
            [10, 13, 14],
            [15, 18, 19],
            [20, 23, 24],
            [25, 28, 29],
        ];
        let guard = AngularGuard::new(0.008)?;
        let run = |split: bool| {
            plan(&sources, &labels, guard, Fallback::Consensus, |id| {
                match id % 5 {
                    0 => &O,
                    1 | 2 if id >= 15 => &SIDE,
                    1 | 2 if split && id < 5 => {
                        if id == 1 {
                            &N
                        } else {
                            &P
                        }
                    }
                    1 | 3 => &P,
                    _ => &N,
                }
            })?
            .layout()
        };
        assert_eq!(
            run(false)?,
            (vec![35, 37, 30, 31, 32], Mode::Mixed { pairs: 1 })
        );
        assert_eq!(run(true)?, (vec![30, 31, 32], Mode::Consensus));
        Ok(())
    }
}
