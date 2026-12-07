//! Full-vocabulary greedy competition when only the direct successor columns move.
//! Gains are nonnegative binary64 values; logits and the ID tie-break are those of serving.
use super::CausalLmResult;
use serde::Serialize;

const MAX_INTERVALS: usize = 2048;

pub(super) fn shifted(base: f32, scale: f64, mass: f64) -> f32 {
    (f64::from(base) + scale * mass) as f32
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct GainColumn {
    pub id: usize,
    /// Before the direct shift on a moving column; the final logit on a fixed column.
    pub base: f64,
    /// weight * mass is the gain slope before rounding, not a derivative of the served logit.
    pub mass: f64,
    /// v2 overlap: add to the rounded direct logit, then round to binary32 again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuation_shift: Option<f64>,
}

impl GainColumn {
    fn logit(&self, scale: f64) -> f64 {
        let direct = if scale == 0. || self.mass == 0. {
            self.base as f32
        } else {
            shifted(self.base as f32, scale, self.mass)
        };
        f64::from(
            self.continuation_shift
                .map_or(direct, |d| shifted(direct, 1., d)),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct GainDecision {
    pub gain: f64,
    pub winner: usize,
    pub target_logit: f64,
    pub rival: usize,
    pub rival_logit: f64,
    pub margin: f64,
}

#[derive(Debug, Serialize)]
pub struct GainCrossing {
    /// already_wins, first_win, never_wins, or unresolved at the fixed interval budget.
    pub status: &'static str,
    pub first: Option<GainDecision>,
    pub predecessor: Option<GainDecision>,
    /// Lowest not-yet-excluded gain and an optional observed winning witness, not an estimate.
    pub unresolved_from: Option<f64>,
    pub witness: Option<GainDecision>,
    pub intervals: usize,
    pub max_intervals: usize,
}

#[derive(Debug, Serialize)]
pub struct SpanGainCrossover {
    pub schema: &'static str,
    pub parent_id: String,
    pub route_id: String,
    pub decision: usize,
    pub evaluated_tokens: usize,
    pub vocabulary: usize,
    pub target: usize,
    pub weight: f64,
    /// The target, every other gain-dependent column, and the best gain-independent rival (if any).
    pub columns: Vec<GainColumn>,
    pub zero: GainDecision,
    pub half: GainDecision,
    pub deployed: GainDecision,
    pub one: GainDecision,
    pub crossing: GainCrossing,
}

fn ahead(x: f64, id: usize, y: f64, other: usize) -> bool {
    x > y || (x == y && id < other)
}

pub(crate) struct Row {
    target: usize,
    weight: f64,
    pub(crate) columns: Vec<GainColumn>,
}

impl Row {
    pub(crate) fn new(
        base: &[f32],
        target: usize,
        weight: f64,
        moves: [(usize, f64); 2],
    ) -> CausalLmResult<Self> {
        Self::with_continuation(base, target, weight, moves, [(0, 0.); 2])
    }

    fn with_continuation(
        base: &[f32],
        target: usize,
        weight: f64,
        moves: [(usize, f64); 2],
        after: [(usize, f64); 2],
    ) -> CausalLmResult<Self> {
        if base.len() < 2
            || target >= base.len()
            || !weight.is_finite()
            || weight <= 0.
            || moves.iter().any(|&(id, m)| {
                id >= base.len()
                    || !(0. ..=1.).contains(&m)
                    || !shifted(base[id], weight, m).is_finite()
            })
            || (moves[0].0 == moves[1].0 && moves[0].1 != 0. && moves[1].1 != 0.)
            || after
                .iter()
                .any(|&(id, d)| id >= base.len() || !d.is_finite())
            || (after[0].0 == after[1].0 && after[0].1 != 0. && after[1].1 != 0.)
        {
            return Err("invalid direct successor competition".into());
        }
        let mut columns = Vec::with_capacity(4);
        let mut fixed: Option<GainColumn> = None;
        for (id, &x) in base.iter().enumerate() {
            if !x.is_finite() {
                return Err("nonfinite successor competition row".into());
            }
            let mass = moves
                .iter()
                .find(|&&(i, m)| i == id && m != 0.)
                .map_or(0., |v| v.1);
            let mut col = GainColumn {
                id,
                base: x.into(),
                mass,
                continuation_shift: after
                    .iter()
                    .find(|&&(i, d)| i == id && d != 0.)
                    .map(|v| v.1),
            };
            if col.continuation_shift.is_some() {
                let zero = col.logit(0.);
                if !zero.is_finite() || !col.logit(weight).is_finite() {
                    return Err("nonfinite continuation competition logit".into());
                }
                if mass == 0. {
                    col.base = zero;
                    col.continuation_shift = None;
                }
            }
            if mass != 0. || id == target {
                columns.push(col)
            } else if fixed.is_none_or(|z| ahead(col.base, id, z.base, z.id)) {
                fixed = Some(col)
            }
        }
        columns.extend(fixed);
        Ok(Self {
            target,
            weight,
            columns,
        })
    }

    pub(crate) fn at(&self, g: f64) -> GainDecision {
        let mut target = 0.;
        let mut rival = (usize::MAX, f64::NEG_INFINITY);
        for c in &self.columns {
            let z = c.logit(self.weight * g);
            if c.id == self.target {
                target = z
            } else if ahead(z, c.id, rival.1, rival.0) {
                rival = (c.id, z)
            }
        }
        GainDecision {
            gain: g,
            target_logit: target,
            rival: rival.0,
            rival_logit: rival.1,
            winner: if ahead(target, self.target, rival.1, rival.0) {
                self.target
            } else {
                rival.0
            },
            margin: target - rival.1,
        }
    }

    fn crossing(
        &self,
        start: GainDecision,
        end: GainDecision,
        extra: [GainDecision; 2],
        cap: usize,
    ) -> GainCrossing {
        self.search(start, end, extra, cap, 0.)
    }

    pub(crate) fn first_with_clearance(&self, gap: f64) -> CausalLmResult<GainCrossing> {
        if !gap.is_finite() || gap < 0. {
            return Err("clearance must be a finite nonnegative logit gap".into());
        }
        Ok(self.search(
            self.at(0.),
            self.at(1.),
            [self.at(0.25), self.at(0.5)],
            MAX_INTERVALS,
            gap,
        ))
    }
    fn search(
        &self,
        start: GainDecision,
        end: GainDecision,
        extra: [GainDecision; 2],
        cap: usize,
        gap: f64,
    ) -> GainCrossing {
        let mut search = Search {
            row: self,
            gap,
            count: 0,
            cap,
            best: None,
        };
        for v in [end, extra[0], extra[1]] {
            search.note(v)
        }
        let t = self.columns.iter().find(|c| c.id == self.target).unwrap();
        let result = if search.accepts(start) {
            Outcome::First(start)
        } else if t.mass == 0.
            || self.columns.iter().any(|c| {
                c.id < t.id
                    && c.base >= t.base
                    && c.mass >= t.mass
                    && c.continuation_shift.unwrap_or(0.) >= t.continuation_shift.unwrap_or(0.)
            })
        {
            Outcome::Empty
        } else {
            search.visit(start, end)
        };
        let mut r = GainCrossing {
            status: "never_wins",
            first: None,
            predecessor: None,
            unresolved_from: None,
            witness: None,
            intervals: search.count,
            max_intervals: cap,
        };
        match result {
            Outcome::Empty => {}
            Outcome::First(s) => {
                r.status = if s.gain == 0. {
                    "already_wins"
                } else {
                    "first_win"
                };
                r.first = Some(s);
                if s.gain > 0. {
                    r.predecessor = Some(self.at(f64::from_bits(s.gain.to_bits() - 1)))
                }
            }
            Outcome::Unknown(lo) => {
                r.status = "unresolved";
                r.unresolved_from = Some(lo);
                r.witness = search.best
            }
        }
        r
    }
}

enum Outcome {
    Empty,
    First(GainDecision),
    Unknown(f64),
}
struct Search<'a> {
    row: &'a Row,
    gap: f64,
    count: usize,
    cap: usize,
    best: Option<GainDecision>,
}

impl Search<'_> {
    fn accepts(&self, s: GainDecision) -> bool {
        s.winner == self.row.target && s.margin >= self.gap
    }
    fn note(&mut self, s: GainDecision) {
        if self.accepts(s) && self.best.is_none_or(|b| s.gain < b.gain) {
            self.best = Some(s)
        }
    }
    fn visit(&mut self, left: GainDecision, right: GainDecision) -> Outcome {
        if self.accepts(left) {
            return Outcome::First(left);
        }
        // Each individual rounded column is nondecreasing. The winner need not be.
        // This rival at the left is a valid lower bound throughout the interval.
        if !ahead(
            right.target_logit,
            self.row.target,
            left.rival_logit,
            left.rival,
        ) || right.target_logit - left.rival_logit < self.gap
        {
            return Outcome::Empty;
        }
        let (lo, hi) = (left.gain.to_bits(), right.gain.to_bits());
        if hi - lo == 1 {
            return if self.accepts(right) {
                Outcome::First(right)
            } else {
                Outcome::Empty
            };
        }
        if self.count == self.cap {
            return Outcome::Unknown(f64::from_bits(lo + 1));
        }
        self.count += 1;
        let mid = self.row.at(f64::from_bits(lo + (hi - lo) / 2));
        self.note(mid);
        match self.visit(left, mid) {
            Outcome::Empty => self.visit(mid, right),
            other => other,
        }
    }
}

pub(crate) struct GainContext<'a> {
    pub parent: &'a str,
    pub route: &'a str,
    pub decision: usize,
    pub evaluated_tokens: usize,
}
pub(crate) fn compare(
    base: &[f32],
    target: usize,
    weight: f64,
    moves: [(usize, f64); 2],
    after: [(usize, f64); 2],
    gain: f64,
    ctx: GainContext<'_>,
) -> CausalLmResult<SpanGainCrossover> {
    if !(0. ..=1.).contains(&gain) {
        return Err("invalid deployed successor gain".into());
    }
    let row = Row::with_continuation(base, target, weight, moves, after)?;
    let (zero, half, deployed, one) = (row.at(0.), row.at(0.5), row.at(gain), row.at(1.));
    let crossing = row.crossing(zero, one, [half, deployed], MAX_INTERVALS);
    Ok(SpanGainCrossover {
        schema: if row.columns.iter().any(|c| c.continuation_shift.is_some()) {
            "spiraltorch.span_gain_crossover.v2"
        } else {
            "spiraltorch.span_gain_crossover.v1"
        },
        parent_id: ctx.parent.into(),
        route_id: ctx.route.into(),
        decision: ctx.decision,
        evaluated_tokens: ctx.evaluated_tokens,
        vocabulary: base.len(),
        target,
        weight,
        columns: row.columns,
        zero,
        half,
        deployed,
        one,
        crossing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cross(r: &Row) -> GainCrossing {
        r.crossing(r.at(0.), r.at(1.), [r.at(0.25), r.at(0.5)], MAX_INTERVALS)
    }
    #[test]
    fn continuation_follows_the_direct_cast_at_endpoints_and_the_first_winning_gain() {
        let tiny = 2_f32.powi(-24);
        let base = [1., tiny];
        let weight = f64::from(tiny);
        let moves = [(1, 1.), (0, 0.)];
        let after = [(1, 1.), (0, 0.)];
        let report = compare(
            &base,
            1,
            weight,
            moves,
            after,
            1.,
            GainContext {
                parent: "parent",
                route: "route",
                decision: 2,
                evaluated_tokens: 3,
            },
        )
        .unwrap();
        assert_eq!(report.schema, "spiraltorch.span_gain_crossover.v2");
        let col = report.columns.iter().find(|c| c.id == 1).unwrap();
        assert_eq!(
            (col.base, col.mass, col.continuation_shift),
            (weight, 1., Some(1.))
        );

        let check = |s: GainDecision| {
            let direct = (f64::from(base[1]) + weight * s.gain) as f32;
            let served = f64::from((f64::from(direct) + 1.) as f32);
            assert_eq!((s.target_logit, s.rival, s.rival_logit), (served, 0, 1.));
            assert_eq!(
                (s.winner, s.margin),
                (usize::from(served > 1.), served - 1.)
            );
        };
        let continuation_first = (f64::from(tiny) + 1.) as f32;
        assert_eq!((f64::from(continuation_first) + weight) as f32, 1.);
        assert_eq!(report.zero.margin, 0.);
        assert_eq!(report.deployed.margin, f64::from(f32::EPSILON));
        assert_eq!(report.one.target_logit, 1. + f64::from(f32::EPSILON));
        assert_eq!(report.crossing.status, "first_win");
        let p = report.crossing.predecessor.unwrap();
        let f = report.crossing.first.unwrap();
        for s in [report.zero, report.half, report.deployed, report.one, p, f] {
            check(s);
        }
        assert_eq!((p.winner, f.winner), (0, 1));
        assert_eq!(p.gain.to_bits() + 1, f.gain.to_bits());

        let r = Row::with_continuation(&base, 1, weight, moves, after).unwrap();
        // Positive ideal slope does not confer a rounded advantage on this plateau.
        assert_eq!(r.at(2_f64.powi(-25)).margin, 0.);
        let bounded = r.crossing(report.zero, report.one, [report.half, report.deployed], 0);
        assert_eq!(bounded.status, "unresolved");
        assert!(bounded.first.is_none());
        check(bounded.witness.unwrap());
    }

    #[test]
    fn dominance_and_fixed_rival_selection_include_the_final_shift() {
        let base = [0., 0., 1.25, 1.25, 1.];
        let moves = [(0, 0.5), (1, 0.5)];
        let r = Row::with_continuation(&base, 1, 2., moves, [(1, 1.), (4, 0.5)]).unwrap();
        assert_eq!(r.columns.len(), 3);
        assert_eq!((r.at(0.).rival, r.at(0.).margin), (4, -0.5));
        assert_eq!((r.at(0.5).winner, r.at(0.5).margin), (1, 0.));
        // ID 0 has the same direct base and slope as the target, but not its continuation.
        let c = cross(&r);
        assert_eq!(c.status, "first_win");
        assert_eq!(
            (c.predecessor.unwrap().winner, c.first.unwrap().winner),
            (4, 1)
        );
        let legacy = compare(
            &base,
            1,
            2.,
            moves,
            [(4, 0.25), (0, 0.)],
            0.5,
            GainContext {
                parent: "parent",
                route: "route",
                decision: 2,
                evaluated_tokens: 3,
            },
        )
        .unwrap();
        assert_eq!(legacy.schema, "spiraltorch.span_gain_crossover.v1");
        assert_eq!(legacy.zero.rival, 2); // Three gain-independent rivals tie.
    }
    #[test]
    fn middle_win_is_not_monotone_and_rival_changes() {
        let r = Row::new(&[1., 0., -1.8, 0.99], 1, 16., [(1, 0.4), (2, 0.6)]).unwrap();
        assert_eq!(
            (r.at(0.).winner, r.at(0.5).winner, r.at(1.).winner),
            (0, 1, 2)
        );
        let s = cross(&r);
        assert_eq!(s.status, "first_win");
        let (a, b) = (s.predecessor.unwrap(), s.first.unwrap());
        assert_eq!(a.gain.to_bits() + 1, b.gain.to_bits());
        assert_eq!((a.winner, b.winner), (0, 1));
        let bounded = r.crossing(r.at(0.), r.at(1.), [r.at(0.25), r.at(0.5)], 0);
        assert_eq!(bounded.status, "unresolved");
        assert!(bounded.first.is_none());
        assert_eq!(bounded.witness.unwrap().winner, 1);
    }
    #[test]
    fn lower_id_wins_rounded_ties_only() {
        for (id, base) in [(0, [0., 1.]), (1, [1., 0.])] {
            let r = Row::new(&base, id, 2., [(id, 1.), (id, 0.)]).unwrap();
            let c = cross(&r);
            let a = c.first.unwrap();
            assert_eq!(a.winner, id);
            assert_ne!(c.predecessor.unwrap().winner, id);
            if id == 0 {
                assert!(a.gain < 0.5);
                assert_eq!(a.margin, 0.)
            } else {
                assert!(a.gain > 0.5);
                assert!(a.margin > 0.)
            }
        }
    }
    #[test]
    fn clearance_requires_the_actual_gap_even_when_the_target_already_wins() {
        let r = Row::new(&[1., 1., -1.8], 0, 16., [(0, 0.4), (2, 0.6)]).unwrap();
        assert_eq!(r.first_with_clearance(0.).unwrap().status, "already_wins");
        let s = r.first_with_clearance(0.25).unwrap();
        let f = s.first.unwrap();
        let p = s.predecessor.unwrap();
        assert_eq!(p.gain.to_bits() + 1, f.gain.to_bits());
        assert!(f.margin >= 0.25 && p.margin < 0.25);
        assert_eq!(s.status, "first_win");
        assert_eq!(r.first_with_clearance(64.).unwrap().status, "never_wins");
        for v in [-1., f64::NAN, f64::INFINITY] {
            assert!(r.first_with_clearance(v).is_err())
        }
    }
    #[test]
    fn initial_unreachable_and_invalid_inputs() {
        let row = |id| Row::new(&[3., 0., 0.], id, 1., [(1, 0.5), (2, 0.5)]).unwrap();
        assert_eq!(cross(&row(0)).status, "already_wins");
        assert_eq!(cross(&row(2)).status, "never_wins");
        for (z, id, w, m) in [
            (vec![1.], 0, 1., [(0, 1.), (0, 0.)]),
            (vec![f32::NAN, 1.], 1, 1., [(0, 1.), (0, 0.)]),
            (vec![1., 0.], 2, 1., [(0, 1.), (0, 0.)]),
            (vec![1., 0.], 1, 0., [(0, 1.), (0, 0.)]),
            (vec![1., 0.], 1, 1., [(0, 0.5), (0, 0.5)]),
            (vec![1., 0.], 1, 1., [(1, -0.5), (0, 0.)]),
        ] {
            assert!(Row::new(&z, id, w, m).is_err());
        }
    }
    #[test]
    fn sparse_competitors_match_independent_dense_rows() {
        for seed in 0..19 {
            let z: Vec<f32> = (0..17)
                .map(|i| (((3 * i + 7 * seed) % 13) as f32 - 6.) / 9.)
                .collect();
            let a = seed % 17;
            let b = (a + 5) % 17;
            let m = f64::from(seed as u32) / 20.;
            let moves = [(a, m), (b, 1. - m)];
            for target in 0..17 {
                let r = Row::new(&z, target, 7., moves).unwrap();
                for i in 0..=32 {
                    let g = i as f64 / 32.;
                    let mut dense = z.clone();
                    for (j, m) in moves {
                        dense[j] = (f64::from(z[j]) + 7. * g * m) as f32
                    }
                    let mut ids: Vec<_> = (0..17).collect();
                    ids.sort_by(|&x, &y| dense[y].partial_cmp(&dense[x]).unwrap().then(x.cmp(&y)));
                    let s = r.at(g);
                    assert_eq!(s.winner, ids[0]);
                    assert_eq!(s.rival, *ids.iter().find(|&&j| j != target).unwrap());
                    assert_eq!(s.target_logit, f64::from(dense[target]));
                }
            }
        }
    }
}
