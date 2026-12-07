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
    pub base: f64,
    pub mass: f64,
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
    /// The target, every other moving column, and the best untouched non-target (if any).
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
            let col = GainColumn {
                id,
                base: x.into(),
                mass,
            };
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
            let z = if c.mass == 0. || g == 0. {
                c.base
            } else {
                f64::from(shifted(c.base as f32, self.weight * g, c.mass))
            };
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
            || self
                .columns
                .iter()
                .any(|c| c.id < t.id && c.base >= t.base && c.mass >= t.mass)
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
    gain: f64,
    ctx: GainContext<'_>,
) -> CausalLmResult<SpanGainCrossover> {
    if !(0. ..=1.).contains(&gain) {
        return Err("invalid deployed successor gain".into());
    }
    let row = Row::new(base, target, weight, moves)?;
    let (zero, half, deployed, one) = (row.at(0.), row.at(0.5), row.at(gain), row.at(1.));
    let crossing = row.crossing(zero, one, [half, deployed], MAX_INTERVALS);
    Ok(SpanGainCrossover {
        schema: "spiraltorch.span_gain_crossover.v1",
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
