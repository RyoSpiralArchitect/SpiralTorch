//! Select among actual discrete serving partitions. Score uncertainty is a training model,
//! not noise applied at inference. Never trade either parent loss for the other.
use super::{axis, Case, Sum, TICK_SCALE};
use crate::causal_lm::span_command::{
    SpanCommandMarginReport, SpanValueReliability, SpanValueReliabilityFitReport,
};

#[derive(Clone, Copy)]
pub(super) enum Window {
    None,
    Additive(u16),
    Relative(SpanValueReliability),
}

impl Window {
    fn active(self) -> bool {
        match self {
            Self::None | Self::Additive(0) => false,
            Self::Additive(_) => true,
            Self::Relative(r) => r.widths() != [0, 0],
        }
    }
    // Endpoint intercept, slope, and strict cut. Keep the old additive cut rather
    // than reassociating the arithmetic at exactly representable boundaries.
    fn lines(self, s: f64, d: f64) -> [(f64, f64, f64); 2] {
        match self {
            Self::Relative(r) => r.endpoints(s, d).map(|(p, v)| (p, v, 0.)),
            Self::Additive(t) => {
                let r = f64::from(t) / TICK_SCALE;
                [(s, d, r), (s, d, -r)]
            }
            Self::None => [(s, d, 0.); 2],
        }
    }
}

pub(super) fn first_change_at(score: f64, slope: f64, cut: f64, limit: u16) -> Option<u16> {
    let side = score > cut;
    if (axis::adjusted(score, slope, limit) > cut) == side {
        return None;
    }
    let (mut lo, mut hi) = (0, limit);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if (axis::adjusted(score, slope, mid) > cut) == side {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(hi)
}

#[derive(Clone, Copy)]
struct Loss {
    hard: f64,
    worst: f64,
    ambiguous: usize,
}

fn measure(cases: &[Case], slopes: &[f64], ticks: u16, window: Window) -> Loss {
    let (mut hard, mut worst) = (Sum::default(), Sum::default());
    let mut ambiguous = 0;
    for (c, &slope) in cases.iter().zip(slopes) {
        let score = c.score.map(|s| axis::adjusted(s, slope, ticks));
        let role = c.role_nll.unwrap_or(c.closed_nll);
        let cost = if score.is_some_and(|s| s > 0.) {
            role
        } else {
            c.closed_nll
        };
        hard.add(cost);
        if window.active() {
            if c.score.is_some_and(|s| {
                let [low, high] = window
                    .lines(s, slope)
                    .map(|(p, d, cut)| axis::adjusted(p, d, ticks) > cut);
                !low && high
            }) {
                ambiguous += 1;
                worst.add(role.max(c.closed_nll));
            } else {
                worst.add(cost);
            }
        }
    }
    let n = cases.len() as u64;
    let hard = hard.mean(n);
    Loss {
        hard,
        worst: if window.active() { worst.mean(n) } else { hard },
        ambiguous,
    }
}

pub(super) struct Choice {
    pub(super) ticks: u16,
    pub(super) partitions: usize,
    pub(super) before: f64,
    pub(super) best: f64,
    pub(super) margin: Option<SpanCommandMarginReport>,
    pub(super) reliability: Option<SpanValueReliabilityFitReport>,
}

#[cfg(test)]
fn select(cases: &[Case], slopes: &[f64], limit: u16, margin: Option<u16>) -> Choice {
    choose(
        cases,
        slopes,
        limit,
        margin.map_or(Window::None, Window::Additive),
    )
}

pub(super) fn choose(cases: &[Case], slopes: &[f64], limit: u16, window: Window) -> Choice {
    let mut trials = vec![];
    for (c, &slope) in cases.iter().zip(slopes) {
        if let Some(s) = c.score {
            if let Some(t) = first_change_at(s, slope, 0., limit) {
                trials.push(t);
            }
            if window.active() {
                for (p, d, cut) in window.lines(s, slope) {
                    if let Some(t) = first_change_at(p, d, cut, limit) {
                        trials.push(t);
                    }
                }
            }
        }
    }
    trials.sort_unstable();
    trials.dedup();
    let base = measure(cases, slopes, 0, window);
    let (mut best, mut winner) = (base, 0);
    for &t in &trials {
        let next = measure(cases, slopes, t, window);
        if next.hard <= base.hard
            && next.worst <= base.worst
            && (next.hard < best.hard || (next.hard == best.hard && next.worst < best.worst))
        {
            best = next;
            winner = t;
        }
    }
    let selection = match (best.hard < base.hard, best.worst < base.worst) {
        (true, true) => "nominal_and_robust",
        (true, false) => "nominal_only",
        (false, true) => "robust_only",
        (false, false) => "kept_parent",
    };
    Choice {
        ticks: winner,
        partitions: 1 + trials.len(),
        before: base.hard,
        best: best.hard,
        margin: if let Window::Additive(r) = window {
            Some(SpanCommandMarginReport {
                score_radius_ticks: r,
                before_worst_mean_nll: base.worst,
                deployed_worst_mean_nll: best.worst,
                before_ambiguous: base.ambiguous,
                deployed_ambiguous: best.ambiguous,
                selection,
            })
        } else {
            None
        },
        reliability: if let Window::Relative(bounds) = window {
            Some(SpanValueReliabilityFitReport {
                bounds,
                before_worst_mean_nll: base.worst,
                deployed_worst_mean_nll: best.worst,
                before_ambiguous: base.ambiguous,
                deployed_ambiguous: best.ambiguous,
                selection,
            })
        } else {
            None
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn case(s: Option<f64>, b: f64, r: f64) -> Case {
        Case {
            prompt: [0; 32],
            command_id: None,
            score: s,
            slot: None,
            values: None,
            closed_nll: b,
            role_nll: s.map(|_| r),
        }
    }
    #[test]
    fn strictly_positive_open_and_closed_at_zero_have_different_margin_edges() {
        let positive = [case(Some(0.0625), 3., 1.)];
        let negative = [case(Some(-0.0625), 1., 3.)];
        assert_eq!(select(&positive, &[1.], 1024, None).ticks, 0);
        let a = select(&positive, &[1.], 1024, Some(128));
        assert_eq!(a.ticks, 65);
        assert_eq!(a.margin.unwrap().selection, "robust_only");
        assert_eq!(select(&negative, &[-1.], 1024, Some(128)).ticks, 64);
        assert_eq!(
            select(&[case(None, 9., 99.)], &[1.], 1024, Some(128))
                .margin
                .unwrap()
                .before_ambiguous,
            0
        );
    }
    #[test]
    fn reject_a_nominal_gain_that_would_increase_parent_worst_loss() {
        let cases = [case(Some(-0.03125), 1., 0.), case(Some(-0.1875), 0., 2.)];
        assert_eq!(select(&cases, &[0.125, 0.25], 512, None).ticks, 257);
        assert_eq!(select(&cases, &[0.125, 0.25], 512, Some(128)).ticks, 0);
    }
    #[test]
    fn relative_partitions_match_exhaustive_four_corner_losses() {
        let cases = [
            case(Some(-0.375), 2., 0.),
            case(Some(0.25), 1., 3.),
            case(Some(-0.5), 0., 1.),
            case(None, 2., 9.),
        ];
        for slopes in [[1., -0.5, 0.25, 1.], [-1., 0.5, -0.25, 1.], [0.; 4]] {
            for (a, b) in [(0, 0), (256, 0), (0, 256), (256, 256), (1023, 1023)] {
                let bounds = SpanValueReliability::new(a, b).unwrap();
                let evaluate = |t: u16| {
                    let mut hard = 0.;
                    let mut worst = 0.;
                    let mut ambiguous = 0;
                    for (c, d) in cases.iter().zip(slopes) {
                        let Some(s) = c.score else {
                            hard += c.closed_nll;
                            worst += c.closed_nll;
                            continue;
                        };
                        let cost = |open| {
                            if open {
                                c.role_nll.unwrap()
                            } else {
                                c.closed_nll
                            }
                        };
                        let k = f64::from(t) / 1024.;
                        hard += cost(s + k * d > 0.);
                        let mut any = false;
                        let mut all = true;
                        for x in [-1., 1.] {
                            for y in [-1., 1.] {
                                let open = (s + x * (a as f64 / 1024.) * s.abs())
                                    + k * (d + y * (b as f64 / 1024.) * d.abs())
                                    > 0.;
                                all &= open;
                                any |= open;
                            }
                        }
                        ambiguous += usize::from(any && !all);
                        worst += cost(any).max(cost(all));
                    }
                    (hard / 4., worst / 4., ambiguous)
                };
                let base = evaluate(0);
                let mut best = (0, base);
                for t in 1..=1025 {
                    let r = evaluate(t);
                    if r.0 <= base.0
                        && r.1 <= base.1
                        && (r.0 < best.1 .0 || (r.0 == best.1 .0 && r.1 < best.1 .1))
                    {
                        best = (t, r);
                    }
                }
                let got = choose(&cases, &slopes, 1025, Window::Relative(bounds));
                assert_eq!(got.ticks, best.0);
                let r = got.reliability.unwrap();
                assert_eq!(
                    (got.best, r.deployed_worst_mean_nll, r.deployed_ambiguous),
                    best.1
                );
                if a == 0 && b == 0 {
                    assert_eq!(got.ticks, select(&cases, &slopes, 1025, None).ticks);
                }
            }
        }
    }
    #[test]
    fn discrete_partitions_match_independent_exhaustion_in_conflicting_batches() {
        let cases = [
            case(Some(-0.25), 2., 1.),
            case(Some(0.125), 1., 3.),
            case(Some(-0.5), 0., 2.),
            case(Some(0.), 4., 2.),
            case(None, 2., 99.),
        ];
        for slopes in [
            [0.5, -0.25, 0.5, -0.125, 1.],
            [-1., 0.25, -0.25, 0.5, -1.],
            [0.; 5],
        ] {
            for limit in [0, 1, 128, 1025] {
                for r in [0, 1, 128, 1023] {
                    let radius = f64::from(r) / 1024.;
                    let eval = |t| {
                        let mut a = 0.;
                        let mut w = 0.;
                        for (c, slope) in cases.iter().zip(slopes) {
                            let cost = |delta| {
                                if c.score
                                    .is_some_and(|s| s + f64::from(t) / 1024. * slope + delta > 0.)
                                {
                                    c.role_nll.unwrap()
                                } else {
                                    c.closed_nll
                                }
                            };
                            a += cost(0.);
                            w += cost(-radius).max(cost(radius));
                        }
                        (a, w)
                    };
                    let base = eval(0);
                    let best = (0..=limit)
                        .filter(|&t| {
                            let e = eval(t);
                            e.0 <= base.0 && e.1 <= base.1
                        })
                        .min_by(|x, y| {
                            let a = eval(*x);
                            let b = eval(*y);
                            a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(x.cmp(y))
                        })
                        .unwrap();
                    let got = select(&cases, &slopes, limit, Some(r));
                    assert_eq!(got.ticks, best);
                    if r == 0 {
                        assert_eq!(got.ticks, select(&cases, &slopes, limit, None).ticks);
                    }
                }
            }
        }
    }
}
