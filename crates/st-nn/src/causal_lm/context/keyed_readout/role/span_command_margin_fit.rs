//! Select among actual discrete serving partitions. Score uncertainty is a training model,
//! not noise applied at inference. Never trade either parent loss for the other.
use super::{axis, Case, TICK_SCALE};
use crate::causal_lm::context::keyed_readout::expansion::Partials;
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

#[derive(Clone)]
struct Loss {
    hard: Partials,
    worst: Partials,
    ambiguous: usize,
}

fn measure(cases: &[Case], slopes: &[f64], ticks: u16, window: Window) -> Loss {
    let (mut hard, mut worst) = (Partials::default(), Partials::default());
    let mut ambiguous = 0;
    for (c, &slope) in cases.iter().zip(slopes) {
        let score = c.score.map(|s| axis::adjusted(s, slope, ticks));
        let cost = c.cost(score.is_some_and(|s| s > 0.));
        hard.accumulate(cost);
        if window.active() {
            if c.score.is_some_and(|s| {
                let [low, high] = window
                    .lines(s, slope)
                    .map(|(p, d, cut)| axis::adjusted(p, d, ticks) > cut);
                !low && high
            }) {
                ambiguous += 1;
                let role_is_worse = c.cost(true).compare(c.cost(false)).is_gt();
                worst.accumulate(c.cost(role_is_worse));
            } else {
                worst.accumulate(cost);
            }
        }
    }
    if !window.active() {
        worst = hard.clone();
    }
    Loss {
        hard,
        worst,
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
    let (mut best, mut winner) = (base.clone(), 0);
    for &t in &trials {
        let next = measure(cases, slopes, t, window);
        // All partitions contain the same cases. Compare unrounded sums,
        // not display means that can conceal a regression on one row.
        if next.hard.compare(&base.hard).is_le()
            && next.worst.compare(&base.worst).is_le()
            && next
                .hard
                .compare(&best.hard)
                .then_with(|| next.worst.compare(&best.worst))
                .is_lt()
        {
            best = next;
            winner = t;
        }
    }
    let selection = match (
        best.hard.compare(&base.hard).is_lt(),
        best.worst.compare(&base.worst).is_lt(),
    ) {
        (true, true) => "nominal_and_robust",
        (true, false) => "nominal_only",
        (false, true) => "robust_only",
        (false, false) => "kept_parent",
    };
    let mean = |loss: &Partials| super::display(loss, cases.len());
    Choice {
        ticks: winner,
        partitions: 1 + trials.len(),
        before: mean(&base.hard),
        best: mean(&best.hard),
        margin: if let Window::Additive(r) = window {
            Some(SpanCommandMarginReport {
                score_radius_ticks: r,
                before_worst_mean_nll: mean(&base.worst),
                deployed_worst_mean_nll: mean(&best.worst),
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
                before_worst_mean_nll: mean(&base.worst),
                deployed_worst_mean_nll: mean(&best.worst),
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
    use super::super::{display, mean};
    use super::*;
    fn case(s: Option<f64>, b: f64, r: f64) -> Case {
        Case {
            prompt: [0; 32],
            command_id: None,
            score: s,
            slot: None,
            values: None,
            closed_nll: mean(&[b]),
            role_nll: s.map(|_| mean(&[r])),
        }
    }
    #[test]
    fn token_logit_terms_guard_unequal_length_answer_risk() {
        use super::super::{loss, Tensor};
        let score = |xs: &[[f32; 2]], id| {
            let mut cost = Partials::default();
            for row in xs {
                loss(
                    &Tensor::from_vec(1, 2, row.to_vec()).unwrap(),
                    id,
                    xs.len(),
                    &mut cost,
                )
                .unwrap();
            }
            cost
        };
        let h = 2_f32.powi(60);
        let mut a = case(Some(0.), 0., 0.);
        a.closed_nll = score(&[[4., h], [0., 0.]], 0);
        a.role_nll = Some(score(&[[0., h], [0., 0.]], 0));
        let mut b = case(Some(0.), 0., 0.);
        b.closed_nll = score(&[[0., 0.]], 1);
        b.role_nll = Some(score(&[[-4., 0.]], 1));
        let cases = [a, b];
        assert!(cases[0].change(true).is_gt() && cases[1].change(true).is_lt());
        assert_eq!(select(&cases, &[1., 1.], 1024, None).ticks, 0);
        let bounds = SpanValueReliability::new(64, 64).unwrap();
        assert_eq!(
            choose(&cases, &[1., 1.], 1024, Window::Relative(bounds)).ticks,
            0
        );
    }

    #[test]
    fn final_division_rounds_once_for_supported_answer_sizes() {
        let h = 2_f64.powi(60);
        for n in 1..=32 {
            for x in [h - 128., h, 0.1, f64::from_bits(1), f64::from_bits(3)] {
                assert_eq!(display(&mean(&vec![x; n]), 1), x);
            }
        }
        assert_eq!(display(&mean(&[h - 128., h]), 1), h);
        assert_eq!(display(&mean(&[h - 256., h - 128.]), 1), h - 256.);
        assert_eq!(display(&mean(&[f64::from_bits(1), 0.]), 1), 0.);
    }

    #[test]
    fn paired_token_costs_survive_answer_and_partition_rounding() {
        let large = 2_f64.powi(60);
        let mut a = case(Some(0.), 0., 0.);
        a.closed_nll = mean(&[large, 0.]);
        let mut cases = [a, case(Some(0.), 2., 1.)];
        for (increase, expected) in [(4., 0), (2., 0), (1., 1)] {
            cases[0].role_nll = Some(mean(&[large, increase]));
            assert_eq!(select(&cases, &[1., 1.], 1024, None).ticks, expected);
            assert_eq!(
                super::super::super::select(&cases, 1, |_| true).0,
                -(expected as i16)
            );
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
    fn robust_gain_cannot_hide_a_nominal_regression_below_display_precision() {
        let cases = [case(Some(0.), 2e-22, 5e-22), case(Some(0.0625), 3., 1.)];
        let result = select(&cases, &[1., 0.998], 1024, Some(128));
        assert_eq!(result.ticks, 0);
        assert_eq!(result.margin.unwrap().selection, "kept_parent");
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
                            hard += display(c.cost(false), 1);
                            worst += display(c.cost(false), 1);
                            continue;
                        };
                        let cost = |open| display(c.cost(open), 1);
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
                                let open = c
                                    .score
                                    .is_some_and(|s| s + f64::from(t) / 1024. * slope + delta > 0.);
                                display(c.cost(open), 1)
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
