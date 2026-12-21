use super::CausalLmPairedRoleCommonStatus;
use crate::causal_lm::context::keyed_readout::expansion::Partials;

pub(super) struct ReciprocalLoss {
    pub margins: [f64; 2],
    pub margin: f64,
    pub nll: f64,
    pub negative_slope: f64,
}

pub(super) fn reciprocal_loss(rows: [&[f32]; 2], ids: [usize; 2]) -> ReciprocalLoss {
    // The displayed per-row margins can each lose the only discriminating
    // bits. Sum the four logits before rounding the reciprocal objective.
    let mut total = Partials::default();
    let margins = [0, 1].map(|i| {
        let target = f64::from(rows[i][ids[i]]);
        let foil = f64::from(rows[i][ids[1 - i]]);
        total.add(target);
        total.add(-foil);
        target - foil
    });
    let margin = total.total() * 0.5;
    let tail = libm::exp(-margin.abs());
    let negative_slope = if margin >= 0. {
        tail / (1. + tail)
    } else {
        1. / (1. + tail)
    };
    ReciprocalLoss {
        margins,
        margin,
        nll: (-margin).max(0.) + libm::log1p(tail),
        negative_slope,
    }
}

/// A drop in the displayed objective is necessary but not sufficient. Rounding
/// the two means separately can turn a losing trade into an apparent gain.
pub(super) fn confirm_gain(
    [a, b]: [f64; 2],
    [c, d]: [f64; 2],
    [prior, candidate]: [f64; 2],
    mix: f64,
) -> CausalLmPairedRoleCommonStatus {
    use CausalLmPairedRoleCommonStatus::*;
    let mut lower = Partials::default();
    let mut upper = Partials::default();
    for x in [a, b, -c, -d] {
        lower.add(x);
        upper.add(x);
    }
    if lower.leading() < 0. {
        return WouldRegress;
    }
    if mix == 0. || candidate <= prior {
        return Accepted;
    }

    // Twice the gain is S + mix * (2 * (prior - candidate) - S), where
    // S = a + b - c - d. A product has at most 106 significant bits; a
    // normal FMA residual is exact. Only tiny residuals can underflow.
    for x in [-a, -b, c, d, 2. * prior, -2. * candidate] {
        let product = mix * x;
        let residual = mix.mul_add(x, -product);
        lower.add(product);
        upper.add(product);
        if residual.is_normal() {
            lower.add(residual);
            upper.add(residual);
        } else {
            lower.add(residual.next_down());
            upper.add(residual.next_up());
        }
    }
    if lower.leading() > 0. {
        Accepted
    } else if upper.leading() < 0. {
        WouldRegress
    } else {
        NoMeasuredGain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_mixed_objective_can_hide_a_losing_trade() {
        use super::super::raw_score;
        let score = |z, x| {
            let a = [z, 0., 2_f32.powi(53)];
            let b = [x, 0., -100.];
            let nll = [raw_score(&a, 0).nll, raw_score(&b, 1).nll];
            let pair = reciprocal_loss([&a, &b], [0, 1]).nll;
            let displayed = 0.25 * (nll[0] + nll[1]) + 0.5 * pair;
            (nll, pair, displayed)
        };
        let (before, prior, old) = score(-0.5, 0.6);
        let (trial, candidate, new) = score(-1., 0.5);
        assert_eq!(old - new, 0.5);
        assert_eq!(before[0], trial[0]);
        assert!(0.25 * (before[1] - trial[1]) + 0.5 * (prior - candidate) < -0.049);
        assert_eq!(
            confirm_gain(before, trial, [prior, candidate], 0.5),
            CausalLmPairedRoleCommonStatus::WouldRegress
        );
    }

    #[test]
    fn exact_product_residuals_cancel_even_when_larger_than_the_gain() {
        use super::super::raw_score;
        let m = 2_f32.powi(30);
        let mix = 0.75_f64.next_up();
        let score = |x, y| {
            let a = [m, x, 3. * 2_f32.powi(109)];
            let b = [0., y, 2_f32.powi(57)];
            let nll = [raw_score(&a, 0).nll, raw_score(&b, 1).nll];
            let pair = reciprocal_loss([&a, &b], [0, 1]).nll;
            let displayed = (1. - mix) * ((nll[0] + nll[1]) * 0.5) + mix * pair;
            (nll, pair, displayed)
        };
        let (before, prior, old) = score(m - 64., -32.);
        let (trial, candidate, new) = score(m, 0.);
        assert_eq!(old - new, 2_f64.powi(55));
        assert_eq!(before[0], trial[0]);
        let gain = 0.5 * (1. - mix) * (before[1] - trial[1]) + mix * (prior - candidate);
        assert!((3.48..3.49).contains(&gain));
        assert_eq!(
            confirm_gain(before, trial, [prior, candidate], mix),
            CausalLmPairedRoleCommonStatus::Accepted
        );
    }

    #[test]
    fn trading_ce_against_reciprocal_loss_requires_a_strict_gain() {
        use CausalLmPairedRoleCommonStatus::*;
        let check = |mix| confirm_gain([4., 1.], [2., 1.], [1., 2.], mix);
        assert_eq!(check(0.), Accepted);
        assert_eq!(check(0.5_f64.next_down()), Accepted);
        assert_eq!(check(0.5), NoMeasuredGain);
        assert_eq!(check(0.5_f64.next_up()), WouldRegress);
        assert_eq!(check(1.), WouldRegress);
        let tiny = f64::from_bits(1);
        assert_eq!(
            confirm_gain([56., 0.], [56., tiny], [2., 1.], 1.),
            WouldRegress
        );
        assert_eq!(
            confirm_gain([tiny, 0.], [0.; 2], [0., tiny], 0.5),
            NoMeasuredGain
        );
    }

    #[test]
    fn small_contrast_survives_large_shared_logit_in_either_column() {
        let big = 2_f32.powi(60);
        for (a, b, ids) in [
            ([big, 1.], [big, 3.], [0, 1]),
            ([1., big], [3., big], [1, 0]),
            ([big, 3.], [big, 1.], [1, 0]),
        ] {
            let score = reciprocal_loss([&a, &b], ids);
            assert_eq!(score.margins[0] + score.margins[1], 0.);
            assert_eq!(score.margin, 1.);
            assert!((score.nll - 0.31326168751822286).abs() < 1e-15);
            assert!((score.negative_slope - 0.2689414213699951).abs() < 1e-15);
            let opposite = reciprocal_loss([&b, &a], ids);
            assert_eq!(opposite.margin, -1.);
            assert!((opposite.nll - score.nll - 1.).abs() < 1e-15);
            assert!((opposite.negative_slope + score.negative_slope - 1.).abs() < 1e-15);
        }
    }

    #[test]
    fn ties_and_saturated_margins_keep_finite_loss_and_slope() {
        let a = [f32::MAX, -f32::MAX];
        let b = [-f32::MAX, f32::MAX];
        let tie = reciprocal_loss([&a, &a], [0, 1]);
        assert_eq!(tie.margin, 0.);
        assert_eq!(tie.nll, std::f64::consts::LN_2);
        assert_eq!(tie.negative_slope, 0.5);
        let win = reciprocal_loss([&a, &b], [0, 1]);
        assert_eq!((win.nll, win.negative_slope), (0., 0.));
        let loss = reciprocal_loss([&b, &a], [0, 1]);
        assert_eq!(loss.nll, 2. * f64::from(f32::MAX));
        assert_eq!(loss.negative_slope, 1.);
    }
}
