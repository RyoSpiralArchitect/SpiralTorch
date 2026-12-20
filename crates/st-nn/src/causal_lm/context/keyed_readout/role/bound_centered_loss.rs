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

#[cfg(test)]
mod tests {
    use super::*;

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
