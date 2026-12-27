// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;

#[test]
fn radial_cancellation_preserves_a_small_roots_direction() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2]; 2]).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 1., 0.).unwrap();
    let aa = 12f64.exp() + 6f64.exp() + 1.;
    let bb = 18f64.exp() + 2.;
    let mut observed = vec![];
    let mut expected = vec![];
    for d in [0., 2f64.powi(-60), -2f64.powi(-60)] {
        let g = loss
            .evaluate(&[vec![12., 6., d], vec![-18., 0., -18.]], 0)
            .unwrap()
            .logit_gradient;
        // At zero, <x,y> = sqrt(aa/bb). Differentiate x2(x2<x,y>-y2)/4.
        let slope = (1. - 1. / aa) / (8. * (aa * bb).sqrt());
        observed.push(g[0][2]);
        expected.push(d * slope);
    }
    assert!(
        observed
            .iter()
            .zip(&expected)
            .all(|(&g, &e)| (g - e).abs() <= 1e-12 * e.abs()),
        "{observed:?} vs {expected:?}"
    );
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

#[test]
fn wide_uniform_sixth_keeps_the_even_target_at_an_exact_midpoint() {
    let plan = ChoiceOrbit::new(vec![(0..36).collect(); 2]).unwrap();
    let a = 432. * (2f64.powi(48) + 1.);
    let loss = ChoiceOrbitSupervision::new(plan, 0., a).unwrap();
    let g = loss
        .evaluate(&[vec![0.; 36], vec![0.; 36]], 0)
        .unwrap()
        .logit_gradient;
    assert_eq!(g[0][0], -(35. * 2f64.powi(47) + 18.));
}

#[test]
fn wide_uneven_grid_keeps_the_correct_rounding_direction() {
    let plan = ChoiceOrbit::new(vec![(0..25).collect(); 7]).unwrap();
    let a = 875. * 2f64.powi(43) + 599.;
    let loss = ChoiceOrbitSupervision::new(plan, 0., a).unwrap();
    let g = loss
        .evaluate(&vec![vec![0.; 25]; 7], 0)
        .unwrap()
        .logit_gradient;
    assert_eq!(g[0][1], a / 1750.);
}

#[test]
fn wide_label_gradient_keeps_the_sticky_bit_at_a_halfway_output() {
    let order = vec![0, 1, 2, 3];
    let plan = ChoiceOrbit::new(vec![order; 2]).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 0., 2f64.powi(56) + 48.).unwrap();
    for (delta, units) in [(2f64.powi(-65), 5.), (0., 4.), (-2f64.powi(-65), 4.)] {
        let rows = vec![vec![delta, 0., 0., 0.]; 2];
        let g = loss.evaluate(&rows, 0).unwrap().logit_gradient;
        // At zero, a*x*(1-x^2)/4 with x=1/2 is 3*2^51+4.5.
        // Its first derivative is positive, so even a tiny positive
        // perturbation must choose the odd neighbor.
        assert_eq!(-g[0][0], 3. * 2f64.powi(51) + units, "delta {delta}");
    }
}

#[test]
fn cancellation_of_the_effective_weight_is_not_an_exact_zero() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2, 3, 4, 5]; 5]).unwrap();
    let mut z = displayed(&plan, &[FOUR_WAY, point(3), point(3), point(4), point(5)]);
    let loss = ChoiceOrbitSupervision::new(plan, 25., 54.).unwrap();
    for tail in [-2000., -900.] {
        for r in &mut z {
            for v in r {
                if *v < -800. {
                    *v = tail;
                }
            }
        }
        for d in [2f64.powi(-54), -2f64.powi(-54)] {
            z[0][3] = d;
            let g = loss.evaluate(&z, 4).unwrap().logit_gradient;
            close(g[0][3] / d, -3. / 32.);
        }
    }
}

#[test]
fn alignment_and_consistency_share_the_final_rounding() {
    let mut failures = Vec::new();
    for (n, points, c, a, scale) in [
        (12, (1..12).collect::<Vec<_>>(), 36260., 2160., 50),
        (
            10,
            [vec![0; 6], (2..8).cycle().take(12).collect(), vec![9; 4]].concat(),
            3125.,
            47916.,
            46,
        ),
    ] {
        let mut uniform = vec![-2000.; n];
        uniform[..9].fill(0.);
        let mut logits = vec![uniform; 3];
        for id in points {
            let mut row = vec![-2000.; n];
            row[id] = 0.;
            logits.push(row);
        }
        let plan = ChoiceOrbit::new(vec![(0..n).collect(); logits.len()]).unwrap();
        let s = 2f64.powi(scale);
        let loss = ChoiceOrbitSupervision::new(plan, c * s, a * s).unwrap();
        let g = loss.evaluate(&logits, 0).unwrap().logit_gradient;
        if n == 10 {
            assert_eq!(g[0][0], -484. * s);
        }
        let value = g[0][1];
        // After regrouping, the effective agreement and target impulse
        // cancel. Their magnitudes are 20s/3 and 242s/3 respectively.
        if value != 0. {
            failures.push((n, value));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn projector_retains_cancelling_column_totals_until_after_the_radial_dot() {
    let d = 2f64.powi(-57);
    let s = 2f64.powi(-117);
    let mut z = vec![vec![0., 0., 0., 0., -2000.]; 4];
    for (i, t) in [[d, -s, 0.], [-s; 3], [d, d, 0.], [d, 0., 0.]]
        .iter()
        .enumerate()
    {
        for &value in t {
            let mut r = vec![-2000.; 5];
            r[4] = 0.;
            r[i] = value;
            z.push(r);
        }
    }
    let p = ChoiceOrbit::new(vec![(0..5).collect(); 16]).unwrap();
    let loss = ChoiceOrbitSupervision::new(p, 2f64.powi(127), 0.).unwrap();
    // The total of column 0 is exactly the mean of columns 0..4:
    // d,-s and zero each occur four times in the twelve two-slot rows.
    let g = loss.evaluate(&z, 0).unwrap().logit_gradient;
    for r in &g[..4] {
        assert_eq!(r[0], 0.);
    }
}

#[test]
fn distant_views_do_not_discard_a_nearby_view() {
    let d = 2f64.powi(-54);
    let l = -2000.;
    let rows = [
        vec![0., 0., l, l, l],
        vec![0., l, l, l, d],
        vec![l, l, l, 0., l],
        vec![0., 0., l, 0., 0.],
        vec![0., l, 0., 0., 0.],
    ];
    let loss =
        ChoiceOrbitSupervision::new(ChoiceOrbit::cyclic(5).unwrap(), 2f64.powi(60), 0.).unwrap();
    let g = loss.evaluate(&rows, 1).unwrap().logit_gradient;
    close(g[0][0], -0.32);
    close(g[0][1], 0.32);
}

#[test]
fn different_support_sizes_cancel_without_spurious_agreement() {
    let supports = [
        vec![0, 1],
        (1..=8).collect(),
        (1..=8).collect(),
        (1..=10).collect(),
        vec![0, 2],
        (0..=10).filter(|&i| i != 1).collect(),
    ];
    let rows = supports.map(|ids| {
        (0..11)
            .map(|id| if ids.contains(&id) { 0. } else { -2000. })
            .collect()
    });
    let plan = ChoiceOrbit::new(vec![(0..11).collect(); 6]).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 2f64.powi(60), 0.).unwrap();
    // At frame 0, 2/sqrt(8) + 1/sqrt(10) = 1/sqrt(2) + 1/sqrt(10).
    assert_eq!(loss.evaluate(&rows, 0).unwrap().logit_gradient[0], [0.; 11]);
}

#[test]
fn distant_views_retain_sub_ulp_asymmetry_in_both_directions() {
    let plan = ChoiceOrbit::cyclic(3).unwrap();
    let scale = 2f64.powi(60);
    let loss = ChoiceOrbitSupervision::new(plan, scale, 0.).unwrap();
    let e = std::f64::consts::E;
    // d/du [(exp(u/2) - 1) / sqrt(1 + exp(u))] at u = 2.
    let slope = (e + e * e) / (2. * (1. + e * e).powf(1.5));
    for d in [2f64.powi(-54), -2f64.powi(-54)] {
        let rows = [
            vec![0., 0., -2000.],
            vec![0., -2000., 2.],
            vec![-2000., d, 2.],
        ];
        let expected = -scale * slope * d * std::f64::consts::FRAC_1_SQRT_2 / 18.;
        let g = loss.evaluate(&rows, 1).unwrap().logit_gradient;
        close(g[0][0], expected);
        close(g[0][1], -expected);
        let (_, g) = loss.plan().consistency(&rows).unwrap();
        close(g[0][0] * scale, expected);
    }
}

fn displayed(plan: &ChoiceOrbit, rows: &[[f64; 6]]) -> Vec<Vec<f64>> {
    plan.orders()
        .iter()
        .zip(rows)
        .map(|(order, row)| order.iter().map(|&i| row[i]).collect())
        .collect()
}

const FOUR_WAY: [f64; 6] = [0., 0., 0., 0., -2000., -2000.];

fn point(i: usize) -> [f64; 6] {
    let mut row = [-2000.; 6];
    row[i] = 0.;
    row
}

#[test]
fn orbit_empty_expansions_return_positive_zero() {
    assert_eq!(sum([0., -0.]).to_bits(), 0);
    assert_eq!(sum([1., -1.]).to_bits(), 0);
    let rows = [vec![0., 1., 0.], vec![1., 0., 0.], vec![0., 0., 1.]];
    let r = ChoiceOrbit::cyclic(3)
        .unwrap()
        .readout(&rows, ChoiceInput::Weights)
        .unwrap();
    assert_eq!(r.dispersion.to_bits(), 0);
}

#[test]
fn orbit_halfway_rounding_does_not_depend_on_the_column_order() {
    let h = 2f64.powi(-53);
    let e = 2f64.powi(-106);
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2, 3]; 2]).unwrap();
    let rows = [
        vec![1., h / 2., h / 2. - e, 2. * h],
        vec![1., h / 2., h / 2. - 2. * e, 2. * h],
    ];
    let reordered = rows.clone().map(|mut row| {
        row[1..].rotate_right(1);
        row
    });
    let dispersion = |w: &[Vec<f64>]| plan.readout(w, ChoiceInput::Weights).unwrap().dispersion;
    assert_eq!(dispersion(&rows), dispersion(&reordered));
    for sign in [1., -1.] {
        assert_eq!(sum(rows[0].iter().map(|x| sign * x)), sign * (1. + 2. * h));
        assert_eq!(sum([sign, sign * h, sign * e]), sign * (1. + 2. * h));
        assert_eq!(sum([sign, sign * h]), sign);
    }
}

#[test]
fn weighted_distant_opposites_cancel_in_every_order() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1]; 5]).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 2f64.powi(127), 0.).unwrap();
    let tails = [[-80., 0.], [-160., 0.], [0., -80.], [0., -160.]];
    let mut count = 0;
    for a in 0..4 {
        for b in (0..4).filter(|&b| b != a) {
            for c in (0..4).filter(|&c| c != a && c != b) {
                let d = 6 - a - b - c;
                let mut rows = vec![vec![0., 0.]];
                rows.extend([a, b, c, d].map(|i| tails[i].to_vec()));
                let g = loss.evaluate(&rows, 0).unwrap().logit_gradient;
                assert_eq!(g[0], [0.; 2], "{rows:?}");
                count += 1;
            }
        }
    }
    assert_eq!(count, 24);
}

#[test]
fn mirrored_orbits_center_each_group_below_one_ulp() {
    let plan = ChoiceOrbit::dihedral(3).unwrap();
    let rows = plan
        .orders()
        .iter()
        .zip([0., 0., 1., 1., 2., 2.])
        .map(|(order, j)| {
            let w = [1., 2f64.powi(-60) * (1. + j * 2f64.powi(-51)), 0.];
            order.iter().map(|&id| w[id]).collect()
        })
        .collect::<Vec<_>>();
    let r = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    let c = r.orientation.unwrap();
    let square = 2f64.powi(-164);
    close(c.within / square, 2. / 9.);
    close(c.between / square, 4. / 9.);
    close(r.dispersion / square, 2. / 3.);
}

#[test]
fn weighted_distant_cyclic_tails_cancel_at_a_uniform_view() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2]; 4]).unwrap();
    let rows = [
        vec![0.; 3],
        vec![0., -80., -160.],
        vec![-160., 0., -80.],
        vec![-80., -160., 0.],
    ];
    let loss = ChoiceOrbitSupervision::new(plan, 2f64.powi(60), 0.).unwrap();
    let mut rows = rows;
    for _ in 0..2 {
        for _ in 0..3 {
            assert_eq!(loss.evaluate(&rows, 0).unwrap().logit_gradient[0], [0.; 3]);
            rows[1..].rotate_left(1);
        }
        rows[1..].reverse();
    }
}

#[test]
fn mirrored_orbits_keep_small_within_group_variation_against_a_distant_group() {
    let plan = ChoiceOrbit::dihedral(3).unwrap();
    let tail = 2f64.powi(-120);
    let rows = plan
        .orders()
        .iter()
        .enumerate()
        .map(|(i, order)| {
            let w = match i {
                0 | 1 => [1., 0., 0.],
                2 => [1., tail, 0.],
                _ => [0., 1., 0.],
            };
            order.iter().map(|&id| w[id]).collect()
        })
        .collect::<Vec<_>>();
    let c = plan
        .readout(&rows, ChoiceInput::Weights)
        .unwrap()
        .orientation
        .unwrap();
    close(c.within / tail, 1. / 9.);
    close(c.between, 0.5);
}

#[test]
fn weighted_tangent_preserves_close_views_among_distant_ones() {
    let plan = ChoiceOrbit::cyclic(3).unwrap();
    let d = 2f64.powi(-54);
    let rows = [
        vec![0., 0., -2000.],
        vec![-d, -2000., 0.],
        vec![0., -2000., -2000.],
    ];
    let loss = ChoiceOrbitSupervision::new(plan, 72. / d, 0.).unwrap();
    let g = loss.evaluate(&rows, 0).unwrap().logit_gradient;
    // View 2 lies on a disjoint support; only view 1 contributes.
    close(g[0][0], -1.);
    close(g[0][1], 1.);
    assert_eq!(g[0][2], 0.);
    let (_, unweighted) = loss.plan().consistency(&rows).unwrap();
    close(unweighted[0][0] * loss.consistency(), -1.);
}

#[test]
fn weighted_alignment_cancels_agreement_before_normalizing_the_mean() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2, 3, 4, 5]; 5]).unwrap();
    let rows = displayed(&plan, &[FOUR_WAY, point(3), point(3), point(4), point(5)]);
    // The total root norm is exactly 3, but the mean norm 3/5 rounds.
    let scale = 2f64.powi(56);
    let loss = ChoiceOrbitSupervision::new(plan, 25. * scale, 54. * scale).unwrap();
    let g = loss.evaluate(&rows, 4).unwrap().logit_gradient;
    assert_eq!(g[0], [0.; 6]);
}

#[test]
fn mirrored_orbits_keep_sub_ulp_orientation_differences() {
    let plan = ChoiceOrbit::dihedral(3).unwrap();
    for changed in [1, 3] {
        let mut rows = vec![vec![0.; 3]; 6];
        for row in &mut rows[..changed] {
            row[0] = 2f64.powi(-54);
        }
        let r = plan.readout(&rows, ChoiceInput::Logits).unwrap();
        let c = r.orientation.unwrap();
        assert!(r.dispersion > 0.);
        close((c.within + c.between) / r.dispersion, 1.);
        close(c.within / r.dispersion, if changed == 1 { 0.8 } else { 1. });
        close(
            c.between / r.dispersion,
            if changed == 1 { 0.2 } else { 0. },
        );
    }
}

#[test]
fn weighted_mixed_tangents_are_independent_of_display_slot() {
    let plan = ChoiceOrbit::cyclic(6).unwrap();
    let logits = displayed(
        &plan,
        &[FOUR_WAY, point(3), point(4), FOUR_WAY, point(3), point(4)],
    );
    let scale = 2f64.powi(56);
    let loss = ChoiceOrbitSupervision::new(plan, 9. * scale, 16. * scale).unwrap();
    let result = loss.evaluate(&logits, 4).unwrap();
    for (view, order) in loss.plan().orders().iter().enumerate().step_by(3) {
        for (slot, &id) in order.iter().enumerate() {
            assert_eq!(result.logit_gradient[view][slot], 0., "view {view} id {id}");
        }
    }
}

#[test]
fn weighted_symmetric_peak_means_do_not_depend_on_view_order() {
    let plan = ChoiceOrbit::cyclic(6).unwrap();
    let tail = [-73., -73., -73., -73., 0., -2000.];
    let logits = displayed(
        &plan,
        &[point(0), FOUR_WAY, tail, point(1), point(2), point(3)],
    );
    let loss = ChoiceOrbitSupervision::new(plan, 2f64.powi(60), 0.).unwrap();
    assert_eq!(
        loss.evaluate(&logits, 4).unwrap().logit_gradient[1],
        [0.; 6]
    );
}

#[test]
fn weighted_logit_gap_survives_rounding_to_identical_roots() {
    let plan = ChoiceOrbit::cyclic(2).unwrap();
    let logits = [vec![0., 0.], vec![0., -2f64.powi(-54)]];
    let scale = 2f64.powi(114);
    let loss = ChoiceOrbitSupervision::new(plan, scale, 0.).unwrap();
    let result = loss.evaluate(&logits, 0).unwrap();
    // At equal probabilities the squared speed is 1/16 per unit logit gap;
    // two equally weighted views contribute one quarter of that separation.
    close(result.penalty, 1.);
    for g in result.logit_gradient {
        close(g[0] / 2f64.powi(55), 1.);
        close(g[1] / 2f64.powi(55), -1.);
    }
    let readout = loss.plan().readout(&logits, ChoiceInput::Logits).unwrap();
    close(readout.dispersion * scale, 1.);
    close(loss.plan().dispersion(&logits).unwrap() * scale, 1.);
    close(loss.plan().consistency(&logits).unwrap().0 * scale, 1.);
}

#[test]
fn weighted_tied_peaks_have_no_artificial_tangent() {
    let plan = ChoiceOrbit::cyclic(4).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan.clone(), 2f64.powi(60), 0.).unwrap();
    let logits = vec![vec![0., -2000., 0., -2000.]; 4];
    for row in loss.evaluate(&logits, 0).unwrap().logit_gradient {
        assert_eq!(row, [0.; 4]);
    }
    let mixed = ChoiceOrbitSupervision::new(plan.clone(), 2f64.powi(60), 1.).unwrap();
    let alignment = ChoiceOrbitSupervision::new(plan, 0., 1.).unwrap();
    assert_eq!(
        mixed.evaluate(&logits, 0).unwrap().logit_gradient,
        alignment.evaluate(&logits, 0).unwrap().logit_gradient
    );
}

#[test]
fn weighted_variance_counts_only_the_distinct_tail() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2]; 7]).unwrap();
    let scale = 2f64.powi(105);
    let loss = ChoiceOrbitSupervision::new(plan, scale, 0.).unwrap();
    let mut logits = vec![vec![0., 0., -2000.]; 7];
    logits[6][2] = -100.;
    // Six zero tails and one exp(-50)/sqrt(2): p(1-p) times the squared gap.
    let expected = scale * (3. / 49.) * (-100f64).exp();
    for _ in 0..7 {
        let actual = loss.value(&logits, 0).unwrap();
        assert!(
            (actual / expected - 1.).abs() < 1e-12,
            "{actual} vs {expected}"
        );
        logits.rotate_left(1);
    }
}

#[test]
fn weighted_gradients_conserve_shift_invariance_at_a_saturated_peak() {
    let plan = ChoiceOrbit::cyclic(2).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 0.0, 1e18).unwrap();
    let result = loss.evaluate(&[vec![80., 0.], vec![80., 0.]], 0).unwrap();
    let expected = 1e18 * (-40_f64).exp() / (4.0 * 2_f64.sqrt());
    for (view, row) in result.logit_gradient.iter().enumerate() {
        close(row[view] / expected, -1.0);
        close(row[1 - view] / expected, 1.0);
    }
}

#[test]
fn weighted_pullback_survives_underflow_of_the_root_itself() {
    let plan = ChoiceOrbit::cyclic(2).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 0.0, 1e30).unwrap();
    let r = loss
        .evaluate(&[vec![1500., 0.], vec![1500., 0.]], 0)
        .unwrap();
    let half = (-375_f64).exp();
    let expected = (1e30 * half) * half / (4.0 * 2_f64.sqrt());
    for (view, row) in r.logit_gradient.iter().enumerate() {
        close(row[view] / expected, -1.0);
        close(row[1 - view] / expected, 1.0);
    }

    // Both rows agree on a near-impossible target with two tied alternatives.
    let plan = ChoiceOrbit::new(vec![vec![0, 1, 2], vec![1, 2, 0]]).unwrap();
    let loss = ChoiceOrbitSupervision::new(plan, 0.0, 1e30).unwrap();
    let rows = [vec![0., 1500., 1500.], vec![1500., 1500., 0.]];
    let r = loss.evaluate(&rows, 0).unwrap();
    for (row, order) in r.logit_gradient.iter().zip(loss.plan().orders()) {
        for (&value, &id) in row.iter().zip(order) {
            close(value / expected, if id == 0 { -1.0 } else { 0.5 });
        }
    }
}

#[test]
fn representable_weighted_tails_survive_unweighted_underflow() {
    let plan = ChoiceOrbit::cyclic(2).unwrap();
    let tail = (-380_f64).exp();
    let expected = (1e30 * tail) * tail;
    let alignment = ChoiceOrbitSupervision::new(plan.clone(), 0.0, 1e30).unwrap();
    let same = [vec![760., 0.], vec![0., 760.]];
    let r = alignment.evaluate(&same, 0).unwrap();
    close(r.penalty / expected, 0.5);
    close(r.logit_gradient[0][0] / expected, -0.25);
    close(r.logit_gradient[0][1] / expected, 0.25);
    // At this smaller scale a gradient is subnormal. Round it once,
    // not once before and once after dividing by the view count.
    let small = ChoiceOrbitSupervision::new(plan.clone(), 0.0, 1e18).unwrap();
    let tiny = small.evaluate(&same, 0).unwrap();
    let component = (0.25e18 * tail) * tail;
    assert!(component.is_subnormal());
    assert_eq!(tiny.logit_gradient[0], [-component, component]);
    let agreement = ChoiceOrbitSupervision::new(plan, 1e30, 0.0).unwrap();
    let shifted = [vec![760., 0.], vec![0., 2000.]];
    close(agreement.value(&shifted, 0).unwrap() / expected, 0.25);
}

#[test]
fn supervised_penalty_matches_public_readout_and_slot_differences() {
    let plan = ChoiceOrbit::dihedral(3).unwrap();
    let logits: Vec<Vec<f64>> = (0..6)
        .map(|v| vec![0.31 * v as f64, 0.6 - 0.13 * v as f64, -0.5])
        .collect();
    let readout = plan.readout(&logits, ChoiceInput::Logits).unwrap();
    for (d, a) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.7, 1.3)] {
        let objective = ChoiceOrbitSupervision::new(plan.clone(), d, a).unwrap();
        let result = objective.evaluate(&logits, 2).unwrap();
        close(result.dispersion, readout.dispersion);
        close(
            result.target_hellinger,
            1.0 - readout.probabilities[2].sqrt(),
        );
        close(
            result.penalty,
            d * result.dispersion + a * result.target_hellinger,
        );
        close(result.penalty, objective.value(&logits, 2).unwrap());
        if d == 1.0 {
            assert_eq!(
                result.logit_gradient,
                *readout.logit_gradient.as_ref().unwrap()
            );
        }
        for (v, row) in result.logit_gradient.iter().enumerate() {
            close(row.iter().sum(), 0.0);
            for (j, g) in row.iter().enumerate() {
                let sample = |delta| {
                    let mut changed = logits.clone();
                    changed[v][j] += delta;
                    objective.value(&changed, 2).unwrap()
                };
                let numeric = (sample(1e-5) - sample(-1e-5)) / 2e-5;
                assert!((numeric - g).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn agreement_is_not_a_label_and_alignment_retains_tiny_tails() {
    let plan = ChoiceOrbit::cyclic(2).unwrap();
    let agree = ChoiceOrbitSupervision::new(plan.clone(), 1.0, 0.0).unwrap();
    let align = ChoiceOrbitSupervision::new(plan.clone(), 0.0, 1.0).unwrap();
    let same = [vec![-1., 1.], vec![1., -1.]];
    assert_eq!(agree.value(&same, 0).unwrap(), 0.0);
    let result = align.evaluate(&same, 0).unwrap();
    assert!(result.penalty > 0.6);
    assert!(result.logit_gradient[0][0] < 0.0 && result.logit_gradient[1][1] < 0.0);
    let near = [vec![50., 0.], vec![0., 50.]];
    let r = align.evaluate(&near, 0).unwrap();
    assert!(r.target_hellinger > 0.0 && r.target_hellinger < 1e-20);
    assert!(r.logit_gradient[0][0] < 0.0 && r.logit_gradient[0][1] > 0.0);
    assert!(align.value(&near, 2).is_err());
    for bad in [-0.1, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(ChoiceOrbitSupervision::new(plan.clone(), 0.0, bad).is_err());
        assert!(ChoiceOrbitSupervision::new(plan.clone(), bad, 0.0).is_err());
    }
}

#[test]
fn mirrored_orbits_decompose_disagreement_and_expose_a_reversal() {
    let plan = ChoiceOrbit::dihedral(3).unwrap();
    assert_eq!(plan.orders()[3], [0, 2, 1]);
    let mut rows = vec![];
    for (i, order) in plan.orders().iter().enumerate() {
        let aligned = if i < 3 {
            [70., 65., 26.]
        } else {
            [58., 77., 26.]
        };
        rows.push(order.iter().map(|&id| aligned[id]).collect());
    }
    let r = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    let c = r.orientation.unwrap();
    assert!(r.balanced);
    assert_eq!(c.forward_selected, Some(0));
    assert_eq!(c.reverse_selected, Some(1));
    assert_eq!(c.stable_selected, None);
    assert_eq!(c.within.to_bits(), 0);
    assert!(c.between > 0.0);
    close(c.between, r.dispersion);
    assert!(r.point_mass_votes.is_none());

    // Neither repeated cycles nor a missing direction qualify as both orientations.
    let repeated = ChoiceOrbit::new([&plan.orders()[..3], &plan.orders()[..3]].concat()).unwrap();
    let r = repeated.readout(&rows, ChoiceInput::Weights).unwrap();
    assert!(r.balanced && r.orientation.is_none());

    rows[0][1] = 71.0;
    let mut shuffled = plan.orders().to_vec();
    shuffled.swap(0, 5);
    rows.swap(0, 5);
    let r = ChoiceOrbit::new(shuffled)
        .unwrap()
        .readout(&rows, ChoiceInput::Weights)
        .unwrap();
    let c = r.orientation.unwrap();
    assert!(c.within > 0.0 && c.between > 0.0);
    close(c.within + c.between, r.dispersion);
}

#[test]
fn point_mass_readout_counts_canonical_votes_and_identical_logits_are_stationary() {
    let rows = vec![vec![2., 0., 0.], vec![0., 0., 1.], vec![0., 0., 3.]];
    let plan = ChoiceOrbit::cyclic(3).unwrap();
    let r = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    assert_eq!(r.point_mass_votes, Some(vec![2, 1, 0]));
    close(r.probabilities[0], 0.8);
    close(r.arithmetic[0], 2.0 / 3.0);
    assert_eq!(r.selected, r.arithmetic_selected);
    let mut soft = rows.clone();
    soft[0][1] = f64::MIN_POSITIVE;
    assert!(plan
        .readout(&soft, ChoiceInput::Weights)
        .unwrap()
        .point_mass_votes
        .is_none());
    assert!(plan
        .readout(&rows, ChoiceInput::Logits)
        .unwrap()
        .point_mass_votes
        .is_none());
    for n in [2, 33, usize::MAX] {
        assert!(ChoiceOrbit::dihedral(n).is_err());
    }
    for n in [3, 4, 32] {
        let plan = ChoiceOrbit::dihedral(n).unwrap();
        let logits: Vec<Vec<_>> = plan
            .orders()
            .iter()
            .map(|order| order.iter().map(|&id| id as f64 * 0.312).collect())
            .collect();
        let r = plan.readout(&logits, ChoiceInput::Logits).unwrap();
        assert_eq!(r.orientation.unwrap().stable_selected, Some(n - 1));
        assert_eq!(plan.dispersion(&logits).unwrap(), 0.0);
        assert!(plan
            .consistency(&logits)
            .unwrap()
            .1
            .iter()
            .flatten()
            .all(|&x| x == 0.0));
    }
}

#[test]
fn cyclic_transport_rewards_identity_not_slot_loyalty() {
    let plan = ChoiceOrbit::cyclic(3).unwrap();
    assert_eq!(
        plan.orders(),
        &[vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]
    );
    let fixed = vec![vec![2.0, 0.0, 0.0]; 3];
    let wrong = plan.readout(&fixed, ChoiceInput::Weights).unwrap();
    assert_eq!((wrong.selected, wrong.arithmetic_selected), (None, None));
    assert!(wrong.balanced);
    close(wrong.dispersion, 2.0 / 3.0);
    close(wrong.coherence.diagnostics.mean_coherence, 0.0);
    assert!(wrong.logit_gradient.is_none());

    let rows = vec![
        vec![2.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.0, 9.0, 0.0],
    ];
    let same = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    assert_eq!(same.selected, Some(0));
    close(same.dispersion, 0.0);
    assert_eq!(same.probabilities, [1.0, 0.0, 0.0]);
    close(same.coherence.partial["coherence_mean"], 1.0);
    close(same.coherence.control.unwrap().spectral_pressure, 1.0);
    let backwards = ChoiceOrbit::new(vec![vec![0, 1, 2], vec![2, 0, 1], vec![1, 2, 0]]).unwrap();
    assert_eq!(
        backwards
            .readout(&rows, ChoiceInput::Weights)
            .unwrap()
            .selected,
        None
    );
}

#[test]
fn geometry_and_arithmetic_can_really_disagree() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1]; 3]).unwrap();
    let rows = vec![vec![1.0, 0.0], vec![21.0, 79.0], vec![0.21, 0.79]];
    let out = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    assert!(!out.balanced);
    assert_eq!((out.selected, out.arithmetic_selected), (Some(0), Some(1)));
    let a = (1.0 + 2.0 * 0.21_f64.sqrt()).powi(2);
    close(out.probabilities[0], a / (a + 4.0 * 0.79));
    close(out.arithmetic[0], 1.42 / 3.0);
}

#[test]
fn relabeling_and_reordering_preserve_probabilities_and_dispersion() {
    let x = vec![
        vec![0.0, 1.0, 3.0],
        vec![2.0, -2.0, 1.5],
        vec![3.0, 0.0, -1.0],
    ];
    let p = ChoiceOrbit::cyclic(3).unwrap();
    let first = p.readout(&x, ChoiceInput::Logits).unwrap();
    let relabel = [2, 1, 0];
    let orders = p
        .orders()
        .iter()
        .rev()
        .map(|r| r.iter().map(|&i| relabel[i]).collect())
        .collect();
    let second = ChoiceOrbit::new(orders)
        .unwrap()
        .readout(
            &x.iter().rev().cloned().collect::<Vec<_>>(),
            ChoiceInput::Logits,
        )
        .unwrap();
    for (i, &j) in relabel.iter().enumerate() {
        close(first.probabilities[i], second.probabilities[j]);
    }
    close(first.dispersion, second.dispersion);
    assert_eq!(second.selected, first.selected.map(|i| relabel[i]));
}

#[test]
fn slot_gradient_matches_central_differences_in_a_rectangular_plan() {
    let p = ChoiceOrbit::new(vec![vec![2, 0, 1], vec![1, 0, 2]]).unwrap();
    let x = vec![vec![-0.2, 0.9, 2.7], vec![2.0, -4.2, -0.5]];
    let out = p.readout(&x, ChoiceInput::Logits).unwrap();
    let (spread, grad) = p.consistency(&x).unwrap();
    assert_eq!(out.dispersion, spread);
    assert_eq!(out.logit_gradient.as_ref().unwrap(), &grad);
    let step = 1e-5;
    for (v, row) in grad.iter().enumerate() {
        close(row.iter().sum(), 0.0);
        for (i, &g) in row.iter().enumerate() {
            let at = |delta| {
                let mut changed = x.clone();
                changed[v][i] += delta;
                p.consistency(&changed).unwrap().0
            };
            let numeric = (at(step) - at(-step)) / (2.0 * step);
            assert!((g - numeric).abs() < 1e-9, "{v}/{i}: {g} vs {numeric}");
        }
    }
}

#[test]
fn rejects_partial_or_ambiguous_evidence_and_extreme_inputs_stay_finite() {
    for size in [0, 1, MAX_ORBIT_SIZE + 1, usize::MAX] {
        assert!(ChoiceOrbit::cyclic(size).is_err());
    }
    for bad in [vec![0, 0], vec![0, 2], vec![1]] {
        assert!(ChoiceOrbit::new(vec![vec![0, 1], bad]).is_err());
    }
    let p = ChoiceOrbit::cyclic(2).unwrap();
    assert!(p.readout(&[], ChoiceInput::Logits).is_err());
    for bad in [
        vec![],
        vec![0.0; 2],
        vec![0.1, -0.1],
        vec![f64::NAN, 1.0],
        vec![1.0, f64::INFINITY],
    ] {
        assert!(p
            .readout(&[bad, vec![0.0, 1.0]], ChoiceInput::Weights)
            .is_err());
    }
    assert!(p
        .consistency(&[vec![1.0, 2.0], vec![0.0, f64::NEG_INFINITY]])
        .is_err());
    assert!(
        serde_json::from_str::<ChoiceOrbitRequest>(r#"{"rows":[[1,2],[2,1]],"winner":1}"#).is_err()
    );
    let extreme = p
        .readout(
            &[vec![f64::MAX, -f64::MAX], vec![-f64::MAX, f64::MAX]],
            ChoiceInput::Logits,
        )
        .unwrap();
    assert_eq!(extreme.selected, Some(0));
    assert!(extreme
        .logit_gradient
        .unwrap()
        .iter()
        .flatten()
        .all(|g| g.is_finite()));
    let weights = p
        .readout(
            &[vec![f64::MAX; 2], vec![f64::from_bits(1); 2]],
            ChoiceInput::Weights,
        )
        .unwrap();
    assert_eq!(weights.selected, None);
    close(weights.probabilities.iter().sum(), 1.0);
}
