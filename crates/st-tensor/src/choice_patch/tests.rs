// SPDX-License-Identifier: AGPL-3.0-or-later
use super::ChoicePatchGeometry::{Probability, Root};
use super::*;
use crate::AutogradTensor;

#[test]
fn shared_tail_equivalent_sources_keep_the_same_boundary_budget() {
    let a: Vec<usize> = (0..64).map(|i| (i + 1) % 64).collect();
    let mut b = a.clone();
    b.swap(0, 63);
    let mut mappings = vec![a; 32];
    mappings.extend(vec![b; 32]);
    let plan = ChoicePatch::new(mappings, Root).unwrap();
    let scores = tensor(1, &[0.; 64]);
    let run = |rows, active| {
        let mut x = vec![0.; rows * 64];
        let mut g = vec![0.; rows * 64];
        for i in 0..rows {
            let at = i * 64;
            if i == active {
                x[at] = -1300.;
            } else {
                x[at + 1] = 1.;
            }
            g[at] = 1.;
            g[at + 1] = -2f32.powi(-24);
            g[at + 2] = -1. + 2f32.powi(-24);
        }
        let (_, route) = plan
            .backward(&tensor(rows, &x), &scores, &tensor(rows, &g))
            .unwrap();
        route.data().to_vec()
    };
    let expected = run(1, 0);
    assert_eq!(expected[..32], [1. / 32.; 32]);
    assert_eq!(expected[32..], [-1. / 32.; 32]);
    for position in [0, 64] {
        assert_eq!(run(65, position), expected);
    }
}

fn opposite_conditionals(rows: usize, gap: f32) {
    let mut x = vec![0.; rows * 2];
    let mut g = vec![0.; rows * 2];
    for i in 0..rows {
        x[i * 2] = 2f32.powi(-(i as i32));
        g[i * 2] = if i + 1 == rows { 1. } else { -1. };
    }
    for swapped in [false, true] {
        let mut maps = vec![vec![0, 1], vec![1, 0]];
        let mut scores = [0., -gap];
        if swapped {
            maps.reverse();
            scores.reverse();
        }
        let plan = ChoicePatch::new(maps, Probability).unwrap();
        let (_, route) = plan
            .backward(&tensor(rows, &x), &tensor(1, &scores), &tensor(rows, &g))
            .unwrap();
        // Contrasts are strictly decreasing. The final positive term
        // is smaller than the absolute value of the first negative one.
        let i = usize::from(swapped);
        assert_eq!(route.data()[i].to_bits(), (-0.0f32).to_bits());
        assert_eq!(route.data()[1 - i].to_bits(), 0);
    }
}

#[test]
fn shared_tail_constant_ratios_do_not_change_rounding_strategy() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let weights = [1., -2., 2., 2f32.powi(-24), 1., -1., 1., -1., 1., -1.];
    for rows in [13, 10] {
        let mut x = Vec::new();
        let mut g = Vec::new();
        for i in 0..rows {
            x.extend([0., -(64. + 2f32.powi(i as i32 - 9))]);
            g.extend(weights.get(i).map_or([1., 1.], |&w| [w, 0.]));
        }
        let (_, route) = plan
            .backward(&tensor(rows, &x), &tensor(1, &[0., 0.]), &tensor(rows, &g))
            .unwrap();
        assert_eq!(route.data(), [0.5, -0.5]);
    }
}

#[test]
fn shared_tail_centering_subtracts_the_midpoint_once() {
    let plan = ChoicePatch::new(
        vec![vec![0, 1, 2], vec![2, 0, 1], vec![1, 2, 0]],
        Probability,
    )
    .unwrap();
    let l = 8192.;
    let e = 2f32.powi(-25);
    let mut x = vec![[0., l, l]; 2];
    x.extend([[1. - l, l + 1., 1.], [0., -1., -1.]]);
    for i in 1..=12 {
        let a = 2f32.powi(i);
        x.push([-l - a, -a, l]);
    }
    let mut weights = [1. / 32.; 16];
    weights[..5].copy_from_slice(&[1.5, 3. * e, -2., 1., 5. / 32. - 3. * e]);
    // Row 3 and the prior collapse to -1. Vary only the fourth
    // row's deficit to round to either side of the same midpoint.
    for (offset, expected) in [(1., 0.5), (7., 0.5 + 2. * e)] {
        x[3] = [0., -offset, -offset];
        for sign in [1., -1.] {
            let seed = weights.map(|w| [sign * w, 0., 0.]);
            let (_, route) = plan
                .backward(
                    &tensor(16, x.as_flattened()),
                    &tensor(1, &[0., -l, -l]),
                    &tensor(16, seed.as_flattened()),
                )
                .unwrap();
            assert_eq!(route.data()[0], sign * expected);
        }
    }
}

#[test]
fn shared_tail_large_mixed_batch_preserves_direction() {
    opposite_conditionals(86, 6500.);
}

#[test]
fn shared_tail_conditional_gap_crosses_the_prior_cutoff() {
    opposite_conditionals(2, 600.);
}

#[test]
fn shared_tail_mixed_zeros_do_not_require_a_product_of_denominators() {
    opposite_conditionals(12, 6500.);
}

#[test]
fn shared_uniform_rows_do_not_spend_the_active_midpoint_budget() {
    let identity: Vec<usize> = (0..64).collect();
    let mut swap = identity.clone();
    swap.swap(0, 1);
    let mut mappings = vec![identity; 32];
    mappings.extend(vec![swap; 32]);
    let plan = ChoicePatch::new(mappings, Root).unwrap();
    let scores = tensor(1, &[0.; 64]);
    let run = |rows: usize, active: usize| {
        let mut x = vec![0.; rows * 64];
        let mut seeds = vec![0.; rows * 64];
        x[active * 64 + 1] = -1300.;
        for seed in seeds.as_chunks_mut::<64>().0 {
            seed[0] = 1.;
            seed[1] = -2f32.powi(-24);
        }
        let (_, route) = plan
            .backward_for(
                &tensor(rows, &x),
                &scores,
                &tensor(rows, &seeds),
                false,
                true,
            )
            .unwrap();
        route
            .unwrap()
            .data()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let expected = run(1, 0);
    assert_eq!(expected[..32], [(1f32 / 32.).to_bits(); 32]);
    assert_eq!(expected[32..], [(-1f32 / 32.).to_bits(); 32]);
    for position in [0, 64] {
        assert_eq!(run(65, position), expected);
    }
}

#[test]
fn common_nonconstant_image_keeps_the_weighted_state_jacobian() {
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![1, 2, 0], vec![0, 2, 1]], geometry).unwrap();
        let x = tensor(1, &[0., 1., 0.]);
        let g = tensor(1, &[2., -3., 4.]);
        for gap in [0., 1., -1.] {
            let scores = tensor(1, &[gap, 0.]);
            let p = 1. / (1. + (-f64::from(gap)).exp());
            let expected = [(2. - 5. * p) as f32, 4., (5. * p - 3.) as f32];
            let (dx, dr) = plan.backward(&x, &scores, &g).unwrap();
            assert_eq!(dx.data(), expected);
            assert_eq!(dr.data(), [0., 0.]);
            let (only, _) = plan.backward_for(&x, &scores, &g, true, false).unwrap();
            assert_eq!(only.unwrap().data(), expected);
        }
    }
}

#[test]
fn uniform_state_cancellation_returns_positive_zero_even_without_a_tie() {
    for geometry in [Root, Probability] {
        let plan =
            ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]], geometry).unwrap();
        for routes in [false, true] {
            let (dx, _) = plan
                .backward_for(
                    &tensor(1, &[0.; 3]),
                    &tensor(1, &[0.; 3]),
                    &tensor(1, &[1., 2., -3.]),
                    true,
                    routes,
                )
                .unwrap();
            assert!(
                dx.unwrap().data().iter().all(|v| v.to_bits() == 0),
                "{geometry:?} sibling={routes}"
            );
        }
    }
}

#[test]
fn two_routes_keep_the_direction_of_underflow_before_and_after_the_fast_cutoff() {
    for gap in [120., 610., 6500.] {
        for geometry in [Root, Probability] {
            let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], geometry).unwrap();
            let x = tensor(1, &[1., 0.]);
            let seed = tensor(1, &[1., -1.]);
            let scores = tensor(1, &[0., -gap]);
            let (_, route) = plan.backward_for(&x, &scores, &seed, false, true).unwrap();
            let bits = route
                .unwrap()
                .data()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(bits, [0, (-0f32).to_bits()], "{gap} {geometry:?}");
        }
    }
}

#[test]
fn two_routes_keep_shared_and_individual_tail_directions_separate() {
    let neg = (-0f32).to_bits();
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], geometry).unwrap();
        let x = tensor(2, &[1., 0., 0., 1.]);
        let scores = tensor(1, &[0., -610.]);
        let seed = tensor(2, &[1., -1., 1., -1.]);
        let run = |p: &ChoicePatch, route: &Tensor, g: &Tensor| {
            p.backward_for(&x, route, g, true, true)
                .unwrap()
                .1
                .unwrap()
                .data()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&plan, &scores, &seed), [0, 0]);
        assert_eq!(
            run(&plan, &scores, &tensor(2, &[1., -1., 2., -2.])),
            [neg, 0]
        );
        assert_eq!(
            run(&plan, &scores, &tensor(2, &[1., -1., -2., 2.])),
            [0, neg]
        );
        assert_eq!(
            run(&plan, &tensor(2, &[0., -610., -610., 0.]), &seed),
            [0, neg, neg, 0]
        );
        let masked = plan.with_write_mask(vec![true, false]);
        assert_eq!(run(&masked, &scores, &seed), [0, neg]);
    }
}

#[test]
fn shared_tail_comparison_skips_a_row_that_would_reverse_the_sign() {
    let scores = tensor(1, &[0., -6500.]);
    let x = tensor(3, &[1., 0., 1., 0., 1., 0.]);
    let seed = tensor(3, &[1., -1., 4., -4., -2., 2.]);
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], geometry).unwrap();
        let (_, before) = plan.backward(&x, &scores, &seed).unwrap();
        let masked = plan.with_write_mask(vec![true, false, true]);
        let (state, after) = masked.backward(&x, &scores, &seed).unwrap();
        assert_eq!(state.data()[2..4], seed.data()[2..4]);
        assert_eq!(before.data()[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(after.data()[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(before.data()[0].to_bits(), 0);
        assert_eq!(after.data()[1].to_bits(), 0);
    }
}

#[test]
fn uniform_route_zero_is_bitwise_independent_of_requested_siblings() {
    let x = tensor(1, &[0.; 3]);
    let scores = tensor(1, &[0.; 3]);
    let seed = tensor(1, &[1., 2., -3.]);
    for geometry in [Root, Probability] {
        let plan =
            ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]], geometry).unwrap();
        let routes = |state| {
            let (_, dr) = plan.backward_for(&x, &scores, &seed, state, true).unwrap();
            dr.unwrap()
                .data()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let single = routes(false);
        let both = routes(true);
        assert_eq!(single, both);
        assert_eq!(both, [0; 3]);
        let state = |routes| {
            let (dx, _) = plan.backward_for(&x, &scores, &seed, true, routes).unwrap();
            dx.unwrap()
                .data()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(state(false), state(true));
    }
}

#[test]
fn uniform_component_does_not_erase_a_shared_route_gradient() {
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 0, 2]], geometry).unwrap();
        let routes = tensor(1, &[0.2, -0.3]);
        let x = tensor(1, &[2., -1., 5.]);
        let seed = tensor(1, &[1., 0., 0.]);
        let (_, expected) = plan.backward(&x, &routes, &seed).unwrap();
        assert_ne!(expected.data()[0], 0.);
        for values in [[2., -1., 5., 3., 3., 7.], [3., 3., 7., 2., -1., 5.]] {
            let input = tensor(2, &values);
            let adjoint = tensor(2, &[1., 0., 0., 1., 0., 0.]);
            let (dx, actual) = plan
                .backward_for(&input, &routes, &adjoint, false, true)
                .unwrap();
            assert!(dx.is_none());
            for (got, want) in actual.unwrap().data().iter().zip(expected.data()) {
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }
}

#[test]
fn mixed_components_preserve_both_siblings_and_the_active_route() {
    let scores = tensor(1, &[0.2, -0.3]);
    let seed = tensor(1, &[1., 0., 1., 0.]);
    for geometry in [Root, Probability] {
        let pair = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], geometry).unwrap();
        let (_, expected) = pair
            .backward(&tensor(1, &[2., -1.]), &scores, &tensor(1, &[1., 0.]))
            .unwrap();
        let plan = ChoicePatch::new(vec![vec![0, 1, 2, 3], vec![1, 0, 3, 2]], geometry).unwrap();
        let bits = |t: &Tensor| t.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for values in [[2., -1., 3., 3.], [3., 3., 2., -1.]] {
            let x = tensor(1, &values);
            let (dx, dr) = plan.backward(&x, &scores, &seed).unwrap();
            let (state, _) = plan.backward_for(&x, &scores, &seed, true, false).unwrap();
            let (_, route) = plan.backward_for(&x, &scores, &seed, false, true).unwrap();
            assert_ne!(dr.data()[0], 0.);
            assert_eq!(bits(&dx), bits(&state.unwrap()));
            assert_eq!(bits(&dr), bits(&route.unwrap()));
            assert_eq!(bits(&dr), bits(&expected));
        }
    }
}

#[test]
fn layout_gate_geometry_selectors_are_strings() {
    let json = r#"{"candidates":[[0,1]],"geometry":{"root":null}}"#;
    assert!(serde_json::from_str::<ChoiceLedgerEvent>(json).is_err());
    assert!(serde_json::from_str::<ChoicePatchGeometry>(r#"{"probability":null}"#).is_err());
}

#[test]
fn layout_gate_contrast_survives_a_mixed_range_component() {
    for geometry in [Probability, Root] {
        let plan =
            ChoicePatch::new(vec![vec![1, 2, 0], vec![1, 2, 0], vec![2, 1, 0]], geometry).unwrap();
        let x = tensor(1, &[0., -2f32.powi(-60), -1.]);
        let y = plan.apply(&x, &tensor(1, &[0.; 3])).unwrap();
        let (_, g) = ChoicePatch::new(vec![vec![0, 1, 2], vec![0, 2, 1]], Probability)
            .unwrap()
            .backward(
                &y,
                &tensor(1, &[0.; 2]),
                &tensor(1, &[0., 3. * 2f32.powi(62), 0.]),
            )
            .unwrap();
        assert_eq!(g.data(), &[1., -1.], "{geometry:?}: {:?}", y.data());
    }
}

#[test]
fn layout_gate_binary_output_feeds_column_updates() {
    let w = tensor(2, &[1., 2., 3., 4.]);
    let col = w.to_layout(crate::Layout::ColMajor).unwrap();
    for rhs in [&col, &w] {
        let mut next = col.clone();
        next.add_scaled(&col.add(rhs).unwrap(), -0.5).unwrap();
        assert_eq!(next.data(), &[0.; 4]);
    }
}

#[test]
fn layout_gate_subtract_logical_columns() {
    let a = tensor(2, &[1., 2., 3., 5.])
        .to_layout(crate::Layout::ColMajor)
        .unwrap();
    let b = tensor(2, &[1., 1., 3., 1.]);
    for rhs in [&b, &b.to_layout(crate::Layout::ColMajor).unwrap()] {
        assert_eq!(
            a.sub(rhs)
                .unwrap()
                .to_layout(crate::Layout::RowMajor)
                .unwrap()
                .data(),
            &[0., 1., 0., 4.]
        );
    }
}

#[test]
fn layout_gate_product_logical_columns() {
    let a = tensor(2, &[1., 2., 3., 4.])
        .to_layout(crate::Layout::ColMajor)
        .unwrap();
    let b = tensor(2, &[2., 4., 5., 1.]);
    for rhs in [&b, &b.to_layout(crate::Layout::ColMajor).unwrap()] {
        assert_eq!(
            a.hadamard(rhs)
                .unwrap()
                .to_layout(crate::Layout::RowMajor)
                .unwrap()
                .data(),
            &[2., 8., 15., 4.]
        );
    }
}

#[test]
fn layout_gate_subunit_contrasts_survive_a_second_patch() {
    for geometry in [Probability, Root] {
        let x = tensor(1, &[0., -2f32.powi(-60)]);
        let y = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], geometry)
            .unwrap()
            .apply(&x, &tensor(1, &[0.; 3]))
            .unwrap();
        let (_, g) = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability)
            .unwrap()
            .backward(
                &y,
                &tensor(1, &[0.; 2]),
                &tensor(1, &[3. * 2f32.powi(62), 0.]),
            )
            .unwrap();
        assert_eq!(g.data(), &[1., -1.], "{:?} -> {:?}", geometry, y.data());
    }
}

fn shared_midpoint_cutoff(gap: f32) {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = tensor(
        13,
        &(0..13)
            .flat_map(|i| [0., -(gap + 2f32.powi(i - 13))])
            .collect::<Vec<_>>(),
    );
    // At infinite separation the result would be an exact midpoint.
    // The true value is below it, even when ties-to-even goes up.
    for offset in [0u32, 1] {
        let mut seed = [0.; 26];
        for g in seed.iter_mut().step_by(2) {
            *g = 1.;
        }
        seed[0] += (1 + 2 * offset) as f32 * 2f32.powi(-21);
        let (_, r) = plan
            .backward_for(&x, &tensor(1, &[0., 0.]), &tensor(13, &seed), false, true)
            .unwrap();
        let below = f32::from_bits(6.5f32.to_bits() + offset);
        assert_eq!(r.unwrap().data(), &[below, -below]);
    }
}

#[test]
fn thirteen_rows_just_above_the_expansion_cutoff() {
    shared_midpoint_cutoff(600.);
}

#[test]
fn thirteen_rows_do_not_need_a_common_denominator() {
    shared_midpoint_cutoff(60.);
}

#[test]
fn saturated_identity_between_exponentials_cannot_hide_overflow() {
    let plan = ChoicePatch::new(
        (0..4)
            .map(|d| (0..4).map(|i| (i + d) % 4).collect())
            .collect(),
        Probability,
    )
    .unwrap();
    let scores = tensor(1, &[0.; 4]);
    let mut failures = vec![];
    for pow in 0..=8 {
        let d = 2f32.powi(pow);
        let mut x = vec![0., -d, -2. * d, -d, -d, 0., -d, -2. * d, 0., 0., -d, -d];
        for i in 0..6 {
            let gap = if i == 5 { -6500. } else { -7000. };
            x.extend([0., 0., gap, gap]);
        }
        for s in [-1., 1.] {
            let mut grad = vec![0.; 36];
            for (row, v) in [
                s,
                s,
                -2. * s,
                f32::MAX,
                f32::MAX,
                f32::MAX,
                f32::MAX,
                2f32.powi(106),
                -2f32.powi(105),
            ]
            .into_iter()
            .enumerate()
            {
                grad[4 * row] = v;
            }
            // The first three rows cancel exactly by exp(-2d)=exp(-d)^2.
            // The last correction is positive at the overflow midpoint.
            if !matches!(plan.backward_for(&tensor(9,&x),&scores,&tensor(9,&grad),false,true),
                Err(TensorError::NonFiniteValue{value,..}) if value.is_infinite())
            {
                failures.push((d, s));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn saturated_opposing_routes_at_unit_separation() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = tensor(2, &[0., -6500., 0., -6501.]);
    let seed = tensor(2, &[1. - 2f32.powi(-24), 0., -2., 0.]);
    let (_, dr) = plan
        .backward_for(&x, &tensor(1, &[0.; 2]), &seed, false, true)
        .unwrap();
    let b = 0.5 + 2f32.powi(-24);
    assert_eq!(dr.unwrap().data(), &[-b, b]);
}

#[test]
fn saturated_requested_vjp_skips_unneeded_hadamard_parent() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = AutogradTensor::variable(tensor(1, &[2.; 2])).unwrap();
    let a = AutogradTensor::constant(tensor(1, &[0.; 2])).unwrap();
    let b = AutogradTensor::constant(tensor(1, &[0.25; 2])).unwrap();
    let y = x.choice_patch(&a, &plan).unwrap().hadamard(&b).unwrap();
    let dx = y
        .vector_jacobian_product(&x, &tensor(1, &[2e38, 0.]))
        .unwrap();
    assert_eq!(dx.data(), &[2.5e37; 2]);
}

#[test]
fn saturated_requested_vjp_skips_unneeded_layer_norm_beta() {
    let x = AutogradTensor::variable(tensor(2, &[0.; 4])).unwrap();
    let gamma = AutogradTensor::variable(tensor(1, &[1.; 2])).unwrap();
    let beta = AutogradTensor::variable(tensor(1, &[0.; 2])).unwrap();
    let y = x.layer_norm_affine(&gamma, &beta, 1.).unwrap();
    let grad = tensor(2, &[2e38; 4]);
    assert!(y.vector_jacobian_product(&beta, &grad).is_err());
    assert_eq!(
        y.vector_jacobian_product(&gamma, &grad).unwrap().data(),
        &[0.; 2]
    );
}

fn tensor(rows: usize, data: &[f32]) -> Tensor {
    Tensor::from_vec(rows, data.len() / rows, data.to_vec()).unwrap()
}

#[test]
fn quadratic_route_residual_can_cross_either_overflow_midpoint() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0], vec![1, 0]], Probability).unwrap();
    let input = tensor(3, &[0., -600., 0., -1400., 0., -1400.]);
    let logits = tensor(1, &[0.; 3]);
    for sign in [1., -1.] {
        let p = sign * 2f32.powi(102);
        let h = sign * 2f32.powi(126);
        let seed = tensor(3, &[3. * p, 12. * p, 3. * h, 0., 3. * h, 0.]);
        // The linear corrections in the first row cancel. Its positive
        // exp(-1200) term dominates the last two exp(-1400) corrections.
        assert!(
            matches!(
                plan.backward_for(&input, &logits, &seed, false, true),
                Err(TensorError::NonFiniteValue { value, .. }) if value == sign * f32::INFINITY
            ),
            "sign {sign}"
        );
        let inside = tensor(3, &[0., -600., 0., -1100., 0., -1100.]);
        let (_, g) = plan
            .backward_for(&inside, &logits, &seed, false, true)
            .unwrap();
        assert_eq!(g.unwrap().data()[0], sign * f32::MAX);
    }
}

#[test]
fn shared_conditional_denominators_are_combined_before_rounding() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = tensor(1, &[0., -6500.]);
    let z = tensor(1, &[0., 0.]);
    let seed = tensor(1, &[1., -3. * 2f32.powi(-25)]);
    let (dx, _) = plan.backward_for(&x, &z, &seed, true, false).unwrap();
    assert_eq!(dx.unwrap().data()[0], 1. - f32::EPSILON);
}

#[test]
fn exact_cancellation_stays_positive_zero_across_a_sibling_midpoint() {
    let plan = ChoicePatch::new(vec![vec![0, 1, 2, 3], vec![1, 0, 3, 2]], Probability).unwrap();
    let x = tensor(1, &[0., -6500., 0., 0.]);
    let z = tensor(1, &[0., 0.]);
    let seed = tensor(1, &[1., -1., 1., 1. + f32::EPSILON]);
    let (dx, _) = plan.backward_for(&x, &z, &seed, true, false).unwrap();
    for &v in &dx.unwrap().data()[..2] {
        assert_eq!(v.to_bits(), 0);
    }
}

#[test]
fn conditional_route_mask_and_row_scores_preserve_the_saturated_direction() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability)
        .unwrap()
        .with_write_mask(vec![true, false]);
    let x = tensor(2, &[0., -6500., 0., -6500.]);
    let (state, dr) = plan
        .backward(
            &x,
            &tensor(2, &[0.; 4]),
            &tensor(2, &[1., -0.5 * f32::EPSILON, 11., 12.]),
        )
        .unwrap();
    assert_eq!(dr.data(), &[0.5, -0.5, 0., 0.]);
    assert_eq!(&state.data()[2..], &[11., 12.]);
}

#[test]
fn conditional_shared_scores_combine_opposite_seeds_of_the_same_responsibility() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = tensor(2, &[0., -6500., 0., -6500.]);
    let seed = [1. + f32::EPSILON, 0., -0.5 * f32::EPSILON, 0.];
    for g in [seed, [seed[2], seed[3], seed[0], seed[1]]] {
        let (_, dr) = plan
            .backward(&x, &tensor(1, &[0.; 2]), &tensor(2, &g))
            .unwrap();
        assert_eq!(dr.data(), &[0.5, -0.5]);
    }
}

#[test]
fn conditional_uniformity_is_local_to_the_source_not_the_whole_cycle() {
    let id = vec![0, 1, 2, 3];
    let rotate = vec![1, 2, 3, 0];
    let x = tensor(1, &[0., 0., 0., -1.]);
    let z = tensor(1, &[0., 0., -6500., -6500.]);
    let b = 1. + f32::EPSILON;
    for g in [Root, Probability] {
        let plan = ChoicePatch::new(
            vec![id.clone(), rotate.clone(), id.clone(), rotate.clone()],
            g,
        )
        .unwrap();
        let (dx, _) = plan
            .backward(&x, &z, &tensor(1, &[-1., 1., b, -b]))
            .unwrap();
        assert_eq!(dx.data()[1], 1.);
    }
}

#[test]
fn conditional_distinct_tiny_scores_do_not_have_equal_influence() {
    let id = vec![0, 1];
    let shift = vec![1, 0];
    let x = tensor(1, &[0., 0.]);
    let b = 1. + f32::EPSILON;
    for g in [Root, Probability] {
        let plan = ChoicePatch::new(
            vec![id.clone(), shift.clone(), id.clone(), shift.clone()],
            g,
        )
        .unwrap();
        for (c, d, expected) in [(-6500., -6501., [1., b]), (-6501., -6500., [b, 1.])] {
            let (dx, _) = plan
                .backward(&x, &tensor(1, &[0., 0., c, d]), &tensor(1, &[1., b]))
                .unwrap();
            assert_eq!(dx.data(), &expected);
        }
    }
}

#[test]
fn unequal_means_of_saturated_uniform_groups_decide_the_rounding_direction() {
    let id = vec![0, 1, 2];
    let shift = vec![1, 2, 0];
    let x = tensor(1, &[0.; 3]);
    let z = tensor(1, &[0., 0., -6500.]);
    let seed = tensor(1, &[1., 1. + f32::EPSILON, 0.]);
    for geometry in [Root, Probability] {
        for (tiny, expected) in [(&id, 1.), (&shift, 1. + f32::EPSILON)] {
            let plan =
                ChoicePatch::new(vec![id.clone(), shift.clone(), tiny.clone()], geometry).unwrap();
            let (dx, dr) = plan.backward(&x, &z, &seed).unwrap();
            assert_eq!(dx.data()[0], expected);
            assert_eq!(dr.data(), &[0.; 3]);
        }
    }
}

#[test]
fn shared_tiny_factors_cancel_before_enclosing_a_rounding_tie() {
    for geometry in [Root, Probability] {
        shared_factors_case(geometry);
    }
}

fn shared_factors_case(geometry: ChoicePatchGeometry) {
    let plan = ChoicePatch::new(
        vec![vec![0, 1], vec![1, 0], vec![0, 1], vec![1, 0]],
        geometry,
    )
    .unwrap();
    let x = tensor(1, &[0., 0.]);
    let z = tensor(1, &[0., 0., -6500., -6500.]);
    for (a, b, expected) in [
        (1., 1. + f32::EPSILON, 1.),
        (
            1. + f32::EPSILON,
            1. + 2. * f32::EPSILON,
            1. + 2. * f32::EPSILON,
        ),
    ] {
        let (dx, _) = plan.backward(&x, &z, &tensor(1, &[a, b])).unwrap();
        assert_eq!(dx.data(), &[expected; 2]);
        let (single, absent) = plan
            .backward_for(&x, &z, &tensor(1, &[a, b]), true, false)
            .unwrap();
        assert_eq!(single.unwrap().data(), dx.data());
        assert!(absent.is_none());
    }
}

#[test]
fn extremely_confident_swap_keeps_the_sign_of_the_departure_from_a_midpoint() {
    let g = 2f32.powi(127);
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    for gap in [6301., 10000., f32::MAX] {
        let (dx, _) = plan
            .backward(
                &tensor(1, &[0., -gap]),
                &tensor(1, &[0., 0.]),
                &tensor(1, &[g, g - 2f32.powi(103)]),
            )
            .unwrap();
        assert_eq!(dx.data()[0], f32::MAX);
    }
}

#[test]
fn shared_route_many_distinct_tails_at_a_midpoint() {
    for rows in [4, 4096] {
        shared_midpoints(rows);
    }
}

fn shared_midpoints(rows: usize) {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let values = (0..rows)
        .flat_map(|i| [0., -5600. - (i % 64) as f32 / 1024.])
        .collect::<Vec<_>>();
    for (sign, low) in [(1., 0u32), (-1., 0), (1., 1), (-1., 1)] {
        let mut seeds = [sign, 0.].repeat(rows);
        seeds[0] += sign * rows as f32 * (2 * low + 1) as f32 * 2f32.powi(-24);
        let (_, dr) = plan
            .backward_for(
                &tensor(rows, &values),
                &tensor(1, &[0., 0.]),
                &tensor(rows, &seeds),
                false,
                true,
            )
            .unwrap();
        // Even when the lower candidate is odd the exact sum lies
        // strictly below the midpoint: rounding the limit is wrong.
        let rounded = sign * f32::from_bits((rows as f32 * 0.5).to_bits() + low);
        assert_eq!(dr.unwrap().data(), &[rounded, -rounded]);
    }
}

#[test]
fn shared_route_many_distinct_tails_do_not_require_a_common_denominator() {
    let rows = 4096;
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let values = (0..rows)
        .flat_map(|i| [0., -5600. - (i % 64) as f32 / 1024.])
        .collect::<Vec<_>>();
    let input = tensor(rows, &values);
    let scores = tensor(1, &[0., 0.]);
    let seed = tensor(rows, &[1., 0.].repeat(rows));
    let (dx, dr) = plan.backward(&input, &scores, &seed).unwrap();
    assert_eq!(dx.data(), seed.data());
    assert_eq!(dr.data(), &[2048., -2048.]);
    let (only_x, none) = plan
        .backward_for(&input, &scores, &seed, true, false)
        .unwrap();
    assert_eq!(only_x.unwrap().data(), dx.data());
    assert!(none.is_none());
    let (none, only_r) = plan
        .backward_for(&input, &scores, &seed, false, true)
        .unwrap();
    assert!(none.is_none());
    assert_eq!(only_r.unwrap().data(), dr.data());
}

#[test]
fn subnormal_tails_remember_the_small_route_offset() {
    let candidates = (0..4)
        .map(|d| (0..4).map(|i| (i + d) % 4).collect())
        .collect();
    let plan = ChoicePatch::new(candidates, Probability).unwrap();
    let g = 2f32.powi(50);
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., -610., -610., -610.]),
            &tensor(1, &[0., 2f32.powi(-45), 0., 0.]),
            &tensor(1, &[-g, g, 1., 2f32.powi(-24)]),
        )
        .unwrap();
    assert_eq!(dx.data()[0], 1. + f32::EPSILON);
}

#[test]
fn shared_route_overflow_uses_the_log_residual_as_well_as_its_head() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let g = 2f32.powi(127);
    let input = tensor(
        5,
        &[
            2f32.powi(-50),
            -601.,
            0.,
            -601.,
            0.,
            -650.,
            0.,
            -650.,
            0.,
            -650.,
        ],
    );
    let seed = tensor(5, &[g, 0., -g, 0., g, 0., g, 0., f32::MAX, 0.]);
    let scores = tensor(1, &[0., 0.]);
    assert!(plan
        .backward_for(&input, &scores, &seed, true, false)
        .is_ok());
    assert!(matches!(
        plan.backward(&input, &scores, &seed),
        Err(TensorError::NonFiniteValue { .. })
    ));
}

#[test]
fn extremely_small_terms_still_decide_the_last_f32_midpoint() {
    let p = 2f32.powi(127);
    let q = p - 2f32.powi(103);
    for geometry in [Probability, Root] {
        let plan = ChoicePatch::new(
            vec![vec![0, 1], vec![0, 1], vec![0, 1], vec![1, 0], vec![1, 0]],
            geometry,
        )
        .unwrap();
        let (dx, _) = plan
            .backward(
                &tensor(1, &[0., -2048.]),
                &tensor(1, &[0.; 5]),
                &tensor(1, &[p, q]),
            )
            .unwrap();
        assert_eq!(dx.data()[0], f32::MAX, "{geometry:?}");
    }
}

#[test]
fn conditional_sixths_tie_to_even() {
    let id = vec![0, 1];
    let swap = vec![1, 0];
    let plan = ChoicePatch::new(
        vec![id.clone(), id.clone(), id, swap.clone(), swap.clone(), swap],
        Probability,
    )
    .unwrap();
    let e = f32::EPSILON;
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0.; 2]),
            &tensor(1, &[0.; 6]),
            &tensor(1, &[1., 1. + 7. * e]),
        )
        .unwrap();
    assert_eq!(dx.data(), &[1. + 4. * e; 2]);
}

#[test]
fn conditional_thirds_tie_to_even() {
    let plan = ChoicePatch::new(
        vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]],
        Probability,
    )
    .unwrap();
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0.; 3]),
            &tensor(1, &[0.; 3]),
            &tensor(1, &[1., 2., 9. * 2f32.powi(-24)]),
        )
        .unwrap();
    assert_eq!(dx.data(), &[1. + 2. * f32::EPSILON; 3]);
}

#[test]
fn conditional_overflow_just_above_a_shared_route_tie_is_rejected() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0], vec![1, 0]], Probability).unwrap();
    let g = 2f32.powi(127);
    let observed = plan.backward(
        &tensor(4, &[0., -1024., 0., -1024., 0., -1024., 0., -512.]),
        &tensor(1, &[0.; 3]),
        &tensor(4, &[g, 0., g, 0., g, 0., -3. * 2f32.powi(102), 0.]),
    );
    assert!(
        matches!(
            observed,
            Err(TensorError::NonFiniteValue { .. }) | Err(TensorError::InvalidValue { .. })
        ),
        "{observed:?}"
    );
}

#[test]
fn probability_tied_conditional_rows_cancel_even_with_a_large_seed() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(120);
    let plan = ChoicePatch::new(
        vec![vec![0, 1, 2], vec![0, 1, 2], vec![1, 2, 0]],
        Probability,
    )
    .unwrap();
    let (_, dr) = plan
        .backward(
            &tensor(1, &[0., -d, -2. * d]),
            &tensor(1, &[0., 0., -d]),
            &tensor(1, &[-2f32.powi(58), g, -g]),
        )
        .unwrap();
    // Both large cotangents see identical conditional distributions.
    // The remaining term in slot 2 is (4/9)*d*2^58 + O(d).
    assert_eq!(dr.data(), &[-1. / 18., -1. / 18., 1. / 9.]);
}

#[test]
fn probability_shared_gradient_is_independent_of_unread_row_peak() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(120);
    let plan = ChoicePatch::new(
        vec![vec![2, 1, 0], vec![2, 1, 0], vec![1, 2, 0], vec![1, 2, 0]],
        Probability,
    )
    .unwrap();
    let (_, dr) = plan
        .backward(
            &tensor(2, &[0., -d, 0., 0., -d, 400.]),
            &tensor(1, &[0., -d, 0., -d]),
            &tensor(2, &[0., g, g, 0., -g, -g]),
        )
        .unwrap();
    assert_eq!(dr.data(), &[0.; 4]);
}

#[test]
fn probability_balanced_duplicate_routes_have_zero_response() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(120);
    let plan = ChoicePatch::new(
        vec![vec![0, 1], vec![0, 1], vec![1, 0], vec![1, 0]],
        Probability,
    )
    .unwrap();
    let (_, dr) = plan
        .backward(
            &tensor(1, &[0., -d]),
            &tensor(1, &[0., -d, 0., -d]),
            &tensor(1, &[g, g]),
        )
        .unwrap();
    assert_eq!(dr.data(), &[0.; 4]);
}

#[test]
fn probability_imbalance_retains_the_second_order_term() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(120);
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], Probability).unwrap();
    let (_, dr) = plan
        .backward(
            &tensor(1, &[0., -d]),
            &tensor(1, &[0., 0., -d]),
            &tensor(1, &[g, g]),
        )
        .unwrap();
    // d log(y0*y1)/ds2 = 2*d^2/27 + O(d^3) for the two unlogged mixtures.
    // g*d^2 = 1 exactly, and the O(d) residual after rescaling is below 1 ulp.
    assert_eq!(dr.data(), &[-1. / 27., -1. / 27., 2. / 27.]);
}

#[test]
fn probability_unread_input_is_independent_for_unequal_masses() {
    let plan = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 2, 0]], Probability).unwrap();
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., -2., -4.]),
            &tensor(1, &[0., 0.]),
            &tensor(1, &[2f32.powi(60), 0., 0.]),
        )
        .unwrap();
    assert_eq!(dx.data()[1], 0., "{:?}", dx.data());
}

#[test]
fn nested_log_residual_retains_a_rare_swap_derivative() {
    let c = 2f32.powi(-52);
    let d = 2f32.powi(-110);
    let g = 2f32.powi(124);
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], geometry).unwrap();
        let (_, ds) = plan
            .backward(
                &tensor(1, &[0., -d]),
                &tensor(1, &[-c, -c, -10.]),
                &tensor(1, &[g, -g]),
            )
            .unwrap();
        // The odd part at displacement d is -2*d times p*(1-p).
        // The next term is O(d^3), below f32 even after scaling by g.
        let w = (-10f64 + f64::from(c)).exp();
        let p = w / (2. + w);
        let expected = -2. * f64::from(g) * f64::from(d) * p * (1. - p);
        assert!(
            (f64::from(ds.data()[2]) / expected - 1.).abs() < 1e-6,
            "{geometry:?} {:?}",
            ds.data()
        );
    }
}

#[test]
fn probability_unread_input_is_independent_even_after_scaling() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(120);
    let plan = ChoicePatch::new(
        vec![vec![0, 1, 2], vec![0, 1, 2], vec![1, 2, 0]],
        Probability,
    )
    .unwrap();
    let (dx, ds) = plan
        .backward(
            &tensor(1, &[0., -d, 0.]),
            &tensor(1, &[0., 0., -d]),
            &tensor(1, &[g, 0., 0.]),
        )
        .unwrap();
    assert_eq!(dx.data()[1], 0., "{:?}", dx.data());
    assert_eq!(ds.data(), &[0.; 3]);
}

#[test]
fn regression_equal_relative_gaps_survive_a_tiny_absolute_mass() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(62);
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], geometry).unwrap();
        let beta = plan.beta();
        let (_, ds) = plan
            .backward(
                &tensor(1, &[0., -400. / beta as f32]),
                &tensor(1, &[0., -d, -443.]),
                &tensor(1, &[-g, g]),
            )
            .unwrap();
        let q = (-43f64).exp();
        let r = (-f64::from(d)).exp();
        let expected = -f64::from(g) * q * r / ((1. + r) * (1. + r + q) * beta);
        assert!(
            (f64::from(ds.data()[1]) / expected - 1.).abs() < 1e-6,
            "{geometry:?} {:?}",
            ds.data()
        );
    }
}

#[test]
fn regression_tied_logits_remain_tied_away_from_the_component_maximum() {
    let d = 2f32.powi(-60);
    let g = 2f32.powi(62);
    for geometry in [Root, Probability] {
        let plan = ChoicePatch::new(vec![vec![0, 1, 2, 3], vec![1, 2, 3, 0]], geometry).unwrap();
        let (dx, _) = plan
            .backward(
                &tensor(1, &[1., 0., -d, -2. * d]),
                &tensor(1, &[0., -(plan.beta() as f32) * d]),
                &tensor(1, &[0., 0., g, -g]),
            )
            .unwrap();
        assert_eq!(dx.data()[2], 0., "{geometry:?} {:?}", dx.data());
    }
}

#[test]
fn regression_probability_route_derivative_centers_unequal_multiplicities() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], Probability).unwrap();
    let g = 2f32.powi(115);
    let (_, dr) = plan
        .backward(
            &tensor(1, &[0., -80.]),
            &tensor(1, &[0.; 3]),
            &tensor(1, &[2. * g, g]),
        )
        .unwrap();
    let t = (-80f64).exp();
    let centered = f64::from(g) * t / (1. + t);
    let expected = centered * (t / (2. + t) - 1. / (1. + 2. * t));
    assert!(
        (f64::from(dr.data()[2]) / expected - 1.).abs() < 1e-6,
        "{:?}",
        dr.data()
    );
}

#[test]
fn regression_root_state_derivative_centers_unequal_multiplicities() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![0, 1], vec![1, 0]], Root).unwrap();
    let g = 2f32.powi(115);
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., -80.]),
            &tensor(1, &[0.; 3]),
            &tensor(1, &[4. * g, g]),
        )
        .unwrap();
    let t = (-40f64).exp();
    let centered = f64::from(g) * (12. * t + 15. * t * t) / (5. + 8. * t + 5. * t * t);
    let expected = 5. * f64::from(g) * t * t / (1. + t * t)
        + centered * (t / (2. + t) - 2. * t / (1. + 2. * t));
    assert!(
        (f64::from(dx.data()[1]) / expected - 1.).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
}

#[test]
fn regression_root_duplicate_routes_keep_sub_ulp_displacement() {
    let mut candidates = vec![vec![0, 1, 2]; 6];
    candidates.push(vec![1, 2, 0]);
    let plan = ChoicePatch::new(candidates, Root).unwrap();
    let g = 3. * 2f32.powi(58);
    let seed = tensor(1, &[g, -g, 0.]);
    let (dx, _) = plan
        .backward(&tensor(1, &[0., -160., -160.]), &tensor(1, &[0.; 7]), &seed)
        .unwrap();
    let q = (-80f64).exp();
    let expected = 35. * f64::from(g) * q / ((6. + q) * (1. + 6. * q));
    assert!(
        (f64::from(dx.data()[0]) / expected - 1.).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
}

#[test]
fn regression_six_matching_patch_terms_cancel_the_seventh() {
    let mut candidates = vec![vec![0, 1, 2]; 6];
    candidates.push(vec![1, 2, 0]);
    let plan = ChoicePatch::new(candidates, Root).unwrap();
    let g = 2f32.powi(53);
    let seed = tensor(1, &[g, -6. * g, 8. * g]);
    let (dx, _) = plan
        .backward(&tensor(1, &[0.; 3]), &tensor(1, &[0.; 7]), &seed)
        .unwrap();
    assert_eq!(dx.data()[0], 0.);
}

#[test]
fn regression_root_dominant_coordinate_keeps_displacement_of_tiny_peers() {
    let plan = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 2, 0]], Root).unwrap();
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., -80., -80.]),
            &tensor(1, &[0., 0.]),
            &tensor(1, &[0., 0., 1e18]),
        )
        .unwrap();
    let expected = 1e18 * (-40f64).exp();
    assert!(
        (f64::from(dx.data()[0]) - expected).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
}

#[test]
fn regression_root_balanced_routes_keep_the_rare_prior() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    for seed in [[1e35, 1e35], [1e35, 0.], [0., 1e35]] {
        let (dx, _) = plan
            .backward(
                &tensor(1, &[0., -80.]),
                &tensor(1, &[0., 0.]),
                &tensor(1, &seed),
            )
            .unwrap();
        let expected = (f64::from(seed[0]) + f64::from(seed[1])) * (-80f64).exp();
        assert!(
            (f64::from(dx.data()[1]) - expected).abs() < 1e-6,
            "{:?}",
            dx.data()
        );
    }
}

#[test]
fn regression_root_pullback_keeps_rare_assignments() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., 0.]),
            &tensor(1, &[0., -50.]),
            &tensor(1, &[1e22, 0.]),
        )
        .unwrap();
    let expected = 1e22f64 * (-50f64).exp();
    assert!(
        (f64::from(dx.data()[1]) - expected).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
    // Roots proportional to [1,2]: the posterior contributes 2 and
    // normalization contributes 12/25 to the first-order coefficient.
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., 4f32.ln()]),
            &tensor(1, &[0., -50.]),
            &tensor(1, &[1e22, 0.]),
        )
        .unwrap();
    assert!(
        (f64::from(dx.data()[1]) - 2.48 * expected).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
}

#[test]
fn regression_probability_pullback_keeps_rare_assignments() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let (dx, _) = plan
        .backward(
            &tensor(1, &[0., 0.]),
            &tensor(1, &[0., -50.]),
            &tensor(1, &[1e22, 0.]),
        )
        .unwrap();
    let expected = 1e22f64 * (-50f64).exp();
    assert!(
        (f64::from(dx.data()[1]) - expected).abs() < 1e-6,
        "{:?}",
        dx.data()
    );
}

#[test]
fn regression_patch_vjp_skips_unrequested_overflow() {
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let x = AutogradTensor::variable(tensor(1, &[4., 0.])).unwrap();
    let a = AutogradTensor::variable(tensor(1, &[0., 0.])).unwrap();
    let y = x.choice_patch(&a, &plan).unwrap();
    let seed = tensor(1, &[3e38, -3e38]);
    assert!(y.vector_jacobian_product(&a, &seed).is_err());
    assert!(y.backward_with_grad(&seed).is_err());
    assert!(x.grad().is_none() && a.grad().is_none());
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        &[0.; 2]
    );

    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    let x = AutogradTensor::variable(tensor(2, &[2., 0., 2., 0.])).unwrap();
    let y = x.choice_patch(&a, &plan).unwrap();
    let seed = tensor(2, &[3e38, -3e38, 3e38, -3e38]);
    assert!(y.vector_jacobian_product(&a, &seed).is_err());
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        &[0.; 4]
    );
}

#[test]
fn temporary_selection_never_unlocks_or_permanently_seals_a_row() {
    let input = AutogradTensor::constant(tensor(3, &[4., -0., 4., -0., 4., -0.])).unwrap();
    let book = ChoiceLedger::new(&input, vec![false, true, true]).unwrap();
    let step = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let route = AutogradTensor::variable(tensor(1, &[0., 0.])).unwrap();
    assert!(book.advance_for(&route, step.clone(), &[true; 2]).is_err());
    assert!(book
        .advance_for(
            &route,
            step.clone().with_write_mask(vec![true; 3]),
            &[true; 3]
        )
        .is_err());
    let one = book
        .advance_for(&route, step.clone(), &[true, true, false])
        .unwrap();
    assert_eq!(one.route_history(), [false, true, false]);
    assert_eq!(one.write_mask(), [false, true, true]);
    assert_eq!(book.route_history(), [false; 3]);
    assert_eq!(one.state().value().data()[1].to_bits(), (-0f32).to_bits());
    assert_eq!(one.state().value().data()[5].to_bits(), (-0f32).to_bits());
    let sealed = one.restrict(vec![false, false, true]).unwrap();
    assert_eq!(sealed.route_history(), one.route_history());
    let detached = sealed.detach().unwrap();
    assert_eq!(detached.route_history(), [false; 3]);
    let second = AutogradTensor::variable(tensor(1, &[0., 0.])).unwrap();
    for (branch, history) in [
        (&sealed, [false, true, true]),
        (&detached, [false, false, true]),
    ] {
        let next = branch.advance(&second, step.clone()).unwrap();
        assert_eq!(next.route_history(), history);
        assert_eq!(next.write_mask(), [false, false, true]);
        let row = next.state().value().data();
        assert_eq!(row[2], row[4]);
        assert_ne!(row[2], 4.);
    }
    let live = sealed.advance(&second, step).unwrap();
    live.state()
        .backward_with_grad(&tensor(3, &[0., 0., 1., 0., 0., 0.]))
        .unwrap();
    assert_ne!(route.grad().unwrap().data()[0], 0.);
    assert_eq!(second.grad().unwrap().data(), [0., 0.]);
}

#[test]
fn no_participant_skips_graph_edges_but_not_input_checks() {
    let input = AutogradTensor::constant(tensor(2, &[1., 0., 4., 0.])).unwrap();
    let start = ChoiceLedger::new(&input, vec![true, false]).unwrap();
    let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let scores = AutogradTensor::variable(tensor(1, &[1., 0.])).unwrap();
    let live = start.advance(&scores, plan.clone()).unwrap();
    live.state()
        .backward_with_grad(&tensor(2, &[1., 0., 0., 0.]))
        .unwrap();
    let grad = scores.grad().unwrap();
    let skipped = start
        .advance_for(&scores, plan.clone(), &[false, true])
        .unwrap();
    assert_eq!(skipped.state().id(), input.id());
    skipped.state().zero_grad_graph();
    assert_eq!(scores.grad().unwrap(), grad);
    let same = ChoicePatch::new(vec![vec![1, 0]; 2], Root).unwrap();
    let swapped = start.advance(&scores, same).unwrap();
    assert_eq!(swapped.route_history(), [false, false]);
    swapped.state().zero_grad_graph();
    assert_eq!(scores.grad().unwrap(), grad);
    assert_eq!(swapped.state().value().data(), &[0., 1., 4., 0.]);
    let wrong = AutogradTensor::constant(tensor(1, &[0.])).unwrap();
    assert!(start.advance_for(&wrong, plan, &[false; 2]).is_err());
}

#[test]
fn the_route_mask_is_about_eligible_events_not_observed_gradients() {
    let state = AutogradTensor::variable(tensor(1, &[2., 2.])).unwrap();
    let book = ChoiceLedger::new(&state, vec![true]).unwrap();
    let route = AutogradTensor::variable(tensor(1, &[0., 0.])).unwrap();
    let same = ChoicePatch::new(vec![vec![1, 0]; 2], Probability).unwrap();
    let distinct = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Probability).unwrap();
    assert_eq!(book.advance(&route, same).unwrap().route_history(), [false]);
    assert_eq!(
        book.advance(&route.detach().unwrap(), distinct.clone())
            .unwrap()
            .route_history(),
        [false]
    );
    let branch = book.advance(&route, distinct).unwrap();
    assert_eq!(branch.route_history(), [true]);
    branch
        .state()
        .backward_with_grad(&tensor(1, &[1., 0.]))
        .unwrap();
    assert_eq!(route.grad().unwrap().data(), [0., 0.]);
}

#[test]
fn ledger_forks_retain_permissions_and_held_gradient_identity() {
    let leaf = AutogradTensor::variable(tensor(2, &[4., -0., 3.875, 4., 0., 3.875])).unwrap();
    let scores = AutogradTensor::variable(tensor(1, &[1., 0.])).unwrap();
    for bad in [vec![], vec![true], vec![false; 3]] {
        assert!(ChoiceLedger::new(&leaf, bad).is_err());
    }
    let start = ChoiceLedger::new(&leaf, vec![false, true]).unwrap();
    let plan = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 0, 2]], Root).unwrap();
    assert!(start
        .advance(&scores, plan.clone().with_write_mask(vec![true; 2]))
        .is_err());
    let once = start.advance(&scores, plan.clone()).unwrap();
    let mut branch = once.clone();
    for _ in 0..3 {
        branch = branch.advance(&scores, plan.clone()).unwrap();
    }
    assert_eq!(start.state().id(), leaf.id());
    assert_ne!(once.state().id(), branch.state().id());
    assert_ne!(branch.state().value().data()[3], 4.);
    for fork in [&once, &branch, &branch.detach().unwrap()] {
        assert_eq!(fork.write_mask(), [false, true]);
        for i in 0..3 {
            assert_eq!(
                fork.state().value().data()[i].to_bits(),
                leaf.value().data()[i].to_bits()
            );
        }
    }
    assert!(!branch.detach().unwrap().state().requires_grad());
    let seed = tensor(2, &[1., -2., 3., 0., 0., 0.]);
    branch.state().backward_with_grad(&seed).unwrap();
    assert_eq!(leaf.grad().unwrap().data(), seed.data());
    assert_eq!(scores.grad().unwrap().data(), [0., 0.]);
}

#[test]
fn held_rows_do_not_contribute_to_shared_routes_or_change_bits() {
    let active = [4., 0., 0.];
    let held = [4., -0., 3.875];
    let state = tensor(2, &[active, held].concat());
    let shared = tensor(1, &[0., 1.]);
    let grad = tensor(2, &[1., -2., 3., 40., -79., 0.125]);
    for geometry in [Root, Probability] {
        let base = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 0, 2]], geometry).unwrap();
        let expected = base.apply(&tensor(1, &active), &shared).unwrap();
        let (d_active, d_route) = base
            .backward(&tensor(1, &active), &shared, &tensor(1, &grad.data()[..3]))
            .unwrap();
        let masked = base.clone().with_write_mask(vec![true, false]);
        let out = masked.apply(&state, &shared).unwrap();
        assert_eq!(&out.data()[..3], expected.data());
        assert_eq!(
            out.data()[3..]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            held.map(f32::to_bits)
        );
        let (dx, dr) = masked.backward(&state, &shared, &grad).unwrap();
        assert_eq!(&dx.data()[..3], d_active.data());
        assert_eq!(&dx.data()[3..], &grad.data()[3..]);
        assert_eq!(dr.data(), d_route.data());
        let locked = base.clone().with_write_mask(vec![false; 2]);
        assert_eq!(locked.apply(&state, &shared).unwrap().data(), state.data());
        let (dx, dr) = locked.backward(&state, &shared, &grad).unwrap();
        assert_eq!(dx.data(), grad.data());
        assert_eq!(dr.data(), &[0., 0.]);
        assert!(locked.apply(&state, &tensor(1, &[f32::NAN, 0.])).is_err());
        for mask in [vec![], vec![true], vec![false; 3]] {
            let wrong = base.clone().with_write_mask(mask);
            assert!(wrong.apply(&state, &shared).is_err());
            assert!(wrong.backward(&state, &shared, &grad).is_err());
        }
    }
}

fn candidates() -> Vec<Vec<usize>> {
    vec![
        vec![0, 1, 2, 3, 4, 5],
        vec![1, 2, 0, 4, 3, 5],
        vec![2, 0, 1, 3, 4, 5],
    ]
}

// Independent reference: scatter probability-like weights in the forward
// direction (no log-space gathers, component discovery, or manual VJP).
fn reference(x: &[f64], a: &[f64], geom: ChoicePatchGeometry) -> Vec<f64> {
    let power = if geom == Root { 0.5 } else { 1. };
    let mut dst = vec![0.; x.len()];
    for (weight, forward) in a.iter().zip(candidates()) {
        for (i, j) in forward.into_iter().enumerate() {
            dst[j] += weight.exp() * (power * x[i]).exp();
        }
    }
    for y in &mut dst {
        *y = y.powf(1. / power);
    }
    for r in [0..3, 3..5, 5..6] {
        let scale =
            x[r.clone()].iter().map(|v| v.exp()).sum::<f64>() / dst[r.clone()].iter().sum::<f64>();
        for j in r {
            dst[j] = (scale * dst[j]).ln();
        }
    }
    dst
}

fn dot(x: &[f64], a: &[f64], dy: &[f32], geom: ChoicePatchGeometry) -> f64 {
    reference(x, a, geom)
        .iter()
        .zip(dy)
        .map(|(v, g)| v * f64::from(*g))
        .sum()
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}

#[test]
fn forward_and_both_gradients_match_independent_f64_reference() {
    for geom in [Root, Probability] {
        let plan = ChoicePatch::new(candidates(), geom).unwrap();
        assert_eq!(plan.components(), &[vec![0, 1, 2], vec![3, 4], vec![5]]);
        let x = tensor(1, &[-0.2, 2., 0.75, 1., -1.2, -0.0]);
        let a = tensor(1, &[0.4, -1.0, 0.2]);
        let g = tensor(1, &[-0.1, 2.1, 1.3, -1., 0.4, 2.0]);
        let y = plan.apply(&x, &a).unwrap();
        let (dx, da) = plan.backward(&x, &a, &g).unwrap();
        let as64 = |x: &Tensor| x.data().iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let mut v = as64(&x);
        let mut r = as64(&a);
        let expected = reference(&v, &r, geom);
        assert!(y.data()[5].is_sign_negative());
        let h = 1.0e-5;
        for i in 0..6 {
            near(f64::from(y.data()[i]), expected[i], 2.0e-7);
            let orig = v[i];
            v[i] = orig + h;
            let plus = dot(&v, &r, g.data(), geom);
            v[i] = orig - h;
            let minus = dot(&v, &r, g.data(), geom);
            v[i] = orig;
            near(f64::from(dx.data()[i]), (plus - minus) / (2. * h), 3.0e-7);
        }
        for i in 0..3 {
            let orig = r[i];
            r[i] = orig + h;
            let plus = dot(&v, &r, g.data(), geom);
            r[i] = orig - h;
            let minus = dot(&v, &r, g.data(), geom);
            r[i] = orig;
            near(f64::from(da.data()[i]), (plus - minus) / (2. * h), 2.0e-7);
        }
        near(as64(&da).iter().sum(), 0., 1.0e-7);
    }
}

#[test]
fn independent_components_keep_mass_and_fixed_ids_over_many_writes() {
    let a = tensor(1, &[1., 2., -3.]);
    let initial = tensor(1, &[4., -1., 1., -5., 0., 1.25]);
    for geom in [Root, Probability] {
        let plan = ChoicePatch::new(candidates(), geom).unwrap();
        let mut y = initial.clone();
        let mass = |t: &Tensor, start, end| {
            t.data()[start..end]
                .iter()
                .map(|&v| f64::from(v).exp())
                .sum::<f64>()
        };
        for _ in 0..512 {
            y = plan.apply(&y, &a).unwrap();
            assert_eq!(y.data()[5].to_bits(), initial.data()[5].to_bits());
            for (p, q) in [(0, 3), (3, 5)] {
                near(mass(&y, p, q) / mass(&initial, p, q), 1., 2.0e-6);
            }
        }
        let (dx, dr) = plan
            .backward(&initial, &a, &tensor(1, &[0., 0., 0., 0., 0., 1.]))
            .unwrap();
        assert_eq!(dx.data(), &[0., 0., 0., 0., 0., 1.]);
        assert_eq!(dr.data(), &[0.; 3]);
    }
}

#[test]
fn broadcast_is_a_sum_and_shared_graph_nodes_do_not_drop_either_path() {
    let p = ChoicePatch::new(candidates(), Root).unwrap();
    let x = tensor(2, &[1., 3., 1., 1., 1., 0., 2., 0., 1., 1., 0., -1.]);
    let a = tensor(1, &[1., 0., -1.]);
    let g = tensor(2, &[0., -1., 1., 2., 0., 0., 1., 0., 1., -3., -4., -5.]);
    let b = tensor(2, &[1., 0., -1., 1., 0., -1.]);
    let (dx, da) = p.backward(&x, &b, &g).unwrap();
    let input = AutogradTensor::variable(x.to_layout(Layout::ColMajor).unwrap()).unwrap();
    let routes = AutogradTensor::variable(a).unwrap();
    let out = input.choice_patch(&routes, &p).unwrap();
    assert_eq!(out.value().data(), p.apply(&x, &b).unwrap().data());
    out.backward_with_grad(&g).unwrap();
    assert_eq!(input.grad().unwrap().data(), dx.data());
    for i in 0..3 {
        near(
            f64::from(routes.grad().unwrap().data()[i]),
            f64::from(da.data()[i] + da.data()[i + 3]),
            3.0e-7,
        );
    }
    let p = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let x = AutogradTensor::variable(tensor(1, &[1., -2.])).unwrap();
    let g = tensor(1, &[2., -1.]);
    let (dx, da) = p.backward(x.value(), x.value(), &g).unwrap();
    x.choice_patch(&x, &p)
        .unwrap()
        .backward_with_grad(&g)
        .unwrap();
    assert_eq!(x.grad().unwrap().data(), dx.add(&da).unwrap().data());
}

#[test]
fn identical_routes_are_exact_even_for_large_offsets() {
    let p = ChoicePatch::new(vec![vec![1, 2, 0]; 2], Root).unwrap();
    let x = tensor(1, &[f32::MAX, -0.125, -f32::MAX]);
    let a = tensor(1, &[-3., 2.]);
    let v = p.apply(&x, &a).unwrap();
    assert_eq!(v.data(), &[-f32::MAX, f32::MAX, -0.125]);
    let (dx, da) = p.backward(&x, &a, &tensor(1, &[4., -1., 2.])).unwrap();
    assert_eq!(dx.data(), &[-1., 2., 4.]);
    assert_eq!(da.data(), &[0., 0.]);
}

#[test]
fn log_space_keeps_nonwinning_slots_and_a_saturated_route_derivative() {
    let p = ChoicePatch::new(vec![vec![0, 1, 2], vec![1, 2, 0]], Root).unwrap();
    let x = tensor(1, &[f32::MAX, 0.25, -0.75]);
    let a = tensor(1, &[f32::MAX, -f32::MAX]);
    assert_eq!(p.apply(&x, &a).unwrap().data(), x.data());
    let x = tensor(1, &[0., 2., -1.]);
    let a = tensor(1, &[0., -50.]);
    let (_, dr) = p.backward(&x, &a, &tensor(1, &[1., 0., 0.])).unwrap();
    assert!(dr.data()[0].abs() > 0.);
    assert_eq!(dr.data()[0], -dr.data()[1]);
}

#[test]
fn guards_reject_bad_routes_shapes_and_unrepresentable_mass() {
    for candidates in [
        vec![],
        vec![vec![1]],
        vec![vec![1, 1]],
        vec![vec![2, 0]],
        vec![vec![0, 1], vec![1, 2, 0]],
        vec![vec![0, 1]; 65],
        vec![(0..65).collect()],
    ] {
        assert!(ChoicePatch::new(candidates, Root).is_err());
    }
    let p = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], Root).unwrap();
    let x = tensor(1, &[1., 0.]);
    let a = tensor(1, &[0., 0.]);
    assert!(p.apply(&x, &tensor(1, &[1.])).is_err());
    assert!(p.apply(&x, &tensor(2, &[1.; 4])).is_err());
    assert!(p.apply(&a, &tensor(1, &[f32::NAN, 0.])).is_err());
    assert!(p.apply(&tensor(1, &[f32::MAX, 0.]), &a).is_err());
    assert!(p.backward(&x, &a, &tensor(1, &[0.])).is_err());
    assert!(p
        .backward(&x, &a, &tensor(1, &[1., f32::INFINITY]))
        .is_err());
}
