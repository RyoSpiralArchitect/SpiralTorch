// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn stable_fixed_root_second_order_shift_preserves_the_sign() {
    let d = 2f64.powi(-56);
    for w in [1., 1. / (d * d)] {
        let p = ChoiceTransport::new(vec![vec![0, 2, 1]], 0., w).unwrap();
        let result = p.evaluate(&[vec![0.; 3], vec![2. * d * d, d, -d]]).unwrap();
        // p0 = (1+d^2)/3 + O(d^4) after the change.
        close(result.penalty / (w * d.powi(4) / 48.), 1., 1e-12);
        close(result.logit_gradient[0][0] / (-w * d * d / 36.), 1., 1e-12);
    }
}

#[test]
fn stable_near_equivalent_partitions_retain_the_residual_in_the_loss() {
    let eps = 2.3190468138462996e-17; // ln(2) - the nearest binary64
    let x = vec![vec![0., std::f64::consts::LN_2, -2000.], vec![0.; 3]];
    for w in [1e38, 1.] {
        let result = ChoiceTransport::new(vec![vec![0, 2, 1]], 0., w)
            .unwrap()
            .evaluate(&x)
            .unwrap();
        close(result.penalty / (w * eps * eps / 108.), 1., 1e-12);
        close(
            result.edges[0].fixed_dispersion / (eps * eps / 108.),
            1.,
            1e-12,
        );
    }
}

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:?} vs {y:?}");
}

fn check_derivative(plan: ChoiceTransport, rows: Vec<Vec<f64>>, frame: usize, derivative: f64) {
    let m = rows.len();
    let n = rows[0].len();
    let result = plan.evaluate(&rows).unwrap();
    let flat = rows.into_iter().flatten().map(|x| x as f32).collect();
    let node = AutogradTensor::variable(Tensor::from_vec(m, n, flat).unwrap()).unwrap();
    plan.autograd_loss(&node).unwrap().backward().unwrap();
    let actual = node.grad().unwrap().data()[frame * n];
    close(f64::from(actual) / derivative, 1., 2e-6);
    close(result.logit_gradient[frame][0] / derivative, 1., 1e-12);
}

#[test]
fn disjoint_keep_edge_cannot_swamp_movement_at_a_tied_frame() {
    let plan = ChoiceTransport::new(vec![vec![0, 1, 2], vec![1, 0, 2]], 1., 1e18).unwrap();
    check_derivative(
        plan,
        vec![
            vec![-2000., -2000., 0.],
            vec![0., 0., -2000.],
            vec![-2000., 0., -2000.],
        ],
        1,
        -std::f64::consts::FRAC_1_SQRT_2 / 16.,
    );
}

#[test]
fn one_edge_preserves_the_small_overlap_even_when_root_differences_round_equal() {
    for (weight, x, y) in [(1e18, -2000., -2000.), (1e20, -400., -200.)] {
        let plan = ChoiceTransport::new(vec![vec![0, 1, 2]], 0., weight).unwrap();
        check_derivative(
            plan,
            vec![vec![0., 0., x], vec![-80., y, 0.]],
            0,
            -weight * (-40f64).exp() * std::f64::consts::FRAC_1_SQRT_2 / 8.,
        );
    }
}

#[test]
fn symmetrically_moving_all_ids_still_changes_the_middle_root() {
    let d = 2f64.powi(-56);
    let w = 1. / (d * d);
    let plan = ChoiceTransport::new(vec![vec![0, 2, 1]], w, w).unwrap();
    check_derivative(plan, vec![vec![0.; 3], vec![0., d, -d]], 0, 1. / 144.);
}

#[test]
fn preserved_id_feels_second_order_change_in_normalization() {
    let d = 2f64.powi(-56);
    let plan = ChoiceTransport::new(vec![vec![0, 2, 1]], 0., 1. / (d * d)).unwrap();
    // The denominator squared is 3 + d^2 + O(d^4).
    let z = vec![vec![0.; 3], vec![0., d, -d]];
    let p = plan.evaluate(&z).unwrap();
    check_derivative(plan, z, 0, 1. / 108.);
    close(p.penalty / (d * d / 432.), 1., 1e-12);
}

fn path() -> Vec<Vec<usize>> {
    vec![vec![1, 2, 0, 3], vec![0, 2, 3, 1], vec![0, 1, 2, 3]]
}

fn rows() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, -0.5, 0.125, -1.0],
        vec![0.4, -0.3, 2.0, -1.2],
        vec![0.8, -1.2, 0.2, 1.0],
        vec![0.4, -0.5, 0.2, 1.7],
    ]
}

#[test]
fn regression_transport_keeps_logit_gap_differences_below_one_ulp() {
    let d = 1e-17;
    let weight = 1e38;
    let plan = ChoiceTransport::new(vec![vec![0, 1]], 0., weight).unwrap();
    let out = plan.evaluate(&[vec![1., 0.], vec![1., d]]).unwrap();
    // Speed squared of sqrt(softmax([1,t])) is p(1-p)/4 at t=0.
    let p = 1. / (1. + 1f64.exp());
    let penalty = weight * d * d * p * (1. - p) / 16.;
    close(out.penalty / penalty, 1., 1e-13);
    for (row, sign) in out.logit_gradient.iter().zip([-1., 1.]) {
        close(row[1] * d / (2. * penalty), sign, 1e-13);
        close(row[0] * d / (2. * penalty), -sign, 1e-13);
    }
}

#[test]
fn graph_loss_composes_with_a_non_leaf_and_accumulates_seeds() {
    let plan = ChoiceTransport::new(path(), 1.5, 0.25).unwrap();
    let raw = rows().into_iter().flatten().map(|x| x as f32).collect();
    let x = AutogradTensor::variable(Tensor::from_vec(4, 4, raw).unwrap()).unwrap();
    let z = x.scale(2.).unwrap();
    let graph = plan.autograd_loss(&z).unwrap();
    let input = z
        .value()
        .data()
        .chunks_exact(z.shape().1)
        .map(|row| row.iter().map(|&x| f64::from(x)).collect())
        .collect::<Vec<_>>();
    let result = plan.evaluate(&input).unwrap();
    assert_eq!(graph.value().data()[0], result.penalty as f32);
    graph.scale(-0.25).unwrap().backward().unwrap();
    let expected = result
        .logit_gradient
        .into_iter()
        .flatten()
        .map(|g| -0.5 * g as f32)
        .collect::<Vec<_>>();
    assert_eq!(x.grad().unwrap().data(), expected);
    assert!(matches!(
        plan.autograd_loss(&x.sum().unwrap()),
        Err(TensorError::ShapeMismatch { .. })
    ));
}

// Independent, forward-only calculation in adjacent local coordinates.
fn reference(z: &[Vec<f64>], weights: [f64; 2]) -> f64 {
    let roots: Vec<Vec<f64>> = z
        .iter()
        .map(|row| {
            let sum: f64 = row.iter().map(|x| x.exp()).sum();
            row.iter().map(|x| (x.exp() / sum).sqrt()).collect()
        })
        .collect();
    let mut total = 0.0;
    for (t, p) in path().iter().enumerate() {
        for (old, &new) in p.iter().enumerate() {
            total += weights[usize::from(old == new)] * (roots[t][old] - roots[t + 1][new]).powi(2);
        }
    }
    total / (4.0 * (z.len() - 1) as f64)
}

#[test]
fn forward_three_cycles_compose_and_a_stale_row_costs() {
    let plan = ChoiceTransport::new(path(), 1.0, 2.0).unwrap();
    assert_eq!(
        plan.orders(),
        &[
            vec![0, 1, 2, 3],
            vec![2, 0, 1, 3],
            vec![2, 3, 0, 1],
            vec![2, 3, 0, 1],
        ]
    );
    let mut states = vec![vec![3.0, -1.0, 2.0, 1.0]];
    for p in path() {
        let mut next = vec![0.0; 4];
        for (i, &j) in p.iter().enumerate() {
            next[j] = states.last().unwrap()[i] + 8.0;
        }
        states.push(next);
    }
    let aligned = plan.evaluate(&states).unwrap();
    assert_eq!(aligned.penalty, 0.0);
    assert!(aligned.logit_gradient.iter().flatten().all(|v| *v == 0.0));
    assert_eq!(
        aligned
            .edges
            .iter()
            .map(|e| e.moved_ids)
            .collect::<Vec<_>>(),
        [3, 3, 0]
    );
    states[1] = states[0].clone();
    let stale = plan.evaluate(&states).unwrap();
    assert!(stale.edges[0].moved_dispersion > 0.1);
    assert_eq!(stale.edges[0].fixed_dispersion, 0.0);
    assert!(stale.penalty > 0.0);
}

#[test]
fn adjacent_energy_and_every_pullback_include_both_sides_of_internal_frames() {
    for w in [[1.0, 1.0], [0.0, 3.0], [2.5, 0.0], [0.125, 2.0], [0.0, 0.0]] {
        let plan = ChoiceTransport::new(path(), w[0], w[1]).unwrap();
        let mut z = rows();
        let result = plan.evaluate(&z).unwrap();
        close(result.penalty, reference(&z, w), 2e-15);
        for (t, row) in result.logit_gradient.iter().enumerate() {
            close(row.iter().sum(), 0.0, 1e-16);
            for (slot, g) in row.iter().enumerate() {
                let x = z[t][slot];
                let h = 1e-5;
                z[t][slot] = x + h;
                let plus = reference(&z, w);
                z[t][slot] = x - h;
                let minus = reference(&z, w);
                z[t][slot] = x;
                close(*g, (plus - minus) / (2.0 * h), 2e-11);
            }
        }
        for (i, e) in result.edges.iter().enumerate() {
            let direct = ChoiceOrbit::new(plan.orders()[i..i + 2].to_vec()).unwrap();
            close(
                e.moved_dispersion + e.fixed_dispersion,
                direct.dispersion(&z[i..i + 2]).unwrap(),
                1e-15,
            );
        }
    }
}

#[test]
fn uniform_is_consistent_but_not_necessarily_correct() {
    let plan = ChoiceTransport::new(path(), 7.0, 3.0).unwrap();
    let out = plan.evaluate(&vec![vec![1.0; 4]; 4]).unwrap();
    assert_eq!(out.penalty, 0.0);
    assert!(out.logit_gradient.iter().flatten().all(|x| *x == 0.0));
}

#[test]
fn weighted_tiny_tail_survives_and_disjoint_peaks_do_not_overflow() {
    let plan = ChoiceTransport::new(vec![vec![0, 1]], 0.0, 1e36).unwrap();
    let z = [vec![0., -800.], vec![0., -1600.]];
    let out = plan.evaluate(&z).unwrap();
    let expected = (1e36 * (-400f64).exp()) * (-400f64).exp() * 0.25;
    assert!(expected > 0.0);
    close(out.penalty / expected, 1., 1e-12);
    close(out.logit_gradient[0][1] / expected, 1., 1e-12);
    assert_eq!(out.edges[0].fixed_dispersion, 0.0);
    let z = [vec![f64::MAX, -f64::MAX], vec![-f64::MAX, f64::MAX]];
    let out = plan.evaluate(&z).unwrap();
    assert_eq!(out.penalty, 0.5e36);
    assert!(out.logit_gradient.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn weighted_peak_difference_survives_when_both_roots_round_to_one() {
    for peaks in [1, 2] {
        let mut permutation: Vec<_> = (0..peaks + 2).collect();
        permutation.swap(peaks, peaks + 1);
        let plan = ChoiceTransport::new(vec![permutation], 0., 1e36).unwrap();
        let mut rows = vec![vec![0.; peaks + 2]; 2];
        rows[0][peaks..].fill(-40.);
        rows[1][peaks..].fill(-80.);
        let result = plan.evaluate(&rows).unwrap();
        let expected = 0.25e36 * (-80f64).exp() / (peaks * peaks) as f64;
        close(result.penalty / expected, 1., 2e-14);
        for g in &result.logit_gradient[0][peaks..] {
            close(*g / expected, 1., 2e-14);
        }
        for g in &result.logit_gradient[0][..peaks] {
            close(*g / expected, -2. / peaks as f64, 2e-14);
        }
    }
}

#[test]
fn equal_peak_with_permuted_tails_is_not_a_spurious_write() {
    let plan = ChoiceTransport::new(vec![vec![0, 2, 3, 1]], 0., 1e36).unwrap();
    let report = plan
        .evaluate(&[vec![1., 0.5, -1., -40.], vec![1., -1., 0.5, -40.]])
        .unwrap();
    assert_eq!(report.penalty, 0.);
    assert!(report.logit_gradient.iter().flatten().all(|g| *g == 0.));
}

#[test]
fn rejects_partial_non_bijective_and_malformed_requests() {
    for p in [
        vec![],
        vec![vec![0]],
        vec![vec![0, 1]; 64],
        vec![vec![0, 1], vec![0]],
        vec![vec![0, 0]],
        vec![vec![0, 2]],
        vec![(0..65).collect()],
    ] {
        assert!(ChoiceTransport::new(p, 1., 1.).is_err());
    }
    for w in [-1., f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(ChoiceTransport::new(path(), w, 0.).is_err());
        assert!(ChoiceTransport::new(path(), 0., w).is_err());
    }
    let plan = ChoiceTransport::new(path(), 0., 0.).unwrap();
    assert!(plan.evaluate(&rows()[..3]).is_err());
    let mut z = rows();
    z[3][0] = f64::NAN;
    assert!(matches!(
        plan.evaluate(&z),
        Err(ChoiceTransportError::Orbit(ChoiceOrbitError::InvalidRow(3)))
    ));
    z[3].pop();
    assert!(plan.evaluate(&z).is_err());
}
