// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::AutogradTensor;

fn t(rows: usize, v: &[f32]) -> Tensor {
    Tensor::from_vec(rows, v.len() / rows, v.to_vec()).unwrap()
}

fn keys() -> Tensor {
    // Roles 0,1,2 name addresses 2,0,3 respectively.
    t(3, &[0., 0., 1., 0., 1., 0., 0., 0., 0., 0., 0., 1.])
}

#[test]
fn transport_uses_current_references_not_fixed_addresses() {
    let forward = t(1, &[0., 0., 0., 2., 0., 0.]);
    let backward = t(1, &[0., 0., 0., 0., 1., 0.]);
    let payload = t(4, &[7., 9., 11., 13.]);
    let p = keys().choice_relay(&forward).unwrap();
    let result = p.matmul(&payload).unwrap();
    assert_eq!(result.data(), &[11., 9., 13., 7.]);
    let undo = keys().choice_relay(&backward).unwrap();
    assert_eq!(undo.matmul(&result).unwrap().data(), payload.data());
    let other = t(3, &[1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.]);
    assert_eq!(
        other
            .choice_relay(&forward)
            .unwrap()
            .matmul(&payload)
            .unwrap()
            .data(),
        &[11., 7., 9., 13.]
    );
}

#[test]
fn disallow_collisions_even_when_marginals_overlap() {
    let a = t(1, &[0., 0., 0., 1., 0., 0.]);
    let one_possible = t(3, &[0., 0., 1., 0., 0.1, 0., 0.9, 0., 0., 0., 0.5, 0.5]);
    assert_eq!(
        one_possible.choice_relay(&a).unwrap().data(),
        keys().choice_relay(&a).unwrap().data()
    );
    let impossible = t(3, &[0., 0., 1., 0., 0., 0., 0.9, 0., 0., 0., 0.5, 0.5]);
    assert!(impossible.choice_relay(&a).is_err());
    assert!(keys().choice_relay(&t(1, &[0.; 6])).is_err());
    assert!(keys().choice_relay(&t(1, &[0.; 5])).is_err());
    assert!(keys()
        .choice_relay(&t(1, &[-0.1, 1., 1., 1., 1., 1.]))
        .is_err());
    for k in [
        t(2, &[1.; 6]),
        t(3, &[1.; 6]),
        t(3, &[1.; 195]),
        t(3, &[-1.; 9]),
    ] {
        assert!(k.choice_relay(&a).is_err());
    }
    assert!(keys().choice_relay_backward(&a, &t(3, &[1.; 9])).is_err());
}

// Sum whole permutation matrices, including their unaffected diagonal.
// Use one normalization across assignments and actions.
fn reference(k: &[f64], a: &[f64]) -> Vec<f64> {
    let n = k.len() / 3;
    let mut out = vec![0.; n * n];
    let mut norm = 0.;
    for i in 0..n {
        for j in 0..n {
            for l in 0..n {
                if i == j || i == l || j == l {
                    continue;
                }
                let rows = [i, j, l];
                for (p, w) in CHOICE_RELAY_ORDERS.iter().zip(a) {
                    let mass = w * k[i] * k[n + j] * k[2 * n + l];
                    norm += mass;
                    for col in 0..n {
                        let dest = rows
                            .iter()
                            .position(|&x| x == col)
                            .map_or(col, |role| rows[p[role]]);
                        out[dest * n + col] += mass;
                    }
                }
            }
        }
    }
    out.into_iter().map(|x| x / norm).collect()
}

#[test]
fn all_entries_and_cotangents_agree_with_enumeration() {
    let k = t(3, &[0., 1., 2., 4., 1., 0., 0., 2., 0., 2., 1., 2.]);
    let a = t(1, &[0., 0.25, 1., 3., 1., 0.5]);
    let u = t(
        4,
        &[
            1., -2., 3., 0., 0., 1., 4., 2., 2., -3., 1., 0., 1., 2., -3., 0.,
        ],
    );
    let layout = |t: &Tensor| t.to_layout(Layout::ColMajor).unwrap();
    let y = layout(&k).choice_relay(&a).unwrap();
    let (dk, da) = k.choice_relay_backward(&a, &layout(&u)).unwrap();
    let w = k
        .data()
        .iter()
        .chain(a.data())
        .map(|x| f64::from(*x))
        .collect::<Vec<_>>();
    let f = |v: &[f64]| reference(&v[..k.len()], &v[k.len()..]);
    for (&got, r) in y.data().iter().zip(f(&w)) {
        assert!((f64::from(got) - r).abs() < 4e-8);
    }
    let dot = |v: &[f64]| {
        f(v).iter()
            .zip(u.data())
            .map(|(x, g)| x * f64::from(*g))
            .sum::<f64>()
    };
    for (i, &grad) in dk.data().iter().chain(da.data()).enumerate() {
        let mut v = w.clone();
        let h = 1e-6;
        v[i] += h;
        let plus = dot(&v);
        let numeric = if w[i] == 0. {
            v[i] += h;
            (4. * plus - 3. * dot(&w) - dot(&v)) / (2. * h)
        } else {
            v[i] -= 2. * h;
            (plus - dot(&v)) / (2. * h)
        };
        assert!(
            (f64::from(grad) - numeric).abs() < 2e-7,
            "{i}: {grad} vs {numeric}"
        );
    }
    let graph = AutogradTensor::variable(k).unwrap();
    let actions = AutogradTensor::variable(a).unwrap();
    let relay = graph.choice_relay(&actions).unwrap();
    assert_eq!(relay.operation_name(), "choice_relay");
    relay.backward_with_grad(&u).unwrap();
    assert_eq!(graph.grad().unwrap().data(), dk.data());
    assert_eq!(actions.grad().unwrap().data(), da.data());
}

#[test]
fn movement_never_spends_a_slot_twice_or_renormalizes_the_outside() {
    let k = t(3, &[1., 2., 3., 0., 4., 0., 1., 0., 0., 2., 3., 0.]);
    let identity = t(1, &[1., 0., 0., 0., 0., 0.]);
    let p = k.choice_relay(&identity).unwrap();
    let x = t(
        4,
        &[
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ],
    );
    assert_eq!(p.data(), x.data());
    let dx = k.choice_relay_backward(&identity, &x).unwrap().0;
    assert_eq!(dx.data(), &[0.; 12]);
    let p = k.choice_relay(&t(1, &[1.; 6])).unwrap();
    assert_eq!(p.data()[15], 1.);
    for i in 0..4 {
        for j in 0..4 {
            let expected = match (i == 3, j == 3) {
                (true, true) => 1.,
                (false, false) => 1. / 3.,
                _ => 0.,
            };
            assert_eq!(p.data()[4 * i + j], expected);
        }
    }
}

#[test]
fn tiny_but_representable_stay_probability_survives() {
    let a = t(1, &[0., 0., 0., 1., 0., 0.]);
    let small = 1e-30;
    let k = t(3, &[1., 0., 0., small, 0., 1., 0., 0., 0., 0., 1., 0.]);
    let p = k.choice_relay(&a).unwrap();
    assert_eq!(p.data()[0], small);
    assert_eq!(p.data()[4 + 3], small);
    assert_eq!(p.data()[12 + 2], small);
    let extreme = t(3, &[f32::MAX; 9]);
    let q = extreme.choice_relay(&t(1, &[f32::MAX; 6])).unwrap();
    assert_eq!(q.data(), &[1. / 3.; 9]);
}

fn pick(n: usize, row: usize, col: usize) -> Tensor {
    let mut x = vec![0.; n * n];
    x[row * n + col] = 1.;
    t(n, &x)
}

#[test]
fn vjp_preserves_quotient_cancellation_before_amplifying_the_remainder() {
    quotient_cancellation(540, 0, false);
}

#[test]
fn vjp_preserves_quotient_cancellation_across_a_double_add() {
    quotient_cancellation(540, 0, true);
}

#[test]
fn vjp_preserves_quotient_cancellation_through_underflow_and_back() {
    quotient_cancellation(116, 5, true);
}

fn quotient_cancellation(exponent: i32, reductions: usize, at_input: bool) {
    cancellation_graph(exponent, reductions, at_input, false);
}

#[test]
fn a_residue_alone_cannot_bypass_the_relu_range_check() {
    cancellation_graph(540, 0, true, true);
}

fn cancellation_graph(exponent: i32, reductions: usize, at_input: bool, relu: bool) {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let x = AutogradTensor::variable(t(1, &[0.; 6])).unwrap();
    x.sum().unwrap().backward().unwrap();
    let s = if relu {
        x.relu().unwrap()
    } else {
        x.scale(1.).unwrap()
    };
    let amplify = |mut node: AutogradTensor, n: i32| {
        for _ in 0..n / 120 {
            node = node.scale(2f32.powi(120)).unwrap();
        }
        node.scale(2f32.powi(n % 120)).unwrap()
    };
    let v = amplify(s.add_row(&s).unwrap(), 1023);
    let mut u = amplify(v.clone(), exponent);
    for _ in 0..reductions {
        u = u.scale(2f32.powi(-120)).unwrap();
    }
    let w = AutogradTensor::constant(t(1, &[0., 1., 0., 1., 0., 0.])).unwrap();
    let a = u
        .add_row(&AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap())
        .unwrap()
        .scale(3.)
        .unwrap();
    let relay = k
        .choice_relay(&a)
        .unwrap()
        .dot(&AutogradTensor::constant(pick(3, 2, 1)).unwrap())
        .unwrap();
    let f = relay.add(&u.dot(&w.scale(-1.).unwrap()).unwrap()).unwrap();
    let g = f.add(&v.dot(&w).unwrap()).unwrap();
    let seed = t(1, &[1.]);
    let cancel = f
        .vector_jacobian_product(if at_input { &x } else { &v }, &seed)
        .unwrap();
    let too_large = g.vector_jacobian_product(&x, &seed);
    assert_eq!(cancel.data(), &[0.; 6]);
    assert!(matches!(too_large, Err(TensorError::NonFiniteValue { .. })));
    assert_eq!(x.grad().unwrap().data(), &[1.; 6]);
}

#[test]
fn unrepresentable_log_softmax_row_sum_stops_before_row_fanout() {
    overflow_row_sum(1.);
}

#[test]
fn a_quotient_must_not_hide_the_scale_of_a_row_sum() {
    overflow_row_sum(3.);
}

fn overflow_row_sum(factor: f32) {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let x = AutogradTensor::variable(t(1, &[0.; 6])).unwrap();
    let zero = AutogradTensor::constant(t(1, &[0.; 6])).unwrap();
    x.sum().unwrap().backward().unwrap();
    let mut y = x.scale(0.).unwrap();
    for _ in 0..3 {
        y = y.add_row(&zero).unwrap();
    }
    let b = AutogradTensor::constant(t(1, &[0., -700., -700., -700., -700., -700.])).unwrap();
    y = y
        .add_row(&b)
        .unwrap()
        .row_log_softmax()
        .unwrap()
        .add_row(&b.scale(-1.).unwrap())
        .unwrap();
    for _ in 0..8 {
        y = y.scale(2f32.powi(120)).unwrap();
    }
    let a = y
        .scale(2f32.powi(63))
        .unwrap()
        .add_row(&AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap())
        .unwrap();
    let z = k.choice_relay(&a.scale(factor).unwrap()).unwrap();
    let result = z.vector_jacobian_product(&x, &pick(3, 2, 1));
    assert!(
        matches!(result, Err(TensorError::NonFiniteValue { .. })),
        "{result:?}"
    );
    assert_eq!(x.grad().unwrap().data(), &[1.; 6]);
}

#[test]
fn relu_cannot_erase_an_invalid_internal_sum() {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let x = AutogradTensor::variable(t(1, &[0.; 6])).unwrap();
    let s = x.relu().unwrap();
    let mut v = s.add_row(&s).unwrap();
    for _ in 0..8 {
        v = v.scale(2f32.powi(120)).unwrap();
    }
    let a = v
        .scale(2f32.powi(63))
        .unwrap()
        .add_row(&AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap())
        .unwrap();
    let y = k.choice_relay(&a).unwrap();
    assert!(matches!(
        y.vector_jacobian_product(&x, &pick(3, 2, 1)),
        Err(TensorError::NonFiniteValue { .. })
    ));
    assert!(x.grad().is_none());
}

#[test]
fn finite_selected_vjp_never_panics_on_an_overflowing_internal_scale() {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let x = AutogradTensor::variable(t(1, &[0.; 6])).unwrap();
    let offset = AutogradTensor::constant(t(1, &[0., -700., -700., -700., -700., -700.])).unwrap();
    let mut y = x
        .scale(0.)
        .unwrap()
        .add_row(&offset)
        .unwrap()
        .row_log_softmax()
        .unwrap()
        .add_row(&offset.scale(-1.).unwrap())
        .unwrap();
    for _ in 0..9 {
        y = y.scale(2f32.powi(120)).unwrap();
    }
    let a = y
        .add_row(&AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap())
        .unwrap();
    let z = k.choice_relay(&a).unwrap();
    let gradient = z.vector_jacobian_product(&x, &pick(3, 2, 1));
    match gradient {
        Ok(v) => assert_eq!(v.data(), &[0.; 6]),
        Err(TensorError::NonFiniteValue { .. }) => assert!(x.grad().is_none()),
        other => panic!("unexpected VJP result {other:?}"),
    }
}

#[test]
fn near_collision_keeps_the_small_conditional_derivative() {
    let s = 2.0_f32.powi(-60);
    let k = t(3, &[s, 1., 0., 0., s * s, 1., 0., 0., 0., 0., 0.5, 0.5]);
    let a = t(1, &[0., 0., 0., 0., 0., 1.]);
    let (dk, _) = k.choice_relay_backward(&a, &pick(4, 2, 0)).unwrap();
    assert_eq!(dk.data()[0], 0.5);
}

#[test]
fn constant_parent_with_large_unused_vjp_does_not_block_routes() {
    let s = 2.0_f32.powi(-70);
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 1., s, 0., 0., 1., s])).unwrap();
    let a = AutogradTensor::variable(t(1, &[1., 0., 1., 0., 0., 0.])).unwrap();
    let relay = k.choice_relay(&a).unwrap();
    relay.backward_with_grad(&pick(3, 1, 0)).unwrap();
    assert_eq!(
        a.grad().unwrap().data(),
        &[-0.25, -0.25, 0.25, 0.25, -0.25, -0.25]
    );
}

#[test]
fn irrelevant_diagonal_does_not_erase_a_live_logit_gradient() {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let w = AutogradTensor::variable(t(1, &[-3., -3., -3., 0., -3., 0.])).unwrap();
    let p = w.row_entmax15().unwrap();
    let seed = t(3, &[2.0_f32.powi(60), 0., 0., 0., 1., 0., 0., 0., 0.]);
    k.choice_relay(&p)
        .unwrap()
        .backward_with_grad(&seed)
        .unwrap();
    let h = std::f32::consts::FRAC_1_SQRT_2 / 2.;
    assert_eq!(w.grad().unwrap().data(), &[0., 0., 0., -h, 0., h]);
}

#[test]
fn vjp_does_not_demand_an_unrepresentable_sibling() {
    let s = 2.0_f32.powi(-70);
    let k = AutogradTensor::variable(t(3, &[1., 0., 0., 1., s, 0., 0., 1., s])).unwrap();
    let a = AutogradTensor::variable(t(1, &[1., 0., 1., 0., 0., 0.])).unwrap();
    let relay = k.choice_relay(&a).unwrap();
    let seed = pick(3, 1, 0);
    assert!(relay.backward_with_grad(&seed).is_err());
    assert!(k.grad().is_none() && a.grad().is_none());
    let dr = relay.vector_jacobian_product(&a, &seed).unwrap();
    assert_eq!(dr.data(), &[-0.25, -0.25, 0.25, 0.25, -0.25, -0.25]);
    assert!(k.grad().is_none() && a.grad().is_none());
}

#[test]
fn regression_shared_key_and_route_quotients_cancel() {
    let s = 2f32.powi(-30);
    let keys = AutogradTensor::variable(t(
        3,
        &[
            s,
            0.,
            2. * s,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
        ],
    ))
    .unwrap();
    let fixed = AutogradTensor::constant(t(
        3,
        &[
            1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0.,
        ],
    ))
    .unwrap();
    let route = AutogradTensor::constant(t(1, &[0., 0., 1., 0., 0., 0.])).unwrap();
    let a = keys.choice_relay(&route).unwrap();
    let b = fixed
        .choice_relay(&keys.gather_rows(&[0]).unwrap())
        .unwrap();
    let y = a.add(&b).unwrap();
    let seed = pick(6, 0, 0);
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(keys.grad().unwrap().data()[0], 0.);
    assert_eq!(
        y.vector_jacobian_product(&keys, &seed).unwrap().data()[0],
        0.
    );
}

fn check_opposite_scales(amplify: bool) {
    let l = if amplify { 2f32.powi(126) } else { 1. };
    let base = AutogradTensor::variable(t(3, &[1. / l; 9])).unwrap();
    let x = if amplify {
        base.scale(l).unwrap()
    } else {
        base.clone()
    };
    let a = x.scale(1.5).unwrap();
    let b = x.scale(1.5).unwrap();
    let id = AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let y = a
        .sub(&b)
        .unwrap()
        .add(&a.choice_relay(&id).unwrap())
        .unwrap();
    let g = if amplify { 4. } else { 1. } * 16_777_214.;
    let seed = pick(3, 0, 0).scale(g).unwrap();
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(base.grad().unwrap().data(), &[0.; 9]);
    assert_eq!(
        y.vector_jacobian_product(&base, &seed).unwrap().data(),
        &[0.; 9]
    );
}

#[test]
fn regression_direct_and_autograd_relay_use_the_same_rounding() {
    let p = 2f32.powi(127);
    let q = p - 2f32.powi(103);
    let k = t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    let u = t(1, &[1., 0., 0., 0., 0., 0.]);
    let seed = t(3, &[0., 0., 0., 0., -p, -1., 0., -1., -q]);
    let key = AutogradTensor::constant(k.clone()).unwrap();
    let actions = AutogradTensor::variable(u.clone()).unwrap();
    let selected = key
        .choice_relay(&actions)
        .unwrap()
        .vector_jacobian_product(&actions, &seed)
        .unwrap();
    let (_, direct) = k.choice_relay_backward(&u, &seed).unwrap();
    assert_eq!(direct.data()[1], f32::MAX);
    assert_eq!(direct.data(), selected.data());
}

#[test]
fn regression_route_gauge_cannot_erase_the_last_deciding_residual() {
    let b = 2f32.powi(127);
    let tiny = f32::from_bits(1);
    let h = 2f32.powi(103);
    let keys = AutogradTensor::constant(t(3, &[b, tiny, 0., 0., b, tiny, tiny, 0., b])).unwrap();
    let u = AutogradTensor::variable(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let seed = AutogradTensor::constant(t(3, &[0., 0., h, 0., 0., 0., -tiny, h, 0.])).unwrap();
    let w = AutogradTensor::constant(t(1, &[0., f32::MAX, 0., 0., 0., 0.])).unwrap();
    for a in [3., 3. * 2f32.powi(126)] {
        let relay = keys.choice_relay(&u.scale(a).unwrap()).unwrap();
        let loss = relay.dot(&seed).unwrap().add(&u.dot(&w).unwrap()).unwrap();
        let selected = loss.vector_jacobian_product(&u, &t(1, &[1.])).unwrap();
        assert_eq!(selected.data()[1], f32::MAX);
    }
}

#[test]
fn shared_table_promotion_keeps_the_scaled_route_and_indices() {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let mut values = vec![0.; 32 * 6];
    values[17 * 6] = 1.;
    let table = AutogradTensor::variable(t(32, &values)).unwrap();
    let u = table.gather_rows(&[17]).unwrap().scale(3.).unwrap();
    let m = AutogradTensor::constant(pick(3, 2, 1).scale(2f32.powi(-24)).unwrap()).unwrap();
    let mut loss = k.choice_relay(&u).unwrap().dot(&m).unwrap();
    for (row, v) in [(5, 7.), (31, 13.), (17, 1. + f32::EPSILON)] {
        let mut w = vec![0.; 32 * 6];
        w[row * 6 + 1] = v;
        loss = table
            .dot(&AutogradTensor::constant(t(32, &w)).unwrap())
            .unwrap()
            .add(&loss)
            .unwrap();
    }
    let selected = loss.vector_jacobian_product(&table, &t(1, &[1.])).unwrap();
    assert_eq!(selected.data()[5 * 6 + 1], 7.);
    assert_eq!(selected.data()[31 * 6 + 1], 13.);
    assert_eq!(selected.data()[17 * 6 + 1], 1. + 2. * f32::EPSILON);
    loss.backward().unwrap();
    assert_eq!(table.grad().unwrap().data(), selected.data());
}

#[test]
fn regression_division_tail_is_not_evidence_against_overflow() {
    let k = AutogradTensor::constant(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let u = AutogradTensor::variable(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let relay = k.choice_relay(&u.scale(3.).unwrap()).unwrap();
    let m = AutogradTensor::constant(pick(3, 2, 1).scale(2f32.powi(103)).unwrap()).unwrap();
    let w = AutogradTensor::constant(t(1, &[0., f32::MAX, 0., 0., 0., 0.])).unwrap();
    let loss = relay.dot(&m).unwrap().add(&u.dot(&w).unwrap()).unwrap();
    // At u[1], MAX + 3*(2^103/3) is exactly the overflow tie.
    let selected = loss.vector_jacobian_product(&u, &t(1, &[1.]));
    assert!(
        matches!(selected, Err(crate::TensorError::NonFiniteValue { .. })),
        "{selected:?}"
    );
    assert!(matches!(
        loss.backward(),
        Err(crate::TensorError::NonFiniteValue { .. })
    ));
}

#[test]
fn regression_observable_gradient_rounds_the_full_residual_at_f32_overflow() {
    let x = AutogradTensor::variable(t(3, &[1., 0., 0., 0., 1., 0., 0., 0., 1.])).unwrap();
    let id = AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let mut loss = x.choice_relay(&id).unwrap().sum().unwrap();
    for v in [
        2f32.powi(74),
        -2f32.powi(21),
        -2f32.powi(75),
        2f32.powi(103),
        f32::MAX,
    ] {
        let weight = AutogradTensor::constant(pick(3, 0, 1).scale(v).unwrap()).unwrap();
        loss = loss.add(&x.dot(&weight).unwrap()).unwrap();
    }
    let selected = loss.vector_jacobian_product(&x, &t(1, &[1.])).unwrap();
    assert_eq!(selected.data()[1], f32::MAX);
    loss.backward().unwrap();
    assert_eq!(x.grad().unwrap().data(), selected.data());
}

#[test]
fn regression_vjp_of_constant_wrt_itself_is_identity() {
    let c = AutogradTensor::constant(t(1, &[1., 2., 3.])).unwrap();
    let seed = t(1, &[3., 4., -8.]);
    assert_eq!(
        c.vector_jacobian_product(&c, &seed).unwrap().data(),
        seed.data()
    );
}

#[test]
fn regression_identity_relay_does_not_change_other_branches() {
    check_opposite_scales(false);
}

#[test]
fn regression_identity_relay_rounding_cannot_create_overflow() {
    check_opposite_scales(true);
}

#[test]
fn regression_relay_shared_scale_precedes_aliased_gather() {
    let x =
        AutogradTensor::variable(t(3, &[1. / 6., 1. / 6., 0., 1., 1., 1., 1., 1., 1.])).unwrap();
    let s = x.scale(1.5).unwrap();
    let k = s.gather_rows(&[0, 1, 1]).unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., 1., 0., 0., 0., 0.])).unwrap();
    let relay = k.choice_relay(&routes).unwrap();
    let y = relay
        .scale(16_777_214.)
        .unwrap()
        .add(&s.scale(-16_777_213.).unwrap())
        .unwrap();
    let seed = pick(3, 0, 0);
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(s.grad().unwrap().data()[0], 1.);
    assert_eq!(x.grad().unwrap().data()[0], 1.5);
    assert_eq!(y.vector_jacobian_product(&x, &seed).unwrap().data()[0], 1.5);
}

#[test]
fn regression_relay_sum_includes_both_ordinary_edges() {
    let x =
        AutogradTensor::variable(t(3, &[1. / 6., 1. / 6., 0., 1., 1., 1., 1., 1., 1.])).unwrap();
    let k = x.scale(1.5).unwrap().gather_rows(&[0, 1, 2]).unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., 1., 0., 0., 0., 0.])).unwrap();
    let relay = k.choice_relay(&routes).unwrap();
    let g = 2f32.powi(30);
    let y = k
        .relu()
        .unwrap()
        .add(&k.scale(-g).unwrap())
        .unwrap()
        .add(&relay.scale(g).unwrap())
        .unwrap();
    let seed = pick(3, 0, 0);
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(k.grad().unwrap().data()[0], 1.);
    assert_eq!(x.grad().unwrap().data()[0], 1.5);
    assert_eq!(y.vector_jacobian_product(&x, &seed).unwrap().data()[0], 1.5);
}

#[test]
fn regression_relay_scale_retains_representable_quotient() {
    let l = 2f32.powi(127);
    let x = AutogradTensor::variable(t(2, &[1.; 12])).unwrap();
    let keys = x.scale(l).unwrap().gather_rows(&[0, 1, 1]).unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., l, 0., 0., 0., 0.])).unwrap();
    let y = keys.choice_relay(&routes).unwrap();
    let seed = pick(6, 0, 0).scale(l).unwrap();
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(x.grad().unwrap().data()[0], l / 18.);
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data()[0],
        l / 18.
    );
}

#[test]
fn regression_unique_gather_preserves_ordinary_gradient_between_opposite_relays() {
    let x =
        AutogradTensor::variable(t(3, &[1. / 6., 1., 0., 1. / 6., 1., 0., 0., 0., 1.])).unwrap();
    let keys = x.gather_rows(&[0, 1, 2]).unwrap().scale(1.5).unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., 0., 0., 0., 0., 1.])).unwrap();
    let entry = AutogradTensor::constant(pick(3, 2, 0)).unwrap();
    let cost = || keys.choice_relay(&routes).unwrap().dot(&entry).unwrap();
    let g = 2f32.powi(30);
    let y = cost()
        .scale(g)
        .unwrap()
        .add(&keys.sum().unwrap())
        .unwrap()
        .add(&cost().scale(-g).unwrap())
        .unwrap();
    y.backward().unwrap();
    assert_eq!(keys.grad().unwrap().data(), &[1.; 9]);
    assert_eq!(x.grad().unwrap().data(), &[1.5; 9]);
}

#[test]
fn regression_relay_broadcast_reduces_after_scaling() {
    let x = AutogradTensor::variable(t(3, &[0.125, 2., 2., 0.125, 2., 2., 0.75, 2., 2.])).unwrap();
    let b = AutogradTensor::variable(t(1, &[0.; 3])).unwrap();
    let k = x.add_row(&b).unwrap().scale(0.5).unwrap().relu().unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., 0., 1., 0., 0., 0.])).unwrap();
    let y = k.choice_relay(&routes).unwrap();
    let g = 2f32.powi(127);
    let seed = t(3, &[g, 0., 0., 0., 0., 0., 0., 0., 0.]);
    assert_eq!(
        y.vector_jacobian_product(&b, &seed).unwrap().data()[0],
        -1.25 * g
    );
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(b.grad().unwrap().data()[0], -1.25 * g);
}

#[test]
fn regression_unique_gather_accumulates_before_local_scaling() {
    let x =
        AutogradTensor::variable(t(3, &[1. / 6., 1., 0., 1. / 6., 1., 0., 0., 0., 1.])).unwrap();
    let keys = x.gather_rows(&[0, 1, 2]).unwrap().scale(1.5).unwrap();
    let routes = AutogradTensor::constant(t(1, &[0., 0., 0., 0., 0., 1.])).unwrap();
    let entry = AutogradTensor::constant(pick(3, 2, 0)).unwrap();
    let cost = || keys.choice_relay(&routes).unwrap().dot(&entry).unwrap();
    let y = cost()
        .scale(16_777_214.)
        .unwrap()
        .add(&cost().scale(-16_777_213.).unwrap())
        .unwrap();
    y.backward().unwrap();
    assert_eq!(keys.grad().unwrap().data()[0], 1.);
    assert_eq!(x.grad().unwrap().data()[0], 1.5);
}

#[test]
fn regression_positive_relu_preserves_partial_gather_broadcast() {
    check_partial_gather_broadcast(false);
}

#[test]
fn regression_relay_identity_scale_after_positive_relu() {
    check_partial_gather_broadcast(true);
}

fn check_partial_gather_broadcast(scaled: bool) {
    let s = 2f32.powi(-30);
    let x = AutogradTensor::variable(t(2, &[s, 1., 1., s, 0.5, 0.5])).unwrap();
    let bias = AutogradTensor::variable(t(1, &[0.; 3])).unwrap();
    let k = x
        .gather_rows(&[0, 0, 1])
        .unwrap()
        .add_row(&bias)
        .unwrap()
        .relu()
        .unwrap();
    let k = if scaled { k.scale(1.).unwrap() } else { k };
    let routes = AutogradTensor::constant(t(1, &[2., 1., 0., 0., 0., 0.])).unwrap();
    let y = k.choice_relay(&routes).unwrap();
    let seed = pick(3, 1, 0);
    assert_eq!(
        y.vector_jacobian_product(&bias, &seed).unwrap().data()[0],
        0.
    );
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(bias.grad().unwrap().data()[0], 0.);
}

#[test]
fn regression_relay_does_not_round_keys_before_the_softmax_jacobian() {
    check_softmax_jacobian(false);
}

#[test]
fn regression_relay_identity_scale_after_softmax() {
    check_softmax_jacobian(true);
}

fn check_softmax_jacobian(scaled: bool) {
    let base = AutogradTensor::variable(t(3, &[0.; 9])).unwrap();
    let bias = AutogradTensor::variable(t(1, &[0., 0., -0.405_465_1])).unwrap();
    let k = base.add_row(&bias).unwrap().row_softmax().unwrap();
    let k = if scaled { k.scale(1.).unwrap() } else { k };
    let routes = AutogradTensor::constant(t(1, &[0., 1., 0., 0., 0., 0.])).unwrap();
    let g = 2f32.powi(30);
    let seed = t(3, &[0., 0., 0., 0., g, 0., 0., 0., -g]);
    let y = k.choice_relay(&routes).unwrap();
    assert_eq!(
        y.vector_jacobian_product(&base, &seed).unwrap().data()[0],
        0.
    );
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(base.grad().unwrap().data()[0], 0.);
}

#[test]
fn regression_relay_softmax_respects_the_independent_base_gradient() {
    let zero = AutogradTensor::variable(t(3, &[0.; 9])).unwrap();
    let bias = AutogradTensor::variable(t(1, &[-20., 0., 0.])).unwrap();
    let keys = zero.add_row(&bias).unwrap().row_softmax().unwrap();
    let a = AutogradTensor::constant(t(1, &[0., 1., 0., 0., 0., 0.])).unwrap();
    let y = keys.choice_relay(&a).unwrap();
    let seed = pick(3, 1, 0);
    y.backward_with_grad(&seed).unwrap();
    let g = y.vector_jacobian_product(&zero, &seed).unwrap();
    assert_eq!(g.data(), zero.grad().unwrap().data());
    // The six equiprobable assignments are one third successful.
    assert_eq!(g.shape(), (3, 3));
    for (row, sign) in g.data().as_chunks::<3>().0.iter().zip([1., -0.5, -0.5]) {
        let target = [-1., -1., 2.].map(|x| sign * x / 9.);
        for (&d, e) in row.iter().zip(target) {
            assert!((d - e).abs() < 1e-6, "{:?}", g.data());
        }
        assert!(row.iter().sum::<f32>().abs() < 1e-6);
    }
    assert_eq!(bias.grad().unwrap().data(), &[0.; 3]);
}

#[test]
fn regression_relay_composed_broadcast_does_not_round_away_shared_key_sum() {
    let x = AutogradTensor::variable(t(1, &[2f32.powi(-30), 0.25, 0.75])).unwrap();
    let bias = AutogradTensor::variable(t(1, &[0.; 3])).unwrap();
    let base = x.gather_rows(&[0, 0, 0]).unwrap();
    let keys = base.add_row(&bias).unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let y = keys.choice_relay(&a).unwrap();
    let seed = pick(3, 1, 0);
    let roles = y.vector_jacobian_product(&base, &seed).unwrap();
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        &[0.; 3]
    );
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(base.grad().unwrap().data(), roles.data());
    assert_eq!(x.grad().unwrap().data(), &[0.; 3]);
    assert_eq!(bias.grad().unwrap().data(), &[0.; 3]);
}

#[test]
fn saturated_relay_identity_propagates_through_add_zero() {
    let x = AutogradTensor::variable(t(3, &[1.; 9])).unwrap();
    let zero = AutogradTensor::constant(t(3, &[0.; 9])).unwrap();
    let a = x.scale(1.5).unwrap();
    let b = x.add(&zero).unwrap().scale(1.5).unwrap();
    let id = AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let y = a
        .sub(&b)
        .unwrap()
        .add(&a.choice_relay(&id).unwrap())
        .unwrap();
    let seed = t(3, &[16_777_214., 0., 0., 0., 0., 0., 0., 0., 0.]);
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        &[0.; 9]
    );
}

#[test]
fn regression_base_vjp_does_not_reduce_an_unneeded_bias() {
    let base = AutogradTensor::variable(t(2, &[0., 0.])).unwrap();
    let bias = AutogradTensor::variable(t(1, &[0.])).unwrap();
    let y = base.add_row(&bias).unwrap();
    let seed = t(2, &[2e38, 2e38]);
    assert!(y.vector_jacobian_product(&bias, &seed).is_err());
    assert_eq!(
        y.vector_jacobian_product(&base, &seed).unwrap().data(),
        seed.data()
    );
}

#[test]
fn regression_broadcast_and_gather_have_the_same_shared_key_gradient() {
    let x = AutogradTensor::variable(t(1, &[2f32.powi(-30), 0.25, 0.75])).unwrap();
    let zeros = AutogradTensor::constant(t(3, &[0.; 9])).unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let seed = pick(3, 1, 0);
    for k in [
        x.gather_rows(&[0, 0, 0]).unwrap(),
        zeros.add_row(&x).unwrap(),
    ] {
        let y = k.choice_relay(&a).unwrap();
        let grad = y.vector_jacobian_product(&x, &seed).unwrap();
        assert_eq!(grad.data(), &[0.; 3]);
        y.backward_with_grad(&seed).unwrap();
        assert_eq!(x.grad().unwrap().data(), grad.data());
        let roles = y.vector_jacobian_product(&k, &seed).unwrap();
        assert_eq!(k.grad().unwrap().data(), roles.data());
    }
}

#[test]
fn broadcast_keeps_base_and_bias_gradients_separate() {
    let x = AutogradTensor::variable(t(1, &[2f32.powi(-30), 0.25, 0.75])).unwrap();
    let base = AutogradTensor::variable(t(3, &[0.; 9])).unwrap();
    let a = AutogradTensor::variable(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let seed = pick(3, 1, 0);
    let k = base.add_row(&x).unwrap();
    let y = k.choice_relay(&a).unwrap();
    let (roles, routes) = k.value().choice_relay_backward(a.value(), &seed).unwrap();
    assert_eq!(
        y.vector_jacobian_product(&base, &seed).unwrap().data(),
        roles.data()
    );
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(x.grad().unwrap().data(), &[0.; 3]);
    assert_eq!(base.grad().unwrap().data(), roles.data());
    assert_eq!(a.grad().unwrap().data(), routes.data());
    assert_eq!(k.grad().unwrap().data(), roles.data());
}

fn shared_identity() -> (AutogradTensor, AutogradTensor, AutogradTensor, Tensor) {
    let b = AutogradTensor::variable(t(1, &[1.; 3])).unwrap();
    let k = b.gather_rows(&[0, 0, 0]).unwrap();
    let identity = AutogradTensor::constant(t(1, &[1., 0., 0., 0., 0., 0.])).unwrap();
    let r = k.choice_relay(&identity).unwrap();
    let seed = t(3, &[2f32.powi(24), 0., 0., 1., 0., 0., 0., 0., 0.]);
    (b, k, r, seed)
}

#[test]
fn output_seed_and_inner_reduction_use_identical_precision() {
    let (b, _, r, seed) = shared_identity();
    let y = r
        .add_row(&b.scale(-1.).unwrap())
        .unwrap()
        .add_row(&b)
        .unwrap();
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(b.grad().unwrap().data(), &[0.; 3]);
    assert_eq!(
        y.vector_jacobian_product(&b, &seed).unwrap().data(),
        &[0.; 3]
    );
}

#[test]
fn targeted_vjp_prunes_computation_but_not_precision_scope() {
    let (_, k, r, seed) = shared_identity();
    let x = AutogradTensor::variable(t(1, &[0.; 3])).unwrap();
    let v = AutogradTensor::constant(t(3, &[1., 1., 1., -1., -1., -1., -1., -1., -1.])).unwrap();
    let branch = v.add_row(&x).unwrap().relu().unwrap();
    let y = r
        .add(&k.add_row(&x).unwrap())
        .unwrap()
        .sub(&branch)
        .unwrap();
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(x.grad().unwrap().data(), &[1., 0., 0.]);
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        &[1., 0., 0.]
    );
}

#[test]
fn three_tied_keys_only_permute_the_same_product() {
    let x = AutogradTensor::variable(t(1, &[1e-10, 0.25, 0.75])).unwrap();
    let k = x.gather_rows(&[0, 0, 0]).unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let y = k.choice_relay(&a).unwrap();
    y.backward_with_grad(&pick(3, 1, 0)).unwrap();
    assert_eq!(x.grad().unwrap().data(), &[0.; 3]);
    let seed = pick(3, 1, 0);
    let expected = k.value().choice_relay_backward(a.value(), &seed).unwrap().0;
    assert_eq!(k.grad().unwrap().data(), expected.data());
    assert_eq!(
        y.vector_jacobian_product(&k, &seed).unwrap().data(),
        expected.data()
    );
    let selected = y.dot(&AutogradTensor::constant(seed).unwrap()).unwrap();
    let joint = selected.add(&k.sum().unwrap()).unwrap();
    joint.backward().unwrap();
    assert_eq!(x.grad().unwrap().data(), &[3.; 3]);
}

#[test]
fn opposite_relay_edges_keep_ordinary_source_and_inspection_gradients() {
    let s = 2.0_f32.powi(-30);
    let x = AutogradTensor::variable(t(2, &[s, 0.25, 0.75, s, 0.25, 0.75])).unwrap();
    let k = x.gather_rows(&[0, 0, 1]).unwrap();
    let a = AutogradTensor::constant(t(1, &[0., 1., 0., 0., 0., 0.])).unwrap();
    let p = AutogradTensor::constant(pick(3, 1, 0)).unwrap();
    let f = || k.choice_relay(&a).unwrap().dot(&p).unwrap();
    let seed = t(1, &[1.]);
    for (node, expected) in [(&x, vec![1.; 6]), (&k, vec![1.; 9])] {
        let loss = f().add(&node.sum().unwrap()).unwrap().sub(&f()).unwrap();
        assert_eq!(
            loss.vector_jacobian_product(node, &seed).unwrap().data(),
            expected
        );
        loss.backward().unwrap();
        assert_eq!(node.grad().unwrap().data(), expected);
        x.zero_grad();
        k.zero_grad();
    }
}

#[test]
fn identical_rows_remain_tied_through_local_transforms() {
    let x = AutogradTensor::variable(t(1, &[0., 1.2, 1.5999999])).unwrap();
    let gathered = x.gather_rows(&[0, 0, 0]).unwrap();
    let k = gathered.row_entmax15().unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let y = k.choice_relay(&a).unwrap();
    let seed = pick(3, 1, 0);
    let via = x.row_entmax15().unwrap().gather_rows(&[0, 0, 0]).unwrap();
    assert_eq!(k.value().data(), via.value().data());
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        [0.; 3]
    );
    let roles = y.vector_jacobian_product(&gathered, &seed).unwrap();
    assert!(roles.data().iter().any(|&v| v != 0.));
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(x.grad().unwrap().data(), [0.; 3]);
    assert_eq!(gathered.grad().unwrap().data(), roles.data());
}

#[test]
fn two_tied_rows_still_train_through_a_shared_key_field() {
    let input = t(2, &[0., 0.17, 0.2, 0.5, -0.1, 0., 0.12, 0.04]);
    let x = AutogradTensor::variable(input).unwrap();
    let ix = [0, 1, 0];
    let field = x.gather_rows(&ix).unwrap();
    let k = field.scale(1.5).unwrap().row_entmax15().unwrap();
    let pre = x
        .scale(1.5)
        .unwrap()
        .row_entmax15()
        .unwrap()
        .gather_rows(&ix)
        .unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let seed = pick(4, 1, 0);
    let left = k.choice_relay(&a).unwrap();
    let right = pre.choice_relay(&a).unwrap();
    let expected = right.vector_jacobian_product(&x, &seed).unwrap();
    assert!(expected.data().iter().all(|x| x.abs() > 1e-6));
    assert_eq!(
        left.vector_jacobian_product(&x, &seed).unwrap().data(),
        expected.data()
    );
    left.backward_with_grad(&seed).unwrap();
    assert_eq!(x.grad().unwrap().data(), expected.data());
}

#[test]
fn tied_source_vjp_can_fit_when_individual_gradients_do_not() {
    let x = AutogradTensor::variable(t(1, &[f32::from_bits(512), 0.25, 0.75])).unwrap();
    let k = x.gather_rows(&[0, 0, 0]).unwrap();
    let a = AutogradTensor::constant(t(1, &[1., 2., 0., 0., 0., 3.])).unwrap();
    let y = k.choice_relay(&a).unwrap();
    let seed = pick(3, 1, 0);
    assert!(y.backward_with_grad(&seed).is_err());
    assert!(k.grad().is_none() && x.grad().is_none());
    assert!(y.vector_jacobian_product(&k, &seed).is_err());
    assert_eq!(
        y.vector_jacobian_product(&x, &seed).unwrap().data(),
        [0.; 3]
    );
}
