// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_tensor::Tensor;

#[test]
fn softmax_order_cannot_change_whether_we_can_weave() {
    let mut scores = vec![-17.; 32];
    scores[0] = 0.;
    let mut orders = ChoiceOrbit::cyclic(32).unwrap().orders;
    let mut got = vec![];
    for _ in 0..2 {
        let z = AutogradTensor::variable(Tensor::from_vec(1, 32, scores.clone()).unwrap()).unwrap();
        let p = z.row_softmax().unwrap();
        let plan = ChoiceWeaveSpec {
            orders: Some(orders.clone()),
            ..spec(&[1, 1], &[1; 32])
        }
        .build()
        .unwrap();
        got.push(plan.joint(&p).unwrap().value().data().to_vec());
        scores.reverse();
        orders.reverse();
    }
    assert_eq!(got[0], got[1]);
}

#[test]
fn degenerate_bases_are_closed_under_repeated_mixing() {
    let orders = ChoiceOrbit::dihedral(3).unwrap().orders;
    let plan = ChoiceWeaveSpec {
        orders: Some(orders),
        ..spec(&[1, 0], &[1, 0, 0])
    }
    .build()
    .unwrap();
    let q = 5. * 2.0_f32.powi(-27);
    for w in [[0.5, q, q, q, q, 0.5 - 4. * q], [1., q, q, q, q, q]] {
        let p = AutogradTensor::variable(Tensor::from_vec(1, 6, w.to_vec()).unwrap()).unwrap();
        let y = plan.joint(&p).unwrap();
        assert_eq!(y.value().data(), &[1., 0., 0., 0., 0., 0.]);
        let again = plan.joint(&y).unwrap();
        assert_eq!(again.value(), y.value());
        y.backward_with_grad(&Tensor::from_vec(1, 6, vec![f32::MAX; 6]).unwrap())
            .unwrap();
        assert_eq!(p.grad().unwrap().data(), &[0.; 6]);
    }
}

#[test]
fn batch_does_not_compute_a_constant_basis_gradient() {
    let z =
        AutogradTensor::variable(Tensor::from_vec(2, 2, vec![1., 0., 1., 0.]).unwrap()).unwrap();
    let y = spec(&[1, 1], &[1, 1])
        .build()
        .unwrap()
        .joint(&z.row_entmax15().unwrap())
        .unwrap();
    let seed = Tensor::from_vec(2, 4, vec![3e38, 0., 0., 0., 3e38, 0., 0., 0.]).unwrap();
    let dx = y.vector_jacobian_product(&z, &seed).unwrap();
    assert_eq!(&dx.data()[..2], &dx.data()[2..]);
    assert!(dx.data()[0] > 4e37 && dx.data()[1] < -4e37);
    y.backward_with_grad(&seed).unwrap();
    assert_eq!(z.grad().unwrap(), dx);
}

fn spec(left: &[u32], right: &[u32]) -> ChoiceWeaveSpec {
    ChoiceWeaveSpec {
        left: left.to_vec(),
        right: right.to_vec(),
        orders: None,
    }
}

#[test]
fn integer_interval_intersections_keep_both_margins() {
    // Independent check: expand both histograms to the same number
    // of tickets and count coincidences instead of comparing intervals.
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                let left = [a, 1, b];
                let right = [c, 2, 1, 0];
                let orders = ChoiceOrbit::dihedral(4).unwrap().orders;
                let plan = ChoiceWeaveSpec {
                    orders: Some(orders.clone()),
                    ..spec(&left, &right)
                }
                .build()
                .unwrap();
                assert_eq!(plan.orders(), orders);
                let m = right.iter().sum::<u32>();
                let n = left.iter().sum::<u32>();
                for (order, basis) in orders.iter().zip(plan.basis()) {
                    let mut counts = [0; 12];
                    let xs = (0..3).flat_map(|i| std::iter::repeat_n(i, (left[i] * m) as usize));
                    let ys = order
                        .iter()
                        .flat_map(|&j| std::iter::repeat_n(j, (right[j] * n) as usize));
                    for (i, j) in xs.zip(ys) {
                        counts[4 * i + j] += 1;
                    }
                    for (&got, k) in basis.iter().zip(counts) {
                        assert_eq!(got, f64::from(k) / f64::from(m * n));
                    }
                }
            }
        }
    }
}

#[test]
fn zero_and_one_unit_at_a_huge_denominator() {
    let m = u32::MAX;
    let plan = spec(&[m - 1, m], &[m - 2, m - 1]).build().unwrap();
    // (m-1)^2 - m*(m-2) == 1. Subtracting f64 CDFs loses this cell.
    let tiny = plan.basis()[0][1];
    assert!(tiny > 0. && tiny < 2e-20 && (tiny as f32) > 0.);
    assert_eq!(plan.basis()[0][2], 0.);
    assert_eq!(
        spec(&[m, m], &[m, m]).build().unwrap().basis()[0],
        [0.5, 0., 0., 0.5]
    );
}

#[test]
fn multiple_rows_and_an_endpoint_pullback() {
    let plan = spec(&[1, 1], &[1, 1]).build().unwrap();
    let x =
        AutogradTensor::variable(Tensor::from_vec(2, 2, vec![0., 0., 2., 0.]).unwrap()).unwrap();
    let y = plan.joint(&x.row_entmax15().unwrap()).unwrap();
    assert_eq!(
        y.value().data(),
        &[0.25, 0.25, 0.25, 0.25, 0.5, 0., 0., 0.5]
    );
    let seed = Tensor::from_vec(2, 4, vec![1., 0., 0., 1., 0., 1., 1., 0.]).unwrap();
    y.backward_with_grad(&seed).unwrap();
    let h = std::f32::consts::FRAC_1_SQRT_2 / 2.;
    assert_eq!(x.grad().unwrap().data(), &[h, -h, 0., 0.]);
    let p = AutogradTensor::variable(Tensor::from_vec(2, 2, vec![1., 0.25, 0., 0.75]).unwrap())
        .unwrap();
    assert_eq!(
        plan.joint(&p.transpose().unwrap()).unwrap().value().data(),
        &[0.5, 0., 0., 0.5, 0.125, 0.375, 0.375, 0.125]
    );
}

#[test]
fn marginals_are_constant_along_the_learned_coordinate() {
    let plan = spec(&[1, 2], &[1, 1, 2]).build().unwrap();
    let z =
        AutogradTensor::variable(Tensor::from_vec(1, 3, vec![0.1, 0.2, -0.5]).unwrap()).unwrap();
    let y = plan.joint(&z.row_softmax().unwrap()).unwrap();
    for seed in [vec![1., 1., 1., 0., 0., 0.], vec![1., 0., 0., 1., 0., 0.]] {
        let d = y
            .vector_jacobian_product(&z, &Tensor::from_vec(1, 6, seed).unwrap())
            .unwrap();
        assert!(d.data().iter().all(|v| v.abs() < 1e-7));
    }
}

#[test]
fn reject_ambiguous_shape_and_unnormalized_mix() {
    for s in [
        spec(&[0, 0], &[1, 1]),
        spec(&[1], &[1, 1]),
        spec(&[1, 2], &[0, 0]),
        spec(&[1; 17], &[1; 16]),
        ChoiceWeaveSpec {
            orders: Some(vec![vec![0, 1]; 2]),
            ..spec(&[1, 1], &[1, 2, 3])
        },
        ChoiceWeaveSpec {
            orders: Some(vec![vec![0, 0]; 2]),
            ..spec(&[1, 1], &[1, 1])
        },
    ] {
        assert!(s.build().is_err());
    }
    assert!(spec(&[1; 16], &[1; 16]).build().is_ok());
    let plan = spec(&[1, 1], &[1, 1]).build().unwrap();
    for p in [
        vec![0., 0.],
        vec![1., 1.],
        vec![0.5, -0.1],
        vec![1., 0., 0.],
    ] {
        let w = AutogradTensor::constant(Tensor::from_vec(1, p.len(), p).unwrap()).unwrap();
        assert!(plan.joint(&w).is_err());
    }
}
