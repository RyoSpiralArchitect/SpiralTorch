use super::*;
use serde_json::json;

const W: usize = 3;
const N: usize = 5;
const G: [f32; W] = [0.25, -0.5, 0.75];
const B: [f32; W] = [-0.125, 0.25, 0.5];

fn runtime(turn: PrefixRotation, logit: f32, strength: f64, keyed: bool) -> NativeGeometryRuntime {
    let schema = if keyed {
        "spiraltorch.keyed_damped_prefix_transport.v1"
    } else {
        "spiraltorch.damped_prefix_transport.v1"
    };
    NativeGeometryRuntime::new(GeometryAdapterArtifact::create_json(&serde_json::to_vec(&json!({
        "schema":"spiraltorch.geometry_adapter_artifact.v1", "training":true,
        "base_model_identity":format!("sha256:{}","a".repeat(64)), "policy":"full_prefix_f32_no_cache.v1",
        "placements":[{"path":"site","training":true,"recipe":{"schema":schema,"features":W,"strength":strength,
            "max_values":2*N*W,"rotation":turn},"tensors":[
            {"name":"gate","shape":[W],"values":G,"requires_grad":true,"role":"parameter"},
            {"name":"bias","shape":[W],"values":B,"requires_grad":true,"role":"parameter"},
            {"name":"retention_logit","shape":[],"values":[logit],"requires_grad":true,"role":"parameter"}]}]
    })).unwrap()).unwrap())
}

// Enumerate lagged pairs, without the running moments or their reverse recurrence.
fn quadratic(vars: &[f64], turn: PrefixRotation) -> Vec<f64> {
    let rows = 2 * N * W;
    let r = 1. / (1. + (-vars[rows + 2 * W]).exp());
    let mut result = Vec::new();
    for doc in vars[..rows].chunks_exact(N * W) {
        for t in 0..N {
            for i in (0..W).step_by(2) {
                let n = (W - i).min(2);
                let q = &doc[t * W + i..t * W + i + n];
                let qnorm = (1. + q.iter().map(|v| v * v).sum::<f64>()).sqrt();
                let (mut acc, mut mass) = ([0.; 2], 0.);
                for u in 0..=t {
                    let lag = t - u;
                    let x = &doc[u * W + i..u * W + i + n];
                    let knorm = (1. + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
                    let score = 1.
                        + 0.75 * q.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() / (qnorm * knorm);
                    let w = r.powi(lag as i32) * score;
                    let (a, b) = (x[0], *x.get(1).unwrap_or(&0.));
                    let phases = match (turn, n) {
                        (PrefixRotation::QuarterTurn, 2) => lag % 4,
                        (PrefixRotation::InverseQuarterTurn, 2) => (3 * lag) % 4,
                        _ => 0,
                    };
                    let v = match phases {
                        0 => [a, b],
                        1 => [-b, a],
                        2 => [-a, -b],
                        _ => [b, -a],
                    };
                    for j in 0..n {
                        acc[j] += w * v[j];
                    }
                    mass += w;
                }
                for j in 0..n {
                    result.push(
                        q[j] + 0.5 * (vars[rows + i + j] * acc[j] / mass + vars[rows + W + i + j]),
                    );
                }
            }
        }
    }
    result
}

#[test]
fn keyed_read_and_all_derivatives_match_quadratic_oracle() {
    let x: Vec<f32> = (0..2 * N * W)
        .map(|i| ((i * 7 % 23) as f32 - 11.) / 8.)
        .collect();
    let dy: Vec<f32> = (0..x.len())
        .map(|i| ((i * 5 % 17) as f32 - 8.) / 8.)
        .collect();
    let vars: Vec<f64> = x
        .iter()
        .chain(&G)
        .chain(&B)
        .chain(&[0.625])
        .copied()
        .map(f64::from)
        .collect();
    for turn in [
        PrefixRotation::Identity,
        PrefixRotation::QuarterTurn,
        PrefixRotation::InverseQuarterTurn,
    ] {
        let batch = runtime(turn, 0.625, 0.5, true)
            .forward_sequence("site", &x, [2, N])
            .unwrap();
        for (a, b) in batch.output().data().iter().zip(quadratic(&vars, turn)) {
            assert!((f64::from(*a) - b).abs() < 3e-7);
        }
        let vjp = batch.vjp(&dy).unwrap();
        assert_eq!(batch.vjp_input(&dy).unwrap(), vjp.input);
        assert_eq!(batch.vjp_parameters(&dy).unwrap(), vjp.parameters);
        let loss = |v: &[f64]| {
            quadratic(v, turn)
                .iter()
                .zip(&dy)
                .map(|(x, g)| x * f64::from(*g))
                .sum::<f64>()
        };
        for (i, &v) in vjp
            .input
            .data()
            .iter()
            .chain(&vjp.parameters["gate"])
            .chain(&vjp.parameters["bias"])
            .chain(&vjp.parameters["retention_logit"])
            .enumerate()
        {
            let mut p = vars.clone();
            p[i] += 1e-5;
            let hi = loss(&p);
            p[i] -= 2e-5;
            let fd = (hi - loss(&p)) / 2e-5;
            assert!(
                (fd - f64::from(v)).abs() < 3e-7,
                "{turn:?} coordinate {i}: {v} vs {fd}"
            );
        }
        let single = runtime(turn, 0.625, 0.5, true)
            .forward_sequence("site", &x[N * W..], [1, N])
            .unwrap();
        assert_eq!(single.output().data(), &batch.output().data()[N * W..]);
    }
}

#[test]
fn identical_transported_values_cannot_train_retention_at_any_scale() {
    let huge = 11. * (1u64 << 53) as f32;
    for turn in [
        PrefixRotation::Identity,
        PrefixRotation::QuarterTurn,
        PrefixRotation::InverseQuarterTurn,
    ] {
        let mut row = [huge as f64, -13. * (1u64 << 51) as f64, huge as f64];
        let mut x = Vec::new();
        for _ in 0..N {
            x.extend(row.iter().map(|v| *v as f32));
            turn.apply(&mut row);
        }
        for logit in [-16., 0., 16.] {
            let batch = runtime(turn, logit, 0.5, true)
                .forward_sequence("site", &x, [1, N])
                .unwrap();
            for t in 0..N {
                let mut d = vec![0.; N * W];
                d[t * W..(t + 1) * W].copy_from_slice(&[1., -0.75, 1.]);
                assert_eq!(batch.vjp_parameters(&d).unwrap()["retention_logit"], [0.]);
            }
        }
    }
}

#[test]
fn keyed_read_separates_equal_ordinary_means_and_is_causal() {
    let facts = [2., 0., 0., -1., 0., 0., 1., 0., 0.];
    let null = [0., 0., 0., 0., 0., 0., 1., 0., 0.];
    for keyed in [false, true] {
        let m = runtime(PrefixRotation::Identity, 0., 0.5, keyed);
        let a = m.forward_sequence("site", &facts, [1, 3]).unwrap();
        let b = m.forward_sequence("site", &null, [1, 3]).unwrap();
        let d = a.output().data()[6] - b.output().data()[6];
        if keyed {
            assert!(d > 0.005, "lost the key/value association: {d}");
        } else {
            assert_eq!(d, 0.);
        }
        let p = m.forward_sequence("site", &facts[..6], [1, 2]).unwrap();
        assert_eq!(&a.output().data()[..6], p.output().data());
    }
}

#[test]
fn one_written_prefix_answers_both_cues_without_advancing() {
    for (k, v, h) in [(0.75, 1.5, 1.25), (2., 0.75, 0.5)] {
        for sign in [-1., 1.] {
            for assignment in [-1., 1.] {
                let mut state = KeyedTransportState::new(3);
                let facts = [
                    sign * k,
                    2. * assignment * v,
                    4.,
                    -sign * k,
                    -assignment * v,
                    4.,
                ];
                state.scan(&facts, PrefixRotation::Identity, 0.5, |_, _, _| {}, false);
                let neutral = state.read_prefix(&[0.; 3]).unwrap();
                let positive = state.read_prefix(&[h, 0., 2.]).unwrap();
                let negative = state.read_prefix(&[-h, 0., -2.]).unwrap();
                assert_eq!(neutral[1], 0.);
                assert!(
                    positive[1] * sign * assignment > 0. && negative[1] * sign * assignment < 0.
                );
                assert_eq!([neutral[2], positive[2], negative[2]], [4.; 3]);
                assert_eq!(state.read_prefix(&[0.; 3]).unwrap(), neutral);
                assert_eq!((state.steps, state.cache_values()), (2, 34));
            }
        }
    }
    assert!(KeyedTransportState::new(3).read_prefix(&[0.; 3]).is_err());
}

#[test]
fn frozen_cue_vjp_has_no_write_path_and_treats_the_odd_lane_as_scalar() {
    let turn = PrefixRotation::Identity;
    let mut s = KeyedTransportState::new(3);
    let q = [0., 0., 0.];
    let dy = [1., -0.5, 1.];
    assert!(s.read_prefix_cue_vjp(&q, &dy).is_err());
    s.scan(&[2., 1., -1.], turn, 0.5, |_, _, _| {}, false);
    assert_eq!(s.read_prefix_cue_vjp(&q, &dy).unwrap(), q);
    s.scan(&[2., 1., 1.], turn, 0.5, |_, _, _| {}, false);
    // At q=0: slope = 0.75 * Cov(value, disk_key), with lag weights 1/3 and 2/3.
    let expected = 0.75 * 8. / (9. * 2f64.sqrt());
    let d = s.read_prefix_cue_vjp(&q, &dy).unwrap();
    assert_eq!(&d[..2], &[0., 0.]);
    assert!((f64::from(d[2]) - expected).abs() < 3e-8);
    assert_eq!(s.read_prefix_cue_vjp(&q, &[0.; 3]).unwrap(), q);
    for (cue, g) in [
        (&q[..2], &dy[..]),
        (&q[..], &dy[..2]),
        (&[0., f32::INFINITY, 0.][..], &dy[..]),
        (&q[..], &[0., 0., f32::NAN][..]),
    ] {
        assert!(s.read_prefix_cue_vjp(cue, g).is_err());
    }
    assert_eq!(s.read_prefix_cue_vjp(&q, &dy).unwrap(), d);
    assert_eq!(s.steps, 2);

    let mut huge = KeyedTransportState::new(1);
    huge.scan(&[-f32::MAX, f32::MAX], turn, 0.5, |_, _, _| {}, false);
    assert!(huge.read_prefix_cue_vjp(&[0.], &[f32::MAX]).is_err());
    assert!(huge.read_prefix_cue_vjp(&[1e12], &[1.]).unwrap()[0] > 0.);
}

#[test]
fn frozen_cue_keeps_the_tiny_radial_derivative_on_a_saturated_diagonal() {
    let mut s = KeyedTransportState::new(2);
    s.scan(
        &[-1., -1., 1., 1.],
        PrefixRotation::Identity,
        0.5,
        |_, _, _| {},
        false,
    );
    let x = 1e8_f32;
    let inv = (1. + 2. * f64::from(x).powi(2)).sqrt().recip();
    // Both value axes equal the same signed bit. Scalar mean=1/3, variance=8/9;
    // after the disk chart its key coordinate is the signed bit / sqrt(3).
    let mean_key = 1. / (3. * 3f64.sqrt());
    let cov = 8. / (9. * 3f64.sqrt());
    let denominator = 1. + 0.75 * mean_key * 2. * f64::from(x) * inv;
    let expected = 2. * 0.75 * cov * inv.powi(3) / denominator.powi(2);
    for dx in s.read_prefix_cue_vjp(&[x, x], &[1., 1.]).unwrap() {
        assert!(
            (f64::from(dx) / expected - 1.).abs() < 2e-6,
            "{dx} vs {expected}"
        );
    }
}

#[test]
fn frozen_cue_saturated_oblique_ray_retains_its_radial_direction() {
    let mut s = KeyedTransportState::new(2);
    s.scan(
        &[-1., -3., 1., 3.],
        PrefixRotation::Identity,
        0.5,
        |_, _, _| {},
        false,
    );
    let t = 2f32.powi(32);
    let up = 2f32.powi(100);
    let inv = (1. + 10. * f64::from(t).powi(2)).sqrt().recip();
    let den = 1. + 0.75 * 10. * f64::from(t) * inv / (3. * 11f64.sqrt());
    let dx = 0.75 * (8. / 9.) * 3. * f64::from(up) * inv.powi(3) / (11f64.sqrt() * den * den);
    let grad = s.read_prefix_cue_vjp(&[t, 3. * t], &[0., up]).unwrap();
    for (actual, expected) in grad.into_iter().zip([dx, 3. * dx]) {
        assert!(
            (f64::from(actual) / expected - 1.).abs() < 2e-6,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn frozen_cue_exactly_orthogonal_upstream_is_zero_before_normalizing() {
    let mut s = KeyedTransportState::new(2);
    let h = 2f32.powi(60);
    s.scan(
        &[-2. * h, -5. * h, 2. * h, 5. * h],
        PrefixRotation::Identity,
        0.5,
        |_, _, _| {},
        false,
    );
    assert_eq!(
        s.read_prefix_cue_vjp(&[1., 0.], &[5., -2.]).unwrap(),
        [0.; 2]
    );
}

#[test]
fn frozen_cue_saturated_same_sign_scalar_keys_do_not_collapse() {
    for sign in [-1., 1.] {
        let mut s = KeyedTransportState::new(1);
        let a = sign * 2f32.powi(27);
        s.scan(
            &[a, 2. * a],
            PrefixRotation::Identity,
            0.5,
            |_, _, _| {},
            false,
        );
        // k(x)=sign(x)*(1-deficit); rationalize 1-|k| instead of subtracting from 1.
        let deficit = |v: f64| {
            let h = v.hypot(1.);
            1. / (h * (h + v.abs()))
        };
        let slope = 0.75
            * (2. / 9.)
            * f64::from(a.abs())
            * (deficit(f64::from(a)) - deficit(2. * f64::from(a)));
        let dx = s.read_prefix_cue_vjp(&[0.], &[2f32.powi(31)]).unwrap()[0];
        let q = 1. / 2f64.sqrt();
        let gain = 2f32.powi(31);
        assert_eq!(s.read_prefix(&[1.]).unwrap(), s.read_prefix(&[0.]).unwrap());
        let shifted = s.cued_residual(&[0.], &[1.], gain).unwrap()[0];
        let expected = f64::from(gain) * slope * q / (1. + 0.75 * f64::from(sign) * q);
        assert!(
            (f64::from(shifted) - expected).abs() < 2e-7,
            "{shifted} vs {expected}"
        );
        assert!(
            (f64::from(dx) - slope * 2f64.powi(31)).abs() < 2e-7,
            "{dx} vs {}",
            slope * 2f64.powi(31)
        );
    }
}

#[test]
fn frozen_cue_rotation_and_promotion_match_written_rows_without_extra_cache() {
    assert_eq!(std::mem::size_of::<Plane>(), 8 * std::mem::size_of::<f64>());
    let rows = [
        [0., 0.],
        [1., 3.],
        [-2., -6.],
        [3., 9.],
        [1., -2.],
        [-1., 0.5],
    ];
    let dy = [0.25, -0.75];
    for turn in [
        PrefixRotation::Identity,
        PrefixRotation::QuarterTurn,
        PrefixRotation::InverseQuarterTurn,
    ] {
        let mut f = Frame::default();
        for (t, x) in rows.iter().enumerate() {
            f.advance(&Cue::from_row(x), turn, 0.5);
            for q in [[0.125f32, -0.5], [-1.5, 0.75]] {
                let loss = |q: [f64; 2]| {
                    let mut sum = 0.;
                    let mut mass = 0.;
                    for (i, x) in rows[..=t].iter().enumerate() {
                        let key = x.map(f64::from);
                        let mut value = key;
                        for _ in i..t {
                            turn.apply(&mut value);
                        }
                        let k = plane::dot(q, key)
                            / ((1. + plane::dot(q, q)) * (1. + plane::dot(key, key))).sqrt();
                        let w = 0.5f64.powi((t - i) as i32) * (1. + 0.75 * k);
                        sum += w * plane::dot(dy, value);
                        mass += w;
                    }
                    sum / mass
                };
                let read = f.plane.read(&Cue::from_row(&q));
                assert!((plane::dot(read.value, dy) - loss(q.map(f64::from))).abs() < 2e-14);
                let dx = f.plane.frozen_cue_vjp(&Cue::from_row(&q), dy);
                for i in 0..2 {
                    let mut hi = q.map(f64::from);
                    let mut lo = hi;
                    hi[i] += 1e-5;
                    lo[i] -= 1e-5;
                    assert!(
                        (dx[i] - (loss(hi) - loss(lo)) / 2e-5).abs() < 2e-9,
                        "{turn:?}, {t}, {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn neutral_quarter_turn_is_cartesian() {
    let h = 2f32.powi(53);
    let mut f = Frame::default();
    for x in [[2. * h, 2. * h], [h, h]] {
        f.advance(&Cue::from_row(&x), PrefixRotation::QuarterTurn, 0.5);
    }
    assert_eq!(f.plane.read(&Cue::from_row(&[0., 0.])).value[0], 0.);
}
#[test]
fn off_ray_query_keeps_axis_component() {
    let t = 2f32.powi(32);
    let up = 2f64.powi(96);
    let mut f = Frame::default();
    for x in [[-1., -1.], [1., 1.]] {
        f.advance(&Cue::from_row(&x), PrefixRotation::Identity, 0.5);
    }
    let g = f.plane.frozen_cue_vjp(&Cue::from_row(&[t, 0.]), [up, 0.]);
    let inv = (1. + f64::from(t).powi(2)).sqrt().recip();
    let den = 1. + 0.75 * f64::from(t) * inv / (3. * 3f64.sqrt());
    let a = 0.75 * (8. / 9.) * up * inv.powi(3) / (3f64.sqrt() * den * den);
    assert!((g[0] / a - 1.).abs() < 2e-6, "{g:?} vs {a}");
}
#[test]
fn line_read_does_not_amplify_roundoff_from_perpendicular_cues() {
    let h = 2f32.powi(55);
    let mut f = Frame::default();
    for row in [[2. * h, 6. * h], [-h, -3. * h]] {
        f.advance(&Cue::from_row(&row), PrefixRotation::Identity, 0.5);
    }
    for q in [[3., -1.], [-3., 1.]] {
        let read = f.plane.read(&Cue::from_row(&q));
        assert_eq!(read.offset, [0.; 2]);
        assert_eq!(read.value, [0.; 2]);
    }
    assert!(f.plane.read(&Cue::from_row(&[1., 3.])).value[0] > f64::from(h) / 2.);
}

#[test]
fn forgotten_origin_cannot_choose_the_chart_forever() {
    let a = 2f32.powi(27);
    for sign in [1., -1.] {
        let mut f = Frame::default();
        for x in std::iter::once(0.5)
            .chain(std::iter::repeat_n(sign * a, 512))
            .chain([2. * sign * a])
        {
            f.advance(&Cue::from_row(&[x]), PrefixRotation::Identity, 0.5);
        }
        let dx = f
            .plane
            .frozen_cue_vjp(&Cue::from_row(&[0.]), [2f64.powi(31), 0.]);
        assert!((dx[0] - 1.125).abs() < 2e-7, "{dx:?} vs 1.125");
    }
}

#[test]
fn keyed_cache_is_exact_bounded_and_identity_strength_skips_the_branch() {
    let x: Vec<_> = (0..N * W).map(|i| (i as f32 - 5.) / 8.).collect();
    for strength in [0., 0.5] {
        for logit in [-16., 0.5, 16.] {
            let m = runtime(PrefixRotation::QuarterTurn, logit, strength, true);
            let full = m.forward_sequence("site", &x, [1, N]).unwrap();
            for cut in 1..N {
                let (first, s) = m
                    .extend_keyed_transport(
                        "site",
                        Tensor::from_vec(cut, W, x[..cut * W].to_vec()).unwrap(),
                        None,
                        cut,
                    )
                    .unwrap();
                let suffix = Tensor::from_vec(N - cut, W, x[cut * W..].to_vec()).unwrap();
                assert!(m
                    .extend_keyed_transport("site", suffix.clone(), Some(&s), N + 1)
                    .is_err());
                let (last, f) = m
                    .extend_keyed_transport("site", suffix, Some(&s), N)
                    .unwrap();
                assert_eq!([first.data(), last.data()].concat(), full.output().data());
                assert_eq!(
                    (s.steps, f.steps, s.cache_values(), f.cache_values()),
                    (cut, N, 34, 34)
                );
            }
            if strength == 0. {
                assert_eq!(full.output().data(), x);
                let g = full.vjp(&x).unwrap();
                assert_eq!(g.input.data(), x);
                assert!(g.parameters.values().flatten().all(|&v| v == 0.));
            }
        }
    }
    assert_eq!(KeyedTransportState::cache_words(usize::MAX), None);
}
