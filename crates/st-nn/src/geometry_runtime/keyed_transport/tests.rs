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
