use super::super::Tensor;
use super::*;

fn identity(c: char) -> String {
    format!("sha256:{}", c.to_string().repeat(64))
}
fn policy() -> CausalLmSpanQueryPolicy {
    CausalLmSpanQueryPolicy {
        boundary_id: 0,
        max_query_tokens: 3,
    }
}
fn stored() -> Stored {
    Stored {
        schema: SCHEMA.into(),
        base: identity('a'),
        head: identity('b'),
        gate: identity('c'),
        policy: policy(),
        width: 2,
        vocabulary: 4,
        features: DelegateFeatures::HiddenAffine,
        ticks: 2048,
        rows: vec![(1, vec![32767, -1333, 0]), (3, vec![17, 9, 5])],
    }
}
fn restored(raw: &str) -> CausalLmResult<NativeCausalLmSpanDelegateResponse> {
    NativeCausalLmSpanDelegateResponse::from_json(
        raw.as_bytes(),
        &format!("sha256:{:x}", Sha256::digest(raw.as_bytes())),
    )
}

#[test]
fn canonical_recipe_fails_closed_and_only_changes_supported_columns() {
    let s = stored();
    let r = NativeCausalLmSpanDelegateResponse::admit(s.clone()).unwrap();
    let raw = r.to_json().unwrap();
    assert_eq!(restored(&raw).unwrap().artifact_id(), r.artifact_id());
    assert!(restored(&(raw.clone() + " ")).is_err());
    assert!(NativeCausalLmSpanDelegateResponse::from_json(raw.as_bytes(), &identity('f')).is_err());
    for i in 0..6 {
        let mut bad = s.clone();
        match i {
            0 => bad.rows.reverse(),
            1 => bad.rows[1].0 = 1,
            2 => bad.rows[0].1[0] = 7,
            3 => bad.rows[1].1[0] = i16::MIN,
            4 => bad.vocabulary = usize::MAX,
            _ => bad.ticks = 0,
        }
        assert!(restored(&serde_json::to_string(&bad).unwrap()).is_err());
    }
    assert!(r.check(&s.base, &s.head, &s.gate, s.policy, 2, 4).is_ok());
    assert!(r
        .check(&s.base, &s.head, &identity('d'), s.policy, 2, 4)
        .is_err());
    let z = [-0., 0.3, -7.25, 0.];
    for hidden in [[0., 0.], [-2., 1.], [2., -1.]] {
        let mut v = z;
        r.apply(&hidden, &mut v).unwrap();
        for i in [0, 2] {
            assert_eq!(z[i].to_bits(), v[i].to_bits());
        }
        assert!(v[1] > z[1]);
        let norm = (0..4)
            .map(|i| (f64::from(v[i]) - f64::from(z[i])).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(norm <= 2.000001);
    }
}

#[test]
fn delegate_accepts_resolved_delta_below_the_parent_loss_ulp() {
    for mut logits in [[0., 2_f32.powi(60)], [10., 2_f32.powi(58)]] {
        let bank = [Case {
            prompt: [1; 32],
            decisions: vec![Decision {
                hidden: vec![0.],
                logits: Tensor::from_vec(1, 2, logits.to_vec()).unwrap().into(),
                target: 0,
            }],
        }];
        let fit = fit(
            &bank,
            &identity('a'),
            &identity('b'),
            &identity('c'),
            policy(),
            1,
            2,
            DelegateFeatures::Bias,
            16.,
        )
        .unwrap();
        assert_eq!(fit.report.gain, 16.);
        fit.response.unwrap().apply(&[0.], &mut logits).unwrap();
        let deployed = f64::from(logits[1]) - f64::from(logits[0]);
        assert_eq!(fit.report.deployed_mean_nll, deployed);
        assert_eq!(
            fit.report.regularized_loss,
            (f64::from(logits[1]) - (f64::from(logits[0]) - 4.))
        );
        assert_eq!(fit.report.mean_nll_change, -16.);
        assert_eq!(fit.report.regularized_loss_change, -12.);
    }
}

#[test]
fn delegate_never_reports_a_rounded_regression_for_a_winning_trial() {
    let bank = [Case {
        prompt: [1; 32],
        decisions: (0..4)
            .map(|i| Decision {
                hidden: vec![0.],
                logits: Tensor::from_vec(
                    1,
                    2,
                    if i < 3 {
                        vec![0., 2_f32.powi(60)]
                    } else {
                        vec![255., 0.]
                    },
                )
                .unwrap()
                .into(),
                target: usize::from(i == 3),
            })
            .collect(),
    }];
    let fit = fit(
        &bank,
        &identity('a'),
        &identity('b'),
        &identity('c'),
        policy(),
        1,
        2,
        DelegateFeatures::Bias,
        4.,
    )
    .unwrap();
    assert!(fit.response.is_some());
    let r = fit.report;
    assert!(r.mean_nll_change < r.regularized_loss_change && r.regularized_loss_change < 0.);
    assert!(r.deployed_mean_nll <= r.regularized_loss && r.regularized_loss <= r.before_mean_nll);
}

#[test]
fn delegate_budget_depends_on_the_requested_feature_width() {
    let capture = CapturePlan::Dense;
    let targets: Vec<_> = (0..16).collect();
    capture.check_collection(&[], &targets).unwrap();
    let bank = [Case {
        prompt: [1; 32],
        decisions: targets
            .into_iter()
            .map(|target| Decision {
                hidden: vec![0.; MAX_WIDTH],
                logits: capture
                    .capture(Tensor::from_vec(1, 33, vec![0.; 33]).unwrap())
                    .unwrap(),
                target,
            })
            .collect(),
    }];
    assert!(capture
        .check_collection(&bank, &(16..32).collect::<Vec<_>>())
        .is_ok());
    assert!(capture
        .check_collection(&bank, &(16..33).collect::<Vec<_>>())
        .is_err());
    let propose = |mode| {
        fit(
            &bank,
            &identity('a'),
            &identity('b'),
            &identity('c'),
            policy(),
            MAX_WIDTH,
            33,
            mode,
            1.,
        )
    };
    assert!(propose(DelegateFeatures::Bias).unwrap().response.is_some());
    assert!(propose(DelegateFeatures::HiddenAffine).is_err());
}

#[test]
fn fitted_direction_and_grid_optimum_match_independent_dense_objective() {
    let ds = [
        (vec![1., -0.5], vec![-0.3, 0.2, 0.7, 1.2], 1usize, 0.5),
        (vec![-0.8, 0.2], vec![2., -0.3, 0.4, 0.1], 2, 0.25),
        (vec![0., 0.], vec![0.5, -1., -1.2, 2.], 1, 0.25),
    ];
    let mk = |i: usize| Decision {
        hidden: ds[i].0.clone(),
        logits: Tensor::from_vec(1, 4, ds[i].1.clone()).unwrap().into(),
        target: ds[i].2,
    };
    let bank = vec![
        Case {
            prompt: [1; 32],
            decisions: vec![mk(0)],
        },
        Case {
            prompt: [2; 32],
            decisions: vec![mk(1), mk(2)],
        },
    ];
    for mode in [DelegateFeatures::Bias, DelegateFeatures::HiddenAffine] {
        let r = fit(
            &bank,
            &identity('a'),
            &identity('b'),
            &identity('c'),
            policy(),
            2,
            4,
            mode,
            4.,
        )
        .unwrap();
        let child = r.response.unwrap();
        let stored = &child.0.s;
        // An independent dense softmax, dense loss and feature construction, not the sparse trial.
        let inputs: Vec<Vec<f64>> = ds
            .iter()
            .map(|(h, _, _, _)| {
                let a = f64::from(h[0]).hypot(f64::from(h[1]));
                let scale = 0.5f64.sqrt();
                if mode == DelegateFeatures::Bias {
                    vec![1.]
                } else if a == 0. {
                    vec![1., 0., 0.]
                } else {
                    vec![
                        scale,
                        scale * f64::from(h[0]) / a,
                        scale * f64::from(h[1]) / a,
                    ]
                }
            })
            .collect();
        let mut grads = vec![vec![0f64; inputs[0].len()]; 2];
        for ((_, z, y, w), x) in ds.iter().zip(&inputs) {
            let den = z.iter().map(|&v| f64::from(v).exp()).sum::<f64>();
            for (i, g) in grads.iter_mut().enumerate() {
                for (a, &v) in g.iter_mut().zip(x) {
                    *a +=
                        w * (f64::from((*y == i + 1) as u8) - f64::from(z[i + 1]).exp() / den) * v;
                }
            }
        }
        let peak = grads.iter().flatten().map(|v| v.abs()).fold(0., f64::max);
        let q: Vec<Vec<i16>> = grads
            .iter()
            .map(|g| {
                g.iter()
                    .map(|v| (v / peak * 32767.).round() as i16)
                    .collect()
            })
            .collect();
        assert_eq!(stored.rows, vec![(1, q[0].clone()), (2, q[1].clone())]);
        let norm = q
            .iter()
            .flatten()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        let dense = |gain: f64| {
            ds.iter()
                .zip(&inputs)
                .map(|((_, z, y, w), x)| {
                    let mut row = z.clone();
                    for (i, r) in q.iter().enumerate() {
                        let dp = r
                            .iter()
                            .zip(x)
                            .map(|(&a, &b)| f64::from(a) * b)
                            .sum::<f64>();
                        row[i + 1] = (f64::from(z[i + 1]) + gain * dp / norm) as f32;
                    }
                    w * (row.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln()
                        - f64::from(row[*y]))
                })
                .sum::<f64>()
        };
        let best = (0..=64)
            .map(|i| {
                let g = f64::from(i) / 16.;
                (i, dense(g) + g * g / 64.)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(i32::from(stored.ticks), best.0 * 64);
        assert!((best.1 - r.report.regularized_loss).abs() < 1e-11);
        assert!((dense(0.) - r.report.before_mean_nll).abs() < 1e-11);
    }
}
