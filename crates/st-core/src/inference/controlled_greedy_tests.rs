use super::*;

fn policy(cfg: ZSpaceGenerationControlConfig, k: Option<usize>, p: f64) -> TokenDecodingConfig {
    TokenDecodingConfig {
        top_k: k,
        top_p: p,
        distribution: TokenDistribution::ZSpace { config: cfg },
        ..Default::default()
    }
}

#[test]
fn certified_controlled_winner_matches_full_report_across_cutoffs_and_temperatures() {
    let x: Vec<f32> = (0..91)
        .map(|i| match i % 10 {
            0 => -0.,
            1 => 0.,
            2 => f32::MIN,
            3 => f32::MAX,
            _ => ((i * 37) % 13) as f32 - 5.,
        })
        .collect();
    for target in [None, Some(0.), Some(2.), Some(100.)] {
        let control = ZSpaceGenerationControlConfig {
            entropy_target: target,
            ngram_size: 3,
            ngram_window: 16,
            ngram_repression_strength: 3.,
            ngram_decay: 0.875,
            ..Default::default()
        };
        for history in [&[][..], &[3, 13, 23, 3, 13, 23, 3, 13][..], &[2, 3, 90][..]] {
            for k in [1, 2, 9, 47, x.len()] {
                let fast = controlled_greedy(&x, history, &control.resolve().unwrap(), k)
                    .expect("certified path");
                for p in [f64::from_bits(1), 0.25, 0.9, 1.] {
                    let cfg = policy(control.clone(), Some(k), p);
                    assert_eq!(
                        fast,
                        prepare_token_candidates_f32(&x, history, &cfg)
                            .unwrap()
                            .greedy()
                            .token_id
                    );
                    assert_eq!(greedy_token_id_f32(&x, history, &cfg).unwrap(), fast);
                }
            }
        }
    }
}

#[test]
fn controlled_ties_use_token_id_after_raw_shortlisting_even_at_zero_scale() {
    let cfg = ZSpaceGenerationControlConfig {
        curvature: -f64::from_bits(1),
        min_temperature: Some(f64::MAX),
        max_temperature: Some(f64::MAX),
        repression_strength: 0.5,
        last_token_repression: 0.5,
        ..Default::default()
    };
    assert_eq!(
        cfg.resolve()
            .unwrap()
            .softmax_config()
            .greedy_scale_ceiling(3),
        Some(0.)
    );
    // Raw leader 2 ties with 1 after repression. ID 0 is not a controlled leader,
    // even though all projected probabilities are now identical.
    for k in [2, 3, 4] {
        let c = policy(cfg.clone(), Some(k), 0.1);
        assert_eq!(
            controlled_greedy(&[-1., 2., 3., -0.], &[2], &cfg.resolve().unwrap(), k),
            Some(1)
        );
        assert_eq!(
            prepare_token_candidates_f32(&[-1., 2., 3., -0.], &[2], &c)
                .unwrap()
                .greedy()
                .token_id,
            1
        );
    }
}

#[test]
fn uncertified_inputs_preserve_error_fields_and_sorted_priority_or_valid_decisions() {
    let default = ZSpaceGenerationControlConfig::default();
    let huge = ZSpaceGenerationControlConfig {
        repression_strength: f64::MAX,
        last_token_repression: f64::MAX,
        ..default.clone()
    };
    let cases: Vec<(Vec<f32>, Vec<usize>, _, _, _)> = vec![
        (
            vec![2., 3., 1.],
            vec![1, 1, 0],
            huge.clone(),
            3,
            Some("token_repression_penalty"),
        ),
        (
            vec![3., 2., 1.],
            vec![1, 1, 0],
            huge.clone(),
            3,
            Some("last_token_repression_penalty"),
        ),
        (vec![2., 1., 3.], vec![1, 1, 0], huge, 1, None),
        (
            vec![1., 0.],
            vec![],
            ZSpaceGenerationControlConfig {
                temperature: f64::from_bits(1),
                min_temperature: Some(f64::from_bits(1)),
                ..default.clone()
            },
            2,
            Some("zspace_softmax_base_scale"),
        ),
        (
            vec![f32::MAX, -1.],
            vec![],
            ZSpaceGenerationControlConfig {
                temperature: 1.0e-300,
                min_temperature: Some(1.0e-300),
                ..default.clone()
            },
            2,
            Some("zspace_softmax_scaled_logit"),
        ),
        (
            vec![0.; 3],
            vec![],
            ZSpaceGenerationControlConfig {
                entropy_target: Some(0.),
                entropy_gain: f64::MAX,
                ..default.clone()
            },
            3,
            Some("zspace_softmax_temperature_adjust"),
        ),
        (
            vec![0.; 3],
            vec![],
            ZSpaceGenerationControlConfig {
                entropy_target: Some(0.),
                entropy_gain: f64::MAX,
                ..default.clone()
            },
            1,
            None,
        ),
        (
            vec![0.; 2],
            vec![],
            ZSpaceGenerationControlConfig {
                entropy_target: Some(10.),
                min_temperature: Some(f64::MAX),
                max_temperature: Some(f64::MAX),
                ..default.clone()
            },
            2,
            Some("zspace_softmax_effective_temperature"),
        ),
        // The small temperature bound is unreachable in this particular projection.
        (
            vec![1., 2.],
            vec![],
            ZSpaceGenerationControlConfig {
                entropy_target: Some(1.),
                min_temperature: Some(f64::from_bits(1)),
                ..default
            },
            2,
            None,
        ),
    ];
    for (x, h, control, k, err) in cases {
        let c = policy(control, Some(k), 0.9);
        let id = greedy_token_id_f32(&x, &h, &c).map_err(|e| e.to_string());
        let oracle = prepare_token_candidates_f32(&x, &h, &c)
            .map(|v| v.greedy().token_id)
            .map_err(|e| e.to_string());
        assert_eq!(id, oracle);
        if let Some(field) = err {
            assert!(id.unwrap_err().contains(field), "expected field {field}");
        } else {
            assert!(id.is_ok());
        }
    }
}
