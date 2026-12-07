use super::*;

const SITE: &str = "transformer.h.1.mlp";
const IDS: [usize; 6] = [2, 4, 6, 7, 3, 1];
const CAP: usize = 1024;

#[test]
fn role_sites_differentiate_both_vectors_on_their_actual_forward_paths() {
    use CausalLmRoleSite::*;
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 5,
        negative_id: 2,
    };
    let p = model
        .prepare_token_routed_readout(SITE, &IDS, CAP, selector)
        .unwrap();
    assert_eq!(p.cue_route().unwrap().scale, -1.);
    let b = [0.25, -0.375, 0.125, 0.5];
    let d = [-0.125, 0.0625, 0.375, 0.25];
    let zero = [0.; 4];
    let ids = [7, 3];
    let origin = p.role_cue_logits(&b, &zero, 16.).unwrap();
    let old = p.propose_role_cue_margin(&b, &d, ids, 16., 0., 0.).unwrap();
    for site in [History, Residual, Normalized] {
        assert_eq!(p.role_cue_logits_at(&b, &zero, 16., site).unwrap(), origin);
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let g = p
            .role_cue_margin_gradient_at(&b, &d, ids, 16., site)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take(), [0, 0, 1]);
        let forward = |b: &[f32], d: &[f32]| {
            let z = p.role_cue_logits_at(b, d, 16., site).unwrap();
            ids.map(|i| f64::from(z[i]))
        };
        assert_eq!(forward(&b, &d), g.logits);
        assert_eq!(g.margin, g.logits[0] - g.logits[1]);
        if site == History {
            assert_eq!(g.logits, old.before_logits.map(f64::from));
            assert_eq!(g.role_gradient, old.role_gradient);
        }
        for (shared, grad) in [(true, &g.shared_gradient), (false, &g.role_gradient)] {
            for (j, actual) in grad.iter().enumerate() {
                let gap = |step: f32| {
                    let (mut x, mut y) = (b, d);
                    if shared {
                        x[j] += step;
                    } else {
                        y[j] += step;
                    }
                    let [a, c] = forward(&x, &y);
                    a - c
                };
                let h = 1. / 512.;
                let numerical = (gap(h) - gap(-h)) / f64::from(2. * h);
                assert!(
                    (actual - numerical).abs() < 3e-5 + 0.004 * numerical.abs(),
                    "{site:?} shared={shared} {j}: {actual} vs {numerical}"
                );
            }
        }
        let inactive = p
            .role_cue_margin_gradient_at(&b, &d, ids, 0., site)
            .unwrap();
        assert_eq!(inactive.shared_gradient, [0.; 4]);
        assert_eq!(
            inactive.role_gradient.iter().all(|&v| v == 0.),
            site == History
        );
        assert!(p.role_cue_logits_at(&b, &d[..3], 1., site).is_err());
        assert!(p.role_cue_logits_at(&b, &[f32::NAN; 4], 0., site).is_err());
        assert!(p
            .role_cue_margin_gradient_at(&b, &d, [7, 7], 0., site)
            .is_err());
        assert!(p
            .role_cue_margin_gradient_at(&b, &d, [7, 999], 1., site)
            .is_err());
    }
    assert!(CausalLmRoleSite::from_name("logits").is_err());
    let raw = model.prepare_keyed_readout(SITE, &IDS, CAP).unwrap();
    assert!(raw.role_cue_logits_at(&b, &d, 1., Residual).is_err());
    assert_eq!(p.role_cue_logits(&b, &zero, 16.).unwrap(), origin);
}

#[test]
fn role_sites_respect_the_bisector_and_the_actual_untied_head() {
    use CausalLmRoleSite::*;
    let mut cfg = config();
    cfg["tie_word_embeddings"] = serde_json::json!(false);
    let mut weights = parameters();
    let token = &mut weights.get_mut("wte.weight").unwrap().1;
    for (id, x) in [(0, 0.), (1, 0.25), (2, 1.), (5, -1.)] {
        token[4 * id..4 * id + 4].copy_from_slice(&[x, 0., 0., 0.]);
    }
    let mut head = vec![0.; 44];
    head[28..32].copy_from_slice(&[0.125, 0.25, -0.375, 0.5]);
    head[12..16].copy_from_slice(&[0., 0.125, -0.125, 0.25]);
    weights.insert("lm_head.weight".into(), (vec![11, 4], head));
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let b = [0.25; 4];
    let d = [0.125, -0.125, 0., 0.25];
    let p = m
        .prepare_token_routed_readout(SITE, &[0, 9, 4], CAP, route)
        .unwrap();
    assert_eq!(p.cue_route().unwrap().scale, 0.);
    let contrast = p.normalized_role_contrast(&d, [7, 3]).unwrap();
    assert_eq!(contrast.axis, [0.; 4]);
    assert_eq!(contrast.predicted_margin_change, 0.);
    assert_eq!(contrast.max_gain_at_same_l2, 0.);
    assert!(p.normalized_role_contrast(&d[..3], [7, 3]).is_err());
    assert!(p.normalized_role_contrast(&[f32::NAN; 4], [7, 3]).is_err());
    assert!(p.normalized_role_contrast(&d, [7, 7]).is_err());
    assert!(p.normalized_role_contrast(&d, [11, 3]).is_err());
    let plain = m.prepare_keyed_readout(SITE, &[0, 9, 4], CAP).unwrap();
    assert!(plain.normalized_role_contrast(&d, [7, 3]).is_err());
    let quarter = m
        .prepare_token_routed_readout(SITE, &[1, 9, 4], CAP, route)
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let c = quarter.normalized_role_contrast(&d, [7, 3]).unwrap();
    assert_eq!(c.route_scale, 0.25);
    assert_eq!(c.axis, [0.03125, 0.03125, -0.0625, 0.0625]);
    assert_eq!(c.predicted_margin_change, 0.015625);
    let reverse = quarter.normalized_role_contrast(&d, [3, 7]).unwrap();
    assert_eq!(reverse.predicted_margin_change, -c.predicted_margin_change);
    assert_eq!(reverse.max_gain_at_same_l2, c.max_gain_at_same_l2);
    assert!(m.backward_head.get().is_none());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
    let neutral = p.role_cue_logits(&b, &[0.; 4], 8.).unwrap();
    for site in [History, Residual, Normalized] {
        assert_eq!(p.role_cue_logits_at(&b, &d, 8., site).unwrap(), neutral);
        let g = p
            .role_cue_margin_gradient_at(&b, &d, [7, 3], 8., site)
            .unwrap();
        assert_eq!(g.role_gradient, [0.; 4]);
    }
    let neg = m
        .prepare_token_routed_readout(SITE, &[5, 9, 4], CAP, route)
        .unwrap();
    let g = neg
        .role_cue_margin_gradient_at(&b, &d, [7, 3], 0., Normalized)
        .unwrap();
    assert_eq!(g.role_gradient, [-0.125, -0.125, 0.25, -0.25]);
}

#[test]
fn bounded_role_margin_differentiates_one_raw_gap_and_rescores_without_redecoding() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let p = m
        .prepare_token_routed_readout(
            SITE,
            &IDS,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
        )
        .unwrap();
    let b = [0.25, -0.375, 0.125, 0.5];
    let d = [-0.125, 0.625, 0.375, 0.25];
    let ids = [7, 3];
    let row = |d: &[f32]| {
        let z = p.role_cue_logits(&b, d, 16.).unwrap();
        ids.map(|i| z[i])
    };
    let gap = |d: &[f32]| {
        let [a, b] = row(d).map(f64::from);
        a - b
    };
    let base = gap(&d);
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
    }
    let proposal = p
        .propose_role_cue_margin(&b, &d, ids, 16., base + 1., 1. / 64.)
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(decoder::work_counts::take(), [0, 0, 2]);
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
    }
    assert_eq!(proposal.before_logits, row(&d));
    assert_eq!(proposal.after_logits, row(&proposal.candidate_role));
    assert!(proposal.distance > 0. && proposal.distance <= 1. / 64.);
    assert!(proposal.measured_gain > 0. && proposal.linear_gain > 0.);
    assert!(proposal.linear_gain <= proposal.linear_budget_gain * (1. + 1e-12));
    for (j, &g) in proposal.role_gradient.iter().enumerate() {
        let (mut a, mut c) = (d, d);
        let h = 1. / 128.;
        a[j] += h;
        c[j] -= h;
        let diff = (gap(&a) - gap(&c)) / f64::from(2. * h);
        assert!(
            (g - diff).abs() < 8e-6 + 0.004 * diff.abs(),
            "{j}: {g} vs {diff}"
        );
    }
    for (goal, radius, gain) in [(base - 1., 1., 16.), (base + 1., 0., 16.), (100., 1., 0.)] {
        let x = p
            .propose_role_cue_margin(&b, &d, ids, gain, goal, radius)
            .unwrap();
        assert_eq!(x.candidate_role, d);
        assert_eq!(x.measured_gain, 0.);
        assert_eq!(x.before_logits, x.after_logits);
    }
    for (tokens, r, goal) in [
        ([7, 7], 1., 0.),
        ([7, 999], 1., 0.),
        (ids, -1., 0.),
        (ids, f64::NAN, 0.),
        (ids, 1., f64::INFINITY),
    ] {
        assert!(p
            .propose_role_cue_margin(&b, &d, tokens, 16., goal, r)
            .is_err());
    }
    assert!(m
        .prepare_keyed_readout(SITE, &IDS, CAP)
        .unwrap()
        .propose_role_cue_margin(&b, &d, ids, 16., 0., 1.)
        .is_err());
}

#[test]
fn training_axis_matches_individually_routed_gradients_with_one_readout_per_example() {
    let model = attach(load(), SITE);
    let rows: &[&[usize]] = &[
        &[2, 1, 4, 3],
        &[5, 3, 4],
        &[3, 0, 1, 6],
        &[5, 4, 2, 2],
        &[2, 5],
    ];
    let flat: Vec<_> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let lengths: Vec<_> = rows.iter().map(|r| r.len()).collect();
    let targets = [6, 7, 2, 3, 4];
    let opt = CausalLmCueAxisOptions {
        position: 0,
        gain: 16.,
        max_cache_values: CAP,
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let fit = model
        .fit_token_cue_axis(SITE, &flat, &lengths, &targets, opt)
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take()[2], rows.len());
    assert_eq!(fit.observed_ids, [2, 3, 5]);
    assert_eq!(fit.candidates.len(), 3);
    let mut best = (0., None);
    for cand in &fit.candidates {
        let mut total = [0f64; 4];
        for (r, t) in rows.iter().zip(targets) {
            let read = model
                .prepare_token_routed_readout(SITE, r, CAP, cand.route)
                .unwrap();
            let grad = read.token_nll_gradient(&[0.; 4], t, opt.gain).unwrap();
            for (acc, g) in total.iter_mut().zip(grad.cue_gradient) {
                *acc += f64::from(g);
            }
        }
        let direct = total.iter().map(|x| x * x).sum::<f64>().sqrt() / rows.len() as f64;
        assert!((cand.mean_gradient_l2 - direct).abs() < 1e-11 + direct * 2e-6);
        if direct > best.0 {
            best = (direct, Some(cand.route));
        }
    }
    assert!(best.0 > 0.);
    assert_eq!(fit.route, best.1);
    let quiet = model
        .fit_token_cue_axis(
            SITE,
            &flat,
            &lengths,
            &targets,
            CausalLmCueAxisOptions { gain: 0., ..opt },
        )
        .unwrap();
    assert!(quiet.route.is_none());
    assert!(quiet.candidates.iter().all(|r| r.mean_gradient_l2 == 0.));
    assert_eq!(quiet.shared_mean_gradient_l2, 0.);
}

#[test]
fn cue_axis_admits_the_exact_bank_budget_across_layers_and_heads() {
    let mut cfg = config();
    cfg["n_positions"] = 33.into();
    let mut weights = parameters();
    weights.insert("wpe.weight".into(), (vec![33, 4], vec![0.; 33 * 4]));
    let model = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let opts = CausalLmCueAxisOptions {
        position: 0,
        gain: 1.,
        max_cache_values: CAP,
    };
    // 256 * 2 layers * 2 heads * 32 squared = 1,048,576 pairs.
    let mut lens = [32; 256];
    assert_eq!(model.cue_axis_input_count(SITE, &lens, opts).unwrap(), 8192);
    lens[255] += 1;
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let err = model
        .fit_token_cue_axis(SITE, &[], &lens, &[], opts)
        .unwrap_err();
    assert!(err.to_string().contains("cue axis attention"));
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
}

#[test]
fn invalid_axis_banks_fail_before_a_decoder_call_and_duplicate_embeddings_tie_by_id() {
    let mut weights = parameters();
    let table = &mut weights.get_mut("wte.weight").unwrap().1;
    table.copy_within(4..8, 8);
    let model = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&config()).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let opts = CausalLmCueAxisOptions {
        position: 0,
        gain: 16.,
        max_cache_values: CAP,
    };
    let targets = [7, 6];
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for (ids, lens, ys, op) in [
        (&[1, 0, 2, 0][..], &[2, 2][..], &targets[..], opts),
        (&[1, 0, 3, 16], &[2, 2], &targets, opts),
        (&[1, 0, 3, 0], &[2, 2], &[7, 23], opts),
        (&[1, 0, 3, 0], &[2, 2], &[7], opts),
        (&[1, 0, 3, 0], &[2, 1], &targets, opts),
        (
            &[1, 0, 3, 0],
            &[2, 2],
            &targets,
            CausalLmCueAxisOptions {
                position: 2,
                ..opts
            },
        ),
        (
            &[1, 0, 3, 0],
            &[2, 2],
            &targets,
            CausalLmCueAxisOptions {
                max_cache_values: 1,
                ..opts
            },
        ),
    ] {
        assert!(model.fit_token_cue_axis(SITE, ids, lens, ys, op).is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
    let fit = model
        .fit_token_cue_axis(SITE, &[1, 0, 3, 0, 2, 0], &[2; 3], &[7, 6, 7], opts)
        .unwrap();
    assert_eq!(fit.skipped_coincident_pairs, 1);
    assert_eq!(fit.candidates.len(), 2);
    assert_eq!(
        fit.candidates[0].mean_gradient_l2,
        fit.candidates[1].mean_gradient_l2
    );
    assert_eq!(fit.route.unwrap().positive_id, 1);
}

#[test]
fn input_embedding_route_uses_only_the_named_prefix_position_and_pulls_back_to_the_shared_vector() {
    let mut weights = parameters();
    let table = &mut weights.get_mut("wte.weight").unwrap().1;
    for (id, x) in [(3, 0.125), (5, -0.125), (9, 0.0625), (2, 0.), (1, -0.125)] {
        table[id * 4..id * 4 + 4].copy_from_slice(&[x, 0.03125, 0., 0.]);
    }
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&config()).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let selector = |position| CausalLmTokenCueRoute {
        position,
        positive_id: 3,
        negative_id: 5,
    };
    let q = [0.5, -0.75, 0.25, 0.375];
    let ids = [3, 5, 9, 2, 4];
    let plain = m.prepare_keyed_readout(SITE, &ids, CAP).unwrap();
    assert!(plain.cue_route().is_none());
    let polarity = |radius| CausalLmCueResponse::Polarity { radius };
    assert!(plain.logits_with_response(&q, 16., polarity(0.)).is_err());
    let cap = plain.cache_values() + 1;
    for (i, s) in [(0, 1.), (1, -1.), (2, 0.5), (3, 0.)] {
        let p = m
            .prepare_token_routed_readout(SITE, &ids, cap, selector(i))
            .unwrap();
        assert_eq!(p.cache_values(), cap);
        let route = p.cue_route().unwrap();
        assert_eq!(
            (route.selector, route.observed_id, route.scale),
            (selector(i), ids[i], s)
        );
        let effective = q.map(|x| x * s);
        let raw = plain.token_nll_gradient(&effective, 7, 16.).unwrap();
        let actual = p.token_nll_gradient(&q, 7, 16.).unwrap();
        for radius in [0., 0.25, 1.] {
            let mode = polarity(radius);
            let k = if s == 0. || radius == 0. {
                0f32
            } else if s > 0. {
                radius as f32
            } else {
                -radius as f32
            };
            assert_eq!(p.cue_multiplier(mode).unwrap().to_bits(), k.to_bits());
            let v = q.map(|x| x * k);
            let expected = plain.token_nll_gradient(&v, 7, 16.).unwrap();
            let g = p
                .token_nll_gradient_with_response(&q, 7, 16., mode)
                .unwrap();
            assert_eq!(
                p.logits_with_response(&q, 16., mode).unwrap(),
                plain.logits(&v, 16.).unwrap()
            );
            assert_eq!(g.score.nll, expected.score.nll);
            for (&grad, direct) in g.cue_gradient.iter().zip(expected.cue_gradient) {
                assert!((grad - k * direct).abs() < 1e-8);
            }
        }
        for bad in [
            f64::NAN,
            f64::INFINITY,
            -f64::MIN_POSITIVE,
            1. + f64::EPSILON,
        ] {
            assert!(p.cue_multiplier(polarity(bad)).is_err());
        }
        assert_eq!(
            p.logits(&q, 16.).unwrap(),
            plain.logits(&effective, 16.).unwrap()
        );
        assert_eq!(raw.score.nll, actual.score.nll);
        for (j, (&gradient, &unrouted)) in actual
            .cue_gradient
            .iter()
            .zip(&raw.cue_gradient)
            .enumerate()
        {
            assert!((gradient - s * unrouted).abs() < 1e-8);
            let (mut a, mut b) = (q, q);
            a[j] += 1. / 64.;
            b[j] -= 1. / 64.;
            let numeric =
                (nll(&p.logits(&a, 16.).unwrap(), 7) - nll(&p.logits(&b, 16.).unwrap(), 7)) * 32.;
            assert!((f64::from(gradient) - numeric).abs() < 3e-6 + 0.005 * numeric.abs());
        }
        assert!(p.logits(&[f32::NAN; 4], 0.).is_err());
        if s == 0. {
            assert_eq!(actual.cue_gradient, [0.; 4]);
        }
        assert!(p.with_suffix(&[1]).is_err());
        let root = m
            .prepare_token_routed_readout(SITE, &ids[..4], cap, selector(i))
            .unwrap();
        let child = root.with_suffix(&ids[4..]).unwrap();
        assert_eq!(root.cue_route(), child.cue_route());
        close(
            &child.logits_with_response(&q, 16., polarity(0.25)).unwrap(),
            &p.logits_with_response(&q, 16., polarity(0.25)).unwrap(),
        );
        close(&child.logits(&q, 16.).unwrap(), &p.logits(&q, 16.).unwrap());
    }
    assert!(m
        .prepare_token_routed_readout(SITE, &ids, cap - 1, selector(0))
        .is_err());
    for r in [
        selector(5),
        CausalLmTokenCueRoute {
            positive_id: 12,
            ..selector(0)
        },
        CausalLmTokenCueRoute {
            negative_id: 3,
            ..selector(0)
        },
        CausalLmTokenCueRoute {
            positive_id: 1,
            ..selector(0)
        },
    ] {
        assert!(m.prepare_token_routed_readout(SITE, &ids, cap, r).is_err());
    }
}

fn attach(model: NativeCausalLm, path: &str) -> NativeCausalLm {
    model
        .with_keyed_damped_prefix_transport_json(
            path,
            br#"{"rotation":"quarter_turn","retention":0.75}"#,
        )
        .unwrap()
}

fn nll(row: &[f32], target: usize) -> f64 {
    let top = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    top - f64::from(row[target])
        + row
            .iter()
            .map(|&v| (f64::from(v) - top).exp())
            .sum::<f64>()
            .ln()
}

#[test]
fn shared_and_role_cues_differentiate_the_actual_two_prefix_objectives() {
    use CausalLmPairedGapObjective::*;
    use CausalLmRoleSite::*;
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let ids = [5, 4, 6, 7, 3, 1];
    let r = m
        .prepare_token_routed_readout(SITE, &IDS, CAP, selector)
        .unwrap();
    let t = m
        .prepare_token_routed_readout(SITE, &ids, CAP, selector)
        .unwrap();
    let raw = m.prepare_keyed_readout(SITE, &ids, CAP).unwrap();
    let b = [0.25, -0.375, 0.125, 0.5];
    let d = [-0.125, 0.625, 0.375, 0.25];
    let zero = [0.; 4];
    assert_eq!(
        t.role_cue_logits(&zero, &d, 16.).unwrap(),
        t.logits(&d, 16.).unwrap()
    );
    assert_eq!(
        t.role_cue_logits(&b, &zero, 16.).unwrap(),
        raw.logits(&b, 16.).unwrap()
    );
    assert!(raw.role_cue_logits(&b, &d, 16.).is_err());
    assert!(r.role_cue_logits(&b, &d[..3], 16.).is_err());
    assert!(r
        .role_cue_logits(&[f32::MAX; 4], &[f32::MAX; 4], 0.)
        .is_err());
    let other = m
        .prepare_token_routed_readout(
            SITE,
            &ids,
            CAP,
            CausalLmTokenCueRoute {
                position: 1,
                ..selector
            },
        )
        .unwrap();
    assert!(r
        .paired_role_cue_gradient(&other, &b, &d, [7, 3], 16., Rank)
        .is_err());
    assert!(r
        .paired_role_cue_gradient(&t, &b, &d, [7, 7], 16., Rank)
        .is_err());
    let quiet = r
        .paired_role_cue_gradient(&t, &b, &d, [7, 3], 0., WeakestLane)
        .unwrap();
    assert_eq!(
        (
            quiet.shared_gradient.as_slice(),
            quiet.role_gradient.as_slice()
        ),
        (&zero[..], &zero[..])
    );
    let common = r.role_cue_nll_gradient(&b, &d, 7, 16.).unwrap();
    assert_eq!(common.shared_gradient, common.role_gradient); // anchor s=1
    let previous = r
        .paired_role_cue_gradient(&t, &b, &d, [7, 3], 16., Rank)
        .unwrap();
    let explicit = r
        .paired_role_cue_gradient_at(&t, &b, &d, [7, 3], 16., Rank, History)
        .unwrap();
    assert_eq!(
        serde_json::to_vec(&previous).unwrap(),
        serde_json::to_vec(&explicit).unwrap()
    );
    for site in [Residual, Normalized] {
        let quiet_shared = r
            .paired_role_cue_gradient_at(&t, &b, &d, [7, 3], 0., Rank, site)
            .unwrap();
        assert_eq!(quiet_shared.shared_gradient, zero);
        assert!(quiet_shared.role_gradient.iter().any(|g| *g != 0.));
        assert!(r
            .paired_role_cue_gradient_at(&other, &b, &d, [7, 3], 16., Rank, site)
            .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
    }
    for (site, obj) in [History, Residual, Normalized]
        .into_iter()
        .flat_map(|site| {
            [
                Binary,
                Rank,
                WeakestLane,
                AnchoredRank {
                    reference_center: -0.375,
                    stiffness: 0.5,
                },
            ]
            .map(|obj| (site, obj))
        })
    {
        let logits = |b: &[f32], d: &[f32]| {
            [&r, &t].map(|r| {
                let z = r.role_cue_logits_at(b, d, 16., site).unwrap();
                [z[7], z[3]]
            })
        };
        let pred = |b: &[f32], d: &[f32]| {
            let gaps = logits(b, d)
                .map(|[preferred, alternative]| f64::from(preferred) - f64::from(alternative));
            let [x, y] = gaps;
            let sp = |x: f64| x.exp().ln_1p();
            match obj {
                Binary => (sp(-x) + sp(y)) * 0.5,
                Rank => sp((y - x) * 0.5),
                WeakestLane => sp((-x).max(y)),
                AnchoredRank {
                    reference_center,
                    stiffness,
                } => {
                    sp((y - x) * 0.5) + 0.5 * stiffness * ((x + y) * 0.5 - reference_center).powi(2)
                }
            }
        };
        let g = r
            .paired_role_cue_gradient_at(&t, &b, &d, [7, 3], 16., obj, site)
            .unwrap();
        assert_eq!(g.score.logits, logits(&b, &d));
        assert!((pred(&b, &d) - g.score.loss).abs() < 1e-12);
        for (role, grad) in [(false, g.shared_gradient), (true, g.role_gradient)] {
            assert!(grad.iter().any(|x| x.abs() > 1e-6));
            for j in 0..4 {
                let loss = |dh| {
                    let (mut b, mut d) = (b, d);
                    (if role { &mut d } else { &mut b })[j] += dh;
                    pred(&b, &d)
                };
                let h = 1. / 128.;
                let observed = (loss(h) - loss(-h)) / f64::from(2. * h);
                assert!(
                    (f64::from(grad[j]) - observed).abs() < 8e-6 + 0.008 * observed.abs(),
                    "{site:?} {obj:?} role={role} [{j}] {} vs {observed}",
                    grad[j]
                );
            }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Three sites and four objectives, each projecting two lanes for one
        // gradient, two baselines and eight finite differences. No prefix replay.
        assert_eq!(
            decoder::work_counts::take(),
            [0, 0, 3 * 4 * 2 * (1 + 2 + 2 * 8)]
        );
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
    }
}

#[test]
fn normalized_role_step_never_differentiates_the_frozen_shared_path() {
    let mut cfg = config();
    cfg["layer_norm_epsilon"] = json!(0.0625);
    let mut weights = parameters();
    for (_, row) in weights.values_mut() {
        row.fill(0.);
    }
    let token = &mut weights.get_mut("wte.weight").unwrap().1;
    token[2 * 4] = 1.;
    token[5 * 4] = -1.;
    token[7 * 4..8 * 4].copy_from_slice(&[1., -1., 0., 0.]);
    weights
        .get_mut("ln_f.weight")
        .unwrap()
        .1
        .fill(2f32.powi(127));
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let [a, b] = [2, 5].map(|id| {
        m.prepare_token_routed_readout(SITE, &[id, 9], CAP, selector)
            .unwrap()
    });
    let site = CausalLmRoleSite::Normalized;
    let zero = [0.; 4];
    let ids = [7, 3];
    // The requested shared VJP overflows, but neither the forward row nor the role VJP does.
    assert!(a
        .role_cue_margin_gradient_at(&zero, &zero, ids, 1., site)
        .is_err());
    let trial = a
        .propose_paired_role_step(
            &b,
            &zero,
            &zero,
            ids,
            CausalLmPairedRoleStepOptions {
                site,
                gain: 1.,
                max_distance: 0.125,
                direction: CausalLmPairedRoleDirection::Common,
            },
        )
        .unwrap();
    assert_eq!(trial.status, CausalLmPairedRoleStepStatus::Accepted);
    assert!(trial.margin_gains.unwrap().iter().all(|g| *g > 0.));
}

#[test]
fn paired_role_step_keeps_origin_on_conflict_and_rescores_on_acceptance() {
    use CausalLmPairedRoleDirection::{Common, Weakest};
    use CausalLmPairedRoleStepStatus::*;
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let a = model
        .prepare_token_routed_readout(SITE, &IDS, CAP, selector)
        .unwrap();
    let mut opposite = IDS;
    opposite[0] = 5;
    let b = model
        .prepare_token_routed_readout(SITE, &opposite, CAP, selector)
        .unwrap();
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [-0.125, 0.0625, 0.375, 0.25];
    let ids = [7, 3];
    let opts = CausalLmPairedRoleStepOptions {
        gain: 16.,
        site: CausalLmRoleSite::Normalized,
        max_distance: 1. / 1024.,
        direction: Common,
    };
    let propose = |other, options| {
        a.propose_paired_role_step(other, &shared, &role, ids, options)
            .unwrap()
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
    }
    let yes = propose(&b, opts);
    assert_eq!(yes.status, Accepted);
    assert!(yes.margin_gains.unwrap().iter().all(|g| *g > 0.));
    assert!(yes.trial_distance > 0. && yes.trial_distance <= opts.max_distance);
    assert_ne!(yes.next_role, role);

    let no = propose(
        &a,
        CausalLmPairedRoleStepOptions {
            direction: Weakest,
            ..opts
        },
    );
    assert_eq!(no.status, WouldRegress);
    assert_eq!(no.next_role, role);
    let [g0, g1] = no.margin_gains.unwrap();
    assert!(g0 * g1 < 0.);
    assert_eq!(g0, -g1);
    let opposing = propose(&a, opts);
    assert_eq!(opposing.status, NoDirection);
    assert_eq!(opposing.trial_logits, None);
    assert_eq!(opposing.next_role, role);
    let tiny = propose(
        &b,
        CausalLmPairedRoleStepOptions {
            max_distance: f64::from(f32::from_bits(1)) * 0.5,
            ..opts
        },
    );
    assert_eq!(tiny.status, RoundedToOrigin);
    assert_eq!(tiny.next_role, role);
    assert_eq!(tiny.trial_logits, None);
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(decoder::work_counts::take(), [0, 0, 12]);
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
    }
    let fresh = [&a, &b].map(|r| {
        r.role_cue_logits_at(&shared, &yes.next_role, opts.gain, opts.site)
            .unwrap()
    });
    assert_eq!(
        yes.trial_logits,
        Some([
            ids.map(|i| f64::from(fresh[0][i])),
            [ids[1], ids[0]].map(|i| f64::from(fresh[1][i])),
        ])
    );
    let other = model
        .prepare_token_routed_readout(
            SITE,
            &opposite,
            CAP,
            CausalLmTokenCueRoute {
                position: 1,
                ..selector
            },
        )
        .unwrap();
    assert!(a
        .propose_paired_role_step(&other, &shared, &role, ids, opts)
        .is_err());
    for max_distance in [-1., f64::NAN, f64::INFINITY] {
        assert!(a
            .propose_paired_role_step(
                &b,
                &shared,
                &role,
                ids,
                CausalLmPairedRoleStepOptions {
                    max_distance,
                    ..opts
                }
            )
            .is_err());
    }
}

#[test]
fn external_cue_reaches_the_actual_tied_and_untied_heads() {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(false);
    let mut weights = parameters();
    let (shape, mut head) = weights["wte.weight"].clone();
    head.reverse();
    weights.insert("lm_head.weight".into(), (shape, head));
    let untied = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&cfg).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    for (base, path) in [(load(), SITE), (untied, "transformer.h.0.attn")] {
        let m = attach(base, path);
        let ctx = NativeCausalLmContext::new(m.clone(), IDS.to_vec(), CAP).unwrap();
        let p = m.prepare_keyed_readout(path, &IDS, CAP).unwrap();
        let zero = [0.; 4];
        let neutral = ctx.read_keyed_prefix(path, &zero).unwrap();
        let terminal = m
            .decode_hidden(&IDS, [1, IDS.len()])
            .unwrap()
            .gather_rows(&[IDS.len() - 1])
            .unwrap();
        let ordinary = ctx.logit_values().to_vec();
        assert_eq!(p.logits(&zero, 16.).unwrap(), ordinary);
        let cue = [0.5, -0.75, 0.25, 0.375];
        assert_eq!(p.logits(&cue, 0.).unwrap(), ordinary);
        assert_eq!(
            p.token_nll_gradient(&cue, 7, 0.).unwrap().cue_gradient,
            zero
        );
        for q in [zero, cue] {
            let read = ctx.read_keyed_prefix(path, &q).unwrap();
            let h: Vec<_> = terminal
                .data()
                .iter()
                .zip(read)
                .zip(&neutral)
                .map(|((&x, a), &b)| x + 16. * (a - b))
                .collect();
            let h = Tensor::from_vec(1, 4, h).unwrap();
            let reference = m.final_norm.forward(&h, m.config.norm_epsilon).unwrap();
            let reference = m.project_readout(&reference).unwrap();
            let logits = p.logits(&q, 16.).unwrap();
            close(&logits, reference.data());
            let g = p.token_nll_gradient(&q, 7, 16.).unwrap();
            assert!((g.score.nll - nll(&logits, 7)).abs() < 1e-12);
            assert_eq!(logits, p.logits(&q, 16.).unwrap());
            assert!(g.cue_gradient.iter().any(|x| x.abs() > 1e-5));
            for (j, &analytical) in g.cue_gradient.iter().enumerate() {
                let (mut a, mut b) = (q, q);
                let h = 1. / 64.;
                a[j] += h;
                b[j] -= h;
                let numerical = (nll(&p.logits(&a, 16.).unwrap(), 7)
                    - nll(&p.logits(&b, 16.).unwrap(), 7))
                    / f64::from(2. * h);
                assert!(
                    (f64::from(analytical) - numerical).abs() < 2e-6 + 0.004 * numerical.abs(),
                    "{path} [{j}]: {analytical} vs {numerical}"
                );
            }
        }
        assert_ne!(p.logits(&cue, 16.).unwrap(), ordinary);
        assert_eq!(ctx.logit_values(), ordinary);
    }
}

#[test]
fn prepared_readout_admits_persistent_state_and_forks_only_selected_tokens() {
    let base = load();
    assert!(base.prepare_keyed_readout(SITE, &IDS, CAP).is_err());
    let uniform = base.with_damped_prefix_transport_json(SITE, b"{}").unwrap();
    assert!(uniform.prepare_keyed_readout(SITE, &IDS, CAP).is_err());
    let model = attach(base, SITE);
    let cap = model.context_cache_values(IDS.len(), CAP).unwrap() + model.config.width;
    assert!(model.prepare_keyed_readout(SITE, &IDS, cap - 1).is_err());
    assert!(model.prepare_keyed_readout(SITE, &[], cap).is_err());
    assert!(model.prepare_keyed_readout(SITE, &IDS, usize::MAX).is_err());
    assert!(model
        .prepare_keyed_readout("transformer.h.0", &IDS, cap)
        .is_err());
    let root = model.prepare_keyed_readout(SITE, &IDS[..4], cap).unwrap();
    let q = [0.5, -0.125, 0.75, -0.25];
    let single = model.prepare_keyed_readout(SITE, &IDS[..1], cap).unwrap();
    assert_eq!(
        single.logits(&q, -8.).unwrap(),
        single.logits(&[0.; 4], -8.).unwrap()
    );
    assert_eq!(
        single.token_nll_gradient(&q, 7, -8.).unwrap().cue_gradient,
        [0.; 4]
    );
    let origin = root.logits(&q, -8.).unwrap();
    assert!(root.logits(&[0.; 3], 1.).is_err());
    assert!(root.logits(&[f32::NAN; 4], 0.).is_err());
    assert!(root.logits(&q, f32::INFINITY).is_err());
    assert!(root
        .token_nll_gradient(&q, model.config.vocabulary, 0.)
        .is_err());
    assert!(root.with_suffix(&[]).is_err());
    assert!(root.with_suffix(&[model.config.vocabulary]).is_err());
    let branch = root.with_suffix(&IDS[4..]).unwrap();
    assert_eq!(
        (
            root.token_count(),
            branch.token_count(),
            branch.cache_values()
        ),
        (4, 6, cap)
    );
    assert!(branch.with_suffix(&[0]).is_err());
    let fresh = model.prepare_keyed_readout(SITE, &IDS, cap).unwrap();
    close(
        &branch.logits(&q, -8.).unwrap(),
        &fresh.logits(&q, -8.).unwrap(),
    );
    close(
        &branch.token_nll_gradient(&q, 3, -8.).unwrap().cue_gradient,
        &fresh.token_nll_gradient(&q, 3, -8.).unwrap().cue_gradient,
    );
    assert_eq!(origin, root.logits(&q, -8.).unwrap());
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
        decoder::work_counts::take_suffixes();
        root.logits(&q, 2.).unwrap();
        root.token_nll_gradient(&q, 1, 2.).unwrap();
        assert_eq!(decoder::work_counts::take(), [0, 0, 2]);
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
        assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
    }
}
