use super::*;

#[path = "keyed_readout_companion_tests.rs"]
mod companions;
#[path = "keyed_readout_content_prefix_tests.rs"]
mod content_prefix;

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
    let origin = [0.1f32, -0., 0.375, 0.25];
    let exact = p
        .propose_role_cue_margin(&b, &origin, ids, 16., base + 1., 0.)
        .unwrap();
    let wire: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&exact).unwrap()).unwrap();
    for (name, values) in [
        ("candidate_role", &origin[..]),
        ("before_logits", &exact.before_logits[..]),
        ("after_logits", &exact.after_logits[..]),
    ] {
        for (i, &value) in values.iter().enumerate() {
            assert_eq!(
                wire[name][i].as_f64().unwrap().to_bits(),
                f64::from(value).to_bits()
            );
        }
    }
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
fn vector_bank_reads_the_marker_at_each_pairs_position() {
    use CausalLmBoundRoleRoutePolicy::{BankWide, PairLocal};
    let model = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F32)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let wide = model.with_readout_accumulator(CausalLmReadoutAccumulator::F64);
    let prepare = |m: &NativeCausalLm, ids: &[usize], position| {
        m.prepare_token_routed_readout(
            SITE,
            ids,
            CAP,
            CausalLmTokenCueRoute {
                position,
                positive_id: 2,
                negative_id: 5,
            },
        )
        .unwrap()
    };
    let a = prepare(&model, &IDS, 0);
    let b = prepare(&model, &[5, 4, 6, 7, 3, 1], 0);
    let primary = CausalLmRoleBankPair {
        first: &a,
        second: &b,
        tokens: [7, 3],
    };
    // The second template has an opposite marker in its first slot.
    let left = [5, 2, 6, 7, 3, 1];
    let right = [2, 5, 6, 7, 3, 1];
    let fixed = CausalLmRoleBankPair {
        first: &prepare(&model, &left, 0),
        second: &prepare(&model, &right, 0),
        ..primary
    };
    let routed = CausalLmRoleBankPair {
        first: &prepare(&model, &left, 1),
        second: &prepare(&model, &right, 1),
        ..primary
    };
    let foreign = CausalLmRoleBankPair {
        first: &prepare(&wide, &left, 1),
        second: &prepare(&wide, &right, 1),
        ..primary
    };
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [-0., 0.0625, 0.375, 0.25];
    let opts = CausalLmPairedRoleStepOptions {
        gain: 16.,
        site: CausalLmRoleSite::Normalized,
        max_distance: 1. / 1024.,
        direction: CausalLmPairedRoleDirection::Common,
    };
    let bank = [primary, routed];
    let guarded = |pairs: &[CausalLmRoleBankPair<'_>], index, policy| {
        propose_paired_role_bank_step_with_route_policy(pairs, index, &shared, &role, opts, policy)
    };
    let joint = |pairs: &[CausalLmRoleBankPair<'_>], policy| {
        propose_paired_role_common_step_with_route_policy(
            pairs,
            &shared,
            &role,
            opts.gain,
            opts.site,
            opts.max_distance,
            policy,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    assert!(propose_paired_role_bank_step(&bank, 0, &shared, &role, opts).is_err());
    assert!(propose_paired_role_common_step(
        &bank,
        &shared,
        &role,
        opts.gain,
        opts.site,
        opts.max_distance
    )
    .is_err());
    for bad in [
        foreign,
        CausalLmRoleBankPair {
            second: fixed.second,
            ..routed
        },
    ] {
        assert!(guarded(&[primary, bad], 1, PairLocal).is_err());
        assert!(joint(&[primary, bad], PairLocal).is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);

    let conflict = [primary, fixed];
    let veto = guarded(&conflict, 0, BankWide).unwrap();
    assert_eq!(veto.status, CausalLmPairedRoleBankStatus::BankWouldRegress);
    assert_eq!(
        joint(&conflict, BankWide).unwrap().status,
        CausalLmPairedRoleCommonStatus::HullNearOrigin
    );
    let accepted = guarded(&bank, 1, PairLocal).unwrap();
    assert_eq!(accepted.status, CausalLmPairedRoleBankStatus::Accepted);
    let common = joint(&bank, PairLocal).unwrap();
    assert_eq!(common.status, CausalLmPairedRoleCommonStatus::Accepted);
    assert_eq!(common.active_lanes, 4);
    for (trial, checks) in [
        (&accepted.next_role, &accepted.checks),
        (&common.next_role, &common.checks),
    ] {
        for (pair, check) in bank.iter().zip(checks) {
            let [i, j] = pair.tokens;
            let [x, y] = [pair.first, pair.second].map(|r| {
                r.role_cue_logits_at(&shared, trial, opts.gain, opts.site)
                    .unwrap()
            });
            assert_eq!(
                check.trial_logits,
                Some([[x[i], x[j]], [y[j], y[i]]].map(|lane| lane.map(f64::from)))
            );
            assert!(check.margin_gains.unwrap().into_iter().all(|g| g > 0.));
        }
    }
}

#[test]
fn paired_role_bank_checks_the_actual_rounded_candidate_and_can_veto_it() {
    use CausalLmPairedRoleBankStatus::*;
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let prepare = |ids| {
        model
            .prepare_token_routed_readout(SITE, ids, CAP, selector)
            .unwrap()
    };
    let a = prepare(&IDS);
    let b = prepare(&[5, 4, 6, 7, 3, 1]);
    let c = prepare(&[2, 4, 6, 7, 1, 3]);
    let d = prepare(&[5, 4, 6, 7, 1, 3]);
    let primary = CausalLmRoleBankPair {
        first: &a,
        second: &b,
        tokens: [7, 3],
    };
    let guard = CausalLmRoleBankPair {
        first: &c,
        second: &d,
        ..primary
    };
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [-0., 0.0625, 0.375, 0.25];
    let opts = CausalLmPairedRoleStepOptions {
        gain: 16.,
        site: CausalLmRoleSite::Normalized,
        max_distance: 1. / 1024.,
        direction: CausalLmPairedRoleDirection::Common,
    };
    let local = a
        .propose_paired_role_step(&b, &shared, &role, primary.tokens, opts)
        .unwrap();
    let propose = |pairs: &[CausalLmRoleBankPair<'_>], anchor| {
        propose_paired_role_bank_step(pairs, anchor, &shared, &role, opts).unwrap()
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
    }
    let accepted = propose(&[guard, primary], 1);
    assert_eq!(accepted.status, Accepted);
    assert_eq!(accepted.primary_status, local.status);
    assert_eq!(accepted.next_role, local.next_role);
    assert_eq!(accepted.trial_distance, local.trial_distance);
    assert_eq!(accepted.checks[1].trial_logits, local.trial_logits);
    assert_eq!(accepted.checks[1].margin_gains, local.margin_gains);
    assert_eq!(accepted.checks[0].pair_index, 0);
    let conflict = CausalLmRoleBankPair {
        tokens: [3, 7],
        ..primary
    };
    let refused = propose(&[conflict, primary, guard], 1);
    assert_eq!(refused.status, BankWouldRegress);
    assert_eq!(refused.primary_status, local.status);
    assert_eq!(refused.checks.len(), 3);
    assert_eq!(refused.trial_distance, local.trial_distance);
    assert_eq!(
        refused.checks[0].margin_gains,
        local.margin_gains.map(|g| g.map(|x| -x))
    );
    assert_eq!(
        refused
            .next_role
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        role.map(f32::to_bits)
    );
    let opposed = CausalLmRoleBankPair {
        second: &a,
        ..primary
    };
    let no_direction = propose(&[guard, opposed], 1);
    assert_eq!(no_direction.status, PrimaryRefused);
    assert_eq!(
        no_direction.primary_status,
        CausalLmPairedRoleStepStatus::NoDirection
    );
    assert_eq!(no_direction.checks.len(), 1);
    assert_eq!(no_direction.checks[0].pair_index, 1);
    assert!(no_direction.checks[0].margin_gains.is_none());
    #[cfg(not(target_arch = "wasm32"))]
    {
        // One vocabulary projection per lane and state, none for untested guards.
        assert_eq!(decoder::work_counts::take(), [0, 0, 8 + 12 + 2]);
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
    }
    // The primary may be an alias of an earlier row. A reversed contrast
    // must still veto it, and the caller sees the original index on refusal.
    let repeated = propose(&[primary, conflict, primary, guard, conflict], 2);
    assert_eq!(repeated.status, BankWouldRegress);
    assert_eq!(repeated.primary_index, 2);
    assert_eq!(repeated.checks.len(), 5);
    for (i, source) in [1, 0, 1, 2, 0].into_iter().enumerate() {
        let expected = CausalLmPairedRoleBankCheck {
            pair_index: i,
            ..refused.checks[source]
        };
        assert_eq!(
            serde_json::to_vec(&repeated.checks[i]).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
    }
    let early = propose(&[opposed, primary, opposed], 2);
    assert_eq!(early.status, PrimaryRefused);
    assert_eq!(early.checks.len(), 1);
    assert_eq!(early.checks[0].pair_index, 2);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 12 + 2]);
    let [x, y] = [&c, &d].map(|prefix| {
        prefix
            .role_cue_logits_at(&shared, &accepted.next_role, opts.gain, opts.site)
            .unwrap()
    });
    assert_eq!(
        accepted.checks[0].trial_logits,
        Some([
            [f64::from(x[7]), f64::from(x[3])],
            [f64::from(y[3]), f64::from(y[7])]
        ])
    );
}

#[test]
fn paired_role_bank_rejects_unmatched_guards_even_when_primary_cannot_move() {
    let model = attach(load(), SITE);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let prepare = |m: &NativeCausalLm, route| {
        m.prepare_token_routed_readout(SITE, &IDS, CAP, route)
            .unwrap()
    };
    let a = prepare(&model, route);
    let another_route = prepare(
        &model,
        CausalLmTokenCueRoute {
            position: 1,
            ..route
        },
    );
    let wide = prepare(
        &model.with_readout_accumulator(CausalLmReadoutAccumulator::F64),
        route,
    );
    let pair = CausalLmRoleBankPair {
        first: &a,
        second: &a,
        tokens: [7, 3],
    };
    let opts = CausalLmPairedRoleStepOptions {
        gain: 16.,
        site: CausalLmRoleSite::History,
        max_distance: 0.,
        direction: CausalLmPairedRoleDirection::Common,
    };
    let propose = |bank: &[CausalLmRoleBankPair<'_>], anchor| {
        propose_paired_role_bank_step(bank, anchor, &[0.; 4], &[0.; 4], opts)
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    CausalLmRoleBankPair::validate_bank(&[pair, pair], 1).unwrap();
    assert!(CausalLmRoleBankPair::validate_bank(&[], 0).is_err());
    assert!(CausalLmRoleBankPair::validate_bank(&[pair], 1).is_err());
    for bad in [
        CausalLmRoleBankPair {
            first: &another_route,
            ..pair
        },
        CausalLmRoleBankPair {
            second: &wide,
            ..pair
        },
        CausalLmRoleBankPair {
            tokens: [7, 7],
            ..pair
        },
        CausalLmRoleBankPair {
            tokens: [7, 999],
            ..pair
        },
    ] {
        assert!(CausalLmRoleBankPair::validate_bank(&[pair, bad], 0).is_err());
        assert!(propose(&[pair, bad], 0).is_err());
    }
    assert!(propose(&[], 0).is_err());
    assert!(propose(&[pair], 1).is_err());
    assert!(propose(&[pair; MAX_PAIRED_ROLE_BANK_PAIRS + 1], 0).is_err());
    assert!(
        admit_paired_role_bank(MAX_PAIRED_ROLE_BANK_PAIRS, MAX_PAIRED_ROLE_BANK_PAIRS - 1).is_ok()
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
}

#[test]
fn paired_role_common_step_improves_the_whole_bank_when_the_primary_is_vetoed() {
    use CausalLmPairedRoleCommonStatus::*;
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(false);
    let mut weights = parameters();
    let mut head = vec![0.; 44];
    head[4 * 7] = 1.;
    head[4 * 4..4 * 5].copy_from_slice(&[-1., 2., 0., 0.]);
    weights.insert("lm_head.weight".into(), (vec![11, 4], head));
    let model = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    )
    .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let selector = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let prepare = |ids: &[usize]| {
        model
            .prepare_token_routed_readout(SITE, ids, CAP, selector)
            .unwrap()
    };
    let a = prepare(&IDS);
    let b = prepare(&[5, 4, 6, 7, 3, 1]);
    let c = prepare(&[2, 4, 6, 7, 1, 3]);
    let d = prepare(&[5, 4, 6, 7, 1, 3]);
    let primary = CausalLmRoleBankPair {
        first: &a,
        second: &b,
        tokens: [7, 3],
    };
    let guard = CausalLmRoleBankPair {
        first: &c,
        second: &d,
        tokens: [4, 6],
    };
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [-0., 0., 0., 0.];
    let cap = 1. / 1024.;
    let (site, gain) = (CausalLmRoleSite::Normalized, 16.);
    let bank = [primary, guard];
    let anchor = propose_paired_role_bank_step(
        &bank,
        0,
        &shared,
        &role,
        CausalLmPairedRoleStepOptions {
            gain,
            site,
            max_distance: cap,
            direction: CausalLmPairedRoleDirection::Common,
        },
    )
    .unwrap();
    assert_eq!(
        anchor.status,
        CausalLmPairedRoleBankStatus::BankWouldRegress
    );
    assert!(anchor.checks[1]
        .margin_gains
        .unwrap()
        .iter()
        .all(|&g| g < 0.));

    // Repeat one direction to force a negative centroid cosine without changing feasibility.
    let mut bank = [primary; MAX_PAIRED_ROLE_BANK_PAIRS];
    bank[MAX_PAIRED_ROLE_BANK_PAIRS - 1] = guard;
    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_cache_rows();
    }
    let joint = propose_paired_role_common_step(&bank, &shared, &role, gain, site, cap).unwrap();
    assert_eq!(joint.status, Accepted);
    assert_eq!(joint.active_lanes, 2 * bank.len());
    assert!(joint.search_steps > 0);
    let optimum = ((1. - 1. / 5f64.sqrt()) / 2.).sqrt();
    assert!((joint.min_direction_cosine.unwrap() - optimum).abs() < 1e-9);
    assert!(joint.trial_distance > 0. && joint.trial_distance <= cap);
    assert!(joint
        .checks
        .iter()
        .all(|p| p.margin_gains.unwrap().iter().all(|&g| g > 0.)));
    assert_eq!(
        joint.checks.last().unwrap().before_logits,
        anchor.checks[1].before_logits
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Two distinct pairs, each with two lanes and two evaluated states.
        assert_eq!(decoder::work_counts::take(), [0, 0, 8]);
        assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
    }
    assert_eq!(joint.checks.len(), bank.len());
    for (i, check) in joint.checks.iter().enumerate() {
        assert_eq!(check.pair_index, i);
        assert_eq!(check.tokens, bank[i].tokens);
    }
    // Re-preparing the same text gives different handles. This is the
    // unshared reference: compare all report fields, not just acceptance.
    let fresh_a = prepare(&IDS);
    let fresh_b = prepare(&[5, 4, 6, 7, 3, 1]);
    let fresh = CausalLmRoleBankPair {
        first: &fresh_a,
        second: &fresh_b,
        ..primary
    };
    let common = |pairs: &[CausalLmRoleBankPair<'_>]| {
        propose_paired_role_common_step(pairs, &shared, &role, gain, site, cap).unwrap()
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let shared_report = common(&[primary, guard, primary]);
    let fresh_report = common(&[primary, guard, fresh]);
    assert_eq!(shared_report.status, Accepted);
    assert_eq!(
        serde_json::to_vec(&shared_report).unwrap(),
        serde_json::to_vec(&fresh_report).unwrap()
    );
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 8 + 12]);
    let z = c
        .role_cue_logits_at(&shared, &joint.next_role, gain, site)
        .unwrap();
    assert_eq!(
        joint.checks.last().unwrap().trial_logits.unwrap()[0],
        [f64::from(z[4]), f64::from(z[6])]
    );

    let reversed = CausalLmRoleBankPair {
        tokens: [3, 7],
        ..primary
    };
    let conflict =
        propose_paired_role_common_step(&[primary, reversed], &shared, &role, gain, site, cap)
            .unwrap();
    assert_eq!(conflict.status, HullNearOrigin);
    assert!(conflict.min_direction_cosine.is_none());
    assert_eq!(
        conflict
            .next_role
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        role.map(f32::to_bits)
    );
    assert!(conflict.checks.iter().all(|p| p.trial_logits.is_none()));
    let tiny = propose_paired_role_common_step(
        &[primary],
        &shared,
        &role,
        gain,
        site,
        f64::from(f32::from_bits(1)) * 0.5,
    )
    .unwrap();
    assert_eq!(tiny.status, RoundedToOrigin);
    assert!(tiny.min_direction_cosine.unwrap() > 0.99);
    assert_eq!(tiny.trial_distance, 0.);
    assert!(tiny.checks[0].trial_logits.is_none());
    let inactive =
        propose_paired_role_common_step(&bank, &shared, &role, 0., CausalLmRoleSite::History, cap)
            .unwrap();
    assert_eq!(inactive.status, NoActiveGradient);
    assert_eq!(inactive.active_lanes, 0);
    assert_eq!(inactive.checks.len(), bank.len());
    for (i, check) in inactive.checks.iter().enumerate() {
        assert_eq!(check.pair_index, i);
        assert!(check.trial_logits.is_none());
    }
}

#[test]
fn bound_role_features_are_antisymmetric_and_admitted_with_the_cache() {
    let model = attach(load(), SITE);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let policy = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![0, 2, 3],
    };
    let read = |ids: &[usize], cap| {
        model.prepare_bound_role_readout(SITE, ids, cap, route, policy.clone())
    };
    let a = read(&IDS, CAP).unwrap();
    let mut swapped = IDS;
    swapped.swap(2, 3);
    let b = read(&swapped, CAP).unwrap();
    assert!(a.features().iter().any(|&v| v != 0.));
    assert!(a
        .features()
        .iter()
        .zip(b.features())
        .all(|(&x, &y)| x == -y));
    assert!(
        a.features()
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            <= 1.
    );
    assert_eq!(a.role_values(), a.width() * policy.axes.len());
    assert_eq!(a.with_suffix(&[0]).unwrap().features(), a.features());
    let plain = model
        .prepare_token_routed_readout(SITE, &IDS, CAP, route)
        .unwrap();
    assert_eq!(a.cache_values(), plain.cache_values() + 3);
    assert!(read(&IDS, a.cache_values()).is_ok());
    assert!(read(&IDS, a.cache_values() - 1).is_err());
    let shared = [0.25; 4];
    let flat = [
        0.125, 0.25, -0.375, 0.0, -0.25, 0.125, 0.25, 0.25, -0.125, 0.25, 0.375, 0.0,
    ];
    let displacement: Vec<f32> = (0..4)
        .map(|j| {
            a.features()
                .iter()
                .zip(flat.chunks_exact(4))
                .map(|(&f, row)| f64::from(f) * f64::from(row[j]))
                .sum::<f64>() as f32
        })
        .collect();
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        assert_eq!(
            a.role_logits(&shared, &flat, 16., site).unwrap(),
            plain
                .role_cue_logits_at(&shared, &displacement, 16., site)
                .unwrap()
        );
    }
    let mut equal = IDS;
    equal[3] = equal[2];
    let zero = read(&equal, CAP).unwrap();
    assert_eq!(zero.features(), &[0.; 3]);
    let site = CausalLmRoleSite::Normalized;
    assert_eq!(
        zero.role_logits(&shared, &flat, 16., site).unwrap(),
        zero.role_logits(&shared, &[0.; 12], 16., site).unwrap()
    );
    assert!(a.role_logits(&shared, &[f32::NAN; 12], 16., site).is_err());
    assert!(a.role_logits(&shared, &[0.; 4], 16., site).is_err());
    let duplicate = CausalLmRoleBinding {
        axes: vec![1, 1],
        ..policy
    };
    assert!(model
        .bound_role_readout_input_count(SITE, IDS.len(), CAP, route, &duplicate)
        .is_err());
}

#[test]
fn content_contrast_parses_one_radius_word_independently_of_json_features() {
    let spec = CausalLmBoundRoleContentContrast::from_json(
        br#"{"space":"full_width","radius":0.9745365320034685}"#,
    )
    .unwrap();
    assert_eq!(spec.radius.to_bits(), 0x3fef_2f67_3cb6_c9f8);
    for input in [
        r#"{"space":"full_width","radius":"0.5"}"#,
        r#"{"space":"full_width","radius":0.5,"radius":0.25}"#,
        r#"{"space":"full_width","radius":0.5,"other":1}"#,
        r#"{"space":"full_width","radius":1e800}"#,
    ] {
        assert!(CausalLmBoundRoleContentContrast::from_json(input.as_bytes()).is_err());
    }
}

#[test]
fn content_contrast_tied_margin_and_cached_generation_share_pinned_displacement() {
    use CausalLmBoundRoleContentSpace::*;
    let mut weights = parameters();
    let (_, embeddings) = weights.get_mut("wte.weight").unwrap();
    // Marker 1 lies on the bisector of marker 2 and marker 5 exactly.
    embeddings[4..8].copy_from_slice(&[0., 0.125, 0., 0.]);
    embeddings[8..12].copy_from_slice(&[0.125, 0., 0., 0.]);
    embeddings[20..24].copy_from_slice(&[-0.125, 0., 0., 0.]);
    let model = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config()).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let model =
        attach(model, SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let prefix = [1, 0, 7, 3];
    let route = CausalLmTokenCueRoute {
        position: prefix.len(),
        positive_id: 2,
        negative_id: 5,
    };
    let binding = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![0],
    };
    let view = |ids: &[usize], binding| {
        model
            .prepare_bound_role_prefix(SITE, ids, CAP, binding)
            .unwrap()
    };
    let seed = view(&prefix, binding.clone());
    let plus = seed.bind_suffix(&[2], route).unwrap();
    let minus = seed.bind_suffix(&[5], route).unwrap();
    let neutral = seed.bind_suffix(&[1], route).unwrap();
    let equal = view(&[1, 0, 7, 7], binding.clone())
        .bind_suffix(&[2], route)
        .unwrap();
    let reverse = view(
        &prefix,
        CausalLmRoleBinding {
            positions: [3, 2],
            ..binding
        },
    )
    .bind_suffix(&[2], route)
    .unwrap();
    let freeze = |row| {
        NativeCausalLmBoundRoleArtifact::from_readouts(
            &[row],
            &[0.; 4],
            &[0.; 4],
            0.,
            CausalLmRoleSite::Normalized,
        )
        .unwrap()
    };
    let add = |base: &NativeCausalLmBoundRoleArtifact, space, radius| {
        base.with_content_contrast(Some(CausalLmBoundRoleContentContrast { space, radius }))
            .unwrap()
    };
    let base = freeze(&plus);
    let full = add(&base, FullWidth, 0.5);
    let axes = add(&base, BindingAxes, 0.5);
    let swapped = add(&freeze(&reverse), FullWidth, 0.5);
    assert!(base.normalized_content_precision(&plus).is_err());
    assert!(full.normalized_content_precision(&reverse).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let precision = full.normalized_content_precision(&plus).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
    assert_eq!(precision.tokens, [7, 3]);
    assert_eq!(precision.artifact_id, full.artifact_id());
    let projected_logits = full.role_logits(&plus).unwrap();
    for (i, id) in precision.tokens.into_iter().enumerate() {
        let diff = precision.forward.reference_cast_logits[i] - f64::from(projected_logits[id]);
        assert!(diff.abs() < 2e-6);
    }
    let tied = model.token.gather_rows(&[7, 3]).unwrap();
    let (a, b) = tied.data().split_at(4);
    let delta: Vec<_> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) - f64::from(y))
        .collect();
    let predicted = 0.5 * delta.iter().map(|d| d * d).sum::<f64>().sqrt();
    let projected = 0.5 * delta[0].abs();
    assert!(predicted > projected);
    let margin = |artifact: &NativeCausalLmBoundRoleArtifact, row| {
        let scores = artifact.role_logits(row).unwrap();
        f64::from(scores[7]) - f64::from(scores[3])
    };
    let origin = margin(&base, &plus);
    let near = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() < 5e-6,
            "actual={actual}, expected={expected}"
        );
    };
    near(margin(&full, &plus) - origin, predicted);
    near(margin(&axes, &plus) - origin, projected);
    near(margin(&full, &minus) - margin(&base, &minus), -predicted);
    near(margin(&swapped, &reverse) - origin, -predicted);
    for row in [&neutral, &equal] {
        assert_eq!(
            full.role_logits(row).unwrap(),
            base.role_logits(row).unwrap()
        );
    }
    let restored = NativeCausalLmBoundRoleArtifact::from_json(
        full.to_json().unwrap().as_bytes(),
        full.artifact_id(),
    )
    .unwrap();
    assert_eq!(restored.to_json().unwrap(), full.to_json().unwrap());
    let old = restored.with_content_contrast(None).unwrap();
    assert_eq!(old.artifact_id(), base.artifact_id());
    assert_eq!(old.to_json().unwrap(), base.to_json().unwrap());
    assert_ne!(full.artifact_id(), base.artifact_id());
    assert_ne!(full.artifact_id(), axes.artifact_id());
    assert_ne!(
        full.artifact_id(),
        add(&base, FullWidth, 0.5f64.next_up()).artifact_id()
    );
    assert!(base
        .with_content_contrast(Some(CausalLmBoundRoleContentContrast {
            space: FullWidth,
            radius: f64::NAN,
        }))
        .is_err());

    let mut cursor = restored.greedy_generator(&plus, 2, &[]).unwrap();
    let mut row = plus.clone();
    for _ in 0..2 {
        let step = cursor.step().unwrap().unwrap();
        let scores = restored.role_logits(&row).unwrap();
        assert_eq!(
            step.logit.to_bits(),
            f64::from(scores[step.token_id]).to_bits()
        );
        assert!(scores.iter().all(|&x| f64::from(x) <= step.logit));
        row = row.with_suffix(&[step.token_id]).unwrap();
    }
}

#[test]
fn bound_role_lifts_opposite_token_orders_into_a_compatible_bank() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let p = |marker, left, right, bind| {
        model
            .prepare_bound_role_readout(
                SITE,
                &[marker, 1, left, 0, right, 9],
                CAP,
                route,
                CausalLmRoleBinding {
                    positions: bind,
                    axes: vec![0, 1, 2, 3],
                },
            )
            .unwrap()
    };
    let run = |positions| {
        let (a, b, c, d) = (
            p(2, 7, 3, positions),
            p(5, 7, 3, positions),
            p(2, 3, 7, positions),
            p(5, 3, 7, positions),
        );
        let pairs = [
            CausalLmBoundRolePair {
                first: &a,
                second: &b,
                tokens: [7, 3],
            },
            CausalLmBoundRolePair {
                first: &c,
                second: &d,
                tokens: [3, 7],
            },
        ];
        propose_paired_bound_role_common_step(
            &pairs,
            &[0.25; 4],
            &[0.; 16],
            16.,
            CausalLmRoleSite::Normalized,
            1. / 16.,
        )
        .unwrap()
    };
    let fixed = run([1, 3]);
    assert_eq!(fixed.status, CausalLmPairedRoleCommonStatus::HullNearOrigin);
    assert_eq!(fixed.next_role, [0.; 16]);
    let bound = run([2, 4]);
    assert_eq!(bound.status, CausalLmPairedRoleCommonStatus::Accepted);
    assert_eq!(bound.active_lanes, 4);
    assert!(bound
        .checks
        .iter()
        .all(|p| p.margin_gains.unwrap().iter().all(|&g| g > 0.)));
    assert!(bound.trial_distance > 0. && bound.trial_distance <= 1. / 16.);
    assert_eq!(fixed.checks[1].before_logits, bound.checks[1].before_logits);
    let a = p(2, 7, 3, [2, 4]);
    let b = p(5, 7, 3, [4, 2]);
    let mixed = [CausalLmBoundRolePair {
        first: &a,
        second: &b,
        tokens: [7, 3],
    }];
    assert!(propose_paired_bound_role_common_step(
        &mixed,
        &[0.; 4],
        &[0.; 16],
        16.,
        CausalLmRoleSite::Normalized,
        1. / 16.
    )
    .is_err());
}

#[test]
fn bound_role_sampler_binds_history_and_matches_core_decoding_with_seeded_draws() {
    use rand::{RngCore, SeedableRng};
    use rand_chacha::ChaCha20Rng;
    use st_core::inference::{
        generation_control::ZSpaceGenerationControlConfig,
        token_decoding::{
            prepare_token_candidates_f32, TokenDecodingConfig, TokenDistribution, TokenSelection,
        },
    };
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let binding = CausalLmRoleBinding {
        positions: [1, 2],
        axes: vec![0, 2],
    };
    let route = CausalLmTokenCueRoute {
        position: 4,
        positive_id: 2,
        negative_id: 5,
    };
    let ids = [3, 1, 9, 5, 2, 3];
    let prefix = m
        .prepare_bound_role_prefix(SITE, &ids[..4], CAP, binding.clone())
        .unwrap();
    let start = prefix
        .bind_suffix(&ids[4..5], route)
        .unwrap()
        .with_suffix(&ids[5..])
        .unwrap();
    let full = m
        .prepare_bound_role_readout(SITE, &ids, CAP, route, binding)
        .unwrap();
    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&start],
        &[0.; 4],
        &[0.125; 8],
        0.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let cfg = CausalLmBoundRoleGenerationConfig {
        max_new_tokens: 3,
        eos_token_ids: Vec::new(),
        seed: 73,
        role_release: None,
        decoding: TokenDecodingConfig {
            selection: TokenSelection::Sample,
            distribution: TokenDistribution::ZSpace {
                config: ZSpaceGenerationControlConfig {
                    repression_strength: 2.,
                    ngram_size: 2,
                    ngram_window: 8,
                    ngram_repression_strength: 2.,
                    ..Default::default()
                },
            },
            top_k: Some(8),
            top_p: 0.95,
        },
    };
    assert!(artifact
        .generator_input_count(&start, ids.len() - 1, &cfg)
        .is_err());
    let mut wrong = ids.to_vec();
    wrong.swap(0, 1);
    assert!(artifact.generator(&start, wrong, cfg.clone()).is_err());
    assert!(artifact.generator(&full, ids.to_vec(), cfg.clone()).is_ok());
    let mut cursor = artifact
        .generator(&start, ids.to_vec(), cfg.clone())
        .unwrap();
    let mut trace = cursor.clone();
    let point = trace.checkpoint_with_id().unwrap();
    for bad in [f64::NAN, f64::INFINITY, -1., 0.] {
        let mut tick = 0;
        assert!(trace
            .advance_ids_profiled(2, || {
                tick += 1;
                Ok(if tick == 6 { bad } else { tick as f64 })
            })
            .is_err());
        assert_eq!(trace.checkpoint_with_id().unwrap(), point);
    }
    let mut stamps = [0., 1., 3., 7., 8., 9., 11., 15.].into_iter();
    let measured = trace
        .advance_ids_profiled(2, || Ok(stamps.next().unwrap()))
        .unwrap();
    assert!(stamps.next().is_none());
    assert_eq!(
        (
            measured.kv_suffix_ms,
            measured.role_and_vocab_ms,
            measured.selection_ms
        ),
        (2., 4., 8.)
    );
    let mut ordinary = cursor.clone();
    assert_eq!(measured.token_ids, ordinary.advance_ids(2).unwrap());
    assert_eq!(
        trace.checkpoint_with_id().unwrap(),
        ordinary.checkpoint_with_id().unwrap()
    );
    assert!(trace
        .advance_ids_profiled(1, || Err("clock unavailable".into()))
        .is_err());
    assert_eq!(
        trace.checkpoint_with_id().unwrap(),
        ordinary.checkpoint_with_id().unwrap()
    );
    assert_eq!(
        trace.advance_ids_profiled(3, || Ok(0.)).unwrap().token_ids,
        ordinary.advance_ids(3).unwrap()
    );
    assert!(trace
        .advance_ids_profiled(0, || panic!("invalid count read the clock"))
        .is_err());
    let done = trace
        .advance_ids_profiled(1, || panic!("terminal cursor read the clock"))
        .unwrap();
    assert!(done.token_ids.is_empty());
    assert_eq!(
        (done.kv_suffix_ms, done.role_and_vocab_ms, done.selection_ms),
        (0., 0., 0.)
    );
    let mut history = ids.to_vec();
    let mut view = start.clone();
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed);
    for i in 0..3 {
        if i > 0 {
            view = view.with_suffix(&history[history.len() - 1..]).unwrap();
        }
        let scores = artifact.role_logits(&view).unwrap();
        let candidates = prepare_token_candidates_f32(&scores, &history, &cfg.decoding).unwrap();
        let uniform = (rng.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0;
        let want = candidates.sample(uniform).unwrap();
        let got = cursor.step().unwrap().unwrap();
        assert_eq!(got.sampling_uniform, Some(uniform));
        assert_eq!(got.token_id, want.token_id);
        assert_eq!(got.logit, f64::from(scores[want.token_id]));
        assert_eq!(got.evaluated_tokens, history.len());
        assert!(want.zspace_contract.is_some());
        history.push(want.token_id);
        assert_eq!(got.decoding, Some(want));
    }
    assert_eq!(cursor.generated_ids(), &history[ids.len()..]);
    let mut chunks = artifact.generator(&start, ids.to_vec(), cfg).unwrap();
    assert_eq!(
        chunks.advance_ids(2).unwrap(),
        &history[ids.len()..ids.len() + 2]
    );
    assert_eq!(chunks.step_token_id().unwrap(), history.last().copied());
    assert_eq!(chunks.generated_ids(), cursor.generated_ids());
}

#[test]
fn bound_role_checkpoint_restores_the_reported_sampling_cursor_without_scoring() {
    use st_core::inference::token_decoding::{
        TokenDecodingConfig, TokenDistribution, TokenSelection,
    };
    let m = attach(load(), SITE);
    let binding = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![1, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 4,
        positive_id: 2,
        negative_id: 5,
    };
    let prefix = m
        .prepare_bound_role_prefix(SITE, &IDS[..4], CAP, binding.clone())
        .unwrap();
    let start = prefix.bind_suffix(&IDS[4..], route).unwrap();
    let alternate = prefix
        .bind_suffix(
            &IDS[4..],
            CausalLmTokenCueRoute {
                position: 5,
                ..route
            },
        )
        .unwrap();
    let full = m
        .prepare_bound_role_readout(SITE, &IDS, CAP, route, binding)
        .unwrap();
    let art = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&start, &alternate],
        &[0.25; 4],
        &[0.125; 8],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let cfg = CausalLmBoundRoleGenerationConfig {
        max_new_tokens: 3,
        eos_token_ids: vec![],
        seed: u64::MAX - 17,
        role_release: None,
        decoding: TokenDecodingConfig {
            selection: TokenSelection::Sample,
            distribution: TokenDistribution::Softmax {
                temperature: f64::from_bits(0x3fec_cccc_cccc_cccd),
            },
            top_k: Some(8),
            top_p: f64::from_bits(0x3fee_6666_6666_6667),
        },
    };
    let mut control = art.generator(&start, IDS.to_vec(), cfg).unwrap();
    control.advance_ids(2).unwrap();
    let (bytes, id) = control.checkpoint_with_id().unwrap();
    assert!(art
        .prepare_generator_restore(&start, bytes.as_bytes(), "wrong")
        .is_err());
    for wrong in [&full, &alternate] {
        assert!(art
            .prepare_generator_restore(wrong, bytes.as_bytes(), &id)
            .is_err());
    }
    let prepared = art
        .prepare_generator_restore(&start, bytes.as_bytes(), &id)
        .unwrap();
    assert_eq!(prepared.prompt_input_count(), IDS.len());
    let mut wrong = IDS;
    wrong.swap(0, 1);
    assert!(prepared.restore(wrong.to_vec()).is_err());

    #[cfg(not(target_arch = "wasm32"))]
    {
        decoder::work_counts::take();
        decoder::work_counts::take_suffixes();
    }
    let mut recovered = art
        .restore_generator(&start, bytes.as_bytes(), &id, IDS.to_vec())
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
        assert_eq!(decoder::work_counts::take_suffixes(), (1, 1));
    }
    assert_eq!(recovered.evaluated_token_count(), IDS.len() + 1);
    assert_eq!(recovered.checkpoint_with_id().unwrap(), (bytes, id));
    assert_eq!(recovered.step().unwrap(), control.step().unwrap());
    assert_eq!(recovered.generated_ids(), control.generated_ids());
    assert!(recovered.finished());
    assert!(recovered.step().unwrap().is_none());
}

#[test]
fn bound_role_release_changes_only_displacement_and_resumes_at_the_same_scale() {
    use sha2::{Digest, Sha256};
    use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};

    let model = attach(load(), SITE);
    let prompt = &IDS[..5];
    let view = model
        .prepare_bound_role_readout(
            SITE,
            prompt,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 5,
                negative_id: 2,
            },
            CausalLmRoleBinding {
                positions: [1, 2],
                axes: vec![0, 2],
            },
        )
        .unwrap();
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [0.125, -0.25, 0.375, 0.25, 0.375, 0.5, -0.125, 0.75];
    let schedule = CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 2,
        final_scale: 0.0,
    };
    let mut cfg = CausalLmBoundRoleGenerationConfig {
        max_new_tokens: 4,
        eos_token_ids: vec![],
        seed: 0,
        decoding: TokenDecodingConfig::default(),
        role_release: Some(schedule),
    };
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        let artifact =
            NativeCausalLmBoundRoleArtifact::from_readouts(&[&view], &shared, &role, 16., site)
                .unwrap();
        let mut live = artifact
            .generator(&view, prompt.to_vec(), cfg.clone())
            .unwrap();
        let mut manual = view.clone();
        let mut resumed: Option<NativeCausalLmBoundRoleGenerator> = None;
        let mut changed = false;
        for (i, scale) in [1.0_f32, 0.5, 0.0, 0.0].into_iter().enumerate() {
            let row = live.step().unwrap().unwrap();
            assert_eq!(row.role_scale, Some(f64::from(scale)));
            let projected = role.map(|value| value * scale);
            let want = manual.role_logits(&shared, &projected, 16., site).unwrap();
            assert_eq!(
                row.token_id,
                greedy_token_id_f32(&want, &[], &cfg.decoding).unwrap()
            );
            assert_eq!(row.logit, f64::from(want[row.token_id]));
            if scale != 1.0 {
                changed |=
                    artifact.role_logits(&manual).unwrap()[row.token_id] != want[row.token_id];
            }
            if let Some(recovered) = resumed.as_mut() {
                assert_eq!(recovered.step().unwrap().unwrap(), row);
            }
            if i == 1 {
                let (raw, pin) = live.checkpoint_with_id().unwrap();
                assert!(raw.contains("\"schema\":\"spiraltorch.bound_role_generation.v2\""));
                resumed = Some(
                    artifact
                        .restore_generator(&view, raw.as_bytes(), &pin, prompt.to_vec())
                        .unwrap(),
                );
                assert_eq!(
                    resumed.as_ref().unwrap().checkpoint_with_id().unwrap(),
                    (raw.clone(), pin)
                );
                let mut wrong: serde_json::Value = serde_json::from_str(&raw).unwrap();
                let deny = |value: &serde_json::Value| {
                    let bytes = serde_json::to_vec(value).unwrap();
                    let id = format!("sha256:{:x}", Sha256::digest(&bytes));
                    artifact
                        .prepare_generator_restore(&view, &bytes, &id)
                        .is_err()
                };
                wrong["schema"] = "spiraltorch.bound_role_generation.v1".into();
                assert!(deny(&wrong));
                wrong["schema"] = "spiraltorch.bound_role_generation.v2".into();
                wrong["decoding"]["role_release"]["final_scale_bits"] = f64::NAN.to_bits().into();
                assert!(deny(&wrong));
                wrong["decoding"]
                    .as_object_mut()
                    .unwrap()
                    .remove("role_release");
                assert!(deny(&wrong));
            }
            if i + 1 < cfg.max_new_tokens {
                manual = manual.with_suffix(&[row.token_id]).unwrap();
            }
        }
        assert!(changed, "release was inert at {site:?}");
        let mut chunked = artifact
            .generator(&view, prompt.to_vec(), cfg.clone())
            .unwrap();
        assert_eq!(chunked.advance_ids(4).unwrap(), live.generated_ids());
    }
    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&view],
        &shared,
        &role,
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    for invalid in [
        CausalLmBoundRoleRelease {
            fade_steps: 0,
            ..schedule
        },
        CausalLmBoundRoleRelease {
            hold_steps: usize::MAX,
            ..schedule
        },
        CausalLmBoundRoleRelease {
            hold_steps: 3,
            ..schedule
        },
        CausalLmBoundRoleRelease {
            final_scale: f64::from_bits(1.0_f64.to_bits() + 1),
            ..schedule
        },
        CausalLmBoundRoleRelease {
            final_scale: f64::NAN,
            ..schedule
        },
    ] {
        cfg.role_release = Some(invalid);
        assert!(artifact
            .generator_input_count(&view, prompt.len(), &cfg)
            .is_err());
    }
    cfg.role_release = Some(CausalLmBoundRoleRelease {
        final_scale: f64::from_bits(0x3fb9_9999_9999_999b),
        ..schedule
    });
    let mut early = artifact
        .generator(&view, prompt.to_vec(), cfg.clone())
        .unwrap();
    let token = early.step_token_id().unwrap().unwrap();
    cfg.eos_token_ids = vec![token];
    let mut stop = artifact.generator(&view, prompt.to_vec(), cfg).unwrap();
    let row = stop.step().unwrap().unwrap();
    assert_eq!(
        (row.finish_reason, row.role_scale),
        (Some("eos"), Some(1.0))
    );
    let (raw, pin) = stop.checkpoint_with_id().unwrap();
    let mut recovered = artifact
        .restore_generator(&view, raw.as_bytes(), &pin, prompt.to_vec())
        .unwrap();
    assert_eq!(recovered.checkpoint_with_id().unwrap(), (raw, pin));
    assert!(recovered.step().unwrap().is_none());
}

#[test]
fn release_training_guards_actual_scaled_logits_and_returns_a_frozen_candidate() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let binding = CausalLmRoleBinding {
        positions: [2, 4],
        axes: vec![0, 1, 2, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let prepare = |marker, route, cap| {
        model
            .prepare_bound_role_readout(SITE, &[marker, 1, 7, 0, 3], cap, route, binding.clone())
            .unwrap()
    };
    let first = prepare(2, route, CAP);
    let second = prepare(5, route, CAP);
    let third = prepare(
        2,
        CausalLmTokenCueRoute {
            position: 1,
            ..route
        },
        CAP,
    );
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [0.125, -0.125, 0.25, -0.0625].repeat(4);
    let mut plan = CausalLmBoundRoleReleasePlan {
        target_pairs: vec![[7, 3], [7, 3], [4, 4], [7, 3]],
        role_release: CausalLmBoundRoleRelease {
            hold_steps: 1,
            fade_steps: 2,
            final_scale: 0.,
        },
        max_distance: 0.125,
    };
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&first, &second, &third],
            &shared,
            &role,
            16.,
            site,
        )
        .unwrap();
        let original = artifact.to_json().unwrap();
        let update = artifact
            .propose_release_step(&first, &second, &plan)
            .unwrap();
        let report = update.report;
        assert_eq!(report.origin_artifact_id, artifact.artifact_id());
        assert_eq!(report.planned_decisions, 4);
        assert_eq!(
            report
                .observations
                .iter()
                .map(|o| (o.decision, o.role_scale, o.evaluated_tokens))
                .collect::<Vec<_>>(),
            [(1, 1., [5, 5]), (2, 0.5, [6, 6]), (4, 0., [8, 8])]
        );
        assert_eq!(report.step.checks.len(), 3);
        let mut views = [first.clone(), second.clone()];
        for (i, targets) in plan.target_pairs.iter().copied().enumerate() {
            if let Some((j, obs)) = report
                .observations
                .iter()
                .enumerate()
                .find(|(_, o)| o.decision == i + 1)
            {
                let check = &report.step.checks[j];
                assert_eq!((check.pair_index, check.tokens), (j, targets));
                let projected = |role: &[f32]| {
                    let scaled: Vec<_> = role.iter().map(|x| x * obs.role_scale as f32).collect();
                    std::array::from_fn(|lane| {
                        let z = views[lane]
                            .role_logits(&shared, &scaled, 16., site)
                            .unwrap();
                        [z[targets[lane]], z[targets[1 - lane]]].map(f64::from)
                    })
                };
                assert_eq!(check.before_logits, projected(&role));
                if let Some(candidate) = update.artifact.as_ref() {
                    assert_eq!(
                        check.trial_logits,
                        Some(projected(candidate.role_parameters()))
                    );
                    assert!(check.margin_gains.unwrap().iter().all(|&v| v >= 0.));
                    if obs.role_scale == 0. {
                        assert_eq!(check.margin_gains, Some([0., 0.]));
                    }
                }
            }
            if i + 1 < plan.target_pairs.len() {
                views = [
                    views[0].with_suffix(&targets[..1]).unwrap(),
                    views[1].with_suffix(&targets[1..]).unwrap(),
                ];
            }
        }
        if site == CausalLmRoleSite::Normalized {
            assert_eq!(report.step.status, CausalLmPairedRoleCommonStatus::Accepted);
            assert_eq!(report.step.active_lanes, 4);
            assert!(
                report.step.trial_distance > 0. && report.step.trial_distance <= plan.max_distance
            );
            let candidate = update.artifact.unwrap();
            assert_eq!(
                report.candidate_artifact_id.as_deref(),
                Some(candidate.artifact_id())
            );
            assert_ne!(candidate.artifact_id(), artifact.artifact_id());
            assert_eq!(candidate.role_parameters(), report.step.next_role);
            let decoded = NativeCausalLmBoundRoleArtifact::from_json(
                candidate.to_json().unwrap().as_bytes(),
                candidate.artifact_id(),
            )
            .unwrap();
            assert_eq!(
                decoded.role_logits(&third).unwrap(),
                candidate.role_logits(&third).unwrap()
            );
        }
        assert_eq!(artifact.to_json().unwrap(), original);
    }

    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&first, &second],
        &shared,
        &role,
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    plan.role_release = CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 1,
        final_scale: 0.,
    };
    let zero = artifact
        .propose_release_step(&first, &second, &plan)
        .unwrap();
    assert_eq!(
        zero.report.step.status,
        CausalLmPairedRoleCommonStatus::NoActiveGradient
    );
    assert_eq!(zero.report.step.active_lanes, 0);
    assert_eq!(zero.report.step.next_role, role);
    assert!(zero.artifact.is_none());
    plan.target_pairs[3] = [usize::MAX, 3];
    assert!(artifact
        .propose_release_step(&first, &second, &plan)
        .is_err());
    plan.target_pairs = vec![[3, 3]; 4];
    assert!(artifact
        .propose_release_step(&first, &second, &plan)
        .is_err());
    plan.target_pairs[3] = [7, 3];
    let tight = prepare(2, route, first.cache_values());
    assert!(artifact
        .propose_release_step(&tight, &second, &plan)
        .is_err());
    assert!(artifact
        .propose_release_step(&first, &third, &plan)
        .is_err());
}

#[test]
fn content_contrast_release_checks_match_continuation_scores_before_and_after_learning() {
    check_content_release("vocabulary");
}

#[test]
fn observed_content_release_checks_use_the_same_scoped_logits_as_scoring() {
    check_content_release("observed_tokens");
}

fn check_content_release(scope: &str) {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let views = [2, 5].map(|marker| {
        model
            .prepare_bound_role_readout(
                SITE,
                &[marker, 1, 7, 0, 3],
                CAP,
                route,
                CausalLmRoleBinding {
                    positions: [2, 4],
                    axes: vec![0, 1, 2, 3],
                },
            )
            .unwrap()
    });
    let base = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&views[0], &views[1]],
        &[0.25, -0.375, 0.125, 0.5],
        &[0.125, -0.125, 0.25, -0.0625].repeat(4),
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let contrast = base
        .with_content_contrast(Some(CausalLmBoundRoleContentContrast {
            space: CausalLmBoundRoleContentSpace::FullWidth,
            radius: 0.125,
        }))
        .unwrap()
        .with_content_output_scope(scope)
        .unwrap();
    let plan = CausalLmBoundRoleReleasePlan {
        target_pairs: vec![[7, 3], [7, 3], [4, 4], [7, 3]],
        role_release: CausalLmBoundRoleRelease {
            hold_steps: 1,
            fade_steps: 2,
            final_scale: 0.,
        },
        max_distance: 0.125,
    };
    let prepared = std::array::from_fn::<_, 2, _>(|lane| {
        let targets = plan
            .target_pairs
            .iter()
            .map(|p| CausalLmBoundRoleContinuationTarget {
                token_id: p[lane],
                foil_id: (p[0] != p[1]).then_some(p[1 - lane]),
            })
            .collect();
        views[lane]
            .prepare_continuation(&CausalLmBoundRoleContinuationPlan { targets })
            .unwrap()
    });
    let score = |artifact| {
        prepared
            .each_ref()
            .map(|p| p.score(artifact, Some(plan.role_release)).unwrap())
    };
    let old = score(&base);
    let before = score(&contrast);
    let update = contrast
        .propose_release_step(&views[0], &views[1], &plan)
        .unwrap();
    assert_eq!(
        update.report.step.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    let candidate = update.artifact.unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&candidate.to_json().unwrap()).unwrap()
            ["observed_content_only"],
        serde_json::from_str::<serde_json::Value>(&contrast.to_json().unwrap()).unwrap()
            ["observed_content_only"],
    );
    let after = score(&candidate);
    assert_ne!(
        before[0].steps[0].target_logit,
        old[0].steps[0].target_logit
    );
    assert_eq!(before[0].steps[3].nll, old[0].steps[3].nll);
    for (obs, row) in update
        .report
        .observations
        .iter()
        .zip(&update.report.step.checks)
    {
        let logits = |reports: &[CausalLmBoundRoleContinuationReport; 2]| {
            reports.each_ref().map(|r| {
                let step = &r.steps[obs.decision - 1];
                [step.target_logit, step.foil.as_ref().unwrap().logit]
            })
        };
        assert_eq!(row.before_logits, logits(&before));
        assert_eq!(row.trial_logits, Some(logits(&after)));
        if obs.role_scale == 0. {
            assert_eq!(row.before_logits, logits(&old));
        }
    }
}

#[test]
fn observed_content_projects_one_full_row_and_replaces_exactly_two_logits() {
    let model = attach(load(), SITE);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let spec = CausalLmBoundRoleContentContrast {
        space: CausalLmBoundRoleContentSpace::FullWidth,
        radius: 0.5,
    };
    for policy in [
        CausalLmReadoutAccumulator::F32,
        CausalLmReadoutAccumulator::F32WideBackward,
        CausalLmReadoutAccumulator::F64,
    ] {
        // Exercise both original packing and an already available transpose.
        let model = model.with_readout_accumulator(policy);
        model
            .vocabulary_head_pullback_as(
                &Tensor::zeros(1, model.config.vocabulary).unwrap(),
                policy.backward_precision(),
            )
            .unwrap();
        for storage in [
            CausalLmForwardStorage::OriginalPacked,
            CausalLmForwardStorage::PreferCachedTranspose,
        ] {
            let model = model.with_forward_readout_storage(storage);
            for (position, marker) in [(4, 2), (4, 5), (2, 5)] {
                let ids = [marker, 4, 7, 7, 3, 1];
                let tokens = [ids[3], ids[position]];
                let view = model
                    .prepare_bound_role_readout(
                        SITE,
                        &ids,
                        CAP,
                        route,
                        CausalLmRoleBinding {
                            positions: [3, position],
                            axes: vec![0, 2],
                        },
                    )
                    .unwrap();
                let freeze = |site| {
                    NativeCausalLmBoundRoleArtifact::from_readouts(
                        &[&view],
                        &[0.25, -0.375, 0.125, 0.5],
                        &[0.125, -0.25, 0.375, 0.25, 0.375, 0.5, -0.125, 0.75],
                        1.,
                        site,
                    )
                    .unwrap()
                };
                let base = freeze(CausalLmRoleSite::Normalized);
                assert!(base.with_content_output_scope("observed_tokens").is_err());
                assert!(freeze(CausalLmRoleSite::Residual)
                    .with_content_contrast(Some(spec))
                    .unwrap()
                    .with_content_output_scope("observed_tokens")
                    .is_err());
                let dense = base.with_content_contrast(Some(spec)).unwrap();
                assert!(dense.with_content_output_scope("unknown").is_err());
                let sparse = dense.with_content_output_scope("observed_tokens").unwrap();
                let payload = sparse.to_json().unwrap();
                let wire: serde_json::Value = serde_json::from_str(&payload).unwrap();
                assert_eq!(wire["schema"], "spiraltorch.bound_role_artifact.v3");
                assert_eq!(wire["observed_content_only"], true);
                assert_ne!(sparse.artifact_id(), dense.artifact_id());
                assert_eq!(
                    sparse
                        .with_content_output_scope("vocabulary")
                        .unwrap()
                        .to_json()
                        .unwrap(),
                    dense.to_json().unwrap()
                );
                assert_eq!(
                    sparse
                        .with_content_contrast(None)
                        .unwrap()
                        .to_json()
                        .unwrap(),
                    base.to_json().unwrap()
                );
                let restored = NativeCausalLmBoundRoleArtifact::from_json(
                    payload.as_bytes(),
                    sparse.artifact_id(),
                )
                .unwrap();
                let baseline = base.role_logits(&view).unwrap();
                let complete = dense.role_logits(&view).unwrap();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    decoder::work_counts::take();
                    decoder::work_counts::take_suffixes();
                }
                let observed = restored.role_logits(&view).unwrap();
                #[cfg(not(target_arch = "wasm32"))]
                {
                    assert_eq!(decoder::work_counts::take(), [0, 0, 1]);
                    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
                }
                for (id, &actual) in observed.iter().enumerate() {
                    let expected = if tokens.contains(&id) {
                        complete[id]
                    } else {
                        baseline[id]
                    };
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{policy:?} {storage:?} {id}"
                    );
                }
            }
        }
    }
}

#[test]
fn release_bank_reuses_prepared_prefixes_and_guards_without_steering() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let prepare = |ids: &[usize], position| {
        model
            .prepare_bound_role_readout(
                SITE,
                ids,
                CAP,
                CausalLmTokenCueRoute {
                    position,
                    positive_id: 2,
                    negative_id: 5,
                },
                CausalLmRoleBinding {
                    positions: [2, 4],
                    axes: vec![0, 1, 2, 3],
                },
            )
            .unwrap()
    };
    let a = prepare(&[2, 1, 7, 0, 3], 0);
    let b = prepare(&[5, 1, 7, 0, 3], 0);
    let c = prepare(&[8, 2, 7, 0, 3], 1);
    let d = prepare(&[8, 5, 7, 0, 3], 1);
    let views = [[&a, &b], [&c, &d]];
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [0.125, -0.125, 0.25, -0.0625].repeat(4);
    let site = CausalLmRoleSite::Normalized;
    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&a, &b, &c, &d],
        &shared,
        &role,
        16.,
        site,
    )
    .unwrap();
    let limited =
        NativeCausalLmBoundRoleArtifact::from_readouts(&[&a, &b], &shared, &role, 16., site)
            .unwrap();
    let release = CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 2,
        final_scale: 0.,
    };
    let trace = CausalLmBoundRoleReleasePlan {
        target_pairs: vec![[7, 3], [7, 3], [4, 4], [7, 3]],
        role_release: release,
        max_distance: 0.125,
    };
    let single = artifact.propose_release_step(&a, &b, &trace).unwrap();
    assert_eq!(
        single.report.step.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    let mut plan = CausalLmBoundRoleReleaseBankPlan {
        calibration_min_cosine: None,
        cases: vec![
            CausalLmBoundRoleReleaseBankCase {
                target_pairs: trace.target_pairs.clone(),
                role_release: release,
                guard_only: false,
                calibrate: false,
            },
            CausalLmBoundRoleReleaseBankCase {
                target_pairs: vec![[3, 7], [3, 7]],
                role_release: CausalLmBoundRoleRelease {
                    fade_steps: 1,
                    final_scale: 0.5,
                    ..release
                },
                guard_only: true,
                calibrate: false,
            },
        ],
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take_suffixes();
    plan.cases[1].target_pairs[1] = [3, usize::MAX];
    assert!(artifact.prepare_release_bank(&views, &plan).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
    plan.cases[1].target_pairs[1] = [3, 7];
    let veto = artifact.prepare_release_bank(&views, &plan).unwrap();
    assert_eq!(veto.case_count(), 2);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (8, 8));
    assert!(veto.propose(&limited, trace.max_distance).is_err());
    for radius in [trace.max_distance, trace.max_distance / 2.] {
        let conflicting = veto.propose(&artifact, radius).unwrap();
        assert!(conflicting.artifact.is_none());
        let reported = conflicting.report;
        assert_eq!(
            reported.step.status,
            CausalLmPairedRoleCommonStatus::WouldRegress
        );
        assert_eq!(reported.step.active_lanes, single.report.step.active_lanes);
        assert_eq!(
            reported.step.min_direction_cosine,
            single.report.step.min_direction_cosine
        );
        assert_eq!(reported.step.next_role, role);
        assert_eq!(
            reported
                .cases
                .iter()
                .map(|c| c.guard_only)
                .collect::<Vec<_>>(),
            [false, true]
        );
        assert_eq!(
            reported
                .observations
                .iter()
                .map(|o| (
                    o.case_index,
                    o.observation.decision,
                    o.observation.role_scale
                ))
                .collect::<Vec<_>>(),
            [(0, 1, 1.), (0, 2, 0.5), (0, 4, 0.), (1, 1, 1.), (1, 2, 0.5)]
        );
        assert!(reported.step.checks[3..].iter().all(|c| c
            .margin_gains
            .unwrap()
            .iter()
            .all(|&g| g < 0.)));
        if radius == trace.max_distance {
            assert_eq!(
                serde_json::to_value(&reported.step.checks[..3]).unwrap(),
                serde_json::to_value(&single.report.step.checks).unwrap()
            );
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));

    plan.cases[1].target_pairs = vec![[7, 3], [7, 3]];
    let accepted = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&artifact, trace.max_distance)
        .unwrap();
    assert_eq!(
        accepted.report.step.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    let candidate = accepted.artifact.unwrap();
    assert_eq!(
        candidate.to_json().unwrap(),
        single.artifact.unwrap().to_json().unwrap()
    );
    plan.cases[1].calibrate = true;
    plan.calibration_min_cosine = Some(0.125);
    assert!(artifact.prepare_release_bank(&views, &plan).is_err());
    plan.cases[1].guard_only = false;
    plan.calibration_min_cosine = None;
    assert!(artifact.prepare_release_bank(&views, &plan).is_err());
    plan.calibration_min_cosine = Some(0.125);
    let direct = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&artifact, trace.max_distance)
        .unwrap();
    assert_eq!(
        direct.report.schema,
        "spiraltorch.bound_role_release_bank.v2"
    );
    assert_eq!(direct.report.step.active_lanes, 4);
    assert_eq!(
        direct.report.calibration.unwrap().status,
        CausalLmBoundRoleReleaseCalibrationStatus::Direct
    );
    assert_eq!(
        direct.artifact.unwrap().artifact_id(),
        candidate.artifact_id()
    );
    plan.cases[1].target_pairs = vec![[3, 7], [3, 7]];
    let opposed = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&artifact, trace.max_distance)
        .unwrap();
    assert!(opposed.artifact.is_none());
    assert_eq!(
        opposed.report.step.status,
        CausalLmPairedRoleCommonStatus::DirectionUnresolved
    );
    assert_eq!(
        opposed.report.calibration.unwrap().status,
        CausalLmBoundRoleReleaseCalibrationStatus::AnchorUnresolved
    );
    assert!(opposed
        .report
        .step
        .checks
        .iter()
        .all(|c| c.trial_logits.is_none()));
    plan.cases[1].target_pairs = vec![[7, 3], [7, 3]];
    plan.cases[1].calibrate = false;
    plan.calibration_min_cosine = None;
    plan.cases[1].guard_only = false;
    let joint = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&candidate, trace.max_distance)
        .unwrap();
    assert_eq!(
        joint.report.step.status,
        CausalLmPairedRoleCommonStatus::Accepted
    );
    assert_eq!(joint.report.step.active_lanes, 8);
    assert_ne!(
        joint.artifact.unwrap().artifact_id(),
        candidate.artifact_id()
    );

    plan.cases[0].role_release = CausalLmBoundRoleRelease {
        hold_steps: 0,
        fade_steps: 1,
        final_scale: 0.,
    };
    plan.cases[1].guard_only = true;
    let muted = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&artifact, trace.max_distance)
        .unwrap();
    assert_eq!(
        muted.report.step.status,
        CausalLmPairedRoleCommonStatus::NoActiveGradient
    );
    assert!(muted.artifact.is_none());
    plan.cases[0].role_release.final_scale = f64::from(f32::MIN_POSITIVE);
    let guard_only_gain = artifact
        .prepare_release_bank(&views, &plan)
        .unwrap()
        .propose(&artifact, trace.max_distance)
        .unwrap();
    assert_eq!(
        guard_only_gain.report.step.status,
        CausalLmPairedRoleCommonStatus::NoMeasuredGain
    );
    assert!(guard_only_gain.artifact.is_none());
    assert!(guard_only_gain.report.step.checks[..3]
        .iter()
        .all(|c| c.margin_gains == Some([0., 0.])));
    assert!(guard_only_gain.report.step.checks[3..].iter().all(|c| c
        .margin_gains
        .unwrap()
        .iter()
        .all(|&g| g > 0.)));
    plan.cases[0].guard_only = true;
    assert!(artifact.prepare_release_bank(&views, &plan).is_err());
}

#[test]
fn bound_role_continuation_scores_actual_prefixes_and_never_replays_them() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let view = m
        .prepare_bound_role_readout(
            SITE,
            &IDS,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [1, 2],
                axes: vec![0, 2],
            },
        )
        .unwrap();
    let shared = [0.25, -0.375, 0.125, 0.5];
    let role = [0.125, -0.25, 0.375, 0.25, 0.375, 0.5, -0.125, 0.75];
    let site = CausalLmRoleSite::Residual;
    let artifact =
        NativeCausalLmBoundRoleArtifact::from_readouts(&[&view], &shared, &role, 16., site)
            .unwrap();
    let mut plan = CausalLmBoundRoleContinuationPlan {
        targets: vec![
            CausalLmBoundRoleContinuationTarget {
                token_id: 7,
                foil_id: Some(3),
            },
            CausalLmBoundRoleContinuationTarget {
                token_id: 4,
                foil_id: None,
            },
            CausalLmBoundRoleContinuationTarget {
                token_id: 1,
                foil_id: Some(1),
            },
        ],
    };
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take_suffixes();
    assert!(view.prepare_continuation(&plan).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
    plan.targets[2].foil_id = None;
    let curve = CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 2,
        final_scale: 0.,
    };
    let prepared = view.prepare_continuation(&plan).unwrap();
    assert_eq!(prepared.target_count(), 3);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (2, 2));
    let constant = prepared.score(&artifact, None).unwrap();
    let scored = prepared.score(&artifact, Some(curve)).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
    assert_eq!(scored.preparation_id, prepared.preparation_id());
    assert_eq!(scored.preparation_id, constant.preparation_id);
    assert_eq!(scored.foil_count, 1);
    assert_eq!(constant.steps[0].target_logit, scored.steps[0].target_logit);
    assert!(prepared
        .score(
            &artifact,
            Some(CausalLmBoundRoleRelease {
                fade_steps: 3,
                ..curve
            })
        )
        .is_err());

    let mut observed = view.clone();
    for (i, (row, scale)) in scored.steps.iter().zip([1., 0.5, 0.]).enumerate() {
        let intended = &plan.targets[i];
        let z = observed
            .role_logits(&shared, &role.map(|v| v * scale), 16., site)
            .unwrap();
        let target = f64::from(z[intended.token_id]);
        let expected = z
            .iter()
            .map(|&v| (f64::from(v) - target).exp())
            .sum::<f64>()
            .ln();
        assert_eq!((row.decision, row.evaluated_tokens), (i + 1, IDS.len() + i));
        assert_eq!(
            (row.target_id, row.target_logit, row.role_scale),
            (intended.token_id, target, f64::from(scale))
        );
        assert!((row.nll - expected).abs() <= 1e-13);
        assert_eq!(
            row.foil.as_ref().map(|f| f.margin),
            intended.foil_id.map(|id| target - f64::from(z[id]))
        );
        if i < 2 {
            observed = observed.with_suffix(&[intended.token_id]).unwrap();
        }
    }
    plan.targets[0].foil_id = Some(4);
    let alternate = view
        .prepare_continuation(&plan)
        .unwrap()
        .score(&artifact, Some(curve))
        .unwrap();
    assert_ne!(alternate.preparation_id, scored.preparation_id);
    assert_eq!(alternate.mean_nll, scored.mean_nll);
    assert_eq!(
        alternate.steps[1].target_logit,
        scored.steps[1].target_logit
    );
}

#[test]
fn continuation_rejects_guard_drift_below_the_rounded_mean() {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = json!(false);
    let mut weights = parameters();
    weights.get_mut("ln_f.weight").unwrap().1.fill(0.);
    weights
        .get_mut("ln_f.bias")
        .unwrap()
        .1
        .copy_from_slice(&[1., 0., 0., 0.]);
    let mut head = vec![0.; 44];
    head[4 * 7] = 56.;
    weights.insert("lm_head.weight".into(), (vec![11, 4], head));
    let model = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&weights),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let view = model
        .prepare_bound_role_readout(
            SITE,
            &IDS[..5],
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [1, 2],
                axes: vec![0, 2],
            },
        )
        .unwrap();
    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&view],
        &[0.; 4],
        &[0.; 8],
        16.,
        CausalLmRoleSite::Normalized,
    )
    .unwrap();
    let prepare = |ids: &[usize]| {
        view.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: ids
                .iter()
                .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id: None,
                })
                .collect(),
        })
        .unwrap()
    };
    // Training moves mass away from 7. The guard's second decision is
    // unaffected by the role, but its CE hides the first decision's loss.
    let train = prepare(&[3]);
    let guard = prepare(&[7, 3]);
    let plan = CausalLmBoundRoleNllPlan {
        cases: vec![
            CausalLmBoundRoleNllCase {
                role_release: None,
                guard_only: false,
                protect_foils: false,
            },
            CausalLmBoundRoleNllCase {
                role_release: Some(CausalLmBoundRoleRelease {
                    hold_steps: 1,
                    fade_steps: 1,
                    final_scale: 0.,
                }),
                guard_only: true,
                protect_foils: false,
            },
        ],
        max_distance: 1. / 64.,
    };
    let update = artifact
        .propose_continuation_nll_step(&[&train, &guard], &plan)
        .unwrap();
    assert!(update.report.checks[0].nll_gain.unwrap() > 0.);
    let check = &update.report.checks[1];
    let trial = check.trial.as_ref().unwrap();
    assert!(trial.steps[0].nll > check.before.steps[0].nll);
    assert_eq!(trial.steps[1].nll, check.before.steps[1].nll);
    assert_eq!(trial.mean_nll, check.before.mean_nll);
    assert_eq!(check.nll_gain, Some(0.));
    assert_eq!(
        check.hidden_nll_increase(),
        Some(trial.steps[0].nll - check.before.steps[0].nll)
    );
    assert!(update.report.checks[0].hidden_nll_increase().is_none());
    // Existing callers can still match every public field without a rest pattern.
    let CausalLmBoundRoleNllCheck {
        guard_only: _,
        protect_foils: _,
        before: _,
        trial: _,
        nll_gain: _,
        objective_gain: _,
        min_foil_gain: _,
    } = check;
    let wire = serde_json::to_value(&update.report.checks).unwrap();
    assert_eq!(
        wire[1]["hidden_nll_increase"].as_f64(),
        check.hidden_nll_increase()
    );
    assert!(wire[0].get("hidden_nll_increase").is_none());
    assert_eq!(
        update.report.status,
        CausalLmPairedRoleCommonStatus::WouldRegress,
        "guard NLL: {:?} -> {:?}, mean {:?}",
        check.before.steps[0].nll,
        trial.steps[0].nll,
        trial.mean_nll
    );
    assert!(update.artifact.is_none());
    assert!(update.report.candidate_artifact_id.is_none());
}

#[test]
fn continuation_nll_uses_the_readout_scores_and_keeps_guard_cases_read_only() {
    check_continuation_nll(None, false);
}

#[test]
fn content_contrast_drives_continuation_nll_and_survives_accepted_role_updates() {
    check_continuation_nll(
        Some(CausalLmBoundRoleContentContrast {
            space: CausalLmBoundRoleContentSpace::FullWidth,
            radius: 0.125,
        }),
        false,
    );
}

#[test]
fn observed_content_scope_survives_continuation_nll_updates() {
    check_continuation_nll(
        Some(CausalLmBoundRoleContentContrast {
            space: CausalLmBoundRoleContentSpace::FullWidth,
            radius: 0.125,
        }),
        true,
    );
}

fn check_continuation_nll(contrast: Option<CausalLmBoundRoleContentContrast>, observed_only: bool) {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let view = model
        .prepare_bound_role_readout(
            SITE,
            &IDS[..5],
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: if observed_only { [3, 4] } else { [1, 2] },
                axes: vec![0, 2],
            },
        )
        .unwrap();
    let make = |ids: &[usize]| {
        view.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
            targets: ids
                .iter()
                .map(|&token_id| CausalLmBoundRoleContinuationTarget {
                    token_id,
                    foil_id: None,
                })
                .collect(),
        })
        .unwrap()
    };
    let prepared = make(&[7, 4, 1]);
    let release = CausalLmBoundRoleRelease {
        hold_steps: 1,
        fade_steps: 2,
        final_scale: 0.,
    };
    let mut plan = CausalLmBoundRoleNllPlan {
        cases: vec![CausalLmBoundRoleNllCase {
            role_release: Some(release),
            guard_only: false,
            protect_foils: false,
        }],
        max_distance: 0.015625,
    };
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        if observed_only && site != CausalLmRoleSite::Normalized {
            continue;
        }
        let without_content = NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&view],
            &[0.25, -0.375, 0.125, 0.5],
            &[0.125, -0.25, 0.375, 0.25, 0.375, 0.5, -0.125, 0.75],
            16.,
            site,
        )
        .unwrap();
        let origin = without_content.with_content_contrast(contrast).unwrap();
        let origin = if observed_only {
            origin.with_content_output_scope("observed_tokens").unwrap()
        } else {
            origin
        };
        let saved = origin.to_json().unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take_suffixes();
        let trained = origin
            .propose_continuation_nll_step(&[&prepared], &plan)
            .unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
        assert_eq!(
            trained.report.status,
            CausalLmPairedRoleCommonStatus::Accepted
        );
        assert_eq!(trained.report.active_training_cases, 1);
        assert!(
            trained.report.trial_distance > 0.
                && trained.report.trial_distance <= plan.max_distance
        );
        assert_eq!(origin.to_json().unwrap(), saved);
        let candidate = trained.artifact.unwrap();
        let r = &trained.report.checks[0];
        let before = prepared.score(&origin, Some(release)).unwrap();
        let after = prepared.score(&candidate, Some(release)).unwrap();
        assert_eq!(
            serde_json::to_value(&r.before).unwrap(),
            serde_json::to_value(&before).unwrap()
        );
        assert_eq!(
            serde_json::to_value(r.trial.as_ref().unwrap()).unwrap(),
            serde_json::to_value(&after).unwrap()
        );
        assert_eq!(r.nll_gain, Some(before.mean_nll - after.mean_nll));
        assert!(r.nll_gain.unwrap() > 0.);
        assert_eq!(before.steps[2].nll, after.steps[2].nll);
        if contrast.is_some() {
            let no_content = prepared.score(&without_content, Some(release)).unwrap();
            assert_ne!(
                no_content.steps[0].target_logit,
                before.steps[0].target_logit
            );
            assert_eq!(
                before.steps[0].target_logit,
                f64::from(origin.role_logits(&view).unwrap()[7])
            );
            assert_eq!(before.steps[2].nll, no_content.steps[2].nll);
            let payload = candidate.to_json().unwrap();
            let original: serde_json::Value = serde_json::from_str(&saved).unwrap();
            let next: serde_json::Value = serde_json::from_str(&payload).unwrap();
            assert_eq!(next["schema"], original["schema"]);
            assert_eq!(
                next["observed_content_only"],
                original["observed_content_only"]
            );
            assert_eq!(next["content_contrast"], original["content_contrast"]);
            let reopened = NativeCausalLmBoundRoleArtifact::from_json(
                payload.as_bytes(),
                candidate.artifact_id(),
            )
            .unwrap();
            assert_eq!(
                prepared.score(&reopened, Some(release)).unwrap().mean_nll,
                after.mean_nll
            );
        }
        if site == CausalLmRoleSite::Normalized {
            let guard = (0..model.config.vocabulary)
                .filter(|&i| i != 7)
                .map(|i| make(&[i]))
                .find(|g| {
                    g.score(&candidate, None).unwrap().mean_nll
                        > g.score(&origin, None).unwrap().mean_nll
                })
                .expect("a moved probability must displace another token");
            let origin_only = origin.artifact_id().to_owned();
            plan.cases.push(CausalLmBoundRoleNllCase {
                role_release: None,
                guard_only: true,
                protect_foils: false,
            });
            let refused = origin
                .propose_continuation_nll_step(&[&prepared, &guard], &plan)
                .unwrap();
            assert_eq!(
                refused.report.status,
                CausalLmPairedRoleCommonStatus::WouldRegress
            );
            assert!(refused.artifact.is_none());
            assert_eq!(refused.report.origin_artifact_id, origin_only);
            assert_eq!(refused.report.active_training_cases, 1);
            assert_eq!(refused.report.checks[0].nll_gain, r.nll_gain);
            assert!(refused.report.checks[1].nll_gain.unwrap() < 0.);
            assert_eq!(
                refused.report.checks[1].trial.as_ref().unwrap().artifact_id,
                candidate.artifact_id()
            );
            plan.cases[1].protect_foils = true;
            assert!(origin
                .propose_continuation_nll_step(&[&prepared, &guard], &plan)
                .is_err());
            plan.cases.pop();
        }
        plan.cases[0].role_release = Some(CausalLmBoundRoleRelease {
            hold_steps: 0,
            fade_steps: 1,
            final_scale: 0.,
        });
        let muted = origin
            .propose_continuation_nll_step(&[&prepared], &plan)
            .unwrap();
        assert_eq!(
            muted.report.status,
            CausalLmPairedRoleCommonStatus::NoActiveGradient
        );
        assert!(muted.artifact.is_none());
        plan.cases[0].role_release = Some(release);
    }
}

#[test]
fn bound_role_checkpoint_admits_pending_eos_but_not_invalid_continuations() {
    use sha2::{Digest, Sha256};
    let m = attach(load(), SITE);
    let view = m
        .prepare_bound_role_readout(
            SITE,
            &IDS,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![1, 3],
            },
        )
        .unwrap();
    let make_artifact = |value| {
        NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&view],
            &[0.; 4],
            &[value; 8],
            0.,
            CausalLmRoleSite::Residual,
        )
        .unwrap()
    };
    let art = make_artifact(0.);
    let first = art
        .greedy_generator(&view, 3, &[])
        .unwrap()
        .step_token_id()
        .unwrap()
        .unwrap();
    let mut eos = art.greedy_generator(&view, 3, &[first]).unwrap();
    let (empty, pin) = eos.checkpoint_with_id().unwrap();
    assert_eq!(
        art.restore_generator(&view, empty.as_bytes(), &pin, vec![])
            .unwrap()
            .finish_reason(),
        None
    );
    eos.step().unwrap();
    let (saved, pin) = eos.checkpoint_with_id().unwrap();
    let mut from = art
        .restore_generator(&view, saved.as_bytes(), &pin, vec![])
        .unwrap();
    assert_eq!(from.generated_ids(), [first]);
    assert_eq!(from.evaluated_token_count(), IDS.len());
    assert_eq!(from.finish_reason(), Some("eos"));
    assert!(from.advance_ids(3).unwrap().is_empty());
    assert!(art
        .restore_generator(&view, saved.as_bytes(), &pin, IDS.to_vec())
        .is_err());
    assert!(make_artifact(0.125)
        .restore_generator(&view, saved.as_bytes(), &pin, vec![])
        .is_err());

    for (field, value, error) in [
        (
            "rng",
            serde_json::json!("other RNG"),
            "schema, RNG or artifact",
        ),
        (
            "generated_ids",
            serde_json::json!([first, first]),
            "continued after EOS",
        ),
        (
            "generated_ids",
            serde_json::json!([m.config.vocabulary]),
            "token history",
        ),
        (
            "frontier_id",
            serde_json::json!("wrong frontier"),
            "restored frontier",
        ),
    ] {
        let mut wire: serde_json::Value = serde_json::from_str(&saved).unwrap();
        wire[field] = value;
        let bytes = serde_json::to_vec(&wire).unwrap();
        let pin = format!("sha256:{:x}", Sha256::digest(&bytes));
        match art.restore_generator(&view, &bytes, &pin, vec![]) {
            Err(e) => assert!(e.to_string().contains(error), "{field}: {e}"),
            Ok(_) => panic!("accepted checkpoint with wrong {field}"),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn bound_role_checkpoint_file_publication_is_no_clobber_and_atomic_for_cursor() {
    use std::fs;
    let m = attach(load(), SITE);
    let view = m
        .prepare_bound_role_readout(
            SITE,
            &IDS,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![1, 3],
            },
        )
        .unwrap();
    let art = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&view],
        &[0.; 4],
        &[0.; 8],
        0.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let mut live = art.greedy_generator(&view, 3, &[]).unwrap();
    let before = live.checkpoint_with_id().unwrap();
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("race.json");
    let staged = live.prepare_checkpoint_interval(2, &path).unwrap();
    assert_eq!(staged.reports().len(), 2);
    assert!(!path.exists());
    fs::write(&path, b"winner").unwrap();
    assert!(staged.publish().is_err());
    assert_eq!(fs::read(&path).unwrap(), b"winner");
    assert_eq!(live.checkpoint_with_id().unwrap(), before);
    let path = d.path().join("next.json");
    let (reports, pin) = live.advance_to_checkpoint_new(2, &path).unwrap();
    assert_eq!(reports.len(), 2);
    let mut recovered = art
        .restore_generator(&view, &fs::read(path).unwrap(), &pin, vec![])
        .unwrap();
    assert_eq!(recovered.generated_ids(), live.generated_ids());
    assert_eq!(recovered.step().unwrap(), live.step().unwrap());
}

#[test]
fn bound_role_generation_matches_single_token_cache_queries_and_stops_without_append() {
    use st_core::inference::token_decoding::{greedy_token_id_f32, TokenDecodingConfig};
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let binding = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![0, 2],
    };
    let reserve = m.config.width + binding.axes.len() + 1;
    let cap = m.context_cache_values(IDS.len() + 2, CAP).unwrap() + reserve;
    let start = m
        .prepare_bound_role_readout(SITE, &IDS, cap, route, binding.clone())
        .unwrap();
    let role = [0.125, -0.25, 0.375, 0.5, -0.125, 0., 0.25, 0.375];
    for site in [
        CausalLmRoleSite::History,
        CausalLmRoleSite::Residual,
        CausalLmRoleSite::Normalized,
    ] {
        let artifact =
            NativeCausalLmBoundRoleArtifact::from_readouts(&[&start], &[0.125; 4], &role, 4., site)
                .unwrap();
        let mut reference = start.clone();
        let mut want = Vec::new();
        for _ in 0..3 {
            if let Some((id, _, _)) = want.last() {
                reference = reference.with_suffix(&[*id]).unwrap();
            }
            let scores = artifact.role_logits(&reference).unwrap();
            let id = greedy_token_id_f32(&scores, &[], &TokenDecodingConfig::default()).unwrap();
            want.push((id, f64::from(scores[id]), reference.cache_values()));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            decoder::work_counts::take();
            decoder::work_counts::take_suffixes();
        }
        let mut cursor = artifact.greedy_generator(&start, 3, &[]).unwrap();
        assert_eq!(cursor.artifact_id(), artifact.artifact_id());
        for (i, &(id, logit, cache)) in want.iter().enumerate() {
            let step = cursor.step().unwrap().unwrap();
            assert_eq!(step.step, i + 1);
            assert_eq!(step.token_id, id);
            assert_eq!(step.logit.to_bits(), logit.to_bits());
            assert_eq!(step.evaluated_tokens, IDS.len() + i);
            assert_eq!(cursor.cache_values(), cache);
        }
        assert!(cursor.finished());
        assert_eq!(cursor.finish_reason(), Some("length"));
        assert!(cursor.step().unwrap().is_none());
        assert!(cursor.advance_ids(1).unwrap().is_empty());
        assert_eq!(cursor.evaluated_token_count(), IDS.len() + 2);
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(decoder::work_counts::take_suffixes(), (2, 2));
            assert_eq!(decoder::work_counts::take(), [0, 0, 3]);
        }
        let mut chunk = artifact.greedy_generator(&start, 3, &[]).unwrap();
        assert!(chunk.advance_ids(0).is_err());
        assert!(chunk.generated_ids().is_empty());
        assert_eq!(chunk.step_token_id().unwrap(), Some(want[0].0));
        assert_eq!(chunk.advance_ids(3).unwrap(), [want[1].0, want[2].0]);
        assert_eq!(chunk.generated_ids(), cursor.generated_ids());
        let mut eos = artifact.greedy_generator(&start, 3, &[want[0].0]).unwrap();
        assert_eq!(eos.advance_ids(3).unwrap(), [want[0].0]);
        assert_eq!(eos.finish_reason(), Some("eos"));
        assert_eq!(eos.evaluated_token_count(), IDS.len());
        assert_eq!(eos.cache_values(), start.cache_values());
        assert!(artifact.greedy_generator(&start, 0, &[]).is_err());
        assert!(artifact.greedy_generator(&start, 4, &[]).is_err());
        assert!(artifact.greedy_generator(&start, 1, &[0, 0]).is_err());
        assert!(artifact
            .greedy_generator(&start, 1, &[m.config.vocabulary])
            .is_err());
        let no_room = m
            .prepare_bound_role_readout(SITE, &IDS, start.cache_values(), route, binding.clone())
            .unwrap();
        assert!(artifact.greedy_generator(&no_room, 1, &[]).is_ok());
        assert!(artifact.greedy_generator(&no_room, 2, &[]).is_err());
    }
}

#[test]
fn bound_origin_checks_host_arithmetic_before_scoring() {
    use sha2::{Digest, Sha256};
    let model = attach(load(), SITE);
    let readout = model
        .prepare_bound_role_readout(
            SITE,
            &IDS,
            CAP,
            CausalLmTokenCueRoute {
                position: 0,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![1, 3],
            },
        )
        .unwrap();
    let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&readout],
        &[0.25; 4],
        &[0.125; 8],
        1.,
        CausalLmRoleSite::Residual,
    )
    .unwrap();
    let wire = artifact.to_json().unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    artifact.validate_origin(&readout).unwrap();
    for (exp, gelu) in [(true, false), (false, true), (true, true)] {
        let mut foreign = wire.clone();
        if exp {
            foreign = foreign.replace(model.host_attention_exp(), "untrusted-exp");
        }
        if gelu {
            foreign = foreign.replace(model.host_gelu_tanh(), "untrusted-tanh");
        }
        let pin = format!("sha256:{:x}", Sha256::digest(foreign.as_bytes()));
        assert_ne!(pin, artifact.artifact_id());
        let other = NativeCausalLmBoundRoleArtifact::from_json(foreign.as_bytes(), &pin).unwrap();
        let why = other.validate_origin(&readout).unwrap_err().to_string();
        assert_eq!(why.contains("portable-host-attention-exp"), exp);
        assert_eq!(why.contains("portable-host-gelu"), gelu);
        assert!(!why.contains("untrusted"));
        assert_eq!(other.role_logits(&readout).unwrap_err().to_string(), why);
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
}

#[test]
fn f64_bound_artifact_and_cursor_restore_across_an_unused_warmed_pack() {
    use sha2::{Digest, Sha256};
    let m = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F64)
        .with_forward_readout_storage(CausalLmForwardStorage::Auto);
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let prep = || {
        m.prepare_bound_role_readout(
            SITE,
            &IDS,
            CAP,
            route,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![1, 3],
            },
        )
        .unwrap()
    };
    let cold = prep();
    let freeze = |r: &NativeCausalLmBoundRoleReadout| {
        NativeCausalLmBoundRoleArtifact::from_readouts(
            &[r],
            &[0.25; 4],
            &[0.125; 8],
            1.,
            CausalLmRoleSite::Residual,
        )
        .unwrap()
    };
    let artifact = freeze(&cold);
    let mut cursor = artifact
        .generator(
            &cold,
            IDS.to_vec(),
            CausalLmBoundRoleGenerationConfig {
                max_new_tokens: 2,
                eos_token_ids: vec![],
                seed: 17,
                decoding: Default::default(),
                role_release: None,
            },
        )
        .unwrap();
    cursor.step().unwrap();
    let (bytes, id) = cursor.checkpoint_with_id().unwrap();
    assert!(m.backward_head.get().is_none());
    let seed = Tensor::from_vec(1, m.config.vocabulary, vec![1.; m.config.vocabulary]).unwrap();
    m.vocabulary_head_pullback_as(&seed, CausalLmHeadPrecision::F64)
        .unwrap();
    assert!(m.backward_head.get().is_some());
    let warm = prep();
    assert_eq!(freeze(&warm).artifact_id(), artifact.artifact_id());
    assert_eq!(
        artifact.role_logits(&cold).unwrap(),
        artifact.role_logits(&warm).unwrap()
    );
    let mut resumed = artifact
        .restore_generator(&warm, bytes.as_bytes(), &id, IDS.to_vec())
        .unwrap();
    let expected = cursor.step().unwrap();
    assert_eq!(expected, resumed.step().unwrap());

    let pin = |s: &str| format!("sha256:{:x}", Sha256::digest(s.as_bytes()));
    let canonical = artifact.to_json().unwrap();
    let legacy = canonical.replace(
        r#""use_existing_pack":false"#,
        r#""use_existing_pack":true"#,
    );
    assert_ne!(canonical, legacy);
    let legacy_id = pin(&legacy);
    let restored =
        NativeCausalLmBoundRoleArtifact::from_json(legacy.as_bytes(), &legacy_id).unwrap();
    assert_eq!(restored.to_json().unwrap(), legacy);
    assert_eq!(restored.artifact_id(), legacy_id);
    assert!(
        NativeCausalLmBoundRoleArtifact::from_json(legacy.as_bytes(), artifact.artifact_id())
            .is_err()
    );
    let checkpoint = bytes.replace(artifact.artifact_id(), &legacy_id);
    assert_ne!(checkpoint, bytes);
    for view in [&cold, &warm] {
        restored.validate_origin(view).unwrap();
        let mut cursor = restored
            .restore_generator(view, checkpoint.as_bytes(), &pin(&checkpoint), IDS.to_vec())
            .unwrap();
        assert_eq!(cursor.step().unwrap(), expected);
    }
    let ambiguous = legacy.replace(
        r#""readout_accumulator":"f64""#,
        r#""readout_accumulator":"f32""#,
    );
    assert_ne!(ambiguous, legacy);
    let auto_transpose = ambiguous.replace(
        r#""use_existing_pack":true"#,
        r#""use_existing_pack":true,"pack_kind":"transpose""#,
    );
    let impossible_original = legacy.replace(
        r#""forward_storage":"auto""#,
        r#""forward_storage":"original_packed""#,
    );
    let false_panels = canonical.replace(
        r#""use_existing_pack":false"#,
        r#""use_existing_pack":false,"pack_kind":"panels""#,
    );
    for invalid in [
        ambiguous.as_str(),
        &auto_transpose,
        &impossible_original,
        &false_panels,
    ] {
        assert!(
            NativeCausalLmBoundRoleArtifact::from_json(invalid.as_bytes(), &pin(invalid)).is_err()
        );
    }
}

#[test]
fn frozen_bound_role_uses_exact_values_and_only_the_admitted_readouts() {
    let model = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F32)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let binding = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![0, 2, 1],
    };
    let ids = [2, 2, 7, 3, 9];
    let route = CausalLmTokenCueRoute {
        position: 0,
        positive_id: 2,
        negative_id: 5,
    };
    let read = |m: &NativeCausalLm, ids, selector| {
        m.prepare_bound_role_readout(SITE, ids, CAP, selector, binding.clone())
            .unwrap()
    };
    let a = read(&model, &ids, route);
    let b = read(&model, &[5, 5, 7, 3, 9], route);
    let next_route = CausalLmTokenCueRoute {
        position: 1,
        ..route
    };
    let c = read(&model, &[2, 2, 3, 7, 9], next_route);
    let d = read(&model, &[5, 5, 3, 7, 9], next_route);
    let pairs = [
        CausalLmBoundRolePair {
            first: &a,
            second: &b,
            tokens: [7, 3],
        },
        CausalLmBoundRolePair {
            first: &c,
            second: &d,
            tokens: [3, 7],
        },
    ];
    let role = [
        -0.,
        f32::from_bits(1),
        0.125,
        -0.375,
        0.,
        0.25,
        -0.5,
        0.,
        0.,
        0.,
        1.,
        0.,
    ];
    let shared = [0.25; 4];
    let site = CausalLmRoleSite::Residual;
    let gain = 16.;
    let make_origin = |pairs: &[CausalLmBoundRolePair<'_>]| {
        prepare_paired_bound_role_origin_with_route_policy(
            pairs,
            &shared,
            &role,
            gain,
            site,
            48,
            CausalLmBoundRoleRoutePolicy::PairLocal,
        )
        .unwrap()
    };
    let origin = make_origin(&pairs);
    let reversed = make_origin(&[pairs[1], pairs[0]]);
    let recovery = origin
        .prepare_recovery(CausalLmRoleDirectionFallback::None)
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    let artifact = origin.freeze_role(&role).unwrap();
    let no_training = NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&d, &c, &b, &a],
        &shared,
        &role,
        gain,
        site,
    )
    .unwrap();
    assert_eq!(artifact.artifact_id(), no_training.artifact_id());
    assert!(
        NativeCausalLmBoundRoleArtifact::from_readouts(&[], &shared, &role, gain, site,).is_err()
    );
    assert!(NativeCausalLmBoundRoleArtifact::from_readouts(
        &[&a; NativeCausalLmBoundRoleArtifact::MAX_READOUTS + 1],
        &shared,
        &role,
        gain,
        site,
    )
    .is_err());
    assert_eq!(
        artifact.artifact_id(),
        reversed.freeze_role(&role).unwrap().artifact_id()
    );
    assert_eq!(
        artifact.artifact_id(),
        recovery.freeze_role(&role).unwrap().artifact_id()
    );
    assert!(origin.freeze_role(&role[..11]).is_err());
    assert!(recovery.freeze_role(&[f32::NAN; 12]).is_err());
    let wire = artifact.to_json().unwrap();
    let id = artifact.artifact_id().to_owned();
    drop((origin, recovery, artifact));
    let restored = NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), &id).unwrap();
    assert_eq!(
        restored
            .role_parameters()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        role.map(f32::to_bits)
    );
    assert_eq!(restored.to_json().unwrap(), wire);
    assert!(NativeCausalLmBoundRoleArtifact::from_json(wire.as_bytes(), "untrusted").is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
    for readout in [&a, &b, &c, &d] {
        assert_eq!(
            restored.role_logits(readout).unwrap(),
            readout.role_logits(&shared, &role, gain, site).unwrap()
        );
    }
    let unknown = read(
        &model,
        &ids,
        CausalLmTokenCueRoute {
            position: 4,
            ..route
        },
    );
    let changed = read(
        &model.with_readout_accumulator(CausalLmReadoutAccumulator::F64),
        &ids,
        route,
    );
    let axes = model
        .prepare_bound_role_readout(
            SITE,
            &ids,
            CAP,
            route,
            CausalLmRoleBinding {
                axes: vec![0, 1, 2],
                ..binding
            },
        )
        .unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    for off_contract in [&unknown, &changed, &axes] {
        assert!(restored.validate_origin(off_contract).is_err());
        assert!(restored.role_logits(off_contract).is_err());
        assert!(restored.greedy_generator(off_contract, 1, &[]).is_err());
    }
    for mixed in [&changed, &axes] {
        assert!(NativeCausalLmBoundRoleArtifact::from_readouts(
            &[&a, mixed],
            &shared,
            &role,
            gain,
            site,
        )
        .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
}

#[test]
fn bound_role_prefix_binds_late_queries_without_replaying_shared_content() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let prefix = [1, 0, 7, 3];
    let binding = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![1, 0, 3],
    };
    let route = CausalLmTokenCueRoute {
        position: prefix.len() + 1,
        positive_id: 2,
        negative_id: 5,
    };
    let a_suffix = [4, route.positive_id, 9];
    let b_suffix = [4, route.negative_id, 9];
    let cap = model
        .context_cache_values(prefix.len() + a_suffix.len(), CAP)
        .unwrap()
        + model.config.width
        + binding.axes.len()
        + 1;
    let seed = model
        .prepare_bound_role_prefix(SITE, &prefix, cap, binding.clone())
        .unwrap();
    assert_eq!(seed.token_count(), prefix.len());
    let seed_values = seed.cache_values();
    let exact_seed_limit = seed_values + model.config.width + 1;
    assert!(model
        .prepare_bound_role_prefix(SITE, &prefix, exact_seed_limit - 1, binding.clone())
        .is_err());
    assert!(model
        .prepare_bound_role_prefix(SITE, &prefix, exact_seed_limit, binding.clone())
        .is_ok());
    let too_small = model
        .prepare_bound_role_prefix(SITE, &prefix, cap - 1, binding.clone())
        .unwrap();

    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take_suffixes();
    assert!(seed.bind_suffix(&[], route).is_err());
    assert!(seed
        .bind_suffix(&[4, model.config.vocabulary, 9], route)
        .is_err());
    assert!(seed
        .bind_suffix(&[model.config.vocabulary, 2, 9], route)
        .is_err());
    assert!(too_small.bind_suffix(&a_suffix, route).is_err());
    for position in [0, prefix.len() - 1, prefix.len() + a_suffix.len()] {
        assert!(seed
            .bind_suffix(&a_suffix, CausalLmTokenCueRoute { position, ..route })
            .is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));

    let a = seed.bind_suffix(&a_suffix, route).unwrap();
    let b = seed.bind_suffix(&b_suffix, route).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        decoder::work_counts::take_suffixes(),
        (2, a_suffix.len() + b_suffix.len())
    );
    let shared = [0.125, 0.5, -0.25, 0.625];
    let role = [
        0.25, -0.125, 0., 0.25, 0.125, 0., -0.25, 0.375, 0., 0.5, 0.125, -0.25,
    ];
    for (suffix, branch) in [(a_suffix, &a), (b_suffix, &b)] {
        let plain = model
            .prepare_bound_role_readout(
                SITE,
                &[prefix.as_slice(), &suffix].concat(),
                cap,
                route,
                binding.clone(),
            )
            .unwrap();
        assert_eq!(branch.features(), plain.features());
        assert_eq!(branch.features(), seed.features());
        assert_eq!(branch.cache_values(), cap);
        assert!(branch.with_suffix(&[0]).is_err());
        for site in [
            CausalLmRoleSite::History,
            CausalLmRoleSite::Residual,
            CausalLmRoleSite::Normalized,
        ] {
            close(
                &branch.role_logits(&shared, &role, 16., site).unwrap(),
                &plain.role_logits(&shared, &role, 16., site).unwrap(),
            );
        }
    }
    assert_eq!(seed.cache_values(), seed_values);
    assert_eq!(seed.token_count(), prefix.len());
    let origin = prepare_paired_bound_role_origin(
        &[CausalLmBoundRolePair {
            first: &a,
            second: &b,
            tokens: [7, 3],
        }],
        &shared,
        &role,
        16.,
        CausalLmRoleSite::Residual,
        24,
    )
    .unwrap();
    assert_eq!(origin.pair_count(), 1);
}

#[test]
fn reversing_bound_role_observations_reuses_the_prepared_readout() {
    let model =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let route = CausalLmTokenCueRoute {
        position: 5,
        positive_id: 2,
        negative_id: 5,
    };
    let binding = CausalLmRoleBinding {
        positions: [2, 3],
        axes: vec![1, 0, 3],
    };
    let reverse_binding = CausalLmRoleBinding {
        positions: [3, 2],
        axes: binding.axes.clone(),
    };
    let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for policy in [
        CausalLmReadoutAccumulator::F32,
        CausalLmReadoutAccumulator::F64,
    ] {
        let model = model.with_readout_accumulator(policy);
        for last in [3, 7] {
            let prefix = [1, 0, 7, last];
            let suffix = [4, route.positive_id, 9];
            let prepare = |binding| {
                model
                    .prepare_bound_role_prefix(SITE, &prefix, CAP, binding)
                    .unwrap()
                    .bind_suffix(&suffix, route)
                    .unwrap()
            };
            let original = prepare(binding.clone());
            let independent = prepare(reverse_binding.clone());
            #[cfg(not(target_arch = "wasm32"))]
            {
                decoder::work_counts::take();
                decoder::work_counts::take_suffixes();
                decoder::work_counts::take_cache_rows();
            }
            let reversed = original.reversed_binding().unwrap();
            let twice = reversed.reversed_binding().unwrap();
            assert_eq!(reversed.token_count(), original.token_count());
            assert_eq!(reversed.role_values(), original.role_values());
            assert_eq!(reversed.cache_values(), original.cache_values());
            assert_eq!(bits(reversed.features()), bits(independent.features()));
            assert_eq!(bits(twice.features()), bits(original.features()));
            if last == 7 {
                assert_eq!(bits(reversed.features()), vec![0; binding.axes.len()]);
            }
            let artifact = |readout: &NativeCausalLmBoundRoleReadout| {
                let artifact = NativeCausalLmBoundRoleArtifact::from_readouts(
                    &[readout],
                    &[0.25, -0.375, 0.125, 0.5],
                    &[0.125, -0.125, 0.25, -0.0625].repeat(binding.axes.len()),
                    1.,
                    CausalLmRoleSite::Normalized,
                )
                .unwrap();
                if last == 7 {
                    artifact
                } else {
                    artifact
                        .with_content_contrast(Some(CausalLmBoundRoleContentContrast {
                            space: CausalLmBoundRoleContentSpace::FullWidth,
                            radius: 0.5,
                        }))
                        .unwrap()
                }
            };
            let fwd = artifact(&original);
            let rev = artifact(&reversed);
            assert_eq!(fwd.to_json().unwrap(), artifact(&twice).to_json().unwrap());
            assert_ne!(fwd.artifact_id(), rev.artifact_id());
            assert_eq!(
                rev.to_json().unwrap(),
                artifact(&independent).to_json().unwrap()
            );
            assert!(fwd.role_logits(&reversed).is_err());
            assert!(rev.role_logits(&original).is_err());
            #[cfg(not(target_arch = "wasm32"))]
            {
                assert_eq!(decoder::work_counts::take(), [0, 0, 0]);
                assert_eq!(decoder::work_counts::take_suffixes(), (0, 0));
                assert_eq!(decoder::work_counts::take_cache_rows(), [0, 0]);
            }
            let check = |a, b| {
                assert_eq!(
                    bits(&rev.role_logits(a).unwrap()),
                    bits(&rev.role_logits(b).unwrap())
                );
            };
            check(&reversed, &independent);
            let more = [1];
            check(
                &reversed.with_suffix(&more).unwrap(),
                &independent.with_suffix(&more).unwrap(),
            );
            let continuation = CausalLmBoundRoleContinuationPlan {
                targets: vec![
                    CausalLmBoundRoleContinuationTarget {
                        token_id: 7,
                        foil_id: Some(3),
                    },
                    CausalLmBoundRoleContinuationTarget {
                        token_id: 4,
                        foil_id: None,
                    },
                ],
            };
            let a = reversed.prepare_continuation(&continuation).unwrap();
            let b = independent.prepare_continuation(&continuation).unwrap();
            assert_eq!(a.preparation_id(), b.preparation_id());
            assert_eq!(
                serde_json::to_string(&a.score(&rev, None).unwrap()).unwrap(),
                serde_json::to_string(&b.score(&rev, None).unwrap()).unwrap()
            );
        }
    }
}

#[test]
fn pair_local_routes_share_a_guard_without_relaxing_runtime_identity() {
    use CausalLmBoundRoleRoutePolicy::{BankWide, PairLocal};
    let model = attach(load(), SITE)
        .with_readout_accumulator(CausalLmReadoutAccumulator::F32)
        .with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let wide = model.with_readout_accumulator(CausalLmReadoutAccumulator::F64);
    let prepare = |m: &NativeCausalLm, position, marker, tokens: [usize; 2], axes| {
        m.prepare_bound_role_readout(
            SITE,
            &[marker, marker, tokens[0], 0, tokens[1], 9],
            CAP,
            CausalLmTokenCueRoute {
                position,
                positive_id: 2,
                negative_id: 5,
            },
            CausalLmRoleBinding {
                positions: [2, 4],
                axes,
            },
        )
        .unwrap()
    };
    let a = prepare(&model, 0, 2, [7, 3], vec![0, 1, 2, 3]);
    let b = prepare(&model, 0, 5, [7, 3], vec![0, 1, 2, 3]);
    let c = prepare(&model, 1, 2, [3, 7], vec![0, 1, 2, 3]);
    let d = prepare(&model, 1, 5, [3, 7], vec![0, 1, 2, 3]);
    let pair = CausalLmBoundRolePair {
        first: &a,
        second: &b,
        tokens: [7, 3],
    };
    let other = CausalLmBoundRolePair {
        first: &c,
        second: &d,
        tokens: [3, 7],
    };
    let bank = [pair, other];
    let shared = [0.25; 4];
    let role = [0.; 16];
    let site = CausalLmRoleSite::Normalized;
    let origin = |pairs: &[CausalLmBoundRolePair<'_>], policy| {
        prepare_paired_bound_role_origin_with_route_policy(
            pairs, &shared, &role, 16., site, 64, policy,
        )
    };

    let w = prepare(&wide, 1, 2, [3, 7], vec![0, 1, 2, 3]);
    let x = prepare(&wide, 1, 5, [3, 7], vec![0, 1, 2, 3]);
    let wrong_axes = prepare(&model, 1, 5, [3, 7], vec![3, 2, 1, 0]);
    #[cfg(not(target_arch = "wasm32"))]
    decoder::work_counts::take();
    assert!(origin(&bank, BankWide).is_err());
    for bad in [
        CausalLmBoundRolePair {
            second: &b,
            ..other
        },
        CausalLmBoundRolePair {
            first: &w,
            second: &x,
            ..other
        },
        CausalLmBoundRolePair {
            second: &wrong_axes,
            ..other
        },
        CausalLmBoundRolePair {
            tokens: [3, 3],
            ..other
        },
    ] {
        assert!(origin(&[pair, bad], PairLocal).is_err());
    }
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(decoder::work_counts::take(), [0, 0, 0]);

    let prepared = origin(&bank, PairLocal).unwrap();
    assert_eq!(prepared.route_policy(), PairLocal);
    assert_eq!(prepared.gradient_values(), 64);
    let recovery = prepared
        .prepare_recovery(CausalLmRoleDirectionFallback::None)
        .unwrap();
    drop(prepared);
    assert_eq!(recovery.route_policy(), PairLocal);
    let report = recovery.select_radius(&[1. / 16., 1. / 32.]).unwrap();
    let trial = &report.trials[report.selected_trial.unwrap()];
    for (p, check) in bank.iter().zip(&trial.checks) {
        let [i, j] = p.tokens;
        let [x, y] = [p.first, p.second].map(|r| {
            r.role_logits(&shared, &report.next_role, 16., site)
                .unwrap()
        });
        assert_eq!(
            check.trial_logits,
            Some([[x[i], x[j]], [y[j], y[i]]].map(|lane| lane.map(f64::from)))
        );
        assert!(check.margin_gains.unwrap().into_iter().all(|g| g > 0.));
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
