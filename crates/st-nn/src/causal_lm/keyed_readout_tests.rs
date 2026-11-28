use super::*;

const SITE: &str = "transformer.h.1.mlp";
const IDS: [usize; 6] = [2, 4, 6, 7, 3, 1];
const CAP: usize = 1024;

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
