use super::*;

const SITE: &str = "transformer.h.1.mlp";
const IDS: [usize; 6] = [2, 4, 6, 7, 3, 1];
const CAP: usize = 1024;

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
