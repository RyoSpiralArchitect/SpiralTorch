// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn atlas_replays_actual_models_and_attributes_only_enabled_columns() -> CausalLmResult<()> {
    for active in [
        [true; 3],
        [false, true, true],
        [true, false, false],
        [false; 3],
    ] {
        let base = model(1);
        let mut wave = adapted(&base, 1, false);
        wave.step_windows(&IDS, [2, 5], None, 0., 0.1, AdamWStep::new(0.01, 0.)?)?;
        let mut cfg = config();
        cfg.active = active;
        cfg.symbols.retain(|s| s.id < 6);
        let mut weights = wave.coefficients().to_vec();
        for (i, x) in weights.iter_mut().enumerate() {
            if !active[i % 3] {
                *x = 0.;
            }
        }
        let wave = NativeCausalLmWaveAttention::new(wave.qkv().clone(), cfg, Some(weights))?;
        let ids = &IDS[..5];
        let before = wave.checkpoint()?;
        let atlas = wave.probe_atlas(ids, 10, 7)?;
        assert_eq!(atlas.arms.len(), 1 << active.iter().filter(|&&b| b).count());
        assert_eq!(atlas.qkv_steps, 1);
        assert_eq!(
            atlas.arms[0].contrast,
            wave.qkv.model.next_token_contrast(ids, 10, 7)?
        );
        let zero = wave.qkv.model.next_token_logits(ids)?;
        for arm in &atlas.arms {
            let mut reference = wave.clone();
            for (i, x) in reference.weights.data_mut().iter_mut().enumerate() {
                if arm.mask & (1 << (i % 3)) == 0 {
                    *x = 0.;
                }
            }
            let actual = reference.logits(ids, [1, 5], true)?;
            assert_eq!(
                arm.contrast,
                NativeCausalLm::contrast_row(actual.data(), 5, 10, 7)
            );
            let distribution = |x: &Tensor| {
                let mut p: Vec<_> = x.data().iter().map(|&v| f64::from(v).exp()).collect();
                let z: f64 = p.iter().sum();
                p.iter_mut().for_each(|v| *v /= z);
                p
            };
            let distance = st_core::inference::concept_diffusion::compare_fisher_rao(
                &distribution(&zero),
                &distribution(&actual),
            )?
            .fisher_rao_distance;
            assert!((distance - arm.fisher_rao_from_zero).abs() < 1e-12);
        }
        // Independent permutation oracle, not the implementation's
        // weighting by subset size. Check each attribution, not just closure.
        let mut expected = [0.; 3];
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let mut mask = 0u8;
            let mut margin = atlas.arms()[0].contrast.target_minus_alternative;
            for j in order {
                if active[j] {
                    mask |= 1 << j;
                }
                let next = atlas
                    .arms()
                    .iter()
                    .find(|arm| arm.mask == mask)
                    .unwrap()
                    .contrast
                    .target_minus_alternative;
                expected[j] += (next - margin) / 6.;
                margin = next;
            }
        }
        for (observed, reference) in atlas.margin_contributions().into_iter().zip(expected) {
            assert!((observed - reference).abs() < 1e-12);
        }
        let last = atlas.arms.last().unwrap();
        let delta: f64 = atlas.margin_contributions.iter().sum();
        assert!((delta - last.margin_from_zero).abs() < 1e-12);
        for (i, &enabled) in active.iter().enumerate() {
            if !enabled {
                assert_eq!(atlas.margin_contributions[i], 0.);
            }
        }
        let swapped = wave.probe_atlas(ids, 7, 10)?;
        assert_eq!(
            swapped.margin_contributions,
            atlas.margin_contributions.map(|x| -x)
        );
        let frame = atlas.to_frame(3.)?;
        assert_eq!(frame.metrics.len(), 8);
        assert_eq!(
            frame.metric_value("wave_attention.margin_delta"),
            Some(delta as f32)
        );
        assert!(atlas.to_frame(0.).is_err());
        assert!(atlas.to_frame(1e-9).is_err());
        assert_eq!(
            atlas.to_frame(f64::from(f32::EPSILON))?.timestamp,
            f32::EPSILON
        );
        assert!(atlas.to_frame(f64::INFINITY).is_err());
        assert!(wave.probe_atlas(ids, 7, 7).is_err());
        assert!(wave.probe_atlas(&[], 3, 5).is_err());
        assert_eq!(before, wave.checkpoint()?);
    }
    Ok(())
}

#[test]
fn atlas_budgets_include_shared_prefix_once_and_each_suffix_readout() -> CausalLmResult<()> {
    let ids = &IDS[..5];
    for enabled in 0..=3 {
        let mut wave = adapted(&model(0), 1, true);
        wave.config.active = std::array::from_fn(|i| i < enabled);
        let arms = 1 << enabled;
        let pairs = (1 + arms) * 2 * ids.len() * ids.len();
        let logits = arms * 11;
        wave.qkv.model.limits.max_attention_pairs = pairs;
        wave.qkv.model.limits.max_logit_elements = logits;
        assert_eq!(wave.probe_atlas(ids, 7, 9)?.arms().len(), arms);
        wave.qkv.model.limits.max_attention_pairs -= 1;
        assert!(wave.probe_atlas(ids, 7, 9).is_err());
        wave.qkv.model.limits.max_attention_pairs = pairs;
        wave.qkv.model.limits.max_logit_elements -= 1;
        assert!(wave.probe_atlas(ids, 7, 9).is_err());
        assert_eq!(wave.logits(ids, [1, 5], true).is_ok(), arms > 1);
    }
    Ok(())
}

#[test]
fn indexed_contrast_differentiates_each_path_and_respects_the_clocks() -> CausalLmResult<()> {
    for policy in [
        CausalLmReadoutAccumulator::F32,
        CausalLmReadoutAccumulator::F32WideBackward,
        CausalLmReadoutAccumulator::F64,
    ] {
        let m = model(1).with_readout_accumulator(policy);
        let mut wave = adapted(&m, 0, false);
        let ids = &IDS[..5];
        for (target, alternative) in [(7, 10), (10, 7)] {
            let g = wave.indexed_gradients(ids, target, alternative)?;
            let probe = wave.probe_atlas(ids, target, alternative)?;
            assert_eq!(g.contrast, Some(probe.arms.last().unwrap().contrast));
            assert_eq!(g.target_tokens, 1);
            let loss = |w: &NativeCausalLmWaveAttention| -> CausalLmResult<f64> {
                let v = w.logits(ids, [1, 5], true)?;
                let a = f64::from(v.data()[target]).exp();
                let b = f64::from(v.data()[alternative]).exp();
                Ok(-(a / (a + b)).ln())
            };
            assert!((loss(&wave)? - f64::from(g.objective_loss)).abs() < 1e-6);
            for (geometry, grad, h) in [
                (true, g.geometry.data(), 1. / 64.),
                (false, g.qkv.data(), 0.005),
            ] {
                let mut peak = 0f64;
                for (i, &analytical) in grad.iter().enumerate() {
                    let at = |delta: f32| -> CausalLmResult<f64> {
                        let mut alt = wave.clone();
                        if geometry {
                            alt.weights.data_mut()[i] += delta;
                        } else {
                            let mut v = alt.qkv.weights().to_vec();
                            v[i] += delta;
                            alt.qkv.install(v)?;
                        }
                        loss(&alt)
                    };
                    let fd = (at(h)? - at(-h)?) / (2. * f64::from(h));
                    peak = peak.max(fd.abs());
                    assert!((fd - f64::from(analytical)).abs() < 1e-5 + 0.015*fd.abs(),
                        "{policy:?} {target} geometry={geometry} lane={i}, fd={fd} analytic={analytical}");
                }
                assert!(
                    peak > 1e-5,
                    "no signal {policy:?} {target} geometry={geometry} peak={peak}"
                );
            }
        }
        let fixed = AdamWStep::new(0., 0.)?;
        let step = AdamWStep::new(0.001, 0.)?;
        let before = wave.checkpoint()?;
        for (target, other) in [(3, 3), (4, 11), (usize::MAX, 0)] {
            assert!(wave.step_indexed(ids, target, other, 1., step).is_err());
            assert_eq!(before, wave.checkpoint()?);
        }
        let q = wave.qkv.checkpoint()?;
        let start = wave.indexed_gradients(ids, 10, 7)?;
        let report = wave.step_indexed(ids, 10, 7, 2., fixed)?;
        assert_eq!(start.contrast, report.contrast);
        assert_eq!((report.geometry_steps, report.qkv_steps), (1, 0));
        assert_eq!(wave.qkv.checkpoint()?, q);
        assert_ne!(before, wave.checkpoint()?);
        let (bytes, id) = wave.checkpoint()?;
        let mut resumed = NativeCausalLmWaveAttention::restore(&m, &bytes, &id)?;
        let coeff = wave.coefficients().to_vec();
        let report = wave.step_indexed(ids, 7, 10, 0., step)?;
        assert_eq!((report.geometry_steps, report.qkv_steps), (1, 1));
        assert_eq!(wave.coefficients(), coeff);
        resumed.step_indexed(ids, 7, 10, 0., step)?;
        assert_eq!(wave.checkpoint()?, resumed.checkpoint()?);
    }
    Ok(())
}
