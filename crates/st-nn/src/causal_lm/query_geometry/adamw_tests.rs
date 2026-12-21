// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use sha2::{Digest, Sha256};
use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};

fn loss(router: &QueryGeometryRouter) -> QueryGeometryLoss {
    router
        .qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
        .unwrap()
}

#[test]
fn query_adamw_tracks_both_blocks_and_resumes_exactly() {
    let base = gradient_model()
        .with_key_lag(CausalLmKeyLag { layer: 1, lag: 1 })
        .unwrap();
    let m = base
        .with_lora(1, 1, 0.5)
        .unwrap()
        .with_geometry(artifact(&base, "transformer.h.1.attn", 0.7))
        .unwrap();
    let config = AdamWConfig::new(0.8, 0.95, 1e-5).unwrap();
    let gate = AdamWStep::new(0.01, 0.05).unwrap();
    let qkv = AdamWStep::new(0.007, 0.01).unwrap();
    let off = AdamWStep::new(0., 0.2).unwrap();
    for basis in BASES {
        for energy in [false, true] {
            let router = if energy {
                m.query_energy(cfg(1), vec![0.2, 1.3, -0.5, -0.8])
            } else {
                m.query_geometry(cfg(1), PARAMS.to_vec())
            }
            .unwrap()
            .with_score_basis(basis)
            .unwrap();
            let mut opt = router.adamw(config).unwrap();
            let original = opt.checkpoint().unwrap();
            let mut moments =
                vec![(0f32, 0f32); router.parameters().len() + router.qkv_weights().unwrap().len()];
            for (g, q, clocks, revision) in [
                (gate, qkv, [1, 1], 1),
                (gate, off, [2, 1], 2),
                (off, off, [2, 1], 2),
                (off, qkv, [2, 2], 3),
                (gate, qkv, [3, 3], 4),
            ] {
                let (packet, id) = opt.checkpoint().unwrap();
                let restored = m.restore_query_adamw(&packet, &id).unwrap();
                assert_eq!(restored.checkpoint().unwrap(), (packet.clone(), id.clone()));
                assert_eq!(restored.config(), config);
                assert!(base.restore_query_adamw(&packet, &id).is_err());
                let current = opt.router();
                let l = loss(current);
                assert!(restored.step(&l, g, q).is_err());
                let next = opt.step(&l, g, q).unwrap();
                let resumed = restored.step(&loss(restored.router()), g, q).unwrap();
                assert_eq!(opt.checkpoint().unwrap(), (packet.clone(), id));
                let (raw, pin) = next.checkpoint().unwrap();
                assert_eq!(resumed.checkpoint().unwrap(), (raw.clone(), pin));
                assert_eq!(next.steps(), clocks);
                assert_eq!(next.revision(), revision);
                if g.rate() == 0. && q.rate() == 0. {
                    assert_eq!(raw, packet);
                }
                // Check every value and moment against the scalar kernel,
                // independent of the trainer's slot layout and dispatch.
                let n = current.parameters().len();
                let grads = l.qkv_gradients().unwrap();
                let weights = current
                    .parameters()
                    .iter()
                    .chain(current.qkv_weights().unwrap());
                let after = next
                    .router()
                    .parameters()
                    .iter()
                    .chain(next.router().qkv_weights().unwrap());
                for (i, ((&old, &grad), &updated)) in weights
                    .zip(l.gradients().iter().chain(&grads))
                    .zip(after)
                    .enumerate()
                {
                    let block = usize::from(i >= n);
                    let (first, second) = moments[i];
                    let reference = [g, q][block]
                        .candidate(config, old, grad, first, second, opt.steps()[block])
                        .unwrap();
                    assert_eq!(updated.to_bits(), reference.value.to_bits());
                    moments[i] = (reference.first, reference.second);
                }
                let mut expected = Vec::new();
                for group in [&moments[..n], &moments[n..]] {
                    for v in group.iter().map(|v| v.0).chain(group.iter().map(|v| v.1)) {
                        expected.extend_from_slice(&v.to_le_bytes());
                    }
                }
                assert_eq!(&raw[raw.len() - expected.len()..], expected);
                opt = next;
            }
            assert_eq!(
                router.adamw(config).unwrap().checkpoint().unwrap(),
                original
            );
        }
    }
}

#[test]
fn query_adamw_rejects_stale_losses_and_stages_both_changes() {
    let m = gradient_model();
    let r = m.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let opt = r.adamw(AdamWConfig::default()).unwrap();
    let original = opt.checkpoint().unwrap();
    let part = |i| {
        r.qkv_loss_gradients(&WINDOWS[i..i + 5], [1, 5], Some(&LABELS[i..i + 5]))
            .unwrap()
    };
    let merged = part(0).merge(&part(5)).unwrap();
    let advance =
        |o: &QueryGeometryAdamW, l: &QueryGeometryLoss| o.step_from_f64(l, 0.1, 0.1, 0., 0.);
    let next = advance(&opt, &merged).unwrap();
    assert_eq!(next.steps(), [1, 1]);
    assert!(advance(&next, &merged).is_err());
    assert!(advance(&opt, &loss(&r.with_signed_source_energy())).is_err());
    assert!(advance(&opt, &r.loss_gradients(&WINDOWS, [2, 5], None).unwrap()).is_err());
    let mut changed = loss(&r);
    changed.target_tokens += 1;
    assert!(advance(&opt, &changed).is_err());
    // Gate arithmetic is valid but QKV decay overflows.
    assert!(opt
        .step_from_f64(&merged, 0.125, 2., 0., f64::from(f32::MAX))
        .is_err());
    for x in [-1., -1e-100, 1e-100, 1e-40, f64::NAN, f64::INFINITY] {
        assert!(r.adamw_from_f64(x, 0.9, 1e-5).is_err());
        assert!(opt.step_from_f64(&merged, 0., x, 0., 0.).is_err());
        assert!(opt.step_from_f64(&merged, 0., 0., x, 0.).is_err());
    }
    assert_eq!(opt.checkpoint().unwrap(), original);
}

#[test]
fn query_adamw_packet_checks_clocks_moments_and_bounds() {
    let m = gradient_model();
    let r = m.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let opt = r.adamw(AdamWConfig::default()).unwrap();
    let (packet, id) = opt.checkpoint().unwrap();
    let (model, model_id) = r.checkpoint().unwrap();
    assert!(m.restore_query_geometry(&packet, &id).is_err());
    assert!(m.restore_query_adamw(&model, &model_id).is_err());
    assert!(m.restore_query_adamw(&packet, &model_id).is_err());
    let restore =
        |data: &[u8]| m.restore_query_adamw(data, &format!("sha256:{:x}", Sha256::digest(data)));
    let put = |data: &mut [u8], i: usize, x: u32| data[i..i + 4].copy_from_slice(&x.to_le_bytes());
    let first = 40 + model.len();
    assert_eq!(&packet[40..first], model);
    for n in [0, 8, 39, 40, first, packet.len() - 1] {
        assert!(restore(&packet[..n]).is_err());
    }
    let mut extra = packet.clone();
    extra.push(0);
    assert!(restore(&extra).is_err());
    for (offset, word) in [
        (0, 0),
        (8, u32::MAX),
        (12, 1f32.to_bits()),
        (20, 0),
        (24, 1),
        (32, 1),
        (first, 1f32.to_bits()),
        (packet.len() - 4, (-0f32).to_bits()),
    ] {
        let mut bad = packet.clone();
        put(&mut bad, offset, word);
        assert!(restore(&bad).is_err());
    }
    let mut terminal = packet.clone();
    put(&mut terminal, 28, u32::MAX);
    put(&mut terminal, 32, u32::MAX);
    let old = restore(&terminal).unwrap();
    let l = loss(old.router());
    assert!(old.step_from_f64(&l, 0.1, 0.1, 0., 0.).is_err());
    let gate_only = old.step_from_f64(&l, 0.1, 0., 0., 0.).unwrap();
    assert_eq!(gate_only.steps(), [1, u32::MAX]);
    assert_eq!(gate_only.revision(), u64::from(u32::MAX) + 1);
    for v in [-1., f32::NAN, f32::INFINITY] {
        let mut bad = terminal.clone();
        put(&mut bad, packet.len() - 4, v.to_bits());
        assert!(restore(&bad).is_err());
    }
}
