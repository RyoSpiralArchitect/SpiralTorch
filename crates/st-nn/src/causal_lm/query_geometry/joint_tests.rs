// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[path = "adamw_tests.rs"]
mod optimizer;

#[path = "self_bias_tests.rs"]
mod self_channel;

const WINDOWS: [usize; 10] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7];
const LABELS: [i64; 10] = [-100, -100, -100, -100, 6, -100, 5, -100, 3, 7];
const BASES: [QueryScoreBasis; 8] = [
    QueryScoreBasis::Metric,
    QueryScoreBasis::SignedCosine,
    QueryScoreBasis::SignedPoincare,
    QueryScoreBasis::SignedTangent,
    QueryScoreBasis::Axis(1),
    QueryScoreBasis::Energy,
    QueryScoreBasis::OddPoincare,
    QueryScoreBasis::OddPoincarePast,
];

fn objective(gate: &QueryGeometryRouter) -> f64 {
    let read = gate
        .forward(&[2, 4, 1, 8, 1, 5, 2, 3], [2, 4], false)
        .unwrap();
    let mut sum = 0.;
    for (row, id) in [(3, 6), (4, 5), (6, 3), (7, 7)] {
        let z = &read.logits.data()[row * 11..(row + 1) * 11];
        sum += z.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln() - f64::from(z[id]);
    }
    sum / 4.
}

#[test]
fn joint_vjp_matches_every_output_major_weight_and_preserves_gate_loss() {
    use AttentionValueRoute::*;
    for layer in 0..2 {
        for (index, basis) in BASES.into_iter().enumerate() {
            let m = gradient_model()
                .with_key_lag(CausalLmKeyLag { layer, lag: 1 })
                .unwrap();
            let m = value_read_gate::placed(
                &m,
                [Attention, Uniform, Fixed { position: 2 }][index % 3],
                0.7,
            );
            for energy in [true, false] {
                let build = |m: &NativeCausalLm| {
                    if energy {
                        m.query_energy(cfg(layer), vec![0.2, 1.3, -0.5, -0.8])
                    } else {
                        m.query_geometry(cfg(layer), PARAMS.to_vec())
                    }
                    .unwrap()
                    .with_score_basis(basis)
                    .unwrap()
                };
                let gate = build(&m);
                let joint = gate
                    .qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
                    .unwrap();
                let old = gate
                    .loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
                    .unwrap();
                assert_eq!(joint.target_tokens, 4);
                assert_eq!(joint.loss, old.loss);
                assert_eq!(joint.gradients(), old.gradients());
                assert_eq!(joint.raw_gain_gradient(), old.raw_gain_gradient());
                let at = |delta| {
                    objective(
                        &gate
                            .with_raw_gain(f64::from(cfg(layer).raw_gain) + delta)
                            .unwrap(),
                    )
                };
                let numeric = (at(0.01) - at(-0.01)) / 0.02;
                let analytic = joint.raw_gain_gradient();
                assert!(
                    (numeric - analytic).abs() < 1e-5 + 0.003 * numeric.abs(),
                    "{basis:?} energy={energy} gain {analytic} vs {numeric}"
                );
                assert!((objective(&gate) - f64::from(joint.loss)).abs() < 5e-7);
                let weights = gate.qkv_weights().unwrap();
                let g = joint.qkv_gradients().unwrap();
                assert_eq!(g.len(), 48);
                for (j, &value) in g.iter().enumerate() {
                    let evaluate = |eps: f32| {
                        let mut changed = m.clone();
                        let mut w = weights.to_vec();
                        w[j] += eps;
                        NativeCausalLmQkvAdamW::install_projection(&mut changed, layer, w).unwrap();
                        objective(&build(&changed))
                    };
                    let eps = 1. / 512.;
                    let fd = (evaluate(eps) - evaluate(-eps)) / (2. * f64::from(eps));
                    assert!(
                        (fd - f64::from(value)).abs() < 1e-4 + 0.005 * fd.abs(),
                        "layer {layer} {basis:?} energy {energy} coefficient {j}: {value} vs {fd}"
                    );
                }
            }
        }
    }
}

#[test]
fn zero_keys_isolate_the_query_route_and_joint_snapshots() {
    let mut model = gradient_model();
    let mut w = model.blocks[0].qkv.weight.as_slice().to_vec();
    w[16..32].fill(0.);
    NativeCausalLmQkvAdamW::install_projection(&mut model, 0, w.clone()).unwrap();
    let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let cache = gate.prefill(IDS[..2].to_vec(), 4096).unwrap();
    let joint = gate
        .qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
        .unwrap();
    let g = joint.qkv_gradients().unwrap();
    for part in g.chunks_exact(16) {
        assert!(part.iter().any(|v| v.abs() > 1e-6));
    }
    let only = joint.sgd_joint(0., 0.125).unwrap();
    assert_eq!(only.parameters(), gate.parameters());
    assert_ne!(only.qkv_weights().unwrap(), w);
    let frozen = joint.sgd_joint(0.125, 0.).unwrap();
    assert_eq!(frozen.parameters(), joint.sgd(0.125).unwrap().parameters());
    assert_eq!(frozen.qkv_weights().unwrap(), w);
    let updated = joint.sgd_joint(0.125, 0.125).unwrap();
    assert_eq!(updated.parameters(), frozen.parameters());
    assert_eq!(updated.qkv_weights().unwrap(), only.qkv_weights().unwrap());
    assert_eq!(gate.qkv_weights().unwrap(), w);
    assert!(objective(&updated) < objective(&gate));
    for (branch, root) in [
        (&gate, cache),
        (&updated, updated.prefill(IDS[..2].to_vec(), 4096).unwrap()),
    ] {
        let suffix = root.with_suffix(&IDS[2..]).unwrap();
        close(
            suffix.logit_values(),
            branch.forward(&IDS, [1, 6], true).unwrap().logits.data(),
        );
    }
}

#[test]
fn checkpoint_roundtrips_joint_and_gate_only_steps_with_exact_continuation() {
    let base = gradient_model()
        .with_key_lag(CausalLmKeyLag { layer: 1, lag: 1 })
        .unwrap();
    let adapted = base.with_lora(1, 1, 0.5).unwrap();
    let m = adapted
        .with_geometry(artifact(&base, "transformer.h.1.attn", 0.7))
        .unwrap();
    let unchanged = m.logits(&IDS, [1, 6], true).unwrap();
    for basis in BASES {
        for energy in [false, true] {
            let router = if energy {
                m.query_energy(cfg(1), vec![-0., 1., 0.25, -0.5])
            } else {
                m.query_geometry(cfg(1), PARAMS.to_vec())
            }
            .unwrap()
            .with_score_basis(basis)
            .unwrap();
            let loss = |r: &QueryGeometryRouter| {
                r.qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
                    .unwrap()
            };
            let initial = loss(&router);
            for trained in [
                initial.sgd(0.125).unwrap(),
                initial.sgd_joint(0.25, 0.125).unwrap(),
            ] {
                let (raw, id) = trained.checkpoint().unwrap();
                let loaded = m.restore_query_geometry(&raw, &id).unwrap();
                assert_eq!(loaded.checkpoint().unwrap(), (raw.clone(), id.clone()));
                assert_eq!(loaded.parameters(), trained.parameters());
                assert_eq!(
                    loaded.qkv_weights().unwrap(),
                    trained.qkv_weights().unwrap()
                );
                assert_eq!(loaded.score_basis(), basis);
                assert_eq!(loaded.uses_innovation_energy(), energy);
                assert_eq!(loaded.config().layer, 1);
                assert!(adapted.restore_query_geometry(&raw, &id).is_err());
                assert!(base.restore_query_geometry(&raw, &id).is_err());
                let (left, right) = (loss(&trained), loss(&loaded));
                assert!(left.merge(&right).is_err());
                assert_eq!(left.qkv_gradients(), right.qkv_gradients());
                assert_eq!(left.gradients(), right.gradients());
                let next =
                    |l: QueryGeometryLoss| l.sgd_joint(0.125, 0.25).unwrap().checkpoint().unwrap();
                assert_eq!(next(left), next(right));
                let cached = loaded
                    .prefill(IDS[..2].to_vec(), 4096)
                    .unwrap()
                    .with_suffix(&IDS[2..])
                    .unwrap();
                close(
                    cached.logit_values(),
                    trained.forward(&IDS, [1, 6], true).unwrap().logits.data(),
                );
            }
        }
    }
    assert_eq!(
        unchanged.data(),
        m.logits(&IDS, [1, 6], true).unwrap().data()
    );
}

#[test]
fn checkpoint_rechecks_owner_limits_and_structure_even_with_new_digest() {
    use sha2::{Digest, Sha256};
    let m = gradient_model();
    let cfg = QueryGeometryConfig {
        raw_gain: -0.,
        ..cfg(0)
    };
    let gate = m.query_geometry(cfg, PARAMS.to_vec()).unwrap();
    let (raw, id) = gate.checkpoint().unwrap();
    assert_eq!(
        m.restore_query_geometry(&raw, &id)
            .unwrap()
            .config()
            .raw_gain
            .to_bits(),
        (-0f32).to_bits()
    );
    assert!(m.restore_query_geometry(&raw, "bad").is_err());
    for other in [
        load(),
        m.with_key_lag(CausalLmKeyLag { layer: 0, lag: 1 }).unwrap(),
        m.with_readout_accumulator(CausalLmReadoutAccumulator::F32WideBackward),
        m.with_lora(0, 1, 0.5).unwrap(),
    ] {
        assert!(other.restore_query_geometry(&raw, &id).is_err());
    }
    let mut limited = m.clone();
    limited.limits.max_parameter_elements = 47;
    assert!(limited.restore_query_geometry(&raw, &id).is_err());
    let reject = |bytes: &[u8]| {
        let pin = format!("sha256:{:x}", Sha256::digest(bytes));
        assert!(m.restore_query_geometry(bytes, &pin).is_err());
    };
    let n = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    for k in [0, 1, 3, 4, 4 + n, raw.len() - 1] {
        reject(&raw[..k]);
    }
    reject(&[255; 4]);
    let mut tampered = raw.clone();
    tampered[4 + n] ^= 1;
    assert!(m.restore_query_geometry(&tampered, &id).is_err());
    for pos in [4 + n, raw.len() - 4] {
        let mut bad = raw.clone();
        bad[pos..pos + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        reject(&bad);
    }
    let mut extra = raw.clone();
    extra.push(0);
    reject(&extra);
    let header = std::str::from_utf8(&raw[4..4 + n]).unwrap();
    for h in [
        header.replace("metric", "axis:2"),
        header.replace("metric", "axis:01"),
        header.replace("qkv.v1", "qkv.v2"),
        header.replace("\"layer\":0", "\"layer\":2"),
        header.replace("\"energy\":false", "\"energy\":true"),
        header.replace(&(-0.75_f32).to_bits().to_string(), "0"),
        format!(" {header}"),
    ] {
        assert_ne!(h, header);
        let mut bad = (h.len() as u32).to_le_bytes().to_vec();
        bad.extend_from_slice(h.as_bytes());
        bad.extend_from_slice(&raw[4 + n..]);
        reject(&bad);
    }
}

#[test]
fn joint_accumulation_and_admission_are_explicit() {
    let mut model = gradient_model();
    let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let part = |i| {
        gate.qkv_loss_gradients(&WINDOWS[i..i + 5], [1, 5], Some(&LABELS[i..i + 5]))
            .unwrap()
    };
    let combined = part(0).merge(&part(5)).unwrap();
    let whole = gate
        .qkv_loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
        .unwrap();
    close(
        &combined.qkv_gradients().unwrap(),
        &whole.qkv_gradients().unwrap(),
    );
    let old = gate
        .loss_gradients(&WINDOWS, [2, 5], Some(&LABELS))
        .unwrap();
    assert!(old.qkv_gradients().is_none());
    assert!(old.sgd_joint(1., 0.).is_err());
    assert!(whole.merge(&old).is_err());
    assert!(whole
        .merge(
            &whole
                .sgd_joint(0., 0.125)
                .unwrap()
                .qkv_loss_gradients(&WINDOWS, [2, 5], None)
                .unwrap()
        )
        .is_err());
    for rate in [-0.1, f64::NAN, f64::INFINITY, 1e-100] {
        assert!(whole.sgd_joint(0., rate).is_err());
        assert!(whole.sgd_joint(rate, 0.).is_err());
    }
    model.limits.max_training_checkpoint_elements = 4 * 8 * 4;
    let limited = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    assert_eq!(limited.loss_input_count([2, 5], true).unwrap(), 10);
    assert!(limited.qkv_loss_input_count([2, 5], true).is_err());
    assert!(limited.qkv_loss_input_count([1, 1], false).is_err());
    assert!(limited
        .qkv_loss_input_count([usize::MAX, 2], false)
        .is_err());
}
