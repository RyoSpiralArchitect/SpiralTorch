//! Observe both updates separately. Unlike the ordinary matrix this keeps
//! merged heads and maps the first gradients before the next forward.
use super::super::query_pullback::{check_bias_vjp, score_offsets};
use super::*;

fn observed_step(
    model: &mut ResidentByteDecoder,
    route: Route,
    revision: u64,
    restored: bool,
) -> Terminal {
    let windows: &[&[u8]] = match revision {
        1 => &[b"abac", b"xyxz"],
        2 => &[b"bcab", b"yzyx"],
        _ => unreachable!(),
    };
    let batch = model
        .prepare_batch(&ByteLmBatch::from_windows(windows).unwrap())
        .unwrap();
    let (z, pair) = score_offsets(model.tensor_device());
    let biases = [Some(&pair), None].map(|pair_bias| ByteDecoderBias {
        z_bias: Some(&z),
        pair_bias,
    });
    for block in &mut model.blocks {
        block.retain_merged_for_test();
    }
    let (forward, loss) = predict(model, route, &batch, Some(&biases));
    assert_eq!(forward.submission, if restored { 1 } else { revision });
    assert_eq!(forward.parameter_revision(), revision - 1);
    assert!(forward
        .blocks
        .iter()
        .all(|b| b.retained_heads().1.is_some()));
    let gradients = model
        .backward_with_options(
            &forward,
            loss.prediction_gradient(),
            ByteDecoderBackwardOptions {
                retain_geometry_split: true,
                retain_geometry_pair_block: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
    let [first, second] = gradients.bias_gradients() else {
        panic!("expected two block gradients")
    };
    assert!(first.pair_bias().is_some() && first.geometry_pair_bias().is_none());
    assert!(second.pair_bias().is_none() && second.geometry_pair_bias().is_some());
    let ce = accept(model, revision, &loss, &gradients);
    let retained = capture(model, route, ce, &forward, &gradients);
    let words = |name: &str| {
        retained
            .tensors
            .iter()
            .find(|(key, _)| key == name)
            .unwrap()
            .1
            .as_slice()
    };
    for i in 0..2 {
        check_bias_vjp(
            words(&format!("z_vjp.{i}")),
            words(&format!("pair_vjp.{i}")),
        );
    }
    for name in ["blocks_vjp", "geometry_vjp", "drive_vjp"] {
        assert!(
            words(name).iter().any(|&v| f32::from_bits(v) != 0.),
            "{name}"
        );
    }
    retained
}

#[test]
fn selected_geometry_pair_matches_joined_tail_across_clipped_updates_and_resume() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let runtime = st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.pair_vjp")
        .unwrap()
        .0;
    assert_ne!(format!("{:?}", runtime.adapter_info().device_type), "Cpu");
    let plan = super::super::query_pullback::contextual_plan();
    let mut baseline: Option<(Terminal, Terminal)> = None;
    for route in [Route::JoinedTail, Route::Production] {
        let mut live = plan.compile_training_wgpu(runtime.clone()).unwrap();
        live.enable_adamw(AdamWConfig::default()).unwrap();
        let first = observed_step(&mut live, route, 1, false);
        let second = observed_step(&mut live, route, 2, false);
        drop(live);
        if let Some((prefix, terminal)) = &baseline {
            prefix.check(&first, route, false);
            terminal.check(&second, route, false);
        } else {
            baseline = Some((first, second));
        }
        let (prefix, terminal) = baseline.as_ref().unwrap();
        let mut restored = ByteDecoderCheckpoint::from_json(&prefix.checkpoint)
            .unwrap()
            .restore_wgpu(runtime.clone())
            .unwrap();
        terminal.check(&observed_step(&mut restored, route, 2, true), route, true);
    }
}
