//! Compare split schedules and a joined tail with a single block submission.
//! This is a synthetic equivalence test, not a replay of a historical failure.
use super::*;
use st_backend_wgpu::resident_tensor::attention::AttentionSpec;
use st_backend_wgpu::resident_training::graph::{ResidualAttentionGraphs, ResidualAttentionPass};
use st_kernel_contracts::classification::ClassReduction;

const MAX_NORM: f32 = 0.01;

mod bias;

#[derive(Clone, Copy, Debug)]
enum Route {
    Split,
    PlainEmbeddingSplit,
    PlainResidualSplit,
    BindOnly,
    ResidualOnly,
    SeparateProjection,
    JoinedTail,
    Production,
}

struct Control {
    route: Route,
    binds: usize,
    residuals: usize,
}

impl GraphSubmission for Control {
    fn embedding_sum(
        &mut self,
        token: &ResidentTensor,
        position: &ResidentTensor,
    ) -> Result<ResidentTensor, GpuTensorError> {
        // Compare with Split: same queues, bindings and block joins.
        if matches!(self.route, Route::PlainEmbeddingSplit) {
            token.add(position)
        } else {
            Joined.embedding_sum(token, position)
        }
    }

    fn bind(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError> {
        self.binds += 1;
        if matches!(
            self.route,
            Route::BindOnly | Route::SeparateProjection | Route::JoinedTail
        ) {
            Joined.bind(graph, input)
        } else {
            graph.set_input_tensor(input)?;
            graph.forward()
        }
    }

    fn block(
        &mut self,
        graphs: ResidualAttentionGraphs<'_>,
        input: &ResidentTensor,
        spec: AttentionSpec,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<ResidualAttentionPass, TrainingError> {
        let pre = self.bind(graphs.pre, input)?;
        let qkv = self.bind(graphs.qkv, pre.prediction())?;
        let heads = qkv.prediction().self_attention_heads(spec)?;
        let merged = heads[0].scaled_dot_attention_merged_heads(
            &heads[1],
            &heads[2],
            spec.scale(),
            spec.mask(),
            z_bias,
            pair_bias,
        )?;
        self.residuals += 1;
        let (projection, feed, prediction) = if matches!(self.route, Route::JoinedTail) {
            graphs
                .feed
                .forward_projected_residual(input, graphs.projection, &merged)?
        } else {
            let projected = self.bind(graphs.projection, &merged)?;
            let (feed, output) =
                if matches!(self.route, Route::ResidualOnly | Route::SeparateProjection) {
                    graphs
                        .feed
                        .forward_residual(input, projected.prediction())?
                } else {
                    // Hold the submission boundaries and input copies fixed
                    // while changing only the two residual kernels.
                    let join = if matches!(self.route, Route::PlainResidualSplit) {
                        ResidentTensor::add
                    } else {
                        ResidentTensor::residual_add
                    };
                    let skip = join(input, projected.prediction())?;
                    graphs.feed.set_input_tensor(&skip)?;
                    let feed = graphs.feed.forward()?;
                    let output = join(&skip, feed.prediction())?;
                    (feed, output)
                };
            (projected, feed, output)
        };
        Ok(ResidualAttentionPass {
            pre,
            qkv,
            heads,
            merged,
            projection,
            feed,
            prediction,
        })
    }
}

fn predict(
    model: &mut ResidentByteDecoder,
    route: Route,
    batch: &ResidentByteBatch,
    biases: Option<&[ByteDecoderBias<'_>]>,
) -> (ResidentByteDecoderForward, ResidentLoss) {
    let forward = if matches!(route, Route::Production) {
        match biases {
            Some(biases) => model.forward_with_external_biases(batch, biases),
            None => model.forward(batch),
        }
        .unwrap()
    } else {
        let mut control = Control {
            route,
            binds: 0,
            residuals: 0,
        };
        let defaults = [ByteDecoderBias::default(); 2];
        let tape = model
            .forward_scheduled(batch, biases.unwrap_or(&defaults), &mut control)
            .unwrap();
        // Geometry + head, then query, pre, QKV and optional separate projection per block.
        let per_block = if matches!(route, Route::JoinedTail) {
            3
        } else {
            4
        };
        assert_eq!((control.binds, control.residuals), (2 + per_block * 2, 2));
        tape
    };
    assert_eq!(forward.head.submitted_forward(), forward.submission);
    assert_eq!(forward.head.input_generation(), forward.submission);
    let loss = forward
        .next_byte_loss(CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap())
        .unwrap();
    (forward, loss)
}

// Only a fresh study evaluates revision zero. Its first training input must
// replace this binding without a parameter change or a backward pass.
fn initial_score(model: &mut ResidentByteDecoder, route: Route) -> u32 {
    let host = ByteLmBatch::from_windows(&[b"pqrs", b"stuv"]).unwrap();
    let batch = model.prepare_batch(&host).unwrap();
    let (forward, loss) = predict(model, route, &batch, None);
    assert_eq!((forward.submission, forward.parameter_revision()), (1, 0));
    let ce = read(loss.value()).unwrap()[0];
    assert!(valid_ce(ce));
    ce.to_bits()
}

fn step(
    model: &mut ResidentByteDecoder,
    route: Route,
    revision: u64,
    windows: &[&[u8]],
) -> (u32, ResidentByteDecoderForward, ResidentByteDecoderVjp) {
    let batch = model
        .prepare_batch(&ByteLmBatch::from_windows(windows).unwrap())
        .unwrap();
    let (forward, loss) = predict(model, route, &batch, None);
    assert_eq!(forward.parameter_revision(), revision - 1);
    let gradients = model
        .backward(&forward, loss.prediction_gradient())
        .unwrap();
    let ce = accept(model, revision, &loss, &gradients);
    (ce, forward, gradients)
}

fn accept(
    model: &mut ResidentByteDecoder,
    revision: u64,
    loss: &ResidentLoss,
    gradients: &ResidentByteDecoderVjp,
) -> u32 {
    let steps = vec![AdamWStep::new(0.005, 0.).unwrap(); model.parameter_layout().len()];
    let update = model
        .adamw_with_steps_clipped(gradients, &steps, GlobalNormClip::new(MAX_NORM).unwrap())
        .unwrap();
    let (accepted, ce) = update
        .snapshot_with_scalar(loss.value())
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(accepted, revision);
    assert!(valid_ce(ce));
    ce.to_bits()
}

struct Terminal {
    revision: u64,
    ce: u32,
    tensors: Vec<(String, Vec<u32>)>,
    checkpoint: String,
}

impl Terminal {
    fn check(&self, other: &Self, route: Route, restored: bool) {
        let arm = format!("{route:?}, restored={restored}, update={}", self.revision);
        assert_eq!(self.revision, other.revision, "{arm}");
        assert_eq!(self.tensors.len(), other.tensors.len(), "{arm}");
        for ((name, expected), (actual_name, actual)) in self.tensors.iter().zip(&other.tensors) {
            assert_eq!(name, actual_name, "{arm}");
            assert_eq!(expected.len(), actual.len(), "{arm} {name}");
            if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
                panic!(
                    "{arm}: {name} differs at word {i}: {:08x} vs {:08x}",
                    expected[i], actual[i]
                );
            }
        }
        assert_eq!(self.ce, other.ce, "{arm} CE");
        assert!(
            self.checkpoint == other.checkpoint,
            "{arm} final model or AdamW state differs"
        );
    }
}

fn second(model: &mut ResidentByteDecoder, route: Route, restored: bool) -> Terminal {
    let (ce, forward, gradients) = step(model, route, 2, &[b"bcab", b"yzyx"]);
    assert_eq!(forward.submission, if restored { 1 } else { 3 });
    capture(model, route, ce, &forward, &gradients)
}

fn capture(
    model: &ResidentByteDecoder,
    route: Route,
    ce: u32,
    forward: &ResidentByteDecoderForward,
    gradients: &ResidentByteDecoderVjp,
) -> Terminal {
    let revision = forward.parameter_revision() + 1;
    // All extra copies follow acceptance. Do not consult recycled graph scratch.
    let mut probes = Vec::new();
    for (i, block) in forward.blocks.iter().enumerate() {
        probes.push((
            format!("router.{i}"),
            forward.geometry_mixture_weights(i).unwrap(),
        ));
        probes.push((format!("bias.{i}"), forward.geometry_pair_bias(i).unwrap()));
        let (qkv, merged) = block.retained_heads();
        probes.push((format!("qkv.{i}"), qkv));
        if let Some(merged) = merged {
            probes.push((format!("merged.{i}"), merged));
        }
        for (site, tensor) in block.retained_test_predictions() {
            probes.push((format!("{site}.{i}"), tensor));
        }
    }
    probes.push(("logits".into(), forward.prediction()));
    probes.push((
        "embedding_vjp".into(),
        gradients.embedding_output_gradient(),
    ));
    for (name, tensor) in [
        ("blocks_vjp", gradients.block_stack_input_gradient()),
        ("geometry_vjp", gradients.geometry_input_gradient()),
        ("drive_vjp", gradients.geometry_drive_gradient()),
    ] {
        if let Some(tensor) = tensor {
            probes.push((name.into(), tensor));
        }
    }
    for (i, bias) in gradients.bias_gradients().iter().enumerate() {
        if let Some(z) = bias.z_bias() {
            probes.push((format!("z_vjp.{i}"), z));
        }
        if let Some(pair) = bias.geometry_pair_bias().or_else(|| bias.pair_bias()) {
            probes.push((format!("pair_vjp.{i}"), pair));
        }
    }
    let first_gradient = probes.len();
    for (i, tensor) in gradients.parameter_gradients().iter().enumerate() {
        probes.push((format!("parameter_vjp.{i}"), tensor));
    }
    let tensors: Vec<_> = probes.iter().map(|(_, t)| *t).collect();
    let values = model
        .tensor_device()
        .snapshot_many(&tensors)
        .unwrap()
        .read()
        .unwrap();
    assert_eq!(
        values.len(),
        first_gradient + model.parameter_layout().len()
    );
    let parameter_gradients = &values[first_gradient..];
    let queries = model
        .parameter_layout()
        .geometry()
        .unwrap()
        .query_projections();
    assert_eq!(queries.len(), 2);
    for range in queries {
        assert!(
            parameter_gradients[range.clone()]
                .iter()
                .flatten()
                .any(|&v| v != 0.),
            "{route:?}: inactive query projection"
        );
    }
    let norm_sq: f64 = parameter_gradients
        .iter()
        .flatten()
        .map(|&x| f64::from(x).powi(2))
        .sum();
    assert!(
        norm_sq > f64::from(MAX_NORM).powi(2),
        "{route:?}: inactive clip"
    );
    let tensors = probes
        .into_iter()
        .zip(values)
        .map(|((name, _), row)| (name, row.into_iter().map(f32::to_bits).collect()))
        .collect();
    let saved = model.checkpoint_snapshot().unwrap().read().unwrap();
    assert_eq!(saved.attempted_revision(), revision);
    assert!(saved
        .adamw_state()
        .unwrap()
        .slots
        .iter()
        .all(|slot| u64::from(slot.steps) == revision));
    Terminal {
        revision,
        ce,
        tensors,
        checkpoint: saved.to_json().unwrap(),
    }
}

#[test]
fn contextual_submission_matrix_preserves_clipped_adamw_and_resume() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let runtime = st_backend_wgpu::runtime::ensure_default_runtime_blocking("byte.submission")
        .unwrap()
        .0;
    assert_ne!(format!("{:?}", runtime.adapter_info().device_type), "Cpu");
    let plan = super::query_pullback::contextual_plan();
    let mut baseline: Option<([u32; 2], String, Terminal)> = None;
    for route in [
        Route::Split,
        Route::BindOnly,
        Route::ResidualOnly,
        Route::SeparateProjection,
        Route::JoinedTail,
        Route::Production,
        Route::PlainResidualSplit,
        Route::PlainEmbeddingSplit,
    ] {
        let mut live = plan.compile_training_wgpu(runtime.clone()).unwrap();
        live.enable_adamw(AdamWConfig::default()).unwrap();
        let initial = initial_score(&mut live, route);
        let first_ce = step(&mut live, route, 1, &[b"abac", b"xyxz"]).0;
        // Equal retention in every arm; no map of the checkpoint between updates.
        let first = live.retain_checkpoint().unwrap();
        let terminal = second(&mut live, route, false);
        let prefix = first.snapshot().unwrap().read().unwrap().to_json().unwrap();
        drop(live);
        if let Some((reference_ce, reference_prefix, reference)) = &baseline {
            assert_eq!(
                [initial, first_ce],
                *reference_ce,
                "{route:?} initial and first CE"
            );
            assert!(
                prefix == *reference_prefix,
                "{route:?} first model or AdamW state differs"
            );
            reference.check(&terminal, route, false);
        } else {
            baseline = Some(([initial, first_ce], prefix, terminal));
        }
        let (_, reference_prefix, reference) = baseline.as_ref().unwrap();
        let checkpoint = ByteDecoderCheckpoint::from_json(reference_prefix).unwrap();
        let mut restored = checkpoint.restore_wgpu(runtime.clone()).unwrap();
        reference.check(&second(&mut restored, route, true), route, true);
    }
}
