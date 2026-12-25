//! Private-device profiling of the same scheduled training step, not a second optimizer.
use super::*;
use crate::runtime::timestamps::{
    PassTimestampRecorder, PassTimestamps, TimestampErrorScopes, TimestampReadback,
    TimestampValidation,
};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug)]
struct ProfilePass {
    phase: &'static str,
    node: Option<usize>,
    part: usize,
    dispatches: usize,
    operand: Option<usize>,
}

fn forward_passes(backend: wgpu::Backend, stages: &[GraphStage]) -> Vec<ProfilePass> {
    let width = forward_stages_per_pass(backend, stages.len());
    stages
        .chunks(width)
        .enumerate()
        .map(|(part, chunk)| ProfilePass {
            phase: match chunk {
                [GraphStage::Linear { .. }] => "forward_dense",
                [GraphStage::Pointwise { .. } | GraphStage::ToposResonator { .. }] => {
                    "forward_pointwise"
                }
                [GraphStage::LayerNorm { .. }] => "forward_layer_norm",
                _ => "forward_mixed",
            },
            node: (chunk.len() == 1).then_some(part * width),
            part,
            // LayerNormKernels::encode_rows checks completion in the same pass.
            dispatches: chunk
                .iter()
                .map(|stage| match stage {
                    GraphStage::LayerNorm { .. } => 2,
                    GraphStage::Linear { .. }
                    | GraphStage::Pointwise { .. }
                    | GraphStage::ToposResonator { .. } => 1,
                })
                .sum(),
            operand: None,
        })
        .collect()
}

impl ResidentGraphTraining {
    fn profile_passes(&self, split_layer_norm: bool) -> Vec<ProfilePass> {
        let backend = self.adapter_info().backend;
        let mut passes = forward_passes(backend, self.definition.stages());
        let append = |passes: &mut Vec<ProfilePass>, phase, node, scheduled: &[Pass]| {
            for (part, chunk) in scheduled
                .chunks(dispatches_per_pass(backend, scheduled.len()))
                .enumerate()
            {
                passes.push(ProfilePass {
                    phase,
                    node,
                    part,
                    dispatches: chunk.len(),
                    operand: None,
                });
            }
        };
        append(&mut passes, "loss", None, &self.loss_passes);
        for (node, stage) in self.nodes.iter().enumerate().rev() {
            match stage {
                Node::Linear { backward, .. } => {
                    append(&mut passes, "dense_backward", Some(node), backward)
                }
                Node::Pointwise {
                    plan, workspace, ..
                } => {
                    for (operand, part) in plan.profile_passes(workspace) {
                        passes.push(ProfilePass {
                            phase: if operand.is_some() {
                                "pointwise_unbroadcast"
                            } else {
                                "pointwise_vjp"
                            },
                            node: Some(node),
                            part,
                            dispatches: 1,
                            operand,
                        });
                    }
                }
                Node::LayerNorm(_) if split_layer_norm => {
                    for (part, phase) in ["layer_norm_backward_input", "layer_norm_backward_affine"]
                        .into_iter()
                        .enumerate()
                    {
                        passes.push(ProfilePass {
                            phase,
                            node: Some(node),
                            part,
                            dispatches: 1,
                            operand: None,
                        });
                    }
                }
                Node::LayerNorm(_) => passes.push(ProfilePass {
                    phase: "layer_norm_backward",
                    node: Some(node),
                    part: 0,
                    dispatches: 2,
                    operand: None,
                }),
            }
        }
        append(&mut passes, "update", None, &self.update_passes);
        passes
    }
}

/// Timestamp-enabled runtime handles never escape this workspace. An unread,
/// cancelled or invalid profile blocks reuse instead of permitting an implicit retry.
pub struct ProfiledGraphTraining {
    inner: ResidentGraphTraining,
    pending: Option<Shared<AtomicBool>>,
}

impl ProfiledGraphTraining {
    pub async fn request(
        definition: GraphDefinition,
        policy: GraphGradientPolicy,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        let runtime =
            WgpuRuntime::request_profiled_headless("graph.training.private_profile").await?;
        let errors = TimestampErrorScopes::try_new(runtime.context().clone())?;
        let inner =
            ResidentGraphTraining::new(runtime, definition, policy, tile, kernel, accumulation);
        errors.finish().check().await?;
        Ok(Self {
            inner: inner?,
            pending: None,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn request_blocking(
        definition: GraphDefinition,
        policy: GraphGradientPolicy,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, TrainingError> {
        pollster::block_on(Self::request(
            definition,
            policy,
            tile,
            kernel,
            accumulation,
        ))
    }

    fn ready(&self) -> Result<(), TrainingError> {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| !p.load(Ordering::Acquire))
        {
            Err(TrainingError::PendingProfile)
        } else {
            Ok(())
        }
    }

    pub fn input_layout(&self) -> &NdLayout {
        self.inner.input_layout()
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.inner.output_layout()
    }
    pub fn gradient_policy(&self) -> GraphGradientPolicy {
        self.inner.gradient_policy()
    }
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        self.inner.adapter_info()
    }
    pub fn submitted_steps(&self) -> u64 {
        self.inner.submitted_steps()
    }
    pub fn batch_generation(&self) -> u64 {
        self.inner.batch_generation()
    }

    pub fn upload_batch(&mut self, input: &[f32], target: &[f32]) -> Result<(), TrainingError> {
        self.ready()?;
        self.inner.upload_batch(input, target)
    }

    /// Uninstrumented control on the same private timestamp-capable device.
    /// This remains an enqueue operation; read a guarded snapshot for acceptance.
    pub fn step(&mut self, rate: f32) -> Result<u64, TrainingError> {
        self.ready()?;
        self.inner.step(rate)
    }

    pub fn loss_snapshot(&self) -> Result<StepReadback, TrainingError> {
        self.ready()?;
        self.inner.loss_snapshot()
    }
    pub fn state_snapshot(&self) -> Result<GraphStateReadback, TrainingError> {
        self.ready()?;
        self.inner.state_snapshot()
    }
    pub fn parameter_snapshot(&self) -> Result<GraphParameterReadback, TrainingError> {
        self.ready()?;
        self.inner.parameter_snapshot()
    }

    /// Instrument existing passes, without splitting, fusing or removing work.
    /// Returned times exclude query resolution/readback and do not prove acceptance
    /// until read() validates both the GPU scopes and this attempt's loss/flags.
    pub fn step_profiled(&mut self, rate: f32) -> Result<GraphProfileReadback, TrainingError> {
        self.step_profiled_inner(rate, false)
    }

    /// Diagnostic-only LayerNorm dispatch timings. Splitting its backward
    /// compute pass changes the pass schedule; do not equate these durations
    /// with unsplit training throughput. Other stages retain their schedule.
    pub fn step_profiled_layer_norm_split(
        &mut self,
        rate: f32,
    ) -> Result<GraphProfileReadback, TrainingError> {
        self.step_profiled_inner(rate, true)
    }

    fn step_profiled_inner(
        &mut self,
        rate: f32,
        split_layer_norm: bool,
    ) -> Result<GraphProfileReadback, TrainingError> {
        self.ready()?;
        let attempt = self.inner.next_attempt(rate)?;
        let split_layer_norm = split_layer_norm
            && self
                .inner
                .nodes
                .iter()
                .any(|node| matches!(node, Node::LayerNorm(_)));
        let passes = self.inner.profile_passes(split_layer_norm);
        let context = self.inner.device.runtime().context();
        let errors = TimestampErrorScopes::try_new(context.clone())?;
        let recorder = PassTimestampRecorder::new(
            context.clone(),
            u32::try_from(passes.len()).map_err(|_| TrainingError::Overflow)?,
        )?;
        let mut encoder = context.device().create_command_encoder(&Default::default());
        let mut cursor = PassTimestampCursor::new(&recorder);
        self.inner
            .encode_step(&mut encoder, &mut cursor, split_layer_norm);
        cursor.finish();
        let loss = StepReadback {
            raw: readback::capture_into(
                context,
                &self.inner.loss_pool,
                &[&self.inner.loss, &self.inner.validation],
                &mut encoder,
            )?,
            stages: self.inner.stage_count() + 2,
            step: attempt,
            batch_generation: self.inner.batch_generation,
        };
        let checked = Shared::new(AtomicBool::new(false));
        self.pending = Some(checked.clone());
        self.inner.write_rate(rate);
        context.queue().submit(Some(encoder.finish()));
        let timestamps = DeferredTimestamps {
            recorder,
            validation: errors.finish(),
            context: context.clone(),
        };
        let direct_copy_bytes = self
            .inner
            .nodes
            .iter()
            .map(|node| match node {
                Node::Linear { .. } => 0,
                Node::Pointwise { plan, .. } => plan.direct_copy_bytes(),
                Node::LayerNorm(_) => 0,
            })
            .sum();
        self.inner.mark_step(attempt);
        Ok(GraphProfileReadback {
            timestamps,
            loss,
            checked,
            passes,
            step: attempt,
            batch_generation: self.inner.batch_generation,
            direct_copy_bytes,
            split_layer_norm,
        })
    }
}

/// Owning result of exactly one attempt; safe after profiler drop.
pub struct GraphProfileReadback {
    timestamps: DeferredTimestamps,
    loss: StepReadback,
    checked: Shared<AtomicBool>,
    passes: Vec<ProfilePass>,
    step: u64,
    batch_generation: u64,
    direct_copy_bytes: u64,
    split_layer_norm: bool,
}

struct DeferredTimestamps {
    recorder: PassTimestampRecorder,
    validation: TimestampValidation,
    context: runtime::WgpuContext,
}

fn resolve_timestamps(
    context: runtime::WgpuContext,
    recorder: PassTimestampRecorder,
) -> Result<TimestampReadback, TrainingError> {
    let errors = TimestampErrorScopes::try_new(context.clone())?;
    let mut encoder = context.device().create_command_encoder(&Default::default());
    let mut readback = recorder.resolve(&mut encoder);
    context.queue().submit(Some(encoder.finish()));
    readback.validate(errors.finish());
    Ok(readback)
}

impl DeferredTimestamps {
    // Metal may expose unwritten final-pass samples if queries are resolved in
    // the training command buffer. Wait for that submission, without changing
    // its pass/copy schedule; query resolution is diagnostic-only follow-up work.
    #[cfg(not(target_arch = "wasm32"))]
    fn read(self) -> Result<PassTimestamps, TrainingError> {
        runtime::submit_with_timeout(
            self.context.device(),
            self.context.queue(),
            std::iter::empty(),
            std::time::Duration::from_secs(30),
            "graph.profile.completion",
        )?;
        pollster::block_on(self.validation.check())?;
        Ok(resolve_timestamps(self.context, self.recorder)?.read()?)
    }

    #[cfg(target_arch = "wasm32")]
    async fn read_async(self) -> Result<PassTimestamps, TrainingError> {
        let (sender, receiver) = futures_channel::oneshot::channel();
        self.context.queue().on_submitted_work_done(move || {
            let _ = sender.send(());
        });
        receiver
            .await
            .map_err(|_| WgpuRuntimeError::SubmissionCallbackDisconnected {
                operation: "graph.profile.completion",
            })?;
        self.validation.check().await?;
        Ok(resolve_timestamps(self.context, self.recorder)?
            .read_async()
            .await?)
    }
}

fn release_after_guard(checked: &AtomicBool, loss: &Result<f32, TrainingError>) {
    // A decoded numerical rejection proves rollback and permits an explicit new
    // attempt. Mapping/validation failures leave the workspace quarantined.
    if loss.is_ok() || matches!(loss, Err(TrainingError::Rejected { .. })) {
        checked.store(true, Ordering::Release);
    }
}

impl GraphProfileReadback {
    pub fn submitted_step(&self) -> u64 {
        self.step
    }
    pub fn batch_generation(&self) -> u64 {
        self.batch_generation
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Result<GraphGpuProfile, TrainingError> {
        let timestamps = self.timestamps.read()?;
        let loss = self.loss.read();
        release_after_guard(&self.checked, &loss);
        Ok(GraphGpuProfile {
            timestamps,
            passes: self.passes,
            loss: loss?,
            step: self.step,
            batch_generation: self.batch_generation,
            direct_copy_bytes: self.direct_copy_bytes,
            split_layer_norm: self.split_layer_norm,
        })
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Result<GraphGpuProfile, TrainingError> {
        let timestamps = self.timestamps.read_async().await?;
        let loss = self.loss.read_async().await;
        release_after_guard(&self.checked, &loss);
        Ok(GraphGpuProfile {
            timestamps,
            passes: self.passes,
            loss: loss?,
            step: self.step,
            batch_generation: self.batch_generation,
            direct_copy_bytes: self.direct_copy_bytes,
            split_layer_norm: self.split_layer_norm,
        })
    }
}

#[derive(Clone, Debug)]
pub struct GraphGpuProfile {
    timestamps: PassTimestamps,
    passes: Vec<ProfilePass>,
    loss: f32,
    step: u64,
    batch_generation: u64,
    direct_copy_bytes: u64,
    split_layer_norm: bool,
}

impl GraphGpuProfile {
    pub fn loss(&self) -> f32 {
        self.loss
    }
    pub fn submitted_step(&self) -> u64 {
        self.step
    }
    pub fn batch_generation(&self) -> u64 {
        self.batch_generation
    }
    pub fn timestamps(&self) -> &PassTimestamps {
        &self.timestamps
    }

    /// Rust-owned client schema. Absolute ticks/counters are strings, not JS f64.
    pub fn report(&self) -> serde_json::Value {
        let mut totals = std::collections::BTreeMap::<&str, Option<f64>>::new();
        let mut zero_intervals = 0;
        let mut ambiguous_pairs = 0;
        let passes: Vec<_> = self.passes.iter().zip(&self.timestamps.passes).map(|(metadata, time)| {
            let ambiguous = time.start_tick == 0 && time.end_tick == 0;
            let total = totals.entry(metadata.phase).or_insert(Some(0.));
            if ambiguous {
                *total = None;
                ambiguous_pairs += 1;
            } else if let Some(total) = total {
                *total += time.elapsed_ns;
            }
            zero_intervals += usize::from(time.elapsed_ns == 0.);
            serde_json::json!({"phase":metadata.phase,"node":metadata.node,"part":metadata.part,
                "dispatches":metadata.dispatches,"operand":metadata.operand,
                "sample_status":if ambiguous {"ambiguous_zero_pair"} else {"observed"},
                "start_tick":time.start_tick.to_string(),"end_tick":time.end_tick.to_string(),"elapsed_ns":time.elapsed_ns})
        }).collect();
        let span = self
            .timestamps
            .passes
            .first()
            .zip(self.timestamps.passes.last())
            .filter(|_| ambiguous_pairs == 0)
            .and_then(|(first, last)| last.end_tick.checked_sub(first.start_tick))
            .map(|ticks| ticks as f64 * self.timestamps.timestamp_period_ns);
        let (pass_schedule, boundary) = if self.split_layer_norm {
            (
                "layer_norm_split",
                "Diagnostic LayerNorm input and affine dispatches are timed in separate compute passes on a private device. This changes the original pass schedule; durations are not unsplit training throughput. Other stages retain their pass grouping. Excludes uploads, CPU encoding, query resolve/readback and untimed copies from compute sums; GPU span includes inter-pass/copy gaps. Instrumentation may perturb execution and browser timestamps may quantize to zero.",
            )
        } else {
            (
                "original",
                "Diagnostic timestamps at existing compute-pass boundaries on a private device. No pass splitting; forward/dense-backward/update may each contain multiple dispatches. Excludes uploads, CPU encoding, query resolve/readback and untimed copies from compute sums; GPU span includes inter-pass/copy gaps. Instrumentation may perturb execution and browser timestamps may quantize to zero.",
            )
        };
        serde_json::json!({"schema":"spiraltorch.graph_training_gpu_profile.v1","instrumented":true,"accepted":true,
            "pass_schedule":pass_schedule,"boundary":boundary,
            "submitted_step":self.step.to_string(),"batch_generation":self.batch_generation.to_string(),"loss":self.loss,
            "timestamp_period_ns":self.timestamps.timestamp_period_ns,"zero_intervals":zero_intervals,"gpu_span_ns":span,
            "timing_complete":ambiguous_pairs == 0,"ambiguous_zero_pairs":ambiguous_pairs,
            "direct_vjp_copy_bytes":self.direct_copy_bytes.to_string(),"phase_totals_ns":totals,"passes":passes})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::timestamps::PassTimestamp;

    #[test]
    fn forward_profiles_count_row_checks_without_adding_passes() {
        let norm = |gain| GraphStage::LayerNorm {
            gain,
            bias: gain + 1,
            epsilon: 1e-5,
        };
        let dense = GraphStage::Linear {
            weight: 2,
            bias: 3,
            gelu: false,
        };
        let stages = [norm(0), dense, norm(4)];
        let metal = forward_passes(wgpu::Backend::Metal, &stages);
        assert_eq!(metal.len(), 1);
        assert_eq!(metal[0].phase, "forward_mixed");
        assert_eq!(metal[0].node, None);
        assert_eq!(metal[0].dispatches, 5);

        let web = forward_passes(wgpu::Backend::BrowserWebGpu, &stages);
        assert_eq!(web.len(), 3);
        for (i, (phase, count)) in [
            ("forward_layer_norm", 2),
            ("forward_dense", 1),
            ("forward_layer_norm", 2),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(web[i].phase, phase);
            assert_eq!(web[i].node, Some(i));
            assert_eq!(web[i].part, i);
            assert_eq!(web[i].dispatches, count);
        }
    }

    #[test]
    fn forward_profiles_keep_lowered_pointwise_stages_single_dispatch() {
        use st_kernel_contracts::{
            pointwise::{PointwiseChain, PointwiseStep},
            topos_resonator::ToposResonatorKernel,
        };

        let stages = [
            GraphStage::Pointwise {
                chain: PointwiseChain::new(1, vec![PointwiseStep::named("relu", None).unwrap()])
                    .unwrap(),
                parameters: vec![],
            },
            GraphStage::ToposResonator {
                gate: 0,
                kernel: ToposResonatorKernel::new(0.25, 1., 0., 4).unwrap(),
                max_volume: 1024,
            },
        ];
        let passes = forward_passes(wgpu::Backend::BrowserWebGpu, &stages);
        assert_eq!(passes.len(), 2);
        for pass in passes {
            assert_eq!(pass.phase, "forward_pointwise");
            assert_eq!(pass.dispatches, 1);
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn split_layer_norm_profile_preserves_state_and_labels() {
        if std::env::var_os("SPIRALTORCH_RUN_WGPU_TIMESTAMP_TESTS").is_none() {
            return;
        }
        let definition = GraphDefinition::new(
            NdLayout::contiguous(&[2, 3]).unwrap(),
            vec![GraphStage::LayerNorm {
                gain: 0,
                bias: 1,
                epsilon: 1e-5,
            }],
            vec![
                GraphParameter {
                    role: ParameterRole::Gain,
                    shape: vec![3],
                    values: vec![1.; 3],
                },
                GraphParameter {
                    role: ParameterRole::Bias,
                    shape: vec![3],
                    values: vec![0.; 3],
                },
            ],
        )
        .unwrap();
        let mut graph = ProfiledGraphTraining::request_blocking(
            definition,
            GraphGradientPolicy::Exact,
            MatmulTile::default(),
            MatmulKernel::Scalar,
            MatmulAccumulation::Sequential,
        )
        .unwrap();
        assert_ne!(graph.adapter_info().device_type, wgpu::DeviceType::Cpu);
        graph
            .upload_batch(&[-1., 0., 1., 2., 3., 4.], &[0.; 6])
            .unwrap();
        let original = graph.step_profiled(0.).unwrap().read().unwrap();
        let original_state = graph.state_snapshot().unwrap().read().unwrap();
        let split = graph
            .step_profiled_layer_norm_split(0.)
            .unwrap()
            .read()
            .unwrap();
        let split_state = graph.state_snapshot().unwrap().read().unwrap();
        let same_bits = |left: &[f32], right: &[f32]| {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        assert_eq!(original_state.loss.to_bits(), split_state.loss.to_bits());
        assert!(same_bits(
            &original_state.prediction,
            &split_state.prediction
        ));
        assert!(same_bits(
            &original_state.input_gradient,
            &split_state.input_gradient
        ));
        assert_eq!(
            original_state.raw_gradients.len(),
            split_state.raw_gradients.len()
        );
        for (left, right) in original_state
            .raw_gradients
            .iter()
            .zip(&split_state.raw_gradients)
        {
            assert!(same_bits(left, right));
        }
        assert_eq!(
            original_state.graph.parameters().len(),
            split_state.graph.parameters().len()
        );
        for (left, right) in original_state
            .graph
            .parameters()
            .iter()
            .zip(split_state.graph.parameters())
        {
            assert!(same_bits(&left.values, &right.values));
        }
        let original = original.report();
        let split = split.report();
        assert_eq!(original["pass_schedule"], "original");
        assert_eq!(split["pass_schedule"], "layer_norm_split");
        assert_eq!(original["timing_complete"], true);
        assert_eq!(split["timing_complete"], true);
        for report in [&original, &split] {
            assert_eq!(report["passes"][0]["phase"], "forward_layer_norm");
            assert_eq!(report["passes"][0]["dispatches"], 2);
        }
        assert_eq!(
            split["passes"].as_array().unwrap().len(),
            original["passes"].as_array().unwrap().len() + 1
        );
        for phase in ["layer_norm_backward_input", "layer_norm_backward_affine"] {
            assert_eq!(
                split["passes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|pass| pass["phase"] == phase)
                    .count(),
                1
            );
        }
    }

    #[test]
    fn report_preserves_integer_ticks_zero_intervals_and_real_pass_groups() {
        let tick = (1u64 << 60) + 1;
        let profile = GraphGpuProfile {
            timestamps: PassTimestamps {
                timestamp_period_ns: 2.,
                passes: vec![
                    PassTimestamp {
                        start_tick: tick,
                        end_tick: tick,
                        elapsed_ns: 0.,
                    },
                    PassTimestamp {
                        start_tick: tick + 5,
                        end_tick: tick + 8,
                        elapsed_ns: 6.,
                    },
                ],
            },
            passes: vec![
                ProfilePass {
                    phase: "forward_mixed",
                    node: None,
                    part: 0,
                    dispatches: 5,
                    operand: None,
                },
                ProfilePass {
                    phase: "update",
                    node: None,
                    part: 0,
                    dispatches: 3,
                    operand: None,
                },
            ],
            loss: 0.5,
            step: u64::MAX,
            batch_generation: tick,
            direct_copy_bytes: 16,
            split_layer_norm: false,
        };
        let report = profile.report();
        assert_eq!(report["zero_intervals"], 1);
        assert_eq!(report["submitted_step"], u64::MAX.to_string());
        assert_eq!(report["batch_generation"], tick.to_string());
        assert_eq!(report["passes"][0]["start_tick"], tick.to_string());
        assert_eq!(report["passes"][0]["dispatches"], 5);
        assert!(report["passes"][0]["node"].is_null());
        assert_eq!(report["phase_totals_ns"]["forward_mixed"], 0.);
        assert_eq!(report["phase_totals_ns"]["update"], 6.);
        assert_eq!(report["gpu_span_ns"], 16.);
        assert_eq!(report["timing_complete"], true);
        assert_eq!(report["pass_schedule"], "original");
        let mut split = profile.clone();
        split.split_layer_norm = true;
        let split_report = split.report();
        assert_eq!(split_report["pass_schedule"], "layer_norm_split");
        assert!(split_report["boundary"]
            .as_str()
            .unwrap()
            .contains("changes the original pass schedule"));
        let mut unknown = profile;
        unknown.timestamps.passes[1] = PassTimestamp {
            start_tick: 0,
            end_tick: 0,
            elapsed_ns: 0.,
        };
        let report = unknown.report();
        assert_eq!(report["timing_complete"], false);
        assert_eq!(report["ambiguous_zero_pairs"], 1);
        assert!(report["phase_totals_ns"]["update"].is_null());
        assert!(report["gpu_span_ns"].is_null());
    }

    #[test]
    fn only_checked_acceptance_or_rollback_unblocks_a_profile() {
        for (loss, ready) in [
            (Ok(1.), true),
            (Err(TrainingError::Rejected { stage: 2, flags: 1 }), true),
            (Err(TrainingError::InvalidReadback), false),
            (
                Err(TrainingError::Runtime(
                    WgpuRuntimeError::InvalidTimestamps {
                        message: "failure".into(),
                    },
                )),
                false,
            ),
        ] {
            let checked = AtomicBool::new(false);
            release_after_guard(&checked, &loss);
            assert_eq!(checked.load(Ordering::Acquire), ready);
        }
    }
}
