//! Internal producers may carry pending words after a clean status word.
use super::*;
use crate::{
    resident_graph::ResidentGraph,
    resident_matmul::{MatmulAccumulation, MatmulKernel, MatmulTile},
    resident_training::{parameters::ResidentParameters, TrainingError},
};
use st_kernel_contracts::{
    adamw::{AdamWConfig, AdamWStep},
    classification::{ClassReduction, CrossEntropySpec},
    gradient_clip::GlobalNormClip,
    graph::{GraphDefinition, GraphStage},
    pointwise::{PointwiseChain, PointwiseExecution, PointwiseStep},
};

fn device() -> Option<TensorDevice> {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return None;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("tensor.update_guards").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    Some(TensorDevice::new(runtime).unwrap())
}

fn guarded(tensor: &ResidentTensor, last: u32) -> ResidentTensor {
    let flags = runtime::upload_slice(
        tensor.device().runtime().context().device(),
        "test.update_guards",
        &[0, 0, last],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )
    .unwrap();
    ResidentTensor {
        validation: Some(Shared::new(flags)),
        ..tensor.clone()
    }
}

fn invalid(tensor: &ResidentTensor) {
    assert!(matches!(
        tensor.snapshot().unwrap().read(),
        Err(TensorError::NonFinite)
    ));
}

#[test]
fn guard_only_packing_preserves_views_and_requires_submission() {
    let Some(d) = device() else { return };
    let gpu = d.runtime().context().device();
    let plain = d.upload(&[2, 2], &[1., 2., 3., 4.]).unwrap();
    let view = guarded(&plain, 0).permute(&[1, 0]).unwrap();
    let mut encoder = gpu.create_command_encoder(&Default::default());
    assert!(matches!(
        plain.single_guard_into(&mut encoder).unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
    let pending = view.single_guard_into(&mut encoder).unwrap();
    assert!(pending.shares_storage_with(&view));
    assert_eq!(pending.layout(), view.layout());
    assert_eq!(pending.flags().size(), 4);
    drop(encoder);
    invalid(&pending);
    let clean = guarded(&plain, 0).contiguous().unwrap();
    assert!(plain.shares_storage_with(&clean));
    assert_eq!(clean.snapshot().unwrap().read().unwrap(), [1., 2., 3., 4.]);
    invalid(&guarded(&plain, 1).contiguous().unwrap());
    assert_eq!(view.snapshot().unwrap().read().unwrap(), [1., 3., 2., 4.]);
}

#[test]
fn loss_and_seed_inherit_late_prediction_and_target_errors() {
    let Some(d) = device() else { return };
    let x = d.upload(&[1, 2], &[0., 0.]).unwrap();
    let y = d.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    for (a, b) in [(1, 0), (0, INVALID_TENSOR_FLAG)] {
        let prediction = guarded(&x, a);
        let ce = prediction
            .cross_entropy_with_logits(&guarded(&y, b), spec)
            .unwrap();
        let mse = prediction.mean_squared_error(&guarded(&x, b)).unwrap();
        for loss in [ce, mse] {
            invalid(loss.value());
            invalid(loss.prediction_gradient());
        }
    }
}

#[test]
fn strided_direct_and_fused_views_do_not_reuse_another_alias_guard() {
    let Some(d) = device() else { return };
    let x = d
        .upload(&[2, 2], &[1., 2., 3., 4.])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let bad = guarded(&x, 1);
    let chain = PointwiseChain::new(1, vec![PointwiseStep::named("relu", None).unwrap()]).unwrap();
    let plan =
        pointwise::PointwisePlan::new(d.clone(), chain.clone(), vec![x.layout().clone()]).unwrap();
    invalid(&plan.run(&[&bad], PointwiseExecution::Fused).unwrap());
    let vjp = pointwise::vjp::PointwiseVjpPlan::new(plan).unwrap();
    invalid(&vjp.run(&[&bad], &x).unwrap()[0]);
    invalid(&vjp.run(&[&x], &bad).unwrap()[0]);
    let stage = GraphStage::Pointwise {
        chain,
        parameters: vec![],
    };
    let definition = GraphDefinition::new(
        NdLayout::contiguous(&[2, 2]).unwrap(),
        vec![stage.clone(), stage],
        vec![],
    )
    .unwrap();
    let mut graph = ResidentGraph::new(
        d.runtime().clone(),
        definition,
        MatmulTile::default(),
        MatmulKernel::Scalar,
        MatmulAccumulation::Sequential,
    )
    .unwrap();
    for input in [&x, &bad, &x] {
        let out = graph.forward_tensor(input).unwrap();
        if std::ptr::eq(input, &bad) {
            invalid(&out);
        } else {
            assert_eq!(out.snapshot().unwrap().read().unwrap(), [1., 3., 2., 4.]);
        }
    }
}

#[test]
fn guarded_scalar_is_independent_of_the_update_and_uses_its_logical_offset() {
    let Some(d) = device() else { return };
    let x = d.upload(&[1], &[1.]).unwrap();
    let mut owner = ResidentParameters::new(vec![x.clone()]).unwrap();
    let g = owner.snapshot().bind_gradients(vec![x]).unwrap();
    let update = owner.sgd(&g, 0.125).unwrap();
    let scalar = d.upload(&[2], &[9., -2.]).unwrap().narrow(0, 1, 1).unwrap();
    for last in [0, 1, INVALID_TENSOR_FLAG] {
        let read = update
            .snapshot_with_scalar(&guarded(&scalar, last))
            .unwrap();
        assert_eq!(read.staging_buffer_count(), 1);
        if last == 0 {
            assert_eq!(read.read().unwrap(), (1, -2.));
        } else {
            assert!(matches!(
                read.read(),
                Err(TrainingError::Tensor(TensorError::NonFinite))
            ));
        }
    }
    assert_eq!(update.snapshot().unwrap().read().unwrap(), 1);
}

#[test]
fn frozen_late_error_rejects_clipped_update_before_scalar_and_preserves_state() {
    let Some(d) = device() else { return };
    let clip = GlobalNormClip::new(1.).unwrap();
    let x = d.upload(&[1], &[2.]).unwrap();
    let y = d.upload(&[1], &[-1.]).unwrap();
    let bad = guarded(&y, 1);
    for adamw in [false, true] {
        let mut owner = ResidentParameters::new(vec![x.clone(), y.clone()]).unwrap();
        if adamw {
            owner.enable_adamw(AdamWConfig::default()).unwrap();
        }
        let history =
            |p: &ResidentParameters| p.adamw_snapshot().unwrap().map(|s| s.read().unwrap());
        let before = history(&owner);
        let gradients = owner
            .snapshot()
            .bind_gradients(vec![x.clone(), bad.clone()])
            .unwrap();
        let update = if adamw {
            let steps = [
                AdamWStep::new(0.125, 0.).unwrap(),
                AdamWStep::new(0., 0.).unwrap(),
            ];
            owner.adamw_with_steps_clipped(&gradients, &steps, clip)
        } else {
            owner.sgd_with_rates_clipped(&gradients, &[0.125, 0.], clip)
        }
        .unwrap();
        assert!(matches!(
            update.snapshot_with_scalar(&bad).unwrap().read(),
            Err(TrainingError::Rejected {
                stage: 0,
                flags: INVALID_TENSOR_FLAG
            })
        ));
        assert_eq!(history(&owner), before);
        let snapshot = owner.snapshot();
        let weights: Vec<_> = snapshot.values().iter().collect();
        assert_eq!(
            d.snapshot_many(&weights).unwrap().read().unwrap(),
            [vec![2.], vec![-1.]]
        );
    }
}
