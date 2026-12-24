//! Tie an optional CE receipt to the producer, not just a matching shape.
use super::*;
use crate::resident_tensor::loss::ResidentLoss;
use crate::resident_training::parameters::{
    ResidentParameterScalarReadback, ResidentParameterUpdate,
};
use st_kernel_contracts::classification::CrossEntropySpec;

/// CE from a particular graph prediction. Keeps its guard and identity, not
/// the logits. Drop or unwrap it to release the prediction pool's reuse gate.
pub struct GraphCrossEntropy {
    loss: ResidentLoss,
    forward: Shared<ForwardIdentity>,
    prediction_guard: Shared<wgpu::Buffer>,
}

impl GraphForward {
    /// Like tensor CE, with the option to freeze this forward's guards in
    /// the optimizer receipt. No additional device work or mapping here.
    pub fn cross_entropy_with_logits(
        &self,
        target: &ResidentTensor,
        spec: CrossEntropySpec,
    ) -> Result<GraphCrossEntropy, TensorError> {
        Ok(GraphCrossEntropy {
            loss: self.prediction.cross_entropy_with_logits(target, spec)?,
            forward: self.identity.clone(),
            prediction_guard: self.prediction.shared_flags().clone(),
        })
    }
}

impl GraphCrossEntropy {
    pub fn loss(&self) -> &ResidentLoss {
        &self.loss
    }

    pub fn into_loss(self) -> ResidentLoss {
        self.loss
    }
}

impl ResidentGraphAutograd {
    /// Freeze the latest forward's validation prefix, its published guard,
    /// the scalar CE and the update in one submission. This is valid after
    /// backward, before the next forward or rebind. It does not prove which
    /// loss seeded the update. A validated rejection keeps its priority.
    pub fn snapshot_update_with_ce(
        &self,
        update: &ResidentParameterUpdate,
        ce: &GraphCrossEntropy,
    ) -> Result<ResidentParameterScalarReadback, TrainingError> {
        if !self
            .current
            .as_ref()
            .is_some_and(|id| Shared::ptr_eq(id, &ce.forward))
        {
            return Err(TrainingError::StaleForward);
        }
        update.snapshot_graph_loss(&ce.loss, &self.forward_validation, &ce.prediction_guard)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn ce_receipt_requires_its_own_latest_forward_and_survives_reuse() {
    use crate::resident_tensor::INVALID_TENSOR_FLAG;
    use crate::resident_training::parameters::ResidentParameters;
    use st_kernel_contracts::classification::ClassReduction;
    let Some(runtime) = runtime::resident_test_runtime("graph.ce.receipt") else {
        return;
    };
    let make = || {
        let spec = GraphDefinition::new(
            NdLayout::contiguous(&[1, 2]).unwrap(),
            vec![GraphStage::Linear {
                weight: 0,
                bias: 1,
                gelu: false,
            }],
            vec![
                GraphParameter {
                    role: ParameterRole::Weight,
                    shape: vec![2, 2],
                    values: vec![0.; 4],
                },
                GraphParameter {
                    role: ParameterRole::Bias,
                    shape: vec![2],
                    values: vec![0.; 2],
                },
            ],
        )
        .unwrap();
        let mut graph = ResidentGraphAutograd::new(
            runtime.clone(),
            spec,
            Default::default(),
            MatmulKernel::Scalar,
            Default::default(),
        )
        .unwrap();
        graph.upload(&[1., 2.]).unwrap();
        graph
    };
    let mut graph = make();
    let mut other = make();
    let device = graph.tensor_device().clone();
    let target = device.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    let forward = graph.forward().unwrap();
    let mut ce = forward.cross_entropy_with_logits(&target, spec).unwrap();
    let submit =
        |graph: &mut ResidentGraphAutograd, pass: &GraphForward, loss: &GraphCrossEntropy| {
            let gradients = graph
                .backward(pass, loss.loss().prediction_gradient())
                .unwrap();
            let mut owner =
                ResidentParameters::new(vec![device.upload(&[1, 2], &[0.; 2]).unwrap()]).unwrap();
            let grads = owner
                .snapshot()
                .bind_gradients(vec![gradients.input_gradient().clone()])
                .unwrap();
            owner.sgd(&grads, 0.).unwrap()
        };
    let update = submit(&mut graph, &forward, &ce);
    other.forward().unwrap();
    assert!(matches!(
        other.snapshot_update_with_ce(&update, &ce),
        Err(TrainingError::StaleForward)
    ));
    let snapshot = graph.snapshot_update_with_ce(&update, &ce).unwrap();
    assert_eq!(snapshot.staging_buffer_count(), 1);
    // Test-only substitution after CE. Rereading the CE slot instead of
    // the independent prediction word would incorrectly accept this receipt.
    let witness = Shared::new(
        runtime::upload_slice(
            runtime.context().device(),
            "test.graph.ce.witness",
            &[INVALID_TENSOR_FLAG],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .unwrap(),
    );
    ce.prediction_guard = witness.clone();
    let contradictory = graph.snapshot_update_with_ce(&update, &ce).unwrap();
    drop(forward);
    let second = graph.forward().unwrap();
    assert!(matches!(
        graph.snapshot_update_with_ce(&update, &ce),
        Err(TrainingError::StaleForward)
    ));
    drop((other, update, ce));

    // Out-of-vocabulary label: a clean forward, but the VJP scratch guard is
    // now invalid. Reading scratch instead of the prefix would blame the forward.
    let invalid = device.upload(&[1], &[2.]).unwrap();
    let mut bad_label = second.cross_entropy_with_logits(&invalid, spec).unwrap();
    let update = submit(&mut graph, &second, &bad_label);
    let rejected = graph.snapshot_update_with_ce(&update, &bad_label).unwrap();
    bad_label.prediction_guard = witness;
    let divergent = graph.snapshot_update_with_ce(&update, &bad_label).unwrap();
    let input = device.upload(&[1, 2], &[1., 2.]).unwrap();
    let poisoned = device
        .guard_together(&[&input, bad_label.loss().value()])
        .unwrap();
    drop((update, second, bad_label));

    // The opposite: identical finite inputs, but the forward now inherits
    // a failed producer. Reuse the workspace before mapping either receipt.
    let third = graph.forward_with_input(&poisoned[0]).unwrap();
    let inherited = third.cross_entropy_with_logits(&target, spec).unwrap();
    let update = submit(&mut graph, &third, &inherited);
    let upstream = graph.snapshot_update_with_ce(&update, &inherited).unwrap();
    use ForwardValueSource::{BoundInput, Tensor};
    let order = [
        Tensor(&input),
        Tensor(&poisoned[0]),
        Tensor(&input),
        BoundInput(&graph, &third),
        Tensor(&poisoned[0]),
        Tensor(&input),
        Tensor(third.prediction()),
    ];
    let words =
        pollster::block_on(ForwardValueSource::read_single_guards(&order, &[1, 2])).unwrap();
    let bad = INVALID_TENSOR_FLAG;
    assert_eq!(words, [0, bad, 0, bad, bad, 0, bad]);
    graph.forward_with_input(&input).unwrap();
    assert!(matches!(
        pollster::block_on(ForwardValueSource::read_single_guards(
            &[BoundInput(&graph, &third)],
            &[1, 2]
        )),
        Err(TrainingError::StaleForward)
    ));
    drop((graph, third, update, inherited));
    let (revision, value) = snapshot.read().unwrap();
    assert_eq!(revision, 1);
    assert!((value - std::f32::consts::LN_2).abs() < 1e-5);
    assert!(matches!(
        contradictory.read(),
        Err(TrainingError::InvalidReadback)
    ));
    for (receipt, local, prediction, witness) in [
        (rejected, INVALID_TENSOR_FLAG, 0, 0),
        (divergent, INVALID_TENSOR_FLAG, 0, INVALID_TENSOR_FLAG),
        (upstream, 0, INVALID_TENSOR_FLAG, INVALID_TENSOR_FLAG),
    ] {
        assert_eq!(receipt.staging_buffer_count(), 1);
        let mut observed = None;
        let result = pollster::block_on(receipt.read_observing_rejection(|r| observed = Some(r)));
        assert!(matches!(result, Err(TrainingError::Rejected { .. })));
        let summary = observed.unwrap();
        let ce = summary.cross_entropy.unwrap();
        assert_eq!([ce.local, ce.prediction, ce.target], [local, prediction, 0]);
        let g = summary.graph.unwrap();
        assert_eq!(g.stages, 1);
        assert_eq!(g.first_stage | g.later_stages, 0);
        assert_eq!(g.tail, [0, prediction, 0, 0]);
        assert_eq!(g.prediction, witness);
    }
}
