use super::*;

fn device() -> Option<TensorDevice> {
    let runtime = runtime::resident_test_runtime("tensor.ce.tests")?;
    Some(TensorDevice::new(runtime).unwrap())
}
fn read(tensor: &ResidentTensor) -> Vec<f32> {
    tensor.snapshot().unwrap().read().unwrap()
}
fn guarded(tensor: &ResidentTensor, words: &[u32]) -> ResidentTensor {
    let flags = runtime::upload_slice(
        tensor.device().runtime().context().device(),
        "test.ce.upstream",
        words,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )
    .unwrap();
    ResidentTensor {
        validation: Some(Shared::new(flags)),
        ..tensor.clone()
    }
}
fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (a - b).abs() <= 2e-6 + 2e-5 * b.abs(),
            "{a} != {b}"
        );
    }
}
#[test]
fn shader_parses_and_validates_without_a_runtime() {
    for shader in [classification_shader(), guard_shader()] {
        let module = naga::front::wgsl::parse_str(&shader).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
fn outstanding_loss_work_counts_logical_groups_not_grid_padding() {
    for (rows, labels) in [
        (0, 0),
        (1, 1),
        (29, 1),
        (30, 1),
        (31, 1),
        (32, 1),
        (256, 1),
        (257, 2),
        (513, 3),
        (65537, 257),
    ] {
        for reduction in [
            ClassReduction::None,
            ClassReduction::Sum,
            ClassReduction::Mean,
        ] {
            let pending = pending_validation(rows, reduction).unwrap();
            let visits = rows + labels + u32::from(reduction != ClassReduction::None);
            assert!(pending.len() <= rows.max(1) as usize);
            assert_eq!(pending[0] & INVALID_TENSOR_FLAG, 0);
            let masks = if visits < 32 {
                assert_eq!(pending.len(), 1);
                &pending[..]
            } else {
                assert_eq!(pending[0], visits.div_ceil(32));
                assert_eq!(pending.len(), 1 + pending[0] as usize);
                &pending[1..]
            };
            for bit in 0..masks.len() * 32 {
                assert_eq!(
                    masks[bit / 32] & (1 << (bit % 32)) != 0,
                    bit < visits as usize
                );
            }
        }
    }
    assert!(matches!(
        pending_validation(u32::MAX, ClassReduction::Mean),
        Err(TensorError::Limit(_))
    ));
}

#[test]
fn missing_classification_work_invalidates_both_zero_outputs() {
    let Some(device) = device() else { return };
    // One class: loss and gradient are genuinely zero. The last label is
    // ignored, so skipping its entire label group also leaves the mean intact.
    let x = device.upload(&[257, 1], &[0.; 257]).unwrap();
    let mut labels = [0.; 257];
    labels[256] = -100.;
    let y = device.upload(&[257], &labels).unwrap();
    for reduction in [
        ClassReduction::None,
        ClassReduction::Sum,
        ClassReduction::Mean,
    ] {
        let spec = CrossEntropySpec::new(reduction, -100, 0.).unwrap();
        let mut omissions: Vec<fn(&mut LossPasses)> = vec![
            |p| p.labels[0] -= 1,
            |p| p.rows[0] -= 1,
            |p| p.capture = false,
            |p| {
                p.labels[0] -= 1;
                p.rows[0] -= 1;
            },
        ];
        if reduction != ClassReduction::None {
            omissions.push(|p| p.reduce = false);
        }
        // Guard inheritance is now a required binding, not a skippable
        // copy. Exercise each pending input through the real binding path.
        let pending = [
            guarded(&x, &[INVALID_TENSOR_FLAG]).cross_entropy_with_logits(&y, spec),
            x.cross_entropy_with_logits(&guarded(&y, &[INVALID_TENSOR_FLAG]), spec),
        ];
        for result in pending.into_iter().chain(
            omissions
                .into_iter()
                .map(|omit| x.cross_entropy_with_passes(&y, spec, omit)),
        ) {
            let pair = result.unwrap();
            for tensor in [pair.value(), pair.prediction_gradient()] {
                assert!(matches!(
                    tensor.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ));
            }
        }
        let pair = x
            .cross_entropy_with_passes(&y, spec, |p| {
                p.labels[1] += 1;
                p.rows[1] += 1;
            })
            .unwrap();
        let len = if reduction == ClassReduction::None {
            257
        } else {
            1
        };
        assert_eq!(read(pair.value()), vec![0.; len]);
        assert_eq!(read(pair.prediction_gradient()), vec![0.; 257]);
    }
}

#[test]
fn rejected_loss_snapshot_keeps_original_ce_guard_order_after_drop() {
    use crate::resident_training::{parameters::ResidentParameters, TrainingError};
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 1], &[0.]).unwrap();
    let y = device.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    // The local visits in order are label group, row, reduction. Skipping
    // the row leaves bit one pending even though both outputs are zero.
    for (slot, word) in [2, INVALID_TENSOR_FLAG, INVALID_TENSOR_FLAG]
        .into_iter()
        .enumerate()
    {
        let snapshot = {
            let loss = match slot {
                0 => x.cross_entropy_with_passes(&y, spec, |p| p.rows[0] = 0),
                1 => guarded(&x, &[word]).cross_entropy_with_logits(&y, spec),
                _ => x.cross_entropy_with_logits(&guarded(&y, &[word]), spec),
            }
            .unwrap();
            let mut owner = ResidentParameters::new(vec![x.clone()]).unwrap();
            let grads = owner
                .snapshot()
                .bind_gradients(vec![loss.prediction_gradient().clone()])
                .unwrap();
            owner
                .sgd(&grads, 0.)
                .unwrap()
                .snapshot_with_loss(&loss)
                .unwrap()
        };
        assert_eq!(snapshot.staging_buffer_count(), 1);
        let mut observed = None;
        let result = pollster::block_on(snapshot.read_observing_rejection(|s| observed = Some(s)));
        assert!(matches!(
            result,
            Err(TrainingError::Rejected {
                stage: 0,
                flags: INVALID_TENSOR_FLAG
            })
        ));
        let summary = observed.unwrap();
        assert!(summary.scalar_finite && !summary.scalar_guard_clear);
        let guards = summary.cross_entropy.unwrap();
        let mut expected = [0; 3];
        expected[slot] = word;
        assert_eq!([guards.local, guards.prediction, guards.target], expected);
    }
}

#[test]
fn publication_distinguishes_ordered_inputs_from_an_unwritten_capture() {
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 1], &[0.]).unwrap();
    let y = device.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    let shared = guarded(&x, &[8]);
    for (prediction, target, capture, expected) in [
        (guarded(&x, &[4]), guarded(&y, &[9]), true, [0, 4, 9]),
        (
            shared.clone(),
            shared.reshape(&[1]).unwrap(),
            true,
            [0, 8, 8],
        ),
        (
            guarded(&x, &[0, 1]),
            y.clone(),
            true,
            [0, INVALID_TENSOR_FLAG, 0],
        ),
        (
            x.clone(),
            guarded(&y, &[0, 0, 1]),
            true,
            [0, 0, INVALID_TENSOR_FLAG],
        ),
        (x, y, false, [u32::MAX; 3]),
    ] {
        let pair = prediction
            .cross_entropy_with_passes(&target, spec, |p| p.capture = capture)
            .unwrap();
        assert!(matches!(
            pair.prediction_gradient().snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
        let item = pair.into_cross_entropy_scalar().unwrap();
        let mut observed = None;
        let result = pollster::block_on(loss::CrossEntropyScalar::read_batch(&[item], |i| {
            observed = Some(i)
        }));
        assert!(matches!(result, Err(TensorError::NonFinite)));
        let issue = observed.unwrap();
        assert_eq!(issue.guard, INVALID_TENSOR_FLAG);
        let g = issue.sources;
        assert_eq!([g.local, g.prediction, g.target], expected);
    }
}

#[test]
fn validation_batch_keeps_each_guard_after_dropping_the_loss_pair() {
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 2], &[0., 1.]).unwrap();
    let y = device.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    let good = x.cross_entropy_with_logits(&y, spec).unwrap();
    let expected = read(good.value());
    let mut items = vec![good.into_cross_entropy_scalar().unwrap()];
    let result = pollster::block_on(loss::CrossEntropyScalar::read_batch(&items, |_| panic!()));
    assert_eq!(result.unwrap(), expected);
    let bad = x
        .cross_entropy_with_logits(&guarded(&y, &[INVALID_TENSOR_FLAG]), spec)
        .unwrap();
    items.push(bad.into_cross_entropy_scalar().unwrap());
    let mut observed = None;
    let result = pollster::block_on(loss::CrossEntropyScalar::read_batch(&items, |i| {
        observed = Some(i)
    }));
    assert!(matches!(result, Err(TensorError::NonFinite)));
    let issue = observed.unwrap();
    assert_eq!(issue.index, 1);
    assert!(issue.scalar_finite);
    assert_eq!(issue.guard, INVALID_TENSOR_FLAG);
    assert_eq!(issue.sources.target, INVALID_TENSOR_FLAG);
    assert_eq!(issue.sources.prediction | issue.sources.local, 0);
    let mse = y.mean_squared_error(&y).unwrap();
    assert!(mse.into_cross_entropy_scalar().is_none());
    let rows = device.upload(&[2, 1], &[0.; 2]).unwrap();
    let labels = device.upload(&[2], &[0.; 2]).unwrap();
    let none = CrossEntropySpec::new(ClassReduction::None, -100, 0.).unwrap();
    let multiple = rows.cross_entropy_with_logits(&labels, none).unwrap();
    assert!(multiple.into_cross_entropy_scalar().is_none());
}

#[test]
fn repeated_classification_work_cannot_replace_the_tail() {
    let Some(device) = device() else { return };
    let x = device.upload(&[257, 1], &[0.; 257]).unwrap();
    for (labels, omit_tail) in [(true, true), (false, true), (true, false), (false, false)] {
        let mut targets = [0.; 257];
        if labels && omit_tail {
            // A skipped validation would hide this out-of-range class.
            targets[256] = 1.;
        }
        let y = device.upload(&[257], &targets).unwrap();
        let spec = CrossEntropySpec::new(ClassReduction::Sum, -100, 0.).unwrap();
        let pair = x
            .cross_entropy_with_passes(&y, spec, |p| {
                if labels {
                    p.labels[0] -= u32::from(omit_tail);
                    p.repeat_labels = true;
                } else {
                    p.rows[0] -= u32::from(omit_tail);
                    p.repeat_rows = true;
                }
            })
            .unwrap();
        for tensor in [pair.value(), pair.prediction_gradient()] {
            assert!(
                matches!(
                    tensor.snapshot().unwrap().read(),
                    Err(TensorError::NonFinite)
                ),
                "labels={labels}, omit_tail={omit_tail}"
            );
        }
    }
}

#[test]
fn completed_classification_does_not_clear_input_failures() {
    let Some(device) = device() else { return };
    let x = device.upload(&[1, 2], &[0., 0.]).unwrap();
    let y = device.upload(&[1], &[0.]).unwrap();
    let spec = CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap();
    let bad = |shape: &[usize], len| {
        let huge = device.upload(shape, &vec![f32::MAX; len]).unwrap();
        huge.add(&huge).unwrap()
    };
    for (prediction, target) in [(bad(&[1, 2], 2), y), (x, bad(&[1], 1))] {
        let pair = prediction.cross_entropy_with_logits(&target, spec).unwrap();
        for tensor in [pair.value(), pair.prediction_gradient()] {
            assert!(matches!(
                tensor.snapshot().unwrap().read(),
                Err(TensorError::NonFinite)
            ));
        }
    }
}

#[test]
fn reductions_smoothed_ignore_views_and_small_tails_stay_resident() {
    let Some(device) = device() else { return };
    let x = device
        .upload(&[3, 2, 4], &[0.; 24])
        .unwrap()
        .permute(&[1, 0, 2])
        .unwrap();
    let y = device
        .upload(&[2, 3], &[0., 1., -100., 2., -100., 3.])
        .unwrap();
    for reduction in [
        ClassReduction::None,
        ClassReduction::Sum,
        ClassReduction::Mean,
    ] {
        let pair = x
            .cross_entropy_with_logits(&y, CrossEntropySpec::new(reduction, -100, 0.2).unwrap())
            .unwrap();
        let d = if reduction == ClassReduction::Mean {
            4.
        } else {
            1.
        };
        let rows: Vec<_> = [1., 1., 0., 1., 0., 1.]
            .iter()
            .map(|v| v * 4f32.ln())
            .collect();
        close(
            &read(pair.value()),
            &if reduction == ClassReduction::None {
                rows
            } else {
                vec![4. * 4f32.ln() / d]
            },
        );
        let expected: Vec<_> = [0, 1, -100, 2, -100, 3]
            .iter()
            .flat_map(|&label| {
                (0..4).map(move |c| {
                    if label == -100 {
                        0.
                    } else {
                        (0.25 - 0.05 - if c == label { 0.8 } else { 0. }) / d
                    }
                })
            })
            .collect();
        close(&read(pair.prediction_gradient()), &expected);
    }
    let x = device.upload(&[1, 2], &[80., 0.]).unwrap();
    let pair = x
        .cross_entropy_with_logits(
            &device.upload(&[1], &[0.]).unwrap(),
            CrossEntropySpec::new(ClassReduction::Mean, -100, 0.).unwrap(),
        )
        .unwrap();
    let tail = (-80f64).exp() as f32;
    for (a, b) in read(pair.value())
        .into_iter()
        .chain(read(pair.prediction_gradient()))
        .zip([tail, -tail, tail])
    {
        assert!((a / b - 1.).abs() < 2e-5, "tiny tail {a} != {b}");
    }
}
#[test]
fn wide_normalized_losses_tiny_smoothing_and_whole_loss_guards() {
    let Some(device) = device() else { return };
    let spec = |r, i, s| CrossEntropySpec::new(r, i, s).unwrap();
    let x = device
        .upload(&[2, 2], &[f32::MAX, -f32::MAX, 0., 0.])
        .unwrap();
    let y = device.upload(&[2], &[1., 0.]).unwrap();
    let pair = x
        .cross_entropy_with_logits(&y, spec(ClassReduction::Mean, -100, 0.))
        .unwrap();
    close(
        &pair
            .value()
            .snapshot()
            .unwrap()
            .read()
            .expect("wide mean value"),
        &[f32::MAX],
    );
    close(&read(pair.prediction_gradient()), &[0.5, -0.5, -0.25, 0.25]);
    let overflow = x
        .cross_entropy_with_logits(&y, spec(ClassReduction::Sum, -100, 0.))
        .unwrap();
    let x = device.upload(&[1, 2], &[f32::MAX, -f32::MAX]).unwrap();
    let y = device.upload(&[1], &[0.]).unwrap();
    let tiny = x
        .cross_entropy_with_logits(&y, spec(ClassReduction::Mean, -100, 1e-40))
        .unwrap();
    close(
        &tiny
            .value()
            .snapshot()
            .unwrap()
            .read()
            .expect("tiny smoothing value"),
        &[(f64::from(f32::MAX) * 1e-40) as f32],
    );
    let mut failures = vec![overflow];
    for (label, ignore) in [
        (0.5, -100),
        (-2., -100),
        (2., -100),
        (i64::MAX as f32, i64::MAX),
        (16777216., 16777217),
        (-100., -100),
    ] {
        let target = device.upload(&[1], &[label]).unwrap();
        failures.push(
            x.cross_entropy_with_logits(&target, spec(ClassReduction::Mean, ignore, 0.))
                .unwrap(),
        );
    }
    let ignored = x
        .cross_entropy_with_logits(
            &device.upload(&[1], &[i64::MIN as f32]).unwrap(),
            spec(ClassReduction::Sum, i64::MIN, 0.),
        )
        .unwrap();
    close(&read(ignored.value()), &[0.]);
    close(&read(ignored.prediction_gradient()), &[0., 0.]);
    let retained = x
        .cross_entropy_with_logits(&y, spec(ClassReduction::Sum, -100, 1.))
        .unwrap();
    drop((device, x, y));
    for pair in failures {
        for t in [pair.value(), pair.prediction_gradient()] {
            assert!(t.snapshot().unwrap().read().is_err());
        }
    }
    close(
        &retained
            .value()
            .snapshot()
            .unwrap()
            .read()
            .expect("retained uniform value"),
        &[f32::MAX],
    );
}

#[test]
fn confident_class_loss_preserves_the_log1p_rounding_correction() {
    let Some(device) = device() else { return };
    // Cover both the small-tail approximation boundary and the cancellation
    // boundary of 1 + exp(-gap), including CI failures at gaps 12 and 6.0078125.
    let mut gaps: Vec<f32> = (0..=5632).map(|i| i as f32 / 256.).collect();
    for boundary in [64_f32.ln().to_bits(), 1024_f32.ln().to_bits()] {
        gaps.extend((boundary - 2..=boundary + 2).map(f32::from_bits));
    }
    let logits: Vec<_> = gaps.iter().flat_map(|&gap| [0., -gap]).collect();
    let x = device.upload(&[gaps.len(), 2], &logits).unwrap();
    let y = device.upload(&[gaps.len()], &vec![0.; gaps.len()]).unwrap();
    let pair = x
        .cross_entropy_with_logits(
            &y,
            CrossEntropySpec::new(ClassReduction::None, -100, 0.).unwrap(),
        )
        .unwrap();
    for (value, &gap) in read(pair.value()).into_iter().zip(&gaps) {
        let expected = (-f64::from(gap)).exp().ln_1p();
        let relative_error = (f64::from(value) / expected - 1.).abs();
        assert!(
            relative_error < 2e-5,
            "gap {gap}: loss {value}, expected {expected}, relative error {relative_error}"
        );
    }
}
