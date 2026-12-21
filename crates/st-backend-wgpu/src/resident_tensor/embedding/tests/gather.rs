use super::*;

fn drop_last_store(store: &str) -> String {
    let source = shader_source();
    assert_eq!(source.matches(store).count(), 1);
    // Leave coverage, plan verification and the peer read intact.
    source.replace(store, &format!("if (i + 1u < params.len) {{ {store} }}"))
}

fn drop_last_pullback_lane() -> String {
    drop_last_store("expected_gradient[lane] = ~bits;\n        output[i] = bits;")
}

#[test]
fn gather_fault_injection_validates_without_a_device() {
    for source in [
        drop_last_store("output[i] = lookup(i);"),
        drop_last_store("output[i] = bits;"),
        drop_last_pullback_lane(),
    ] {
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

fn device() -> Option<TensorDevice> {
    let runtime = runtime::resident_test_runtime("embedding.gather")?;
    Some(TensorDevice::new(runtime).unwrap())
}

fn rejected(tensor: &ResidentTensor) {
    assert!(matches!(
        tensor.snapshot().unwrap().read(),
        Err(TensorError::NonFinite)
    ));
}

#[test]
fn missing_gather_store_invalidates_sum_and_table_pullback_on_real_gpu() {
    let Some(device) = device() else { return };
    let gpu = device.runtime().context().device();
    device
        .0
        .embedding
        .set(EmbeddingKernels::new(
            gpu,
            drop_last_store("output[i] = lookup(i);"),
        ))
        .unwrap();
    // Direct guard, multiword capture, odd tail with an inactive peer.
    for n in [16, 33, 257] {
        let ids = device
            .upload_embedding_indices(&[1, n], 2, &vec![1; n])
            .unwrap();
        let seed = device.upload(&[1, n, 1], &vec![1.; n]).unwrap();
        for value in [1., 0.] {
            let table = device.upload(&[2, 1], &[3., value]).unwrap();
            let tape = table.embedding(&ids).unwrap();
            let sum = tape.prediction().add(&seed).unwrap();
            let gradient = tape.backward(&seed).unwrap();
            if value != 0. {
                rejected(tape.prediction());
                rejected(&sum);
                rejected(&gradient);
            } else {
                // The omitted word would really be +0. The next tape must
                // not inherit the previous tape's error.
                assert_eq!(sum.snapshot().unwrap().read().unwrap(), vec![1.; n]);
                assert_eq!(gradient.snapshot().unwrap().read().unwrap(), [0., n as f32]);
            }
        }
    }
}

#[test]
fn missing_pullback_store_rejects_both_optimizers_on_real_gpu() {
    let Some(device) = device() else { return };
    let paired = TensorDevice::new(device.runtime().clone()).unwrap();
    check_missing_pullback(device, drop_last_store("output[i] = bits;"), false);
    check_missing_pullback(paired, drop_last_pullback_lane(), true);
}

fn check_missing_pullback(device: TensorDevice, shader: String, missing_witness: bool) {
    use crate::resident_training::{parameters::ResidentParameters, TrainingError};
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};

    let gpu = device.runtime().context().device();
    device
        .0
        .embedding
        .set(EmbeddingKernels::new(gpu, shader))
        .unwrap();
    for rows in [1, 33, 257, 8193] {
        let ids = device
            .upload_embedding_indices(&[1], rows, &[rows - 1])
            .unwrap();
        let table = device.upload(&[rows, 1], &vec![2.; rows]).unwrap();
        let tape = table.embedding(&ids).unwrap();
        let seed = device.upload(&[1, 1], &[1.]).unwrap();
        let grad = tape.backward(&seed).unwrap();
        if rows == 257 {
            // Each optimizer must reject the bad gradient without a host precheck.
            for adamw in [false, true] {
                let mut owner = ResidentParameters::new(vec![table.clone()]).unwrap();
                if adamw {
                    owner.enable_adamw(AdamWConfig::default()).unwrap();
                }
                let bound = owner.snapshot().bind_gradients(vec![grad.clone()]).unwrap();
                let update = if adamw {
                    owner.adamw(&bound, AdamWStep::new(0.125, 0.).unwrap())
                } else {
                    owner.sgd(&bound, 0.125)
                }
                .unwrap();
                assert!(matches!(
                    update.snapshot().unwrap().read(),
                    Err(TrainingError::Rejected { .. })
                ));
                assert_eq!(
                    owner.snapshot().values()[0]
                        .snapshot()
                        .unwrap()
                        .read()
                        .unwrap(),
                    vec![2.; rows]
                );
            }
        }
        rejected(&grad);
        assert_eq!(tape.prediction().snapshot().unwrap().read().unwrap(), [2.]);
        // A cancelling sum is distinguishable from a missing pair of writes
        // only if the reduction published a witness for the zero.
        let repeated = device
            .upload_embedding_indices(&[2], rows, &[rows - 1; 2])
            .unwrap();
        let cancel = device.upload(&[2, 1], &[1., -1.]).unwrap();
        let zero = table
            .embedding(&repeated)
            .unwrap()
            .backward(&cancel)
            .unwrap();
        if missing_witness {
            rejected(&zero);
        } else {
            assert_eq!(zero.snapshot().unwrap().read().unwrap(), vec![0.; rows]);
        }
    }
}

#[test]
fn large_plan_check_has_its_own_grid_and_only_three_bindings() {
    let mut limits = wgpu::Limits::default();
    assert_eq!(boundary_grid(256, &limits).unwrap(), None);
    assert_eq!(boundary_grid(257, &limits).unwrap(), Some([2, 1, 2]));
    assert_eq!(
        boundary_grid(1 << 20, &limits).unwrap(),
        Some([4096, 1, 4096])
    );
    limits.max_compute_workgroups_per_dimension = 2;
    assert_eq!(boundary_grid(513, &limits).unwrap(), Some([2, 2, 3]));
    assert_eq!(boundary_grid(1025, &limits).unwrap(), Some([2, 2, 4]));
    let source = shader_source();
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let entry = module
        .entry_points
        .iter()
        .position(|e| e.name == "validate_boundaries")
        .unwrap();
    let uses = info.get_entry_point(entry);
    let mut bindings: Vec<_> = module
        .global_variables
        .iter()
        .filter(|(h, _)| !uses[*h].is_empty())
        .map(|(_, v)| v.binding.as_ref().unwrap().binding)
        .collect();
    bindings.sort_unstable();
    assert_eq!(bindings, [1, 4, 5]);
}

#[test]
fn empty_row_boundaries_are_checked_even_outside_the_token_grid() {
    let Some(device) = device() else { return };
    let gpu = device.runtime().context().device();
    for rows in [3, 256, 257, 513, 8193] {
        let ids = device.upload_embedding_indices(&[1], rows, &[0]).unwrap();
        let table = device.upload(&[rows, 1], &vec![7.; rows]).unwrap();
        let seed = device.upload(&[1, 1], &[1.]).unwrap();
        let alias = ids.clone();
        let mut abandoned = gpu.create_command_encoder(&Default::default());
        encode_embedding(&mut abandoned, &ids, &table, seed.layout(), 1, None).unwrap();
        drop(abandoned);
        assert_eq!(alias.boundaries.get().is_some(), rows > 256);
        assert_eq!(
            table
                .embedding(&alias)
                .unwrap()
                .prediction()
                .snapshot()
                .unwrap()
                .read()
                .unwrap(),
            [7.]
        );
        // One token in row zero, then a descending boundary in the empty tail.
        let mut words = vec![1u32; rows + 3];
        words[0] = 0;
        words[1] = 0;
        words[rows] = 0;
        words[rows + 2] = 0;
        let bad = ResidentEmbeddingIndices {
            boundaries: Default::default(),
            transport: Shared::new(
                runtime::upload_slice(
                    gpu,
                    "embedding.test.empty_row",
                    &words,
                    wgpu::BufferUsages::STORAGE,
                )
                .unwrap(),
            ),
            ..ids
        };
        let tape = table.embedding(&bad).unwrap();
        rejected(tape.prediction());
        rejected(&tape.backward(&seed).unwrap());
        rejected(table.embedding(&bad.clone()).unwrap().prediction());
    }
}

#[test]
fn gather_and_reverse_grouping_must_agree_even_for_equal_rows_on_real_gpu() {
    let Some(device) = device() else { return };
    let gpu = device.runtime().context().device();
    let ids = device
        .upload_embedding_indices(&[3], 2, &[1, 0, 1])
        .unwrap();
    let table = device.upload(&[2, 1], &[7., 7.]).unwrap();
    let seed = device.upload(&[3, 1], &[1., 2., 4.]).unwrap();
    // Three IDs, three row boundaries, three grouped positions.
    for (word, replacement) in [(0, 0), (0, u32::MAX), (4, 2), (5, u32::MAX), (8, 0), (8, 3)] {
        let mut words = [1u32, 0, 1, 0, 1, 3, 1, 0, 2];
        words[word] = replacement;
        let bad = ResidentEmbeddingIndices {
            boundaries: Default::default(),
            transport: Shared::new(
                runtime::upload_slice(
                    gpu,
                    "embedding.test.plan",
                    &words,
                    wgpu::BufferUsages::STORAGE,
                )
                .unwrap(),
            ),
            ..ids.clone()
        };
        let tape = table.embedding(&bad).unwrap();
        rejected(tape.prediction());
        rejected(&tape.backward(&seed).unwrap());
    }
    let tape = table.embedding(&ids).unwrap();
    assert_eq!(
        tape.prediction().snapshot().unwrap().read().unwrap(),
        [7.; 3]
    );
    assert_eq!(
        tape.backward(&seed)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        [2., 5.]
    );
}
