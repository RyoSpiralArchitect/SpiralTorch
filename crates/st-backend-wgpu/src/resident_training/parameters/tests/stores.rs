use super::*;

#[test]
fn pending_commit_count_reserves_the_sticky_error_bit() {
    assert!(pending_commits(0).is_err());
    assert!(pending_commits(INVALID_TENSOR_FLAG as usize).is_err());
    assert!(pending_commits(usize::MAX).is_err());
    for n in [1, 2, 513, INVALID_TENSOR_FLAG - 1] {
        let initial = pending_commits(n as usize).unwrap();
        assert_eq!(initial, n);
        for completed in [0, n / 2, n] {
            let pending = initial - completed;
            assert_eq!(pending == 0, completed == n);
            assert_eq!(
                (pending | INVALID_TENSOR_FLAG) - pending,
                INVALID_TENSOR_FLAG
            );
        }
    }
}

#[test]
fn verify_store_scratch_before_creating_optimizer_pipelines() {
    for words in [1, 4] {
        let bytes = GROUP_SIZE as u32 * words * 4;
        let mut limits = wgpu::Limits {
            max_compute_workgroup_storage_size: bytes - 1,
            ..Default::default()
        };
        assert!(check_store_scratch(&limits, words).is_err());
        limits.max_compute_workgroup_storage_size = bytes;
        check_store_scratch(&limits, words).unwrap();
    }
}

#[test]
fn store_faults_override_numerical_rejection_even_with_a_matching_vote() {
    let done = PREPARED | COMMITTED;
    let submission = active_adamw(2, FIRST_EXHAUSTED);
    for error in [
        0,
        INVALID_TENSOR_FLAG,
        st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK,
    ] {
        // A prepare error is in the vote; a commit error appears afterwards.
        for voted in [0, STORE_MISMATCH] {
            let receipt = [
                done | error,
                done | STORE_MISMATCH,
                2,
                PREPARED | error | voted,
            ]
            .map(u32::to_le)
            .to_vec();
            assert!(matches!(
                ResidentParameterUpdateReadback::decode(&[receipt.clone(), vec![0]], &submission),
                Err(TrainingError::InvalidReadback)
            ));
            let scalar = [receipt, vec![1f32.to_bits().to_le()], vec![0], vec![0]];
            assert!(matches!(
                ResidentParameterScalarReadback::decode(&scalar, &submission, 1),
                Err(TrainingError::InvalidReadback)
            ));
        }
    }
}

// Skip the entire last candidate (including its workgroup witness) but
// keep barriers, the peer check and the workgroup's phase record intact.
pub(in super::super) fn omit_last_preparation(source: &str) -> String {
    let (prefix, body) = source.split_once("fn prepare(").unwrap();
    let (before, after) = body.split_once("if (i < p.len) {").unwrap();
    assert!(!before.contains("workgroupBarrier()"));
    format!(
        "{prefix}fn prepare({before}if (i < p.len && (p.index != 0u || i + 1u < p.len)) {{{after}"
    )
}

// Omit only the last logical write for tensor zero, never its phase witness.
pub(in super::super) fn omit(source: String, store: &str) -> String {
    assert_eq!(source.matches(store).count(), 1);
    source.replace(
        store,
        &format!("if (p.index != 0u || i + 1u < p.len) {{ {store} }}"),
    )
}

pub(in super::super) fn replace_pipeline(
    gpu: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: String,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let layout = gpu.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let module = gpu.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    gpu.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point,
        compilation_options: Default::default(),
    })
}

pub(in super::super) fn check_fault(
    update: &ResidentParameterUpdate,
    owner: &ResidentParameters,
    seed: &ResidentTensor,
) {
    let saved = owner.snapshot();
    let ids = owner
        .tensor_device()
        .upload_embedding_indices(&[1], 257, &[256])
        .unwrap();
    let lookup = saved.values()[0].embedding(&ids).unwrap();
    // The second parameter had no fault of its own, even during commit.
    let sibling = saved.values()[1].mul(seed).unwrap();
    assert!(matches!(
        update.snapshot().unwrap().read(),
        Err(TrainingError::InvalidReadback)
    ));
    assert!(matches!(
        update.snapshot_with_scalar(seed).unwrap().read(),
        Err(TrainingError::InvalidReadback)
    ));
    for t in [&saved.values()[0], lookup.prediction(), &sibling] {
        assert!(matches!(
            t.snapshot().unwrap().read(),
            Err(TensorError::NonFinite)
        ));
    }
}

pub(in super::super) fn omit_retirement(shader: &str) -> String {
    let retire = "atomicSub(&output_flags[0], 1u);";
    assert_eq!(shader.matches(retire).count(), 1);
    shader.replace(retire, &format!("if (p.index != 0u) {{ {retire} }}"))
}

fn missing_stores() -> [(&'static str, String); 4] {
    let shader = source();
    [
        ("prepare", omit_last_preparation(&shader)),
        ("commit", omit_retirement(&shader)),
        (
            "prepare",
            omit(
                shader.clone(),
                "candidates[i] = bitcast<u32>(candidate.value);",
            ),
        ),
        (
            "commit",
            omit(
                shader,
                "output[i] = select(old[i], candidates[i], accepted);",
            ),
        ),
    ]
}

#[test]
fn sgd_store_fault_shaders_validate_without_a_device() {
    for (_, shader) in missing_stores() {
        validate_sgd(&shader);
    }
}

#[test]
fn sgd_store_faults_invalidate_both_receipts_and_the_next_lookup() {
    let Some(runtime) = runtime::resident_test_runtime("parameters.sgd.stores") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let gpu = device.runtime().context().device();
    let seed = device.upload(&[1], &[1.]).unwrap();
    let table = device.upload(&[257, 1], &[1.; 257]).unwrap();
    for (entry, shader) in missing_stores() {
        let mut owner = ResidentParameters::new(vec![table.clone(), seed.clone()]).unwrap();
        let pipe = replace_pipeline(gpu, &owner.kernels.layout, shader, entry);
        if entry == "prepare" {
            owner.kernels.prepare = pipe;
        } else {
            owner.kernels.commit = pipe;
        }
        let gradients = owner
            .snapshot()
            .bind_gradients(vec![table.clone(), seed.clone()])
            .unwrap();
        let update = owner.sgd(&gradients, 0.125).unwrap();
        check_fault(&update, &owner, &seed);
    }
}
