//! One logical row per workgroup. Slot order matches attention_coverage.wgsl.
use super::*;
use crate::resident_tensor::pass_coverage::PassCoverage;

pub(super) fn issue(pass: &mut wgpu::ComputePass<'_>, [x, y]: [u32; 2]) {
    pass.dispatch_workgroups(x, y, 1);
}

pub(super) fn guarded_output(
    device: &TensorDevice,
    encoder: &mut wgpu::CommandEncoder,
    layout: &NdLayout,
    inputs: &[Option<&ResidentTensor>],
    rows: &[usize],
) -> Result<(ResidentTensor, PassCoverage), TensorError> {
    let coverage = PassCoverage::new(device, encoder, inputs.iter().flatten().copied(), rows)?;
    let output = device.allocate_output_with_guard(layout, Some(coverage.validity.clone()))?;
    Ok((output, coverage))
}
