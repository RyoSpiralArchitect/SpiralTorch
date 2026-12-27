// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

use crate::execution::{
    current_accelerator_fallback, current_matmul_backend, current_prepacked_matmul_backend,
    current_tensor_util_backend_for_values, current_tensor_util_route,
};
use crate::module::{Module, Parameter};
use crate::schedule::GradientBands;
use crate::{PureResult, Tensor, TensorError};
use st_core::util::math::{ramanujan_pi, LeechProjector};
#[cfg(feature = "wgpu")]
use st_tensor::backend::wgpu_dense;
#[cfg(feature = "wgpu")]
use st_tensor::TensorContentStamp;
use st_tensor::{emit_tensor_op, emit_tensor_op_meta, TensorUtilBackend};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
#[cfg(feature = "wgpu")]
use std::sync::OnceLock;

fn validate_positive(value: usize, _label: &str) -> PureResult<()> {
    if value == 0 {
        return Err(TensorError::InvalidDimensions {
            rows: 1,
            cols: value,
        });
    }
    Ok(())
}

fn validate_finite_gradient(label: &'static str, values: &[f32]) -> PureResult<()> {
    for &value in values {
        if !value.is_finite() {
            return Err(TensorError::NonFiniteValue { label, value });
        }
    }
    Ok(())
}

// Host uploads/readback outweigh the kernel for small depthwise workloads.
const DEPTHWISE_AUTO_WGPU_MIN_WORK: usize = 1_500_000;

fn should_attempt_depthwise_wgpu(backend: TensorUtilBackend, work: usize) -> bool {
    matches!(backend, TensorUtilBackend::GpuWgpu)
        || (matches!(backend, TensorUtilBackend::Auto) && work >= DEPTHWISE_AUTO_WGPU_MIN_WORK)
}

fn tensor_util_backend_label(backend: TensorUtilBackend) -> &'static str {
    match backend {
        TensorUtilBackend::Auto => "auto",
        TensorUtilBackend::Cpu => "cpu",
        TensorUtilBackend::GpuWgpu => "wgpu",
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_pool2d_meta(
    op_name: &'static str,
    pool_kind: &'static str,
    batch: usize,
    channels: usize,
    input_hw: (usize, usize),
    output_hw: (usize, usize),
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    backward: bool,
    backend: &'static str,
    requested_backend: &'static str,
    kernel_name: &'static str,
    fallback_message: Option<&str>,
) {
    let input_values = batch
        .saturating_mul(channels)
        .saturating_mul(input_hw.0)
        .saturating_mul(input_hw.1);
    let output_values = batch
        .saturating_mul(channels)
        .saturating_mul(output_hw.0)
        .saturating_mul(output_hw.1);
    emit_tensor_op(
        op_name,
        &[batch, channels, input_hw.0, input_hw.1],
        &[batch, channels, output_hw.0, output_hw.1],
    );
    emit_tensor_op_meta(op_name, || {
        let mut data = serde_json::json!({
            "backend": backend,
            "requested_backend": requested_backend,
            "kernel": kernel_name,
            "kind": pool_kind,
            "batch": batch,
            "channels": channels,
            "input_height": input_hw.0,
            "input_width": input_hw.1,
            "input_values": input_values,
            "output_height": output_hw.0,
            "output_width": output_hw.1,
            "output_values": output_values,
            "kernel_height": kernel.0,
            "kernel_width": kernel.1,
            "stride_height": stride.0,
            "stride_width": stride.1,
            "padding_height": padding.0,
            "padding_width": padding.1,
            "window_values": kernel.0.saturating_mul(kernel.1),
            "estimated_window_ops": output_values.saturating_mul(kernel.0).saturating_mul(kernel.1),
            "estimated_scatter_adds": if backward { output_values.saturating_mul(kernel.0).saturating_mul(kernel.1) } else { 0 },
            "empty": batch == 0 || channels == 0 || output_hw.0 == 0 || output_hw.1 == 0,
        });
        if let Some(message) = fallback_message {
            data["fallback"] = serde_json::json!({"from": "wgpu", "message": message});
        }
        data
    });
}

fn kernel_span(in_channels: usize, kernel: usize) -> usize {
    in_channels * kernel
}

fn dilated_extent(size: usize, dilation: usize) -> PureResult<usize> {
    size.checked_sub(1)
        .and_then(|value| value.checked_mul(dilation))
        .and_then(|value| value.checked_add(1))
        .ok_or(TensorError::InvalidDimensions {
            rows: size,
            cols: dilation,
        })
}

const INVALID_NEIGHBOR: usize = usize::MAX;
const DEFAULT_CONV6DA_OFFSETS: [(isize, isize, isize); 7] = [
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];
const RAMANUJAN_PI_ORDER: usize = 6;

fn shape_product(shape: &[usize]) -> PureResult<usize> {
    let mut product = 1usize;
    for &dim in shape {
        product = product
            .checked_mul(dim)
            .ok_or(TensorError::InvalidDimensions {
                rows: product,
                cols: dim,
            })?;
    }
    Ok(product)
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![1; shape.len()];
    let mut acc = 1usize;
    for (idx, &dim) in shape.iter().enumerate().rev() {
        strides[idx] = acc;
        acc *= dim;
    }
    strides
}

#[allow(clippy::too_many_arguments)]
fn einsum_recursive(
    depth: usize,
    sum_axes: &[usize],
    axis_dims: &[usize],
    axis_values: &mut [usize],
    left_axis_ids: &[usize],
    left_strides: &[usize],
    left_data: &[f32],
    right_axis_ids: &[usize],
    right_strides: &[usize],
    right_data: &[f32],
) -> f32 {
    if depth == sum_axes.len() {
        let mut left_index = 0usize;
        for (&axis, &stride) in left_axis_ids.iter().zip(left_strides.iter()) {
            left_index += axis_values[axis] * stride;
        }
        let mut right_index = 0usize;
        for (&axis, &stride) in right_axis_ids.iter().zip(right_strides.iter()) {
            right_index += axis_values[axis] * stride;
        }
        return left_data[left_index] * right_data[right_index];
    }
    let axis = sum_axes[depth];
    let dim = axis_dims[axis];
    let mut acc = 0.0f32;
    for value in 0..dim {
        axis_values[axis] = value;
        acc += einsum_recursive(
            depth + 1,
            sum_axes,
            axis_dims,
            axis_values,
            left_axis_ids,
            left_strides,
            left_data,
            right_axis_ids,
            right_strides,
            right_data,
        );
    }
    acc
}

fn einsum_contract(
    left_data: &[f32],
    left_shape: &[usize],
    left_axes: &[char],
    right_data: &[f32],
    right_shape: &[usize],
    right_axes: &[char],
    output_axes: &[char],
) -> PureResult<(Vec<f32>, Vec<usize>)> {
    if left_shape.len() != left_axes.len() {
        return Err(TensorError::InvalidDimensions {
            rows: left_shape.len(),
            cols: left_axes.len(),
        });
    }
    if right_shape.len() != right_axes.len() {
        return Err(TensorError::InvalidDimensions {
            rows: right_shape.len(),
            cols: right_axes.len(),
        });
    }
    let expected_left = shape_product(left_shape)?;
    if expected_left != left_data.len() {
        return Err(TensorError::DataLength {
            expected: expected_left,
            got: left_data.len(),
        });
    }
    let expected_right = shape_product(right_shape)?;
    if expected_right != right_data.len() {
        return Err(TensorError::DataLength {
            expected: expected_right,
            got: right_data.len(),
        });
    }

    let mut axis_positions: HashMap<char, usize> = HashMap::new();
    let mut axis_dims: Vec<usize> = Vec::new();
    let mut register_axis = |axis: char, dim: usize| -> PureResult<()> {
        if let Some(&idx) = axis_positions.get(&axis) {
            if axis_dims[idx] != dim {
                return Err(TensorError::InvalidDimensions {
                    rows: axis_dims[idx],
                    cols: dim,
                });
            }
        } else {
            let idx = axis_dims.len();
            axis_positions.insert(axis, idx);
            axis_dims.push(dim);
        }
        Ok(())
    };

    for (&axis, &dim) in left_axes.iter().zip(left_shape.iter()) {
        register_axis(axis, dim)?;
    }
    for (&axis, &dim) in right_axes.iter().zip(right_shape.iter()) {
        register_axis(axis, dim)?;
    }
    let mut output_axis_ids = Vec::with_capacity(output_axes.len());
    for &axis in output_axes {
        if let Some(&idx) = axis_positions.get(&axis) {
            output_axis_ids.push(idx);
        } else {
            return Err(TensorError::InvalidDimensions { rows: 0, cols: 0 });
        }
    }

    let left_axis_ids: Vec<usize> = left_axes.iter().map(|axis| axis_positions[axis]).collect();
    let right_axis_ids: Vec<usize> = right_axes.iter().map(|axis| axis_positions[axis]).collect();

    let output_dims: Vec<usize> = output_axis_ids
        .iter()
        .map(|&axis| axis_dims[axis])
        .collect();
    let output_len = shape_product(&output_dims)?;
    let output_strides = compute_strides(&output_dims);

    let output_axis_set: HashSet<usize> = output_axis_ids.iter().copied().collect();
    let mut seen_sum = HashSet::new();
    let mut sum_axes = Vec::new();
    for &axis in &left_axis_ids {
        if !output_axis_set.contains(&axis) && seen_sum.insert(axis) {
            sum_axes.push(axis);
        }
    }
    for &axis in &right_axis_ids {
        if !output_axis_set.contains(&axis) && seen_sum.insert(axis) {
            sum_axes.push(axis);
        }
    }
    let left_strides = compute_strides(left_shape);
    let right_strides = compute_strides(right_shape);

    let mut axis_values = vec![0usize; axis_dims.len()];
    let mut output = vec![0.0f32; output_len];

    for (linear_idx, value) in output.iter_mut().enumerate() {
        let mut remainder = linear_idx;
        for ((&axis, &stride), &dim) in output_axis_ids
            .iter()
            .zip(output_strides.iter())
            .zip(output_dims.iter())
        {
            if dim == 0 {
                return Err(TensorError::InvalidDimensions { rows: 0, cols: 0 });
            }
            let coordinate = remainder / stride;
            remainder %= stride;
            axis_values[axis] = coordinate;
        }
        *value = einsum_recursive(
            0,
            &sum_axes,
            &axis_dims,
            &mut axis_values,
            &left_axis_ids,
            &left_strides,
            left_data,
            &right_axis_ids,
            &right_strides,
            right_data,
        );
    }

    Ok((output, output_dims))
}

/// One-dimensional convolution with explicit stride and padding controls.
#[derive(Debug)]
pub struct Conv1d {
    weight: Parameter,
    bias: Parameter,
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Conv1d {
    pub fn new(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> PureResult<Self> {
        validate_positive(in_channels, "in_channels")?;
        validate_positive(out_channels, "out_channels")?;
        validate_positive(kernel_size, "kernel_size")?;
        validate_positive(stride, "stride")?;
        validate_positive(dilation, "dilation")?;
        let name = name.into();
        let span = kernel_span(in_channels, kernel_size);
        let mut seed = 0.01f32;
        let weight = Tensor::from_fn(out_channels, span, |_r, _c| {
            let value = seed;
            seed = (seed * 1.37).rem_euclid(0.1).max(1e-3);
            value
        })?;
        let bias = Tensor::zeros(1, out_channels)?;
        Ok(Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), bias),
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
        })
    }

    /// Overrides the dilation factor applied to the convolution kernel.
    pub fn set_dilation(&mut self, dilation: usize) -> PureResult<()> {
        validate_positive(dilation, "dilation")?;
        self.dilation = dilation;
        Ok(())
    }

    /// Builder-style helper returning a new instance configured with dilation.
    pub fn with_dilation(mut self, dilation: usize) -> PureResult<Self> {
        self.set_dilation(dilation)?;
        Ok(self)
    }

    fn infer_width(&self, cols: usize) -> PureResult<usize> {
        if !cols.is_multiple_of(self.in_channels) {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, self.in_channels),
            });
        }
        Ok(cols / self.in_channels)
    }

    fn output_width(&self, input_width: usize) -> PureResult<usize> {
        let numer = input_width + 2 * self.padding;
        let effective_kernel = dilated_extent(self.kernel_size, self.dilation)?;
        if numer < effective_kernel {
            return Err(TensorError::InvalidDimensions {
                rows: input_width,
                cols: effective_kernel,
            });
        }
        Ok((numer - effective_kernel) / self.stride + 1)
    }

    fn im2col(
        &self,
        input: &Tensor,
        batch: usize,
        width: usize,
        out_width: usize,
    ) -> PureResult<Tensor> {
        let span = kernel_span(self.in_channels, self.kernel_size);
        let mut columns = Tensor::zeros(batch * out_width, span)?;
        let cols = input.shape().1;
        {
            let input_data = input.data();
            let column_data = columns.data_mut();
            for b in 0..batch {
                let row = &input_data[b * cols..(b + 1) * cols];
                for ow in 0..out_width {
                    let row_index = b * out_width + ow;
                    let offset = row_index * span;
                    for ic in 0..self.in_channels {
                        let channel_offset = ic * width;
                        for k in 0..self.kernel_size {
                            let pos = ow * self.stride + k * self.dilation;
                            let column_index = offset + ic * self.kernel_size + k;
                            column_data[column_index] = if pos < self.padding {
                                0.0
                            } else {
                                let idx = pos - self.padding;
                                if idx >= width {
                                    0.0
                                } else {
                                    row[channel_offset + idx]
                                }
                            };
                        }
                    }
                }
            }
        }
        Ok(columns)
    }

    fn output_matrix_to_feature_tensor(
        &self,
        matrix: &[f32],
        batch: usize,
        out_width: usize,
    ) -> PureResult<Tensor> {
        let expected = batch * out_width * self.out_channels;
        if matrix.len() != expected {
            return Err(TensorError::DataLength {
                expected,
                got: matrix.len(),
            });
        }
        let mut output = Tensor::zeros(batch, self.out_channels * out_width)?;
        let output_cols = output.shape().1;
        {
            let output_data = output.data_mut();
            for b in 0..batch {
                let output_row = &mut output_data[b * output_cols..(b + 1) * output_cols];
                for ow in 0..out_width {
                    let matrix_offset = (b * out_width + ow) * self.out_channels;
                    for oc in 0..self.out_channels {
                        output_row[oc * out_width + ow] = matrix[matrix_offset + oc];
                    }
                }
            }
        }
        Ok(output)
    }

    fn forward_im2col(
        &self,
        input: &Tensor,
        batch: usize,
        width: usize,
        out_width: usize,
    ) -> PureResult<Tensor> {
        let patches = self.im2col(input, batch, width, out_width)?;
        let pack_t = self.weight.ensure_logical_matmul_transpose_pack()?;
        let matrix = patches.matmul_prepacked_bias_with_backend(
            &pack_t,
            &self.bias.logical_row()?,
            current_prepacked_matmul_backend(),
        )?;
        self.output_matrix_to_feature_tensor(matrix.data(), batch, out_width)
    }

    /// Keeps legacy composite modules' parameter normalization explicit while
    /// `Module::backward` remains the unscaled vector-Jacobian product.
    pub(crate) fn backward_with_parameter_gradient_scale(
        &mut self,
        input: &Tensor,
        grad_output: &Tensor,
        parameter_gradient_scale: f32,
    ) -> PureResult<Tensor> {
        if !parameter_gradient_scale.is_finite() || parameter_gradient_scale <= 0.0 {
            return Err(TensorError::InvalidValue {
                label: "conv1d_parameter_gradient_scale",
            });
        }
        let (batch, cols) = input.shape();
        let width = self.infer_width(cols)?;
        let out_width = self.output_width(width)?;
        if grad_output.shape() != (batch, self.out_channels * out_width) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (batch, self.out_channels * out_width),
            });
        }
        if batch == 0 {
            return Tensor::zeros(batch, cols);
        }
        let span = kernel_span(self.in_channels, self.kernel_size);
        let mut grad_weight = Tensor::zeros(self.out_channels, span)?;
        let mut grad_bias = vec![0.0f32; self.out_channels];
        let mut grad_input = Tensor::zeros(batch, cols)?;
        let weight = self.weight.row_major_value()?;
        let weight_data = weight.data();
        let grad_out_cols = grad_output.shape().1;
        let grad_input_cols = grad_input.shape().1;
        {
            let grad_weight_data = grad_weight.data_mut();
            let grad_input_data = grad_input.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let grad_row = &grad_output.data()[b * grad_out_cols..(b + 1) * grad_out_cols];
                let (start_in, end_in) = (b * grad_input_cols, (b + 1) * grad_input_cols);
                let grad_in_row = &mut grad_input_data[start_in..end_in];
                for oc in 0..self.out_channels {
                    let weight_row = &weight_data[oc * span..(oc + 1) * span];
                    for ow in 0..out_width {
                        let go = grad_row[oc * out_width + ow];
                        grad_bias[oc] += go;
                        for ic in 0..self.in_channels {
                            let channel_offset = ic * width;
                            for k in 0..self.kernel_size {
                                let pos = ow * self.stride + k * self.dilation;
                                if pos < self.padding {
                                    continue;
                                }
                                let idx = pos - self.padding;
                                if idx >= width {
                                    continue;
                                }
                                let input_val = row[channel_offset + idx];
                                let weight_idx = ic * self.kernel_size + k;
                                grad_weight_data[oc * span + weight_idx] += go * input_val;
                                grad_in_row[channel_offset + idx] += go * weight_row[weight_idx];
                            }
                        }
                    }
                }
            }
        }
        validate_finite_gradient("conv1d_weight_gradient", grad_weight.data())?;
        validate_finite_gradient("conv1d_bias_gradient", &grad_bias)?;
        let bias_tensor = Tensor::from_vec(1, self.out_channels, grad_bias)?;
        let grad_weight = if parameter_gradient_scale == 1.0 {
            grad_weight
        } else {
            grad_weight.scale_with_backend(
                parameter_gradient_scale,
                current_tensor_util_backend_for_values(grad_weight.data().len()),
            )?
        };
        let bias_tensor = if parameter_gradient_scale == 1.0 {
            bias_tensor
        } else {
            bias_tensor.scale_with_backend(
                parameter_gradient_scale,
                current_tensor_util_backend_for_values(bias_tensor.data().len()),
            )?
        };
        self.weight.accumulate_euclidean(&grad_weight)?;
        self.bias.accumulate_euclidean(&bias_tensor)?;
        Ok(grad_input)
    }
}

impl Module for Conv1d {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let width = self.infer_width(cols)?;
        let out_width = self.output_width(width)?;
        if batch == 0 {
            return Tensor::zeros(batch, self.out_channels * out_width);
        }
        self.forward_im2col(input, batch, width, out_width)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        self.backward_with_parameter_gradient_scale(input, grad_output, 1.0)
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)?;
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)?;
        Ok(())
    }
}

/// Two-dimensional convolution over flat host batches or resident NCHW tensors.
#[derive(Debug)]
pub struct Conv2d {
    weight: Parameter,
    bias: Parameter,
    in_channels: usize,
    out_channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    input_hw: (usize, usize),
    #[cfg(feature = "wgpu")]
    resident: RefCell<Option<ResidentConvParameters>>,
}

#[cfg(feature = "wgpu")]
#[derive(Debug)]
struct ResidentConvParameters {
    weight: st_backend_wgpu::resident_tensor::ResidentTensor,
    bias: st_backend_wgpu::resident_tensor::ResidentTensor,
    frozen_weight: Tensor,
    frozen_bias: Tensor,
    weight_stamp: Option<TensorContentStamp>,
    bias_stamp: Option<TensorContentStamp>,
}

#[cfg(feature = "wgpu")]
impl ResidentConvParameters {
    fn matches(
        &mut self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> bool {
        self.weight
            .device()
            .runtime()
            .context()
            .shares_handles_with(input.device().runtime().context())
            && crate::resident::same_parameter(&self.frozen_weight, weight, &mut self.weight_stamp)
            && crate::resident::same_parameter(&self.frozen_bias, bias, &mut self.bias_stamp)
    }

    fn upload(
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
        weight_shape: &[usize],
        bias_shape: &[usize],
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Self, crate::resident::InferenceError> {
        let resident_weight = input.device().upload(weight_shape, weight.data())?;
        let resident_bias = input.device().upload(bias_shape, bias.data())?;
        Ok(Self {
            weight: resident_weight,
            bias: resident_bias,
            frozen_weight: weight.snapshot(),
            frozen_bias: bias.snapshot(),
            weight_stamp: weight.content_stamp(),
            bias_stamp: bias.content_stamp(),
        })
    }
}

impl Conv2d {
    /// Capture geometry only; resident model owners supply current GPU weights.
    #[cfg(feature = "wgpu")]
    pub fn resident_spec(&self) -> crate::resident::ResidentConvolutionSpec {
        crate::resident::ResidentConvolutionSpec {
            input_chw: [self.in_channels, self.input_hw.0, self.input_hw.1],
            weight_shape: vec![
                self.out_channels,
                self.in_channels,
                self.kernel.0,
                self.kernel.1,
            ],
            output_channels: self.out_channels,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            depthwise: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        input_hw: (usize, usize),
    ) -> PureResult<Self> {
        validate_positive(in_channels, "in_channels")?;
        validate_positive(out_channels, "out_channels")?;
        validate_positive(kernel.0, "kernel_h")?;
        validate_positive(kernel.1, "kernel_w")?;
        validate_positive(stride.0, "stride_h")?;
        validate_positive(stride.1, "stride_w")?;
        validate_positive(dilation.0, "dilation_h")?;
        validate_positive(dilation.1, "dilation_w")?;
        validate_positive(input_hw.0, "input_height")?;
        validate_positive(input_hw.1, "input_width")?;
        let name = name.into();
        let span = in_channels * kernel.0 * kernel.1;
        let mut seed = 0.02f32;
        let weight = Tensor::from_fn(out_channels, span, |_r, _c| {
            let value = seed;
            seed = (seed * 1.57).rem_euclid(0.15).max(5e-3);
            value
        })?;
        let bias = Tensor::zeros(1, out_channels)?;
        let conv = Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), bias),
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            input_hw,
            #[cfg(feature = "wgpu")]
            resident: RefCell::new(None),
        };
        // Validate configuration by computing the output size once during construction.
        conv.output_hw()?;
        Ok(conv)
    }

    #[cfg(feature = "wgpu")]
    fn resident_parameters_for(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<
        (
            st_backend_wgpu::resident_tensor::ResidentTensor,
            st_backend_wgpu::resident_tensor::ResidentTensor,
        ),
        crate::resident::InferenceError,
    > {
        use st_backend_wgpu::resident_tensor::TensorError as ResidentTensorError;

        crate::resident::require_uncommitted_route()?;
        let shape = input.layout().shape();
        if shape.len() != 4
            || shape[1] != self.in_channels
            || shape[2] != self.input_hw.0
            || shape[3] != self.input_hw.1
        {
            return Err(ResidentTensorError::ConvolutionShape("expected NCHW input").into());
        }
        let mut resident = self.resident.borrow_mut();
        if !resident
            .as_mut()
            .is_some_and(|cached| cached.matches(input, self.weight.value(), self.bias.value()))
        {
            *resident = Some(ResidentConvParameters::upload(
                input,
                &[
                    self.out_channels,
                    self.in_channels,
                    self.kernel.0,
                    self.kernel.1,
                ],
                &[self.out_channels],
                self.weight.value(),
                self.bias.value(),
            )?);
        }
        let cached = resident.as_ref().unwrap();
        Ok((cached.weight.clone(), cached.bias.clone()))
    }

    /// Return resident `(input, weight, bias)` VJPs without changing host
    /// gradients or parameters. The caller owns validation and updates.
    #[cfg(feature = "wgpu")]
    pub fn vjp_resident(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
        upstream: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<
        [st_backend_wgpu::resident_tensor::ResidentTensor; 3],
        crate::resident::InferenceError,
    > {
        let (weight, _) = self.resident_parameters_for(input)?;
        Ok(input.conv2d_vjp(&weight, upstream, self.stride, self.padding, self.dilation)?)
    }

    /// Overrides the dilation factors used by the convolution.
    pub fn set_dilation(&mut self, dilation: (usize, usize)) -> PureResult<()> {
        validate_positive(dilation.0, "dilation_h")?;
        validate_positive(dilation.1, "dilation_w")?;
        let previous = self.dilation;
        self.dilation = dilation;
        if let Err(error) = self.output_hw() {
            self.dilation = previous;
            return Err(error);
        }
        Ok(())
    }

    /// Builder-style helper that returns a new instance with custom dilation factors.
    pub fn with_dilation(mut self, dilation: (usize, usize)) -> PureResult<Self> {
        self.set_dilation(dilation)?;
        Ok(self)
    }

    fn output_hw(&self) -> PureResult<(usize, usize)> {
        let (h, w) = self.input_hw;
        let eff_kh = dilated_extent(self.kernel.0, self.dilation.0)?;
        let eff_kw = dilated_extent(self.kernel.1, self.dilation.1)?;
        let (ph, pw) = self.padding;
        let (sh, sw) = self.stride;
        if h + 2 * ph < eff_kh || w + 2 * pw < eff_kw {
            return Err(TensorError::InvalidDimensions {
                rows: h + 2 * ph,
                cols: eff_kh.max(eff_kw),
            });
        }
        let oh = (h + 2 * ph - eff_kh) / sh + 1;
        let ow = (w + 2 * pw - eff_kw) / sw + 1;
        Ok((oh, ow))
    }

    fn im2col(&self, input: &Tensor, batch: usize, oh: usize, ow: usize) -> PureResult<Tensor> {
        let kernel_elems = self.in_channels * self.kernel.0 * self.kernel.1;
        let mut columns = Tensor::zeros(batch * oh * ow, kernel_elems)?;
        let cols = input.shape().1;
        let (h, w) = self.input_hw;
        let (dilation_h, dilation_w) = self.dilation;
        let pad_h = self.padding.0 as isize;
        let pad_w = self.padding.1 as isize;
        {
            let input_data = input.data();
            let column_data = columns.data_mut();
            for b in 0..batch {
                let row = &input_data[b * cols..(b + 1) * cols];
                for oh_idx in 0..oh {
                    for ow_idx in 0..ow {
                        let row_index = b * oh * ow + oh_idx * ow + ow_idx;
                        let offset = row_index * kernel_elems;
                        let mut col_idx = 0;
                        for ic in 0..self.in_channels {
                            let channel_offset = ic * h * w;
                            for kh in 0..self.kernel.0 {
                                for kw in 0..self.kernel.1 {
                                    let pos_h = oh_idx * self.stride.0 + kh * dilation_h;
                                    let pos_w = ow_idx * self.stride.1 + kw * dilation_w;
                                    let idx_h = pos_h as isize - pad_h;
                                    let idx_w = pos_w as isize - pad_w;
                                    column_data[offset + col_idx] = if idx_h < 0
                                        || idx_w < 0
                                        || idx_h >= h as isize
                                        || idx_w >= w as isize
                                    {
                                        0.0
                                    } else {
                                        let ih = idx_h as usize;
                                        let iw = idx_w as usize;
                                        row[channel_offset + ih * w + iw]
                                    };
                                    col_idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(columns)
    }

    fn grad_output_to_matrix(
        &self,
        grad_output: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Tensor> {
        let mut matrix = Tensor::zeros(batch * oh * ow, self.out_channels)?;
        let grad_cols = grad_output.shape().1;
        let spatial = oh * ow;
        {
            let grad_data = grad_output.data();
            let matrix_data = matrix.data_mut();
            for b in 0..batch {
                let grad_row = &grad_data[b * grad_cols..(b + 1) * grad_cols];
                for oh_idx in 0..oh {
                    for ow_idx in 0..ow {
                        let row_index = b * spatial + oh_idx * ow + ow_idx;
                        let offset = row_index * self.out_channels;
                        for oc in 0..self.out_channels {
                            let grad_idx = oc * spatial + oh_idx * ow + ow_idx;
                            matrix_data[offset + oc] = grad_row[grad_idx];
                        }
                    }
                }
            }
        }
        Ok(matrix)
    }

    fn accumulate_from_grad_matrix(
        &mut self,
        grad_matrix: &Tensor,
        patches: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Tensor> {
        if batch == 0 {
            return Tensor::zeros(batch, self.in_channels * self.input_hw.0 * self.input_hw.1);
        }
        let grad_weight = grad_matrix.matmul_lhs_transpose_scaled_with_backend(
            patches,
            1.0,
            current_matmul_backend(),
        )?;
        let bias_backend = current_tensor_util_backend_for_values(grad_matrix.data().len());
        let bias_sums = grad_matrix.try_sum_axis0_scaled_with_backend(1.0, bias_backend)?;
        let bias_tensor = Tensor::from_vec(1, self.out_channels, bias_sums)?;
        let grad_input = if let Some(grad) = self.try_grad_input_wgpu(grad_matrix, batch, oh, ow)? {
            grad
        } else {
            let pack = self.weight.ensure_matmul_pack()?;
            let grad_patches = grad_matrix
                .matmul_prepacked_with_backend(&pack, current_prepacked_matmul_backend())?;
            self.col2im(&grad_patches, batch, oh, ow)?
        };
        self.weight.accumulate_euclidean(&grad_weight)?;
        self.bias.accumulate_euclidean(&bias_tensor)?;
        Ok(grad_input)
    }

    /// Propagates Above/Here/Beneath gradients individually, returning the
    /// corresponding input gradients stacked as a [`GradientBands`] volume.
    pub fn backward_band_volume(
        &mut self,
        input: &Tensor,
        bands: &GradientBands,
    ) -> PureResult<GradientBands> {
        let (batch, cols) = input.shape();
        let expected_cols = self.in_channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, expected_cols),
            });
        }
        let (oh, ow) = self.output_hw()?;
        let patches = self.im2col(input, batch, oh, ow)?;
        let mut outputs: [Option<Tensor>; 3] = [None, None, None];
        for (idx, grad) in bands.iter().iter().enumerate() {
            if grad.shape() != (batch, self.out_channels * oh * ow) {
                return Err(TensorError::ShapeMismatch {
                    left: grad.shape(),
                    right: (batch, self.out_channels * oh * ow),
                });
            }
            let backend = current_tensor_util_backend_for_values(grad.data().len());
            if grad.squared_l2_norm_with_backend(backend)? == 0.0 {
                outputs[idx] = Some(Tensor::zeros(batch, expected_cols)?);
                continue;
            }
            let grad_matrix = self.grad_output_to_matrix(grad, batch, oh, ow)?;
            let grad_input =
                self.accumulate_from_grad_matrix(&grad_matrix, &patches, batch, oh, ow)?;
            outputs[idx] = Some(grad_input);
        }
        let take_or_zero = |slot: Option<Tensor>| -> PureResult<Tensor> {
            match slot {
                Some(tensor) => Ok(tensor),
                None => Tensor::zeros(batch, expected_cols),
            }
        };
        let above = take_or_zero(outputs[0].take())?;
        let here = take_or_zero(outputs[1].take())?;
        let beneath = take_or_zero(outputs[2].take())?;
        GradientBands::from_components(above, here, beneath)
    }

    fn col2im(&self, cols: &Tensor, batch: usize, oh: usize, ow: usize) -> PureResult<Tensor> {
        let expected_rows = batch * oh * ow;
        let kernel_elems = self.in_channels * self.kernel.0 * self.kernel.1;
        if cols.shape() != (expected_rows, kernel_elems) {
            return Err(TensorError::ShapeMismatch {
                left: cols.shape(),
                right: (expected_rows, kernel_elems),
            });
        }
        let mut output =
            Tensor::zeros(batch, self.in_channels * self.input_hw.0 * self.input_hw.1)?;
        let (h, w) = self.input_hw;
        let (dilation_h, dilation_w) = self.dilation;
        let pad_h = self.padding.0 as isize;
        let pad_w = self.padding.1 as isize;
        let spatial = oh * ow;
        let output_cols = output.shape().1;
        {
            let cols_data = cols.data();
            let output_data = output.data_mut();
            for b in 0..batch {
                let (start, end) = (b * output_cols, (b + 1) * output_cols);
                let grad_in_row = &mut output_data[start..end];
                for oh_idx in 0..oh {
                    for ow_idx in 0..ow {
                        let row_index = b * spatial + oh_idx * ow + ow_idx;
                        let column_row =
                            &cols_data[row_index * kernel_elems..(row_index + 1) * kernel_elems];
                        let mut col_idx = 0;
                        for ic in 0..self.in_channels {
                            let channel_offset = ic * h * w;
                            for kh in 0..self.kernel.0 {
                                for kw in 0..self.kernel.1 {
                                    let pos_h = oh_idx * self.stride.0 + kh * dilation_h;
                                    let pos_w = ow_idx * self.stride.1 + kw * dilation_w;
                                    let idx_h = pos_h as isize - pad_h;
                                    let idx_w = pos_w as isize - pad_w;
                                    if idx_h >= 0
                                        && idx_w >= 0
                                        && idx_h < h as isize
                                        && idx_w < w as isize
                                    {
                                        let ih = idx_h as usize;
                                        let iw = idx_w as usize;
                                        let index = channel_offset + ih * w + iw;
                                        grad_in_row[index] += column_row[col_idx];
                                    }
                                    col_idx += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(output)
    }

    fn output_matrix_to_feature_tensor(
        &self,
        matrix: &[f32],
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Tensor> {
        let spatial = oh * ow;
        let expected = batch * spatial * self.out_channels;
        if matrix.len() != expected {
            return Err(TensorError::DataLength {
                expected,
                got: matrix.len(),
            });
        }
        let mut output = Tensor::zeros(batch, self.out_channels * spatial)?;
        let output_cols = output.shape().1;
        {
            let output_data = output.data_mut();
            for b in 0..batch {
                let output_row = &mut output_data[b * output_cols..(b + 1) * output_cols];
                for spatial_idx in 0..spatial {
                    let matrix_offset = (b * spatial + spatial_idx) * self.out_channels;
                    for oc in 0..self.out_channels {
                        output_row[oc * spatial + spatial_idx] = matrix[matrix_offset + oc];
                    }
                }
            }
        }
        Ok(output)
    }
}

impl Module for Conv2d {
    #[cfg(feature = "wgpu")]
    fn forward_resident(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::ResidentTensor, crate::resident::InferenceError>
    {
        let (weight, bias) = self.resident_parameters_for(input)?;
        Ok(input.conv2d(&weight, &bias, self.stride, self.padding, self.dilation)?)
    }

    #[cfg(feature = "wgpu")]
    fn forward_resident_snapshot(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::TensorReadback, crate::resident::InferenceError>
    {
        Ok(self.forward_resident(input)?.snapshot()?)
    }

    #[cfg(feature = "wgpu")]
    fn clear_resident_forward_cache(&self) {
        *self.resident.borrow_mut() = None;
    }

    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let expected_cols = self.in_channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, expected_cols),
            });
        }
        let (oh, ow) = self.output_hw()?;
        #[cfg(feature = "wgpu")]
        {
            if let Some(tensor) = self.try_forward_wgpu(input, batch, oh, ow)? {
                return Ok(tensor);
            }
        }
        self.forward_cpu(input, batch, oh, ow)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let expected_cols = self.in_channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, expected_cols),
            });
        }
        let (oh, ow) = self.output_hw()?;
        if grad_output.shape() != (batch, self.out_channels * oh * ow) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (batch, self.out_channels * oh * ow),
            });
        }
        let patches = self.im2col(input, batch, oh, ow)?;
        let grad_matrix = self.grad_output_to_matrix(grad_output, batch, oh, ow)?;
        self.accumulate_from_grad_matrix(&grad_matrix, &patches, batch, oh, ow)
    }

    fn backward_bands(&mut self, input: &Tensor, bands: &GradientBands) -> PureResult<Tensor> {
        let volume = self.backward_band_volume(input, bands)?;
        volume.combine()
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)?;
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)?;
        Ok(())
    }
}

/// Channel-wise two-dimensional convolution on flattened NCHW tensors.
#[derive(Debug)]
pub struct DepthwiseConv2d {
    weight: Parameter,
    bias: Parameter,
    channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    input_hw: (usize, usize),
    #[cfg(feature = "wgpu")]
    resident: RefCell<Option<ResidentConvParameters>>,
}

impl DepthwiseConv2d {
    /// Capture geometry only; resident model owners supply current GPU weights.
    #[cfg(feature = "wgpu")]
    pub fn resident_spec(&self) -> crate::resident::ResidentConvolutionSpec {
        crate::resident::ResidentConvolutionSpec {
            input_chw: [self.channels, self.input_hw.0, self.input_hw.1],
            weight_shape: vec![self.channels, self.kernel.0, self.kernel.1],
            output_channels: self.channels,
            stride: self.stride,
            padding: self.padding,
            dilation: self.dilation,
            depthwise: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        input_hw: (usize, usize),
    ) -> PureResult<Self> {
        for value in [
            channels, kernel.0, kernel.1, stride.0, stride.1, dilation.0, dilation.1, input_hw.0,
            input_hw.1,
        ] {
            validate_positive(value, "depthwise_conv2d_dimension")?;
        }
        let span = kernel
            .0
            .checked_mul(kernel.1)
            .ok_or(TensorError::InvalidDimensions {
                rows: kernel.0,
                cols: kernel.1,
            })?;
        if channels.checked_mul(span).is_none()
            || channels
                .checked_mul(input_hw.0)
                .and_then(|value| value.checked_mul(input_hw.1))
                .is_none()
        {
            return Err(TensorError::InvalidDimensions {
                rows: channels,
                cols: span,
            });
        }
        let name = name.into();
        let mut seed = 0.02f32;
        let weight = Tensor::from_fn(channels, span, |_channel, _kernel| {
            let value = seed;
            seed = (seed * 1.57).rem_euclid(0.15).max(5e-3);
            value
        })?;
        let layer = Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), Tensor::zeros(1, channels)?),
            channels,
            kernel,
            stride,
            padding,
            dilation,
            input_hw,
            #[cfg(feature = "wgpu")]
            resident: RefCell::new(None),
        };
        let (oh, ow) = layer.output_hw()?;
        if channels
            .checked_mul(oh)
            .and_then(|value| value.checked_mul(ow))
            .is_none()
        {
            return Err(TensorError::InvalidDimensions {
                rows: channels,
                cols: oh,
            });
        }
        Ok(layer)
    }

    #[cfg(feature = "wgpu")]
    fn resident_parameters_for(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<
        (
            st_backend_wgpu::resident_tensor::ResidentTensor,
            st_backend_wgpu::resident_tensor::ResidentTensor,
        ),
        crate::resident::InferenceError,
    > {
        use st_backend_wgpu::resident_tensor::TensorError as ResidentTensorError;

        crate::resident::require_uncommitted_route()?;
        let shape = input.layout().shape();
        if shape.len() != 4
            || shape[1] != self.channels
            || shape[2] != self.input_hw.0
            || shape[3] != self.input_hw.1
        {
            return Err(ResidentTensorError::ConvolutionShape("expected NCHW input").into());
        }

        let mut resident = self.resident.borrow_mut();
        let reusable = resident
            .as_mut()
            .is_some_and(|cached| cached.matches(input, self.weight.value(), self.bias.value()));
        if !reusable {
            *resident = Some(ResidentConvParameters::upload(
                input,
                &[self.channels, self.kernel.0, self.kernel.1],
                &[self.channels],
                self.weight.value(),
                self.bias.value(),
            )?);
        }
        let cached = resident.as_ref().unwrap();
        Ok((cached.weight.clone(), cached.bias.clone()))
    }

    /// Return resident `(input, weight, bias)` VJPs without mutating the host
    /// parameters or reading the gradients back. The caller owns the update.
    #[cfg(feature = "wgpu")]
    pub fn vjp_resident(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
        upstream: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<
        [st_backend_wgpu::resident_tensor::ResidentTensor; 3],
        crate::resident::InferenceError,
    > {
        let (weight, _) = self.resident_parameters_for(input)?;
        Ok(input.depthwise_conv2d_vjp(
            &weight,
            upstream,
            self.stride,
            self.padding,
            self.dilation,
        )?)
    }

    fn output_hw(&self) -> PureResult<(usize, usize)> {
        let padded_h = self
            .padding
            .0
            .checked_mul(2)
            .and_then(|pad| self.input_hw.0.checked_add(pad));
        let padded_w = self
            .padding
            .1
            .checked_mul(2)
            .and_then(|pad| self.input_hw.1.checked_add(pad));
        let effective_h = dilated_extent(self.kernel.0, self.dilation.0)?;
        let effective_w = dilated_extent(self.kernel.1, self.dilation.1)?;
        let (Some(padded_h), Some(padded_w)) = (padded_h, padded_w) else {
            return Err(TensorError::InvalidDimensions {
                rows: self.input_hw.0,
                cols: self.input_hw.1,
            });
        };
        if padded_h < effective_h || padded_w < effective_w {
            return Err(TensorError::InvalidDimensions {
                rows: padded_h,
                cols: padded_w,
            });
        }
        Ok((
            (padded_h - effective_h) / self.stride.0 + 1,
            (padded_w - effective_w) / self.stride.1 + 1,
        ))
    }

    fn validate_input(&self, input: &Tensor) -> PureResult<(usize, usize, usize)> {
        let (batch, cols) = input.shape();
        let expected_cols = self.channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (batch, cols),
                right: (batch, expected_cols),
            });
        }
        let (oh, ow) = self.output_hw()?;
        Ok((batch, oh, ow))
    }

    fn input_coordinate(&self, output: (usize, usize), kernel: (usize, usize)) -> Option<usize> {
        let row = output.0 * self.stride.0 + kernel.0 * self.dilation.0;
        let col = output.1 * self.stride.1 + kernel.1 * self.dilation.1;
        let row = row.checked_sub(self.padding.0)?;
        let col = col.checked_sub(self.padding.1)?;
        if row < self.input_hw.0 && col < self.input_hw.1 {
            Some(row * self.input_hw.1 + col)
        } else {
            None
        }
    }

    fn emit_meta(
        &self,
        op_name: &'static str,
        batch: usize,
        output_hw: (usize, usize),
        backend: &'static str,
        requested_backend: &'static str,
        fallback: Option<&str>,
    ) {
        emit_tensor_op(
            op_name,
            &[batch, self.channels, self.input_hw.0, self.input_hw.1],
            &[batch, self.channels, output_hw.0, output_hw.1],
        );
        emit_tensor_op_meta(op_name, || {
            let mut data = serde_json::json!({
                "backend": backend,
                "requested_backend": requested_backend,
                "kernel": "depthwise_conv2d",
                "batch": batch,
                "channels": self.channels,
                "input_height": self.input_hw.0,
                "input_width": self.input_hw.1,
                "output_height": output_hw.0,
                "output_width": output_hw.1,
                "kernel_height": self.kernel.0,
                "kernel_width": self.kernel.1,
                "weight_values": self.channels * self.kernel.0 * self.kernel.1,
                "empty": batch == 0,
            });
            if let Some(message) = fallback {
                data["fallback"] = serde_json::json!({"from": "wgpu", "message": message});
            }
            data
        });
    }

    #[cfg(feature = "wgpu")]
    fn forward_wgpu(
        &self,
        input: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> Result<Tensor, String> {
        let pad_h = i32::try_from(self.padding.0)
            .map_err(|_| "depthwise padding exceeds shader index range".to_string())?;
        let pad_w = i32::try_from(self.padding.1)
            .map_err(|_| "depthwise padding exceeds shader index range".to_string())?;
        let data = wgpu_dense::depthwise_conv2d_forward(
            input.data(),
            self.weight.value().data(),
            self.bias.value().data(),
            batch,
            self.channels,
            self.input_hw.0,
            self.input_hw.1,
            self.kernel.0,
            self.kernel.1,
            self.stride.0,
            self.stride.1,
            pad_h,
            pad_w,
            self.dilation.0,
            self.dilation.1,
            oh,
            ow,
        )?;
        Tensor::from_vec(batch, self.channels * oh * ow, data).map_err(|err| err.to_string())
    }
}

impl Module for DepthwiseConv2d {
    #[cfg(feature = "wgpu")]
    fn forward_resident(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::ResidentTensor, crate::resident::InferenceError>
    {
        let (weight, bias) = self.resident_parameters_for(input)?;
        Ok(input.depthwise_conv2d(&weight, &bias, self.stride, self.padding, self.dilation)?)
    }

    #[cfg(feature = "wgpu")]
    fn forward_resident_snapshot(
        &self,
        input: &st_backend_wgpu::resident_tensor::ResidentTensor,
    ) -> Result<st_backend_wgpu::resident_tensor::TensorReadback, crate::resident::InferenceError>
    {
        Ok(self.forward_resident(input)?.snapshot()?)
    }

    #[cfg(feature = "wgpu")]
    fn clear_resident_forward_cache(&self) {
        *self.resident.borrow_mut() = None;
    }

    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, oh, ow) = self.validate_input(input)?;
        let output_values = batch
            .saturating_mul(self.channels)
            .saturating_mul(oh)
            .saturating_mul(ow);
        let work = output_values
            .saturating_mul(self.kernel.0)
            .saturating_mul(self.kernel.1);
        let route = current_tensor_util_route(output_values);
        let requested_backend = route.requested_backend_label();
        let attempt_wgpu = batch > 0 && should_attempt_depthwise_wgpu(route.selected_backend, work);
        let mut fallback = None;
        if attempt_wgpu {
            #[cfg(feature = "wgpu")]
            let result = self.forward_wgpu(input, batch, oh, ow);
            #[cfg(not(feature = "wgpu"))]
            let result: Result<Tensor, String> = Err("wgpu feature is not enabled".into());
            match result {
                Ok(output) => {
                    self.emit_meta(
                        "depthwise_conv2d_forward",
                        batch,
                        (oh, ow),
                        "wgpu_dense",
                        requested_backend,
                        None,
                    );
                    return Ok(output);
                }
                Err(message) if current_accelerator_fallback().allows_fallback() => {
                    fallback = Some(message);
                }
                Err(message) => {
                    return Err(TensorError::BackendFailure {
                        backend: "wgpu",
                        message,
                    });
                }
            }
        }
        let input_spatial = self.input_hw.0 * self.input_hw.1;
        let output_spatial = oh * ow;
        let span = self.kernel.0 * self.kernel.1;
        let mut output = Tensor::zeros(batch, self.channels * output_spatial)?;
        let input_data = input.data();
        let weight_data = self.weight.value().data();
        let bias_data = self.bias.value().data();
        let output_data = output.data_mut();
        for b in 0..batch {
            for channel in 0..self.channels {
                for y in 0..oh {
                    for x in 0..ow {
                        let mut value = bias_data[channel];
                        for kh in 0..self.kernel.0 {
                            for kw in 0..self.kernel.1 {
                                if let Some(position) = self.input_coordinate((y, x), (kh, kw)) {
                                    let input_idx =
                                        (b * self.channels + channel) * input_spatial + position;
                                    let weight_idx = channel * span + kh * self.kernel.1 + kw;
                                    value += input_data[input_idx] * weight_data[weight_idx];
                                }
                            }
                        }
                        if !value.is_finite() {
                            return Err(TensorError::NonFiniteValue {
                                label: "depthwise_conv2d_output",
                                value,
                            });
                        }
                        let output_idx =
                            (b * self.channels + channel) * output_spatial + y * ow + x;
                        output_data[output_idx] = value;
                    }
                }
            }
        }
        self.emit_meta(
            "depthwise_conv2d_forward",
            batch,
            (oh, ow),
            "cpu",
            requested_backend,
            fallback.as_deref(),
        );
        Ok(output)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, oh, ow) = self.validate_input(input)?;
        let input_spatial = self.input_hw.0 * self.input_hw.1;
        let output_spatial = oh * ow;
        let expected = (batch, self.channels * output_spatial);
        if grad_output.shape() != expected {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: expected,
            });
        }
        if batch == 0 {
            let grad_input = Tensor::zeros(0, self.channels * input_spatial)?;
            self.emit_meta(
                "depthwise_conv2d_backward",
                batch,
                (oh, ow),
                "cpu",
                "cpu",
                None,
            );
            return Ok(grad_input);
        }
        let span = self.kernel.0 * self.kernel.1;
        let mut grad_weight = vec![0.0f32; self.channels * span];
        let mut grad_bias = vec![0.0f32; self.channels];
        let mut grad_input = Tensor::zeros(batch, self.channels * input_spatial)?;
        let input_data = input.data();
        let seed_data = grad_output.data();
        let weight_data = self.weight.value().data();
        let grad_input_data = grad_input.data_mut();
        for b in 0..batch {
            for channel in 0..self.channels {
                for y in 0..oh {
                    for x in 0..ow {
                        let output_idx =
                            (b * self.channels + channel) * output_spatial + y * ow + x;
                        let seed = seed_data[output_idx];
                        grad_bias[channel] += seed;
                        for kh in 0..self.kernel.0 {
                            for kw in 0..self.kernel.1 {
                                if let Some(position) = self.input_coordinate((y, x), (kh, kw)) {
                                    let input_idx =
                                        (b * self.channels + channel) * input_spatial + position;
                                    let weight_idx = channel * span + kh * self.kernel.1 + kw;
                                    grad_weight[weight_idx] += seed * input_data[input_idx];
                                    grad_input_data[input_idx] += seed * weight_data[weight_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
        validate_finite_gradient("depthwise_conv2d_weight_gradient", &grad_weight)?;
        validate_finite_gradient("depthwise_conv2d_bias_gradient", &grad_bias)?;
        validate_finite_gradient("depthwise_conv2d_input_gradient", grad_input.data())?;
        self.weight
            .accumulate_euclidean(&Tensor::from_vec(self.channels, span, grad_weight)?)?;
        self.bias
            .accumulate_euclidean(&Tensor::from_vec(1, self.channels, grad_bias)?)?;
        self.emit_meta(
            "depthwise_conv2d_backward",
            batch,
            (oh, ow),
            "cpu",
            "cpu",
            None,
        );
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)
    }
}

#[derive(Debug)]
pub struct Conv3d {
    weight: Parameter,
    bias: Parameter,
    in_channels: usize,
    out_channels: usize,
    kernel: (usize, usize, usize),
    stride: (usize, usize, usize),
    padding: (usize, usize, usize),
    dilation: (usize, usize, usize),
    input_dhw: (usize, usize, usize),
}

impl Conv3d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        dilation: (usize, usize, usize),
        input_dhw: (usize, usize, usize),
    ) -> PureResult<Self> {
        validate_positive(in_channels, "in_channels")?;
        validate_positive(out_channels, "out_channels")?;
        validate_positive(kernel.0, "kernel_d")?;
        validate_positive(kernel.1, "kernel_h")?;
        validate_positive(kernel.2, "kernel_w")?;
        validate_positive(stride.0, "stride_d")?;
        validate_positive(stride.1, "stride_h")?;
        validate_positive(stride.2, "stride_w")?;
        validate_positive(dilation.0, "dilation_d")?;
        validate_positive(dilation.1, "dilation_h")?;
        validate_positive(dilation.2, "dilation_w")?;
        validate_positive(input_dhw.0, "input_depth")?;
        validate_positive(input_dhw.1, "input_height")?;
        validate_positive(input_dhw.2, "input_width")?;
        let name = name.into();
        let kernel_volume = kernel.0 * kernel.1 * kernel.2;
        let mut seed = 0.015f32;
        let weight = Tensor::from_fn(out_channels, in_channels * kernel_volume, |_r, _c| {
            let value = seed;
            seed = (seed * 1.41).rem_euclid(0.11).max(3e-3);
            value
        })?;
        let bias = Tensor::zeros(1, out_channels)?;
        let conv = Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), bias),
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            input_dhw,
        };
        conv.output_dhw()?;
        Ok(conv)
    }

    pub fn set_dilation(&mut self, dilation: (usize, usize, usize)) -> PureResult<()> {
        validate_positive(dilation.0, "dilation_d")?;
        validate_positive(dilation.1, "dilation_h")?;
        validate_positive(dilation.2, "dilation_w")?;
        let previous = self.dilation;
        self.dilation = dilation;
        if let Err(error) = self.output_dhw() {
            self.dilation = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn with_dilation(mut self, dilation: (usize, usize, usize)) -> PureResult<Self> {
        self.set_dilation(dilation)?;
        Ok(self)
    }

    fn output_dhw(&self) -> PureResult<(usize, usize, usize)> {
        let (d, h, w) = self.input_dhw;
        let eff_kd = dilated_extent(self.kernel.0, self.dilation.0)?;
        let eff_kh = dilated_extent(self.kernel.1, self.dilation.1)?;
        let eff_kw = dilated_extent(self.kernel.2, self.dilation.2)?;
        let (pd, ph, pw) = self.padding;
        let (sd, sh, sw) = self.stride;
        if d + 2 * pd < eff_kd || h + 2 * ph < eff_kh || w + 2 * pw < eff_kw {
            return Err(TensorError::InvalidDimensions {
                rows: d + 2 * pd,
                cols: eff_kd.max(eff_kh.max(eff_kw)),
            });
        }
        let od = (d + 2 * pd - eff_kd) / sd + 1;
        let oh = (h + 2 * ph - eff_kh) / sh + 1;
        let ow = (w + 2 * pw - eff_kw) / sw + 1;
        Ok((od, oh, ow))
    }

    fn input_volume(&self) -> PureResult<usize> {
        shape_product(&[self.input_dhw.0, self.input_dhw.1, self.input_dhw.2])
    }

    fn kernel_volume(&self) -> PureResult<usize> {
        shape_product(&[self.kernel.0, self.kernel.1, self.kernel.2])
    }

    #[cfg(feature = "wgpu")]
    fn grad_output_to_matrix(
        &self,
        grad_output: &Tensor,
        batch: usize,
        od: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Tensor> {
        let mut matrix = Tensor::zeros(batch * od * oh * ow, self.out_channels)?;
        let grad_cols = grad_output.shape().1;
        let spatial = od * oh * ow;
        let grad_data = grad_output.data();
        let matrix_data = matrix.data_mut();
        for b in 0..batch {
            let grad_row = &grad_data[b * grad_cols..(b + 1) * grad_cols];
            for od_idx in 0..od {
                for oh_idx in 0..oh {
                    for ow_idx in 0..ow {
                        let row_index = (((b * od) + od_idx) * oh + oh_idx) * ow + ow_idx;
                        let offset = row_index * self.out_channels;
                        for oc in 0..self.out_channels {
                            let grad_idx = oc * spatial + od_idx * (oh * ow) + oh_idx * ow + ow_idx;
                            matrix_data[offset + oc] = grad_row[grad_idx];
                        }
                    }
                }
            }
        }
        Ok(matrix)
    }

    #[cfg(feature = "wgpu")]
    #[allow(dead_code)]
    fn try_grad_input_wgpu(
        &self,
        grad_output: &Tensor,
        batch: usize,
        od: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Option<Tensor>> {
        if !wgpu_dense::is_available() {
            return Ok(None);
        }
        let kernel_volume = self.kernel_volume()?;
        let span =
            self.in_channels
                .checked_mul(kernel_volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: kernel_volume,
                })?;
        let rows = batch
            .checked_mul(od)
            .and_then(|value| value.checked_mul(oh))
            .and_then(|value| value.checked_mul(ow))
            .ok_or(TensorError::InvalidDimensions {
                rows: batch,
                cols: od * oh * ow,
            })?;
        let total_work = rows
            .checked_mul(span)
            .and_then(|value| value.checked_mul(self.out_channels))
            .unwrap_or(usize::MAX);
        if total_work < 4096 {
            return Ok(None);
        }
        let pad_d = match i32::try_from(self.padding.0) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_h = match i32::try_from(self.padding.1) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_w = match i32::try_from(self.padding.2) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let grad_matrix = self.grad_output_to_matrix(grad_output, batch, od, oh, ow)?;
        let maybe = wgpu_dense::conv3d_grad_input_fused(
            grad_matrix.data(),
            self.weight.value().data(),
            batch,
            self.in_channels,
            self.input_dhw.0,
            self.input_dhw.1,
            self.input_dhw.2,
            self.kernel.0,
            self.kernel.1,
            self.kernel.2,
            self.stride.0,
            self.stride.1,
            self.stride.2,
            pad_d,
            pad_h,
            pad_w,
            self.dilation.0,
            self.dilation.1,
            self.dilation.2,
            od,
            oh,
            ow,
            self.out_channels,
        );
        let buffer = match maybe {
            Ok(buffer) => buffer,
            Err(_) => return Ok(None),
        };
        Tensor::from_vec(
            batch,
            self.in_channels * self.input_dhw.0 * self.input_dhw.1 * self.input_dhw.2,
            buffer,
        )
        .map(Some)
        .or(Ok(None))
    }

    #[cfg(not(feature = "wgpu"))]
    #[allow(dead_code)]
    fn try_grad_input_wgpu(
        &self,
        _grad_output: &Tensor,
        _batch: usize,
        _od: usize,
        _oh: usize,
        _ow: usize,
    ) -> PureResult<Option<Tensor>> {
        Ok(None)
    }
}

impl Module for Conv3d {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let volume = self.input_volume()?;
        let expected_cols =
            self.in_channels
                .checked_mul(volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: volume,
                })?;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (batch, cols),
                right: (batch, expected_cols),
            });
        }
        let (od, oh, ow) = self.output_dhw()?;
        let output_volume = od * oh * ow;
        let mut out = Tensor::zeros(batch, self.out_channels * output_volume)?;
        let weight = self.weight.value();
        let bias = self.bias.value();
        let bias_data = bias.data();
        let weight_data = weight.data();
        let kernel_volume = self.kernel_volume()?;
        let out_cols = out.shape().1;
        let plane = self.input_dhw.1 * self.input_dhw.2;
        let area = self.input_dhw.2;
        {
            let input_data = input.data();
            let out_data = out.data_mut();
            for b in 0..batch {
                let row = &input_data[b * cols..(b + 1) * cols];
                let out_row = &mut out_data[b * out_cols..(b + 1) * out_cols];
                for oc in 0..self.out_channels {
                    let weight_row = &weight_data[oc * (self.in_channels * kernel_volume)
                        ..(oc + 1) * (self.in_channels * kernel_volume)];
                    let bias = bias_data[oc];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                let mut acc = bias;
                                for ic in 0..self.in_channels {
                                    let channel_offset = ic * volume;
                                    for kd in 0..self.kernel.0 {
                                        let pos_d = od_idx * self.stride.0 + kd * self.dilation.0;
                                        if pos_d < self.padding.0 {
                                            continue;
                                        }
                                        let idx_d = pos_d - self.padding.0;
                                        if idx_d >= self.input_dhw.0 {
                                            continue;
                                        }
                                        for kh in 0..self.kernel.1 {
                                            let pos_h =
                                                oh_idx * self.stride.1 + kh * self.dilation.1;
                                            if pos_h < self.padding.1 {
                                                continue;
                                            }
                                            let idx_h = pos_h - self.padding.1;
                                            if idx_h >= self.input_dhw.1 {
                                                continue;
                                            }
                                            for kw in 0..self.kernel.2 {
                                                let pos_w =
                                                    ow_idx * self.stride.2 + kw * self.dilation.2;
                                                if pos_w < self.padding.2 {
                                                    continue;
                                                }
                                                let idx_w = pos_w - self.padding.2;
                                                if idx_w >= self.input_dhw.2 {
                                                    continue;
                                                }
                                                let index = channel_offset
                                                    + idx_d * plane
                                                    + idx_h * area
                                                    + idx_w;
                                                let input_val = row[index];
                                                let weight_idx = ic * kernel_volume
                                                    + kd * (self.kernel.1 * self.kernel.2)
                                                    + kh * self.kernel.2
                                                    + kw;
                                                acc += input_val * weight_row[weight_idx];
                                            }
                                        }
                                    }
                                }
                                let out_idx =
                                    oc * output_volume + od_idx * (oh * ow) + oh_idx * ow + ow_idx;
                                out_row[out_idx] = acc;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let volume = self.input_volume()?;
        let expected_cols =
            self.in_channels
                .checked_mul(volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: volume,
                })?;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (batch, cols),
                right: (batch, expected_cols),
            });
        }
        let (od, oh, ow) = self.output_dhw()?;
        let output_volume = od * oh * ow;
        if grad_output.shape() != (batch, self.out_channels * output_volume) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (batch, self.out_channels * output_volume),
            });
        }
        if batch == 0 {
            return Tensor::zeros(batch, cols);
        }
        let kernel_volume = self.kernel_volume()?;
        let span = self.in_channels * kernel_volume;
        let mut grad_weight = Tensor::zeros(self.out_channels, span)?;
        let mut grad_bias = vec![0.0f32; self.out_channels];
        #[cfg(feature = "wgpu")]
        let (mut grad_input, gpu_grad_input) = {
            let maybe = self.try_grad_input_wgpu(grad_output, batch, od, oh, ow)?;
            match maybe {
                Some(tensor) => (tensor, true),
                None => (Tensor::zeros(batch, cols)?, false),
            }
        };
        #[cfg(not(feature = "wgpu"))]
        let (mut grad_input, gpu_grad_input) = (Tensor::zeros(batch, cols)?, false);
        let weight = self.weight.value();
        let weight_data = weight.data();
        let grad_out_cols = grad_output.shape().1;
        let plane = self.input_dhw.1 * self.input_dhw.2;
        let area = self.input_dhw.2;
        if gpu_grad_input {
            let grad_weight_data = grad_weight.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let grad_row = &grad_output.data()[b * grad_out_cols..(b + 1) * grad_out_cols];
                for oc in 0..self.out_channels {
                    let _weight_row = &weight_data[oc * span..(oc + 1) * span];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                let go = grad_row[oc * output_volume
                                    + od_idx * (oh * ow)
                                    + oh_idx * ow
                                    + ow_idx];
                                grad_bias[oc] += go;
                                for ic in 0..self.in_channels {
                                    let channel_offset = ic * volume;
                                    for kd in 0..self.kernel.0 {
                                        let pos_d = od_idx * self.stride.0 + kd * self.dilation.0;
                                        if pos_d < self.padding.0 {
                                            continue;
                                        }
                                        let idx_d = pos_d - self.padding.0;
                                        if idx_d >= self.input_dhw.0 {
                                            continue;
                                        }
                                        for kh in 0..self.kernel.1 {
                                            let pos_h =
                                                oh_idx * self.stride.1 + kh * self.dilation.1;
                                            if pos_h < self.padding.1 {
                                                continue;
                                            }
                                            let idx_h = pos_h - self.padding.1;
                                            if idx_h >= self.input_dhw.1 {
                                                continue;
                                            }
                                            for kw in 0..self.kernel.2 {
                                                let pos_w =
                                                    ow_idx * self.stride.2 + kw * self.dilation.2;
                                                if pos_w < self.padding.2 {
                                                    continue;
                                                }
                                                let idx_w = pos_w - self.padding.2;
                                                if idx_w >= self.input_dhw.2 {
                                                    continue;
                                                }
                                                let index = channel_offset
                                                    + idx_d * plane
                                                    + idx_h * area
                                                    + idx_w;
                                                let input_val = row[index];
                                                let weight_idx = ic * kernel_volume
                                                    + kd * (self.kernel.1 * self.kernel.2)
                                                    + kh * self.kernel.2
                                                    + kw;
                                                grad_weight_data[oc * span + weight_idx] +=
                                                    go * input_val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let grad_weight_data = grad_weight.data_mut();
            let grad_input_cols = grad_input.shape().1;
            let grad_input_data = grad_input.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let grad_row = &grad_output.data()[b * grad_out_cols..(b + 1) * grad_out_cols];
                let grad_in_row =
                    &mut grad_input_data[b * grad_input_cols..(b + 1) * grad_input_cols];
                for oc in 0..self.out_channels {
                    let weight_row = &weight_data[oc * span..(oc + 1) * span];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                let go = grad_row[oc * output_volume
                                    + od_idx * (oh * ow)
                                    + oh_idx * ow
                                    + ow_idx];
                                grad_bias[oc] += go;
                                for ic in 0..self.in_channels {
                                    let channel_offset = ic * volume;
                                    for kd in 0..self.kernel.0 {
                                        let pos_d = od_idx * self.stride.0 + kd * self.dilation.0;
                                        if pos_d < self.padding.0 {
                                            continue;
                                        }
                                        let idx_d = pos_d - self.padding.0;
                                        if idx_d >= self.input_dhw.0 {
                                            continue;
                                        }
                                        for kh in 0..self.kernel.1 {
                                            let pos_h =
                                                oh_idx * self.stride.1 + kh * self.dilation.1;
                                            if pos_h < self.padding.1 {
                                                continue;
                                            }
                                            let idx_h = pos_h - self.padding.1;
                                            if idx_h >= self.input_dhw.1 {
                                                continue;
                                            }
                                            for kw in 0..self.kernel.2 {
                                                let pos_w =
                                                    ow_idx * self.stride.2 + kw * self.dilation.2;
                                                if pos_w < self.padding.2 {
                                                    continue;
                                                }
                                                let idx_w = pos_w - self.padding.2;
                                                if idx_w >= self.input_dhw.2 {
                                                    continue;
                                                }
                                                let index = channel_offset
                                                    + idx_d * plane
                                                    + idx_h * area
                                                    + idx_w;
                                                let input_val = row[index];
                                                let weight_idx = ic * kernel_volume
                                                    + kd * (self.kernel.1 * self.kernel.2)
                                                    + kh * self.kernel.2
                                                    + kw;
                                                grad_weight_data[oc * span + weight_idx] +=
                                                    go * input_val;
                                                grad_in_row[index] += go * weight_row[weight_idx];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        validate_finite_gradient("conv3d_weight_gradient", grad_weight.data())?;
        validate_finite_gradient("conv3d_bias_gradient", &grad_bias)?;
        let bias_tensor = Tensor::from_vec(1, self.out_channels, grad_bias)?;
        self.weight.accumulate_euclidean(&grad_weight)?;
        self.bias.accumulate_euclidean(&bias_tensor)?;
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)?;
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)?;
        Ok(())
    }
}

#[derive(Debug)]
pub struct Conv4d {
    weight: Parameter,
    bias: Parameter,
    in_channels: usize,
    out_channels: usize,
    kernel: (usize, usize, usize, usize),
    stride: (usize, usize, usize, usize),
    padding: (usize, usize, usize, usize),
    dilation: (usize, usize, usize, usize),
    input_dims: (usize, usize, usize, usize),
}

impl Conv4d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize, usize, usize),
        stride: (usize, usize, usize, usize),
        padding: (usize, usize, usize, usize),
        dilation: (usize, usize, usize, usize),
        input_dims: (usize, usize, usize, usize),
    ) -> PureResult<Self> {
        validate_positive(in_channels, "in_channels")?;
        validate_positive(out_channels, "out_channels")?;
        validate_positive(kernel.0, "kernel_d")?;
        validate_positive(kernel.1, "kernel_h")?;
        validate_positive(kernel.2, "kernel_w")?;
        validate_positive(kernel.3, "kernel_t")?;
        validate_positive(stride.0, "stride_d")?;
        validate_positive(stride.1, "stride_h")?;
        validate_positive(stride.2, "stride_w")?;
        validate_positive(stride.3, "stride_t")?;
        validate_positive(dilation.0, "dilation_d")?;
        validate_positive(dilation.1, "dilation_h")?;
        validate_positive(dilation.2, "dilation_w")?;
        validate_positive(dilation.3, "dilation_t")?;
        validate_positive(input_dims.0, "input_depth")?;
        validate_positive(input_dims.1, "input_height")?;
        validate_positive(input_dims.2, "input_width")?;
        validate_positive(input_dims.3, "input_time")?;
        let name = name.into();
        let kernel_volume = shape_product(&[kernel.0, kernel.1, kernel.2, kernel.3])?;
        let mut seed = 0.017f32;
        let weight = Tensor::from_fn(out_channels, in_channels * kernel_volume, |_r, _c| {
            let value = seed;
            seed = (seed * 1.29).rem_euclid(0.09).max(2e-3);
            value
        })?;
        let bias = Tensor::zeros(1, out_channels)?;
        let conv = Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), bias),
            in_channels,
            out_channels,
            kernel,
            stride,
            padding,
            dilation,
            input_dims,
        };
        conv.output_dims()?;
        Ok(conv)
    }

    pub fn set_dilation(&mut self, dilation: (usize, usize, usize, usize)) -> PureResult<()> {
        validate_positive(dilation.0, "dilation_d")?;
        validate_positive(dilation.1, "dilation_h")?;
        validate_positive(dilation.2, "dilation_w")?;
        validate_positive(dilation.3, "dilation_t")?;
        let previous = self.dilation;
        self.dilation = dilation;
        if let Err(error) = self.output_dims() {
            self.dilation = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn with_dilation(mut self, dilation: (usize, usize, usize, usize)) -> PureResult<Self> {
        self.set_dilation(dilation)?;
        Ok(self)
    }

    fn output_dims(&self) -> PureResult<(usize, usize, usize, usize)> {
        let (d, h, w, t) = self.input_dims;
        let eff_kd = dilated_extent(self.kernel.0, self.dilation.0)?;
        let eff_kh = dilated_extent(self.kernel.1, self.dilation.1)?;
        let eff_kw = dilated_extent(self.kernel.2, self.dilation.2)?;
        let eff_kt = dilated_extent(self.kernel.3, self.dilation.3)?;
        let (pd, ph, pw, pt) = self.padding;
        let (sd, sh, sw, st) = self.stride;
        if d + 2 * pd < eff_kd || h + 2 * ph < eff_kh || w + 2 * pw < eff_kw || t + 2 * pt < eff_kt
        {
            return Err(TensorError::InvalidDimensions {
                rows: d + 2 * pd,
                cols: eff_kd.max(eff_kh.max(eff_kw.max(eff_kt))),
            });
        }
        let od = (d + 2 * pd - eff_kd) / sd + 1;
        let oh = (h + 2 * ph - eff_kh) / sh + 1;
        let ow = (w + 2 * pw - eff_kw) / sw + 1;
        let ot = (t + 2 * pt - eff_kt) / st + 1;
        Ok((od, oh, ow, ot))
    }

    fn input_volume(&self) -> PureResult<usize> {
        shape_product(&[
            self.input_dims.0,
            self.input_dims.1,
            self.input_dims.2,
            self.input_dims.3,
        ])
    }

    fn kernel_volume(&self) -> PureResult<usize> {
        shape_product(&[self.kernel.0, self.kernel.1, self.kernel.2, self.kernel.3])
    }

    #[cfg(feature = "wgpu")]
    fn grad_output_to_matrix(
        &self,
        grad_output: &Tensor,
        batch: usize,
        od: usize,
        oh: usize,
        ow: usize,
        ot: usize,
    ) -> PureResult<Tensor> {
        let mut matrix = Tensor::zeros(batch * od * oh * ow * ot, self.out_channels)?;
        let grad_cols = grad_output.shape().1;
        let spatial = od * oh * ow * ot;
        let grad_data = grad_output.data();
        let matrix_data = matrix.data_mut();
        for b in 0..batch {
            let grad_row = &grad_data[b * grad_cols..(b + 1) * grad_cols];
            for od_idx in 0..od {
                for oh_idx in 0..oh {
                    for ow_idx in 0..ow {
                        for ot_idx in 0..ot {
                            let row_index =
                                ((((b * od) + od_idx) * oh + oh_idx) * ow + ow_idx) * ot + ot_idx;
                            let offset = row_index * self.out_channels;
                            for oc in 0..self.out_channels {
                                let grad_idx = oc * spatial
                                    + od_idx * (oh * ow * ot)
                                    + oh_idx * (ow * ot)
                                    + ow_idx * ot
                                    + ot_idx;
                                matrix_data[offset + oc] = grad_row[grad_idx];
                            }
                        }
                    }
                }
            }
        }
        Ok(matrix)
    }

    #[cfg(feature = "wgpu")]
    #[allow(dead_code)]
    fn try_grad_input_wgpu(
        &self,
        grad_output: &Tensor,
        batch: usize,
        od: usize,
        oh: usize,
        ow: usize,
        ot: usize,
    ) -> PureResult<Option<Tensor>> {
        if !wgpu_dense::is_available() {
            return Ok(None);
        }
        let kernel_volume = self.kernel_volume()?;
        let span =
            self.in_channels
                .checked_mul(kernel_volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: kernel_volume,
                })?;
        let rows = batch
            .checked_mul(od)
            .and_then(|value| value.checked_mul(oh))
            .and_then(|value| value.checked_mul(ow))
            .and_then(|value| value.checked_mul(ot))
            .ok_or(TensorError::InvalidDimensions {
                rows: batch,
                cols: od * oh * ow * ot,
            })?;
        let total_work = rows
            .checked_mul(span)
            .and_then(|value| value.checked_mul(self.out_channels))
            .unwrap_or(usize::MAX);
        if total_work < 4096 {
            return Ok(None);
        }
        let pad_d = match i32::try_from(self.padding.0) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_h = match i32::try_from(self.padding.1) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_w = match i32::try_from(self.padding.2) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_t = match i32::try_from(self.padding.3) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let grad_matrix = self.grad_output_to_matrix(grad_output, batch, od, oh, ow, ot)?;
        let maybe = wgpu_dense::conv4d_grad_input_fused(
            grad_matrix.data(),
            self.weight.value().data(),
            batch,
            self.in_channels,
            self.input_dims.0,
            self.input_dims.1,
            self.input_dims.2,
            self.input_dims.3,
            self.kernel.0,
            self.kernel.1,
            self.kernel.2,
            self.kernel.3,
            self.stride.0,
            self.stride.1,
            self.stride.2,
            self.stride.3,
            pad_d,
            pad_h,
            pad_w,
            pad_t,
            self.dilation.0,
            self.dilation.1,
            self.dilation.2,
            self.dilation.3,
            od,
            oh,
            ow,
            ot,
            self.out_channels,
        );
        let buffer = match maybe {
            Ok(buffer) => buffer,
            Err(_) => return Ok(None),
        };
        Tensor::from_vec(
            batch,
            self.in_channels
                * self.input_dims.0
                * self.input_dims.1
                * self.input_dims.2
                * self.input_dims.3,
            buffer,
        )
        .map(Some)
        .or(Ok(None))
    }

    #[cfg(not(feature = "wgpu"))]
    #[allow(dead_code)]
    fn try_grad_input_wgpu(
        &self,
        _grad_output: &Tensor,
        _batch: usize,
        _od: usize,
        _oh: usize,
        _ow: usize,
        _ot: usize,
    ) -> PureResult<Option<Tensor>> {
        Ok(None)
    }
}

impl Module for Conv4d {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let volume = self.input_volume()?;
        let expected_cols =
            self.in_channels
                .checked_mul(volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: volume,
                })?;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (batch, cols),
                right: (batch, expected_cols),
            });
        }
        let (od, oh, ow, ot) = self.output_dims()?;
        let output_volume = od * oh * ow * ot;
        let mut out = Tensor::zeros(batch, self.out_channels * output_volume)?;
        let weight = self.weight.value();
        let bias = self.bias.value();
        let weight_data = weight.data();
        let bias_data = bias.data();
        let kernel_volume = self.kernel_volume()?;
        let out_cols = out.shape().1;
        let plane = self.input_dims.1 * self.input_dims.2 * self.input_dims.3;
        let area = self.input_dims.2 * self.input_dims.3;
        let line = self.input_dims.3;
        {
            let out_data = out.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let out_row = &mut out_data[b * out_cols..(b + 1) * out_cols];
                for oc in 0..self.out_channels {
                    let weight_row = &weight_data[oc * (self.in_channels * kernel_volume)
                        ..(oc + 1) * (self.in_channels * kernel_volume)];
                    let bias = bias_data[oc];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                for ot_idx in 0..ot {
                                    let mut acc = bias;
                                    for ic in 0..self.in_channels {
                                        let channel_offset = ic * volume;
                                        for kd in 0..self.kernel.0 {
                                            let pos_d =
                                                od_idx * self.stride.0 + kd * self.dilation.0;
                                            if pos_d < self.padding.0 {
                                                continue;
                                            }
                                            let idx_d = pos_d - self.padding.0;
                                            if idx_d >= self.input_dims.0 {
                                                continue;
                                            }
                                            for kh in 0..self.kernel.1 {
                                                let pos_h =
                                                    oh_idx * self.stride.1 + kh * self.dilation.1;
                                                if pos_h < self.padding.1 {
                                                    continue;
                                                }
                                                let idx_h = pos_h - self.padding.1;
                                                if idx_h >= self.input_dims.1 {
                                                    continue;
                                                }
                                                for kw in 0..self.kernel.2 {
                                                    let pos_w = ow_idx * self.stride.2
                                                        + kw * self.dilation.2;
                                                    if pos_w < self.padding.2 {
                                                        continue;
                                                    }
                                                    let idx_w = pos_w - self.padding.2;
                                                    if idx_w >= self.input_dims.2 {
                                                        continue;
                                                    }
                                                    for kt in 0..self.kernel.3 {
                                                        let pos_t = ot_idx * self.stride.3
                                                            + kt * self.dilation.3;
                                                        if pos_t < self.padding.3 {
                                                            continue;
                                                        }
                                                        let idx_t = pos_t - self.padding.3;
                                                        if idx_t >= self.input_dims.3 {
                                                            continue;
                                                        }
                                                        let index = channel_offset
                                                            + idx_d * plane
                                                            + idx_h * area
                                                            + idx_w * line
                                                            + idx_t;
                                                        let input_val = row[index];
                                                        let weight_idx = ic * kernel_volume
                                                            + kd * (self.kernel.1
                                                                * self.kernel.2
                                                                * self.kernel.3)
                                                            + kh * (self.kernel.2 * self.kernel.3)
                                                            + kw * self.kernel.3
                                                            + kt;
                                                        acc += input_val * weight_row[weight_idx];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    let out_idx = oc * output_volume
                                        + od_idx * (oh * ow * ot)
                                        + oh_idx * (ow * ot)
                                        + ow_idx * ot
                                        + ot_idx;
                                    out_row[out_idx] = acc;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let volume = self.input_volume()?;
        let expected_cols =
            self.in_channels
                .checked_mul(volume)
                .ok_or(TensorError::InvalidDimensions {
                    rows: self.in_channels,
                    cols: volume,
                })?;
        if cols != expected_cols {
            return Err(TensorError::ShapeMismatch {
                left: (batch, cols),
                right: (batch, expected_cols),
            });
        }
        let (od, oh, ow, ot) = self.output_dims()?;
        let output_volume = od * oh * ow * ot;
        if grad_output.shape() != (batch, self.out_channels * output_volume) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (batch, self.out_channels * output_volume),
            });
        }
        if batch == 0 {
            return Tensor::zeros(batch, cols);
        }
        let kernel_volume = self.kernel_volume()?;
        let span = self.in_channels * kernel_volume;
        let mut grad_weight = Tensor::zeros(self.out_channels, span)?;
        let mut grad_bias = vec![0.0f32; self.out_channels];
        #[cfg(feature = "wgpu")]
        let (mut grad_input, gpu_grad_input) = {
            let maybe = self.try_grad_input_wgpu(grad_output, batch, od, oh, ow, ot)?;
            match maybe {
                Some(tensor) => (tensor, true),
                None => (Tensor::zeros(batch, cols)?, false),
            }
        };
        #[cfg(not(feature = "wgpu"))]
        let (mut grad_input, gpu_grad_input) = (Tensor::zeros(batch, cols)?, false);
        let weight = self.weight.value();
        let weight_data = weight.data();
        let grad_out_cols = grad_output.shape().1;
        let plane = self.input_dims.1 * self.input_dims.2 * self.input_dims.3;
        let area = self.input_dims.2 * self.input_dims.3;
        let line = self.input_dims.3;
        if gpu_grad_input {
            let grad_weight_data = grad_weight.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let grad_row = &grad_output.data()[b * grad_out_cols..(b + 1) * grad_out_cols];
                for oc in 0..self.out_channels {
                    let _weight_row = &weight_data[oc * span..(oc + 1) * span];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                for ot_idx in 0..ot {
                                    let go = grad_row[oc * output_volume
                                        + od_idx * (oh * ow * ot)
                                        + oh_idx * (ow * ot)
                                        + ow_idx * ot
                                        + ot_idx];
                                    grad_bias[oc] += go;
                                    for ic in 0..self.in_channels {
                                        let channel_offset = ic * volume;
                                        for kd in 0..self.kernel.0 {
                                            let pos_d =
                                                od_idx * self.stride.0 + kd * self.dilation.0;
                                            if pos_d < self.padding.0 {
                                                continue;
                                            }
                                            let idx_d = pos_d - self.padding.0;
                                            if idx_d >= self.input_dims.0 {
                                                continue;
                                            }
                                            for kh in 0..self.kernel.1 {
                                                let pos_h =
                                                    oh_idx * self.stride.1 + kh * self.dilation.1;
                                                if pos_h < self.padding.1 {
                                                    continue;
                                                }
                                                let idx_h = pos_h - self.padding.1;
                                                if idx_h >= self.input_dims.1 {
                                                    continue;
                                                }
                                                for kw in 0..self.kernel.2 {
                                                    let pos_w = ow_idx * self.stride.2
                                                        + kw * self.dilation.2;
                                                    if pos_w < self.padding.2 {
                                                        continue;
                                                    }
                                                    let idx_w = pos_w - self.padding.2;
                                                    if idx_w >= self.input_dims.2 {
                                                        continue;
                                                    }
                                                    for kt in 0..self.kernel.3 {
                                                        let pos_t = ot_idx * self.stride.3
                                                            + kt * self.dilation.3;
                                                        if pos_t < self.padding.3 {
                                                            continue;
                                                        }
                                                        let idx_t = pos_t - self.padding.3;
                                                        if idx_t >= self.input_dims.3 {
                                                            continue;
                                                        }
                                                        let index = channel_offset
                                                            + idx_d * plane
                                                            + idx_h * area
                                                            + idx_w * line
                                                            + idx_t;
                                                        let input_val = row[index];
                                                        let weight_idx = ic * kernel_volume
                                                            + kd * (self.kernel.1
                                                                * self.kernel.2
                                                                * self.kernel.3)
                                                            + kh * (self.kernel.2 * self.kernel.3)
                                                            + kw * self.kernel.3
                                                            + kt;
                                                        grad_weight_data[oc * span + weight_idx] +=
                                                            go * input_val;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let grad_weight_data = grad_weight.data_mut();
            let grad_input_cols = grad_input.shape().1;
            let grad_input_data = grad_input.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let grad_row = &grad_output.data()[b * grad_out_cols..(b + 1) * grad_out_cols];
                let grad_in_row =
                    &mut grad_input_data[b * grad_input_cols..(b + 1) * grad_input_cols];
                for oc in 0..self.out_channels {
                    let weight_row = &weight_data[oc * span..(oc + 1) * span];
                    for od_idx in 0..od {
                        for oh_idx in 0..oh {
                            for ow_idx in 0..ow {
                                for ot_idx in 0..ot {
                                    let go = grad_row[oc * output_volume
                                        + od_idx * (oh * ow * ot)
                                        + oh_idx * (ow * ot)
                                        + ow_idx * ot
                                        + ot_idx];
                                    grad_bias[oc] += go;
                                    for ic in 0..self.in_channels {
                                        let channel_offset = ic * volume;
                                        for kd in 0..self.kernel.0 {
                                            let pos_d =
                                                od_idx * self.stride.0 + kd * self.dilation.0;
                                            if pos_d < self.padding.0 {
                                                continue;
                                            }
                                            let idx_d = pos_d - self.padding.0;
                                            if idx_d >= self.input_dims.0 {
                                                continue;
                                            }
                                            for kh in 0..self.kernel.1 {
                                                let pos_h =
                                                    oh_idx * self.stride.1 + kh * self.dilation.1;
                                                if pos_h < self.padding.1 {
                                                    continue;
                                                }
                                                let idx_h = pos_h - self.padding.1;
                                                if idx_h >= self.input_dims.1 {
                                                    continue;
                                                }
                                                for kw in 0..self.kernel.2 {
                                                    let pos_w = ow_idx * self.stride.2
                                                        + kw * self.dilation.2;
                                                    if pos_w < self.padding.2 {
                                                        continue;
                                                    }
                                                    let idx_w = pos_w - self.padding.2;
                                                    if idx_w >= self.input_dims.2 {
                                                        continue;
                                                    }
                                                    for kt in 0..self.kernel.3 {
                                                        let pos_t = ot_idx * self.stride.3
                                                            + kt * self.dilation.3;
                                                        if pos_t < self.padding.3 {
                                                            continue;
                                                        }
                                                        let idx_t = pos_t - self.padding.3;
                                                        if idx_t >= self.input_dims.3 {
                                                            continue;
                                                        }
                                                        let index = channel_offset
                                                            + idx_d * plane
                                                            + idx_h * area
                                                            + idx_w * line
                                                            + idx_t;
                                                        let input_val = row[index];
                                                        let weight_idx = ic * kernel_volume
                                                            + kd * (self.kernel.1
                                                                * self.kernel.2
                                                                * self.kernel.3)
                                                            + kh * (self.kernel.2 * self.kernel.3)
                                                            + kw * self.kernel.3
                                                            + kt;
                                                        grad_weight_data[oc * span + weight_idx] +=
                                                            go * input_val;
                                                        grad_in_row[index] +=
                                                            go * weight_row[weight_idx];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        validate_finite_gradient("conv4d_weight_gradient", grad_weight.data())?;
        validate_finite_gradient("conv4d_bias_gradient", &grad_bias)?;
        let bias_tensor = Tensor::from_vec(1, self.out_channels, grad_bias)?;
        self.weight.accumulate_euclidean(&grad_weight)?;
        self.bias.accumulate_euclidean(&bias_tensor)?;
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)?;
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)?;
        Ok(())
    }
}

#[derive(Debug)]
pub struct Conv6da {
    weight: Parameter,
    bias: Parameter,
    in_channels: usize,
    out_channels: usize,
    depth: usize,
    height: usize,
    width: usize,
    neighbor_offsets: Vec<(isize, isize, isize)>,
    neighbor_indices: Vec<Vec<usize>>,
    neighbor_count: usize,
    leech_projector: LeechProjector,
}

impl Conv6da {
    #[cfg(feature = "wgpu")]
    fn ramanujan_pi_boost() -> f64 {
        static BOOST: OnceLock<f64> = OnceLock::new();
        *BOOST.get_or_init(|| {
            if wgpu_dense::is_available() {
                if let Ok(value) = wgpu_dense::ramanujan_pi_gpu(RAMANUJAN_PI_ORDER) {
                    return value;
                }
            }
            ramanujan_pi(RAMANUJAN_PI_ORDER)
        })
    }

    #[cfg(not(feature = "wgpu"))]
    fn ramanujan_pi_boost() -> f64 {
        ramanujan_pi(RAMANUJAN_PI_ORDER)
    }

    fn ramanujan_pi_delta() -> f32 {
        (Self::ramanujan_pi_boost() - std::f64::consts::PI) as f32
    }

    pub fn new(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        grid: (usize, usize, usize),
        leech_rank: usize,
        leech_weight: f64,
    ) -> PureResult<Self> {
        Self::with_neighbors(
            name,
            in_channels,
            out_channels,
            grid,
            leech_rank,
            leech_weight,
            &DEFAULT_CONV6DA_OFFSETS,
        )
    }

    pub fn with_neighbors(
        name: impl Into<String>,
        in_channels: usize,
        out_channels: usize,
        grid: (usize, usize, usize),
        leech_rank: usize,
        leech_weight: f64,
        offsets: &[(isize, isize, isize)],
    ) -> PureResult<Self> {
        validate_positive(in_channels, "in_channels")?;
        validate_positive(out_channels, "out_channels")?;
        validate_positive(grid.0, "depth")?;
        validate_positive(grid.1, "height")?;
        validate_positive(grid.2, "width")?;
        if offsets.is_empty() {
            return Err(TensorError::EmptyInput("conv6da_neighbors"));
        }
        let name = name.into();
        let neighbor_count = offsets.len();
        let span = in_channels * neighbor_count;
        let depth = grid.0;
        let height = grid.1;
        let width = grid.2;
        let plane = height * width;
        let volume = depth * plane;
        let mut neighbor_indices = vec![vec![INVALID_NEIGHBOR; neighbor_count]; volume];
        for depth_idx in 0..depth {
            for height_idx in 0..height {
                for width_idx in 0..width {
                    let cell_index = depth_idx * plane + height_idx * width + width_idx;
                    for (offset_idx, (od, oh, ow)) in offsets.iter().enumerate() {
                        let nd = depth_idx as isize + *od;
                        let nh = height_idx as isize + *oh;
                        let nw = width_idx as isize + *ow;
                        if nd < 0
                            || nh < 0
                            || nw < 0
                            || nd >= depth as isize
                            || nh >= height as isize
                            || nw >= width as isize
                        {
                            continue;
                        }
                        let base = nd as usize * plane + nh as usize * width + nw as usize;
                        neighbor_indices[cell_index][offset_idx] = base;
                    }
                }
            }
        }
        let mut seed = 0.01f32;
        let weight = Tensor::from_fn(out_channels, span, |_r, _c| {
            let value = seed;
            seed = (seed * 1.31).rem_euclid(0.2).max(1e-3);
            value
        })?;
        let bias = Tensor::zeros(1, out_channels)?;
        Ok(Self {
            weight: Parameter::new(format!("{name}::weight"), weight),
            bias: Parameter::new(format!("{name}::bias"), bias),
            in_channels,
            out_channels,
            depth,
            height,
            width,
            neighbor_offsets: offsets.to_vec(),
            neighbor_indices,
            neighbor_count,
            leech_projector: LeechProjector::new(leech_rank, leech_weight),
        })
    }

    fn cells(&self) -> usize {
        self.depth * self.height * self.width
    }

    fn expected_cols(&self) -> usize {
        self.in_channels * self.cells()
    }

    pub fn neighbor_count(&self) -> usize {
        self.neighbor_count
    }

    pub fn neighbor_offsets(&self) -> &[(isize, isize, isize)] {
        &self.neighbor_offsets
    }

    fn neighbor_span(&self) -> usize {
        self.in_channels * self.neighbor_count
    }

    fn gather_neighbors(&self, row: &[f32], buffer: &mut [f32], cell_index: usize) -> f64 {
        buffer.fill(0.0);
        let mut geodesic_sq = 0.0f64;
        let volume = self.cells();
        let indices = &self.neighbor_indices[cell_index];
        for (offset_idx, &base) in indices.iter().enumerate() {
            if base == INVALID_NEIGHBOR {
                continue;
            }
            for ic in 0..self.in_channels {
                let channel_offset = ic * volume;
                let value = row[channel_offset + base];
                buffer[offset_idx * self.in_channels + ic] = value;
                geodesic_sq += f64::from(value) * f64::from(value);
            }
        }
        geodesic_sq.sqrt()
    }
}

impl Module for Conv6da {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        if cols != self.expected_cols() {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, self.expected_cols()),
            });
        }
        let span = self.neighbor_span();
        let volume = self.cells();
        let mut out = Tensor::zeros(batch, self.out_channels * volume)?;
        let weight = self.weight.value();
        let bias = self.bias.value();
        let weight_data = weight.data();
        let bias_data = bias.data();
        let mut neighbors = vec![0.0f32; span];
        let out_cols = out.shape().1;
        let mut out_rows = out.data_mut().chunks_exact_mut(out_cols);
        let mut input_rows = input.data().chunks_exact(cols);
        for (row, out_row) in (&mut input_rows).zip(&mut out_rows) {
            for cell_index in 0..volume {
                let geodesic = self.gather_neighbors(row, &mut neighbors, cell_index);
                let density =
                    self.leech_projector.enrich(geodesic) as f32 + Self::ramanujan_pi_delta();
                for (oc, weight_row) in weight_data.chunks_exact(span).enumerate() {
                    let mut acc = bias_data[oc] + density;
                    for (value, weight) in neighbors.iter().zip(weight_row.iter()) {
                        acc += value * weight;
                    }
                    out_row[oc * volume + cell_index] = acc;
                }
            }
        }
        debug_assert!(input_rows.remainder().is_empty());
        debug_assert!(out_rows.into_remainder().is_empty());
        Ok(out)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        if cols != self.expected_cols() {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, self.expected_cols()),
            });
        }
        let volume = self.cells();
        let span = self.neighbor_span();
        if grad_output.shape() != (batch, self.out_channels * volume) {
            return Err(TensorError::ShapeMismatch {
                left: grad_output.shape(),
                right: (batch, self.out_channels * volume),
            });
        }
        if batch == 0 {
            return Tensor::zeros(batch, cols);
        }
        let mut grad_weight = vec![0.0f32; self.out_channels * span];
        let mut grad_bias = vec![0.0f32; self.out_channels];
        let mut grad_input = Tensor::zeros(batch, cols)?;
        let mut neighbors = vec![0.0f32; span];
        let volume_per_channel = volume;
        let weight = self.weight.value();
        let grad_cols = grad_output.shape().1;
        let leech_factor = self.leech_projector.enrich(1.0);
        let mut grad_input_rows = grad_input.data_mut().chunks_exact_mut(cols);
        let mut input_rows = input.data().chunks_exact(cols);
        let mut grad_rows = grad_output.data().chunks_exact(grad_cols);
        let weight_data = weight.data();
        for ((row, grad_row), grad_in_row) in (&mut input_rows)
            .zip(&mut grad_rows)
            .zip(&mut grad_input_rows)
        {
            for cell_index in 0..volume {
                let geodesic = self.gather_neighbors(row, &mut neighbors, cell_index);
                let indices = &self.neighbor_indices[cell_index];
                let mut sum_go = 0.0f64;
                for (oc, weight_row) in weight_data.chunks_exact(span).enumerate() {
                    let go = grad_row[oc * volume + cell_index];
                    sum_go += f64::from(go);
                    grad_bias[oc] += go;
                    for (idx, &value) in neighbors.iter().enumerate() {
                        grad_weight[oc * span + idx] += go * value;
                    }
                    for ic in 0..self.in_channels {
                        let channel_offset = ic * volume_per_channel;
                        for (offset_idx, &base) in indices.iter().enumerate() {
                            if base == INVALID_NEIGHBOR {
                                continue;
                            }
                            let input_index = channel_offset + base;
                            let weight_idx = offset_idx * self.in_channels + ic;
                            grad_in_row[input_index] += go * weight_row[weight_idx];
                        }
                    }
                }
                if geodesic > 0.0 && leech_factor > f64::EPSILON && sum_go.abs() > f64::EPSILON {
                    let scale = (sum_go * leech_factor / geodesic) as f32;
                    for ic in 0..self.in_channels {
                        let channel_offset = ic * volume_per_channel;
                        for (offset_idx, &base) in indices.iter().enumerate() {
                            if base == INVALID_NEIGHBOR {
                                continue;
                            }
                            let input_index = channel_offset + base;
                            let value = neighbors[offset_idx * self.in_channels + ic];
                            grad_in_row[input_index] += scale * value;
                        }
                    }
                }
            }
        }
        debug_assert!(input_rows.remainder().is_empty());
        debug_assert!(grad_rows.remainder().is_empty());
        debug_assert!(grad_input_rows.into_remainder().is_empty());
        validate_finite_gradient("conv6da_weight_gradient", &grad_weight)?;
        validate_finite_gradient("conv6da_bias_gradient", &grad_bias)?;
        let grad_weight_tensor = Tensor::from_vec(self.out_channels, span, grad_weight)?;
        let grad_bias_tensor = Tensor::from_vec(1, self.out_channels, grad_bias)?;
        self.weight.accumulate_euclidean(&grad_weight_tensor)?;
        self.bias.accumulate_euclidean(&grad_bias_tensor)?;
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&self.weight)?;
        visitor(&self.bias)?;
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        visitor(&mut self.weight)?;
        visitor(&mut self.bias)?;
        Ok(())
    }
}

impl Conv2d {
    fn forward_cpu(
        &self,
        input: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Tensor> {
        let patches = self.im2col(input, batch, oh, ow)?;
        let weight = self.weight.value();
        let bias = self.bias.value();
        let patch_shape = patches.shape();
        let weight_shape = weight.shape();
        let left_shape = [patch_shape.0, patch_shape.1];
        let right_shape = [weight_shape.0, weight_shape.1];
        let left_axes = ['p', 's'];
        let right_axes = ['o', 's'];
        let output_axes = ['p', 'o'];
        let (contracted_data, contracted_dims) = einsum_contract(
            patches.data(),
            &left_shape,
            &left_axes,
            weight.data(),
            &right_shape,
            &right_axes,
            &output_axes,
        )?;
        let mut contracted = match contracted_dims.as_slice() {
            [rows, cols] => Tensor::from_vec(*rows, *cols, contracted_data)?,
            _ => {
                return Err(TensorError::InvalidDimensions {
                    rows: contracted_dims.len(),
                    cols: 2,
                })
            }
        };
        contracted.add_row_inplace_with_backend(
            bias.data(),
            current_tensor_util_backend_for_values(contracted.data().len()),
        )?;
        self.output_matrix_to_feature_tensor(contracted.data(), batch, oh, ow)
    }

    #[cfg(feature = "wgpu")]
    fn try_forward_wgpu(
        &self,
        input: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Option<Tensor>> {
        if !wgpu_dense::is_available() {
            return Ok(None);
        }
        let span = self.in_channels * self.kernel.0 * self.kernel.1;
        let rows = batch * oh * ow;
        let total_work = rows
            .checked_mul(span)
            .and_then(|value| value.checked_mul(self.out_channels))
            .unwrap_or(usize::MAX);
        if total_work < 4096 {
            return Ok(None);
        }
        let pad_h = match i32::try_from(self.padding.0) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_w = match i32::try_from(self.padding.1) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };

        let mut weight_t = vec![0.0f32; span * self.out_channels];
        let weight_data = self.weight.value().data();
        for oc in 0..self.out_channels {
            let start = oc * span;
            let end = start + span;
            for (idx, value) in weight_data[start..end].iter().enumerate() {
                weight_t[idx * self.out_channels + oc] = *value;
            }
        }

        let bias_value = self.bias.value();
        let bias_data = bias_value.data();
        let maybe = wgpu_dense::conv_im2col_gemm(
            input.data(),
            batch,
            self.in_channels,
            self.input_hw.0,
            self.input_hw.1,
            self.kernel.0,
            self.kernel.1,
            self.stride.0,
            self.stride.1,
            pad_h,
            pad_w,
            self.dilation.0,
            self.dilation.1,
            &weight_t,
            Some(bias_data),
            self.out_channels,
            oh,
            ow,
        );

        let buffer = match maybe {
            Ok(buffer) => buffer,
            Err(_) => return Ok(None),
        };
        match self.output_matrix_to_feature_tensor(&buffer, batch, oh, ow) {
            Ok(tensor) => Ok(Some(tensor)),
            Err(_) => Ok(None),
        }
    }

    #[cfg(feature = "wgpu")]
    fn try_grad_input_wgpu(
        &self,
        grad_matrix: &Tensor,
        batch: usize,
        oh: usize,
        ow: usize,
    ) -> PureResult<Option<Tensor>> {
        if !wgpu_dense::is_available() {
            return Ok(None);
        }
        let span = self.in_channels * self.kernel.0 * self.kernel.1;
        let rows = batch * oh * ow;
        let total_work = rows
            .checked_mul(span)
            .and_then(|value| value.checked_mul(self.out_channels))
            .unwrap_or(usize::MAX);
        if total_work < 4096 {
            return Ok(None);
        }
        let pad_h = match i32::try_from(self.padding.0) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let pad_w = match i32::try_from(self.padding.1) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        let maybe = wgpu_dense::conv_grad_input_fused(
            grad_matrix.data(),
            self.weight.value().data(),
            batch,
            self.in_channels,
            self.input_hw.0,
            self.input_hw.1,
            self.kernel.0,
            self.kernel.1,
            self.stride.0,
            self.stride.1,
            pad_h,
            pad_w,
            self.dilation.0,
            self.dilation.1,
            oh,
            ow,
            self.out_channels,
        );
        let buffer = match maybe {
            Ok(buffer) => buffer,
            Err(_) => return Ok(None),
        };
        match Tensor::from_vec(
            batch,
            self.in_channels * self.input_hw.0 * self.input_hw.1,
            buffer,
        ) {
            Ok(tensor) => Ok(Some(tensor)),
            Err(_) => Ok(None),
        }
    }
}

#[cfg(not(feature = "wgpu"))]
impl Conv2d {
    fn try_grad_input_wgpu(
        &self,
        _grad_matrix: &Tensor,
        _batch: usize,
        _oh: usize,
        _ow: usize,
    ) -> PureResult<Option<Tensor>> {
        Ok(None)
    }
}

/// Max pooling over 2D feature maps.
#[derive(Debug)]
pub struct MaxPool2d {
    channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    input_hw: (usize, usize),
    last_indices: RefCell<Vec<usize>>,
}

impl MaxPool2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        input_hw: (usize, usize),
    ) -> PureResult<Self> {
        validate_positive(channels, "channels")?;
        validate_positive(kernel.0, "kernel_h")?;
        validate_positive(kernel.1, "kernel_w")?;
        validate_positive(stride.0, "stride_h")?;
        validate_positive(stride.1, "stride_w")?;
        validate_positive(input_hw.0, "input_height")?;
        validate_positive(input_hw.1, "input_width")?;
        Ok(Self {
            channels,
            kernel,
            stride,
            padding,
            input_hw,
            last_indices: RefCell::new(Vec::new()),
        })
    }

    fn output_hw(&self) -> PureResult<(usize, usize)> {
        let (h, w) = self.input_hw;
        let (kh, kw) = self.kernel;
        let (ph, pw) = self.padding;
        let (sh, sw) = self.stride;
        if h + 2 * ph < kh || w + 2 * pw < kw {
            return Err(TensorError::InvalidDimensions {
                rows: h + 2 * ph,
                cols: kh.max(kw),
            });
        }
        Ok(((h + 2 * ph - kh) / sh + 1, (w + 2 * pw - kw) / sw + 1))
    }
}

impl Module for MaxPool2d {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let expected = self.channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, expected),
            });
        }
        let (oh, ow) = self.output_hw()?;
        let output_values = batch
            .saturating_mul(self.channels)
            .saturating_mul(oh)
            .saturating_mul(ow);
        let route_backend = current_tensor_util_backend_for_values(output_values);
        let requested_backend = tensor_util_backend_label(route_backend);
        #[cfg(feature = "wgpu")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu")]
        {
            if matches!(route_backend, TensorUtilBackend::GpuWgpu) && wgpu_dense::is_available() {
                match wgpu_dense::max_pool2d_forward(
                    input.data(),
                    batch,
                    self.channels,
                    self.input_hw.0,
                    self.input_hw.1,
                    oh,
                    ow,
                    self.kernel.0,
                    self.kernel.1,
                    self.stride.0,
                    self.stride.1,
                    self.padding.0,
                    self.padding.1,
                ) {
                    Ok((values, wgpu_indices)) => {
                        let output = Tensor::from_vec(batch, self.channels * oh * ow, values)?;
                        let mut indices = self.last_indices.borrow_mut();
                        indices.clear();
                        indices.extend_from_slice(&wgpu_indices);
                        emit_pool2d_meta(
                            "max_pool2d_forward",
                            "max_pool2d_forward",
                            batch,
                            self.channels,
                            self.input_hw,
                            (oh, ow),
                            self.kernel,
                            self.stride,
                            self.padding,
                            false,
                            "wgpu_dense",
                            requested_backend,
                            "pool2d.max_forward_wgpu",
                            None,
                        );
                        return Ok(output);
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut out = Tensor::zeros(batch, self.channels * oh * ow)?;
        let mut indices = self.last_indices.borrow_mut();
        indices.clear();
        indices.resize(batch * self.channels * oh * ow, 0);
        let (h, w) = self.input_hw;
        let out_cols = out.shape().1;
        {
            let out_data = out.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let (start, end) = (b * out_cols, (b + 1) * out_cols);
                let out_row = &mut out_data[start..end];
                for c in 0..self.channels {
                    let channel_offset = c * h * w;
                    for oh_idx in 0..oh {
                        for ow_idx in 0..ow {
                            let mut best = f32::MIN;
                            let mut best_idx = channel_offset;
                            for kh in 0..self.kernel.0 {
                                for kw in 0..self.kernel.1 {
                                    let pos_h = oh_idx * self.stride.0 + kh;
                                    let pos_w = ow_idx * self.stride.1 + kw;
                                    if pos_h < self.padding.0 || pos_w < self.padding.1 {
                                        continue;
                                    }
                                    let idx_h = pos_h - self.padding.0;
                                    let idx_w = pos_w - self.padding.1;
                                    if idx_h >= h || idx_w >= w {
                                        continue;
                                    }
                                    let index = channel_offset + idx_h * w + idx_w;
                                    let value = row[index];
                                    if value > best {
                                        best = value;
                                        best_idx = index;
                                    }
                                }
                            }
                            let out_index = c * (oh * ow) + oh_idx * ow + ow_idx;
                            out_row[out_index] = best;
                            indices[b * self.channels * oh * ow + out_index] = best_idx;
                        }
                    }
                }
            }
        }
        emit_pool2d_meta(
            "max_pool2d_forward",
            "max_pool2d_forward",
            batch,
            self.channels,
            self.input_hw,
            (oh, ow),
            self.kernel,
            self.stride,
            self.padding,
            false,
            "cpu",
            requested_backend,
            "pool2d.scalar",
            {
                #[cfg(feature = "wgpu")]
                {
                    wgpu_failure.as_deref()
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    None
                }
            },
        );
        Ok(out)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = grad_output.shape();
        let (oh, ow) = self.output_hw()?;
        if cols != self.channels * oh * ow {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, self.channels * oh * ow),
            });
        }
        let expected_input_cols = self.channels * self.input_hw.0 * self.input_hw.1;
        if input.shape() != (batch, expected_input_cols) {
            return Err(TensorError::ShapeMismatch {
                left: input.shape(),
                right: (batch, expected_input_cols),
            });
        }
        let route_backend = current_tensor_util_backend_for_values(grad_output.data().len());
        let requested_backend = tensor_util_backend_label(route_backend);
        #[cfg(feature = "wgpu")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu")]
        {
            if matches!(route_backend, TensorUtilBackend::GpuWgpu) && wgpu_dense::is_available() {
                match wgpu_dense::max_pool2d_backward(
                    input.data(),
                    grad_output.data(),
                    batch,
                    self.channels,
                    self.input_hw.0,
                    self.input_hw.1,
                    oh,
                    ow,
                    self.kernel.0,
                    self.kernel.1,
                    self.stride.0,
                    self.stride.1,
                    self.padding.0,
                    self.padding.1,
                ) {
                    Ok(values) => {
                        let output = Tensor::from_vec(
                            batch,
                            self.channels * self.input_hw.0 * self.input_hw.1,
                            values,
                        )?;
                        emit_pool2d_meta(
                            "max_pool2d_backward",
                            "max_pool2d_backward_argmax_scatter",
                            batch,
                            self.channels,
                            self.input_hw,
                            (oh, ow),
                            self.kernel,
                            self.stride,
                            self.padding,
                            true,
                            "wgpu_dense",
                            requested_backend,
                            "pool2d.max_backward_wgpu",
                            None,
                        );
                        return Ok(output);
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut grad_input =
            Tensor::zeros(batch, self.channels * self.input_hw.0 * self.input_hw.1)?;
        let indices = self.last_indices.borrow();
        let grad_input_cols = grad_input.shape().1;
        {
            let grad_input_data = grad_input.data_mut();
            for b in 0..batch {
                let grad_row = &grad_output.data()[b * cols..(b + 1) * cols];
                let (start, end) = (b * grad_input_cols, (b + 1) * grad_input_cols);
                let grad_in_row = &mut grad_input_data[start..end];
                for idx in 0..cols {
                    let input_index = indices[b * cols + idx];
                    grad_in_row[input_index] += grad_row[idx];
                }
            }
        }
        emit_pool2d_meta(
            "max_pool2d_backward",
            "max_pool2d_backward_argmax_scatter",
            batch,
            self.channels,
            self.input_hw,
            (oh, ow),
            self.kernel,
            self.stride,
            self.padding,
            true,
            "cpu",
            requested_backend,
            "pool2d.scalar",
            {
                #[cfg(feature = "wgpu")]
                {
                    wgpu_failure.as_deref()
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    None
                }
            },
        );
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        _visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        _visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        Ok(())
    }
}

/// Average pooling over 2D feature maps.
#[derive(Debug)]
pub struct AvgPool2d {
    channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    input_hw: (usize, usize),
}

impl AvgPool2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: usize,
        kernel: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        input_hw: (usize, usize),
    ) -> PureResult<Self> {
        validate_positive(channels, "channels")?;
        validate_positive(kernel.0, "kernel_h")?;
        validate_positive(kernel.1, "kernel_w")?;
        validate_positive(stride.0, "stride_h")?;
        validate_positive(stride.1, "stride_w")?;
        validate_positive(input_hw.0, "input_height")?;
        validate_positive(input_hw.1, "input_width")?;
        Ok(Self {
            channels,
            kernel,
            stride,
            padding,
            input_hw,
        })
    }

    fn output_hw(&self) -> PureResult<(usize, usize)> {
        let (h, w) = self.input_hw;
        let (kh, kw) = self.kernel;
        let (ph, pw) = self.padding;
        let (sh, sw) = self.stride;
        if h + 2 * ph < kh || w + 2 * pw < kw {
            return Err(TensorError::InvalidDimensions {
                rows: h + 2 * ph,
                cols: kh.max(kw),
            });
        }
        Ok(((h + 2 * ph - kh) / sh + 1, (w + 2 * pw - kw) / sw + 1))
    }
}

impl Module for AvgPool2d {
    fn forward(&self, input: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = input.shape();
        let expected = self.channels * self.input_hw.0 * self.input_hw.1;
        if cols != expected {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, expected),
            });
        }
        let (oh, ow) = self.output_hw()?;
        let output_values = batch
            .saturating_mul(self.channels)
            .saturating_mul(oh)
            .saturating_mul(ow);
        let route_backend = current_tensor_util_backend_for_values(output_values);
        let requested_backend = tensor_util_backend_label(route_backend);
        #[cfg(feature = "wgpu")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu")]
        {
            if matches!(route_backend, TensorUtilBackend::GpuWgpu) && wgpu_dense::is_available() {
                match wgpu_dense::avg_pool2d_forward(
                    input.data(),
                    batch,
                    self.channels,
                    self.input_hw.0,
                    self.input_hw.1,
                    oh,
                    ow,
                    self.kernel.0,
                    self.kernel.1,
                    self.stride.0,
                    self.stride.1,
                    self.padding.0,
                    self.padding.1,
                ) {
                    Ok(values) => {
                        let output = Tensor::from_vec(batch, self.channels * oh * ow, values)?;
                        emit_pool2d_meta(
                            "avg_pool2d_forward",
                            "avg_pool2d_forward",
                            batch,
                            self.channels,
                            self.input_hw,
                            (oh, ow),
                            self.kernel,
                            self.stride,
                            self.padding,
                            false,
                            "wgpu_dense",
                            requested_backend,
                            "pool2d.avg_forward_wgpu",
                            None,
                        );
                        return Ok(output);
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut out = Tensor::zeros(batch, self.channels * oh * ow)?;
        let (h, w) = self.input_hw;
        let area = (self.kernel.0 * self.kernel.1) as f32;
        let out_cols = out.shape().1;
        {
            let out_data = out.data_mut();
            for b in 0..batch {
                let row = &input.data()[b * cols..(b + 1) * cols];
                let (start, end) = (b * out_cols, (b + 1) * out_cols);
                let out_row = &mut out_data[start..end];
                for c in 0..self.channels {
                    let channel_offset = c * h * w;
                    for oh_idx in 0..oh {
                        for ow_idx in 0..ow {
                            let mut acc = 0.0f32;
                            for kh in 0..self.kernel.0 {
                                for kw in 0..self.kernel.1 {
                                    let pos_h = oh_idx * self.stride.0 + kh;
                                    let pos_w = ow_idx * self.stride.1 + kw;
                                    if pos_h < self.padding.0 || pos_w < self.padding.1 {
                                        continue;
                                    }
                                    let idx_h = pos_h - self.padding.0;
                                    let idx_w = pos_w - self.padding.1;
                                    if idx_h >= h || idx_w >= w {
                                        continue;
                                    }
                                    let index = channel_offset + idx_h * w + idx_w;
                                    acc += row[index];
                                }
                            }
                            out_row[c * (oh * ow) + oh_idx * ow + ow_idx] = acc / area;
                        }
                    }
                }
            }
        }
        emit_pool2d_meta(
            "avg_pool2d_forward",
            "avg_pool2d_forward",
            batch,
            self.channels,
            self.input_hw,
            (oh, ow),
            self.kernel,
            self.stride,
            self.padding,
            false,
            "cpu",
            requested_backend,
            "pool2d.scalar",
            {
                #[cfg(feature = "wgpu")]
                {
                    wgpu_failure.as_deref()
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    None
                }
            },
        );
        Ok(out)
    }

    fn backward(&mut self, input: &Tensor, grad_output: &Tensor) -> PureResult<Tensor> {
        let (batch, cols) = grad_output.shape();
        let (oh, ow) = self.output_hw()?;
        if cols != self.channels * oh * ow {
            return Err(TensorError::ShapeMismatch {
                left: (1, cols),
                right: (1, self.channels * oh * ow),
            });
        }
        let expected_input_cols = self.channels * self.input_hw.0 * self.input_hw.1;
        if input.shape() != (batch, expected_input_cols) {
            return Err(TensorError::ShapeMismatch {
                left: input.shape(),
                right: (batch, expected_input_cols),
            });
        }
        let route_backend = current_tensor_util_backend_for_values(input.data().len());
        let requested_backend = tensor_util_backend_label(route_backend);
        #[cfg(feature = "wgpu")]
        let mut wgpu_failure: Option<String> = None;

        #[cfg(feature = "wgpu")]
        {
            if matches!(route_backend, TensorUtilBackend::GpuWgpu) && wgpu_dense::is_available() {
                match wgpu_dense::avg_pool2d_backward(
                    input.data(),
                    grad_output.data(),
                    batch,
                    self.channels,
                    self.input_hw.0,
                    self.input_hw.1,
                    oh,
                    ow,
                    self.kernel.0,
                    self.kernel.1,
                    self.stride.0,
                    self.stride.1,
                    self.padding.0,
                    self.padding.1,
                ) {
                    Ok(values) => {
                        let output = Tensor::from_vec(batch, expected_input_cols, values)?;
                        emit_pool2d_meta(
                            "avg_pool2d_backward",
                            "avg_pool2d_backward_scatter",
                            batch,
                            self.channels,
                            self.input_hw,
                            (oh, ow),
                            self.kernel,
                            self.stride,
                            self.padding,
                            true,
                            "wgpu_dense",
                            requested_backend,
                            "pool2d.avg_backward_wgpu",
                            None,
                        );
                        return Ok(output);
                    }
                    Err(message) => {
                        wgpu_failure = Some(message);
                    }
                }
            }
        }

        let mut grad_input =
            Tensor::zeros(batch, self.channels * self.input_hw.0 * self.input_hw.1)?;
        let (h, w) = self.input_hw;
        let area = (self.kernel.0 * self.kernel.1) as f32;
        let grad_input_cols = grad_input.shape().1;
        {
            let grad_input_data = grad_input.data_mut();
            for b in 0..batch {
                let grad_row = &grad_output.data()[b * cols..(b + 1) * cols];
                let (start, end) = (b * grad_input_cols, (b + 1) * grad_input_cols);
                let grad_in_row = &mut grad_input_data[start..end];
                for c in 0..self.channels {
                    let channel_offset = c * h * w;
                    for oh_idx in 0..oh {
                        for ow_idx in 0..ow {
                            let go = grad_row[c * (oh * ow) + oh_idx * ow + ow_idx] / area;
                            for kh in 0..self.kernel.0 {
                                for kw in 0..self.kernel.1 {
                                    let pos_h = oh_idx * self.stride.0 + kh;
                                    let pos_w = ow_idx * self.stride.1 + kw;
                                    if pos_h < self.padding.0 || pos_w < self.padding.1 {
                                        continue;
                                    }
                                    let idx_h = pos_h - self.padding.0;
                                    let idx_w = pos_w - self.padding.1;
                                    if idx_h >= h || idx_w >= w {
                                        continue;
                                    }
                                    let index = channel_offset + idx_h * w + idx_w;
                                    grad_in_row[index] += go;
                                }
                            }
                        }
                    }
                }
            }
        }
        emit_pool2d_meta(
            "avg_pool2d_backward",
            "avg_pool2d_backward_scatter",
            batch,
            self.channels,
            self.input_hw,
            (oh, ow),
            self.kernel,
            self.stride,
            self.padding,
            true,
            "cpu",
            requested_backend,
            "pool2d.scalar",
            {
                #[cfg(feature = "wgpu")]
                {
                    wgpu_failure.as_deref()
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    None
                }
            },
        );
        Ok(grad_input)
    }

    fn visit_parameters(
        &self,
        _visitor: &mut dyn FnMut(&Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        Ok(())
    }

    fn visit_parameters_mut(
        &mut self,
        _visitor: &mut dyn FnMut(&mut Parameter) -> PureResult<()>,
    ) -> PureResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "wgpu")]
    use st_tensor::backend::wgpu_dense;
    use std::sync::{Arc, Mutex};

    fn observer_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::test_global_state_lock()
    }

    #[test]
    fn depthwise_auto_route_avoids_measured_small_workload() {
        assert!(!should_attempt_depthwise_wgpu(
            TensorUtilBackend::Auto,
            8 * 48 * 48 * 49
        ));
        assert!(should_attempt_depthwise_wgpu(
            TensorUtilBackend::Auto,
            8 * 64 * 64 * 49
        ));
        assert!(should_attempt_depthwise_wgpu(TensorUtilBackend::GpuWgpu, 1));
        assert!(!should_attempt_depthwise_wgpu(
            TensorUtilBackend::Cpu,
            usize::MAX
        ));
    }

    #[test]
    fn depthwise_conv2d_keeps_channels_independent_and_backpropagates() {
        let mut layer =
            DepthwiseConv2d::new("dw", 2, (2, 2), (1, 1), (0, 0), (1, 1), (2, 2)).unwrap();
        assert_eq!(layer.weight.value().shape(), (2, 4));
        layer
            .weight
            .value_mut()
            .data_mut()
            .copy_from_slice(&[1.0; 8]);
        layer.weight.value_mut().data_mut()[4..].fill(2.0);
        let input =
            Tensor::from_vec(1, 8, vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]).unwrap();
        assert_eq!(layer.forward(&input).unwrap().data(), &[10.0, 200.0]);

        let seed = Tensor::from_vec(1, 2, vec![1.0, 1.0]).unwrap();
        let input_gradient = layer.backward(&input, &seed).unwrap();
        assert_eq!(
            input_gradient.data(),
            &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        );
        assert_eq!(
            layer.weight.gradient().unwrap().data(),
            &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
        );
        assert_eq!(layer.bias.gradient().unwrap().data(), &[1.0, 1.0]);
    }

    #[test]
    fn depthwise_conv2d_rejects_nonfinite_gradients_before_accumulation() {
        let mut layer =
            DepthwiseConv2d::new("dw", 2, (1, 1), (1, 1), (0, 0), (1, 1), (1, 1)).unwrap();
        let input = Tensor::from_vec(1, 2, vec![1.0e30; 2]).unwrap();
        let seed = Tensor::from_vec(1, 2, vec![1.0e30; 2]).unwrap();
        assert!(matches!(
            layer.backward(&input, &seed),
            Err(TensorError::NonFiniteValue { .. })
        ));
        assert!(layer.weight.gradient().is_none());
        assert!(layer.bias.gradient().is_none());
    }

    #[test]
    fn depthwise_conv2d_empty_batch_has_no_parameter_update() {
        let mut layer =
            DepthwiseConv2d::new("dw", 2, (1, 1), (1, 1), (0, 0), (1, 1), (1, 1)).unwrap();
        let input = Tensor::zeros(0, 2).unwrap();
        let seed = Tensor::zeros(0, 2).unwrap();
        assert_eq!(layer.backward(&input, &seed).unwrap().shape(), (0, 2));
        assert!(layer.weight.gradient().is_none());
        assert!(layer.bias.gradient().is_none());
    }

    #[test]
    fn depthwise_conv2d_reports_cpu_forward_and_backward() {
        use crate::execution::{push_backend_policy, BackendPolicy};
        use st_core::backend::device_caps::DeviceCaps;

        let _lock = observer_lock();
        let _policy = push_backend_policy(BackendPolicy::from_device_caps(DeviceCaps::cpu()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let mut layer =
            DepthwiseConv2d::new("dw", 1, (1, 1), (1, 1), (0, 0), (1, 1), (2, 2)).unwrap();
        let input = Tensor::from_vec(1, 4, vec![1.0; 4]).unwrap();
        let output = layer.forward(&input).unwrap();
        layer.backward(&input, &output).unwrap();
        st_tensor::set_thread_meta_observer(previous);
        let events = events.lock().unwrap();
        for name in ["depthwise_conv2d_forward", "depthwise_conv2d_backward"] {
            assert!(events.iter().any(|(op, data)| {
                *op == name && data["backend"] == "cpu" && data["kernel"] == "depthwise_conv2d"
            }));
        }
    }

    #[cfg(not(feature = "wgpu"))]
    #[test]
    fn depthwise_conv2d_auto_without_gpu_records_fallback() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let layer =
            DepthwiseConv2d::new("dw", 8, (7, 7), (1, 1), (3, 3), (1, 1), (64, 64)).unwrap();
        let input = Tensor::from_vec(1, 8 * 64 * 64, vec![1.0; 8 * 64 * 64]).unwrap();
        assert_eq!(layer.forward(&input).unwrap().shape(), (1, 8 * 64 * 64));
        st_tensor::set_thread_meta_observer(previous);
        assert!(events.lock().unwrap().iter().any(|(op, data)| {
            *op == "depthwise_conv2d_forward"
                && data["backend"] == "cpu"
                && data["fallback"]["message"] == "wgpu feature is not enabled"
        }));
    }

    #[cfg(not(feature = "wgpu"))]
    #[test]
    fn depthwise_conv2d_auto_without_gpu_honors_strict_fallback() {
        use crate::execution::{
            push_backend_policy, AcceleratorFallback, BackendPolicy, ExecutionConfig,
        };
        use st_core::backend::device_caps::DeviceCaps;

        let policy = BackendPolicy::from_device_caps_with_config(
            DeviceCaps::wgpu(32, true, 256),
            ExecutionConfig::new(AcceleratorFallback::Forbid, 1),
        );
        assert_eq!(policy.tensor_util_backend_label(), "auto");
        let _guard = push_backend_policy(policy);
        let layer =
            DepthwiseConv2d::new("dw", 8, (7, 7), (1, 1), (3, 3), (1, 1), (64, 64)).unwrap();
        let input = Tensor::from_vec(1, 8 * 64 * 64, vec![1.0; 8 * 64 * 64]).unwrap();
        assert!(matches!(
            layer.forward(&input),
            Err(TensorError::BackendFailure {
                backend: "wgpu",
                ..
            })
        ));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn depthwise_conv2d_respects_output_value_threshold() {
        use crate::execution::{
            push_backend_policy, AcceleratorFallback, BackendPolicy, ExecutionConfig,
        };
        use st_core::backend::device_caps::DeviceCaps;

        let _lock = observer_lock();
        let policy = BackendPolicy::from_device_caps_with_config(
            DeviceCaps::wgpu(32, true, 256),
            ExecutionConfig::new(AcceleratorFallback::Allow, 19),
        );
        let _guard = push_backend_policy(policy);
        let layer = DepthwiseConv2d::new("dw", 2, (3, 3), (1, 1), (1, 1), (1, 1), (3, 3)).unwrap();
        let input = Tensor::from_vec(1, 18, vec![1.0; 18]).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        layer.forward(&input).unwrap();
        st_tensor::set_thread_meta_observer(previous);
        assert!(events.lock().unwrap().iter().any(|(op, data)| {
            *op == "depthwise_conv2d_forward"
                && data["backend"] == "cpu"
                && data["requested_backend"] == "wgpu"
        }));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn depthwise_conv2d_forced_wgpu_matches_cpu_and_reports_actual_backend() {
        use crate::execution::{
            push_backend_policy, AcceleratorFallback, BackendPolicy, ExecutionConfig,
        };
        use st_core::backend::device_caps::DeviceCaps;

        let available = wgpu_dense::is_available();
        if std::env::var_os("SPIRALTORCH_REQUIRE_WGPU_DEPTHWISE").is_some() {
            assert!(
                available,
                "depthwise WGPU runtime is required for this test"
            );
        }
        if !available {
            return;
        }
        let _lock = observer_lock();
        let layer = DepthwiseConv2d::new("dw", 2, (3, 3), (1, 1), (1, 1), (1, 1), (3, 3)).unwrap();
        let input = Tensor::from_fn(2, 18, |row, col| {
            ((row * 17 + col * 13) % 29) as f32 * 0.03 - 0.25
        })
        .unwrap();
        let cpu = {
            let _guard = push_backend_policy(BackendPolicy::from_device_caps(DeviceCaps::cpu()));
            layer.forward(&input).unwrap()
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let gpu = {
            let policy = BackendPolicy::from_device_caps_with_config(
                DeviceCaps::wgpu(32, true, 256),
                ExecutionConfig::new(AcceleratorFallback::Forbid, 1),
            );
            let _guard = push_backend_policy(policy);
            layer.forward(&input).unwrap()
        };
        st_tensor::set_thread_meta_observer(previous);
        for (index, (&expected, &actual)) in cpu.data().iter().zip(gpu.data()).enumerate() {
            assert!(
                (expected - actual).abs() <= 1e-5,
                "depthwise output {index}: cpu={expected}, wgpu={actual}"
            );
        }
        assert!(events.lock().unwrap().iter().any(|(name, data)| {
            *name == "depthwise_conv2d_forward" && data["backend"] == "wgpu_dense"
        }));

        let asymmetric =
            DepthwiseConv2d::new("asymmetric", 2, (2, 3), (2, 1), (1, 2), (2, 1), (5, 4)).unwrap();
        let asymmetric_input = Tensor::from_fn(2, 2 * 5 * 4, |row, col| {
            ((row * 11 + col * 7) % 19) as f32 * 0.07 - 0.3
        })
        .unwrap();
        let asymmetric_cpu = {
            let _guard = push_backend_policy(BackendPolicy::from_device_caps(DeviceCaps::cpu()));
            asymmetric.forward(&asymmetric_input).unwrap()
        };
        let asymmetric_gpu = {
            let policy = BackendPolicy::from_device_caps_with_config(
                DeviceCaps::wgpu(32, true, 256),
                ExecutionConfig::new(AcceleratorFallback::Forbid, 1),
            );
            let _guard = push_backend_policy(policy);
            asymmetric.forward(&asymmetric_input).unwrap()
        };
        assert_eq!(asymmetric_cpu.shape(), asymmetric_gpu.shape());
        for (&expected, &actual) in asymmetric_cpu.data().iter().zip(asymmetric_gpu.data()) {
            assert!(
                (expected - actual).abs() <= 1e-5,
                "cpu={expected}, wgpu={actual}"
            );
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[test]
    fn depthwise_resident_vjp_matches_module_backward_without_host_accumulation() {
        use st_backend_wgpu::resident_tensor::TensorDevice;
        use st_backend_wgpu::runtime::ensure_default_runtime_blocking;

        if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (runtime, _) = ensure_default_runtime_blocking("nn.depthwise_vjp.test").unwrap();
        assert_ne!(format!("{:?}", runtime.adapter_info().device_type), "Cpu");
        let device = TensorDevice::new(runtime).unwrap();
        let mut layer =
            DepthwiseConv2d::new("resident.dw.vjp", 2, (3, 3), (1, 1), (1, 1), (1, 1), (3, 3))
                .unwrap();
        let input = Tensor::from_fn(2, 18, |row, col| {
            ((row * 13 + col * 7) % 29) as f32 / 23.0 - 0.5
        })
        .unwrap();
        let seed = Tensor::from_fn(2, 18, |row, col| {
            ((row * 11 + col * 3) % 17) as f32 / 19.0 - 0.4
        })
        .unwrap();
        let resident_input = device.upload(&[2, 2, 3, 3], input.data()).unwrap();
        let resident_seed = device.upload(&[2, 2, 3, 3], seed.data()).unwrap();
        let gradients = layer.vjp_resident(&resident_input, &resident_seed).unwrap();
        assert!(layer.weight.gradient().is_none());
        assert!(layer.bias.gradient().is_none());
        let reference_input = layer.backward(&input, &seed).unwrap();
        let references = [
            reference_input.data(),
            layer.weight.gradient().unwrap().data(),
            layer.bias.gradient().unwrap().data(),
        ];
        for (gradient, reference) in gradients.iter().zip(references) {
            let actual = gradient.snapshot().unwrap().read().unwrap();
            assert_eq!(actual.len(), reference.len());
            for (&value, &expected) in actual.iter().zip(reference) {
                assert!(
                    (value - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                    "gpu={value} cpu={expected}"
                );
            }
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[test]
    fn conv2d_resident_vjp_matches_module_backward_and_refreshes_parameters() {
        use st_backend_wgpu::resident_tensor::TensorDevice;
        use st_backend_wgpu::runtime::ensure_default_runtime_blocking;

        if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (runtime, _) = ensure_default_runtime_blocking("nn.conv2d_vjp.test").unwrap();
        assert_ne!(format!("{:?}", runtime.adapter_info().device_type), "Cpu");
        let device = TensorDevice::new(runtime).unwrap();
        let mut layer = Conv2d::new(
            "resident.conv.vjp",
            2,
            3,
            (2, 3),
            (2, 1),
            (1, 2),
            (2, 1),
            (4, 5),
        )
        .unwrap();
        let input = Tensor::from_fn(2, 40, |row, col| {
            ((row * 17 + col * 7) % 31) as f32 / 29.0 - 0.5
        })
        .unwrap();
        let seed = Tensor::from_fn(2, 42, |row, col| {
            ((row * 11 + col * 3) % 23) as f32 / 19.0 - 0.4
        })
        .unwrap();
        let resident_input = device.upload(&[2, 2, 4, 5], input.data()).unwrap();
        let resident_seed = device.upload(&[2, 3, 2, 7], seed.data()).unwrap();
        let first = layer.vjp_resident(&resident_input, &resident_seed).unwrap();
        assert!(layer.weight.gradient().is_none());
        assert!(layer.bias.gradient().is_none());
        let original_values: Vec<_> = first
            .iter()
            .map(|gradient| gradient.snapshot().unwrap().read().unwrap())
            .collect();
        let cached_weight = layer.resident.borrow().as_ref().unwrap().weight.clone();
        layer.vjp_resident(&resident_input, &resident_seed).unwrap();
        assert!(
            cached_weight.shares_storage_with(&layer.resident.borrow().as_ref().unwrap().weight)
        );

        let compare =
            |layer: &mut Conv2d,
             gradients: &[st_backend_wgpu::resident_tensor::ResidentTensor; 3]| {
                let expected_input = layer.backward(&input, &seed).unwrap();
                let references = [
                    expected_input.data(),
                    layer.weight.gradient().unwrap().data(),
                    layer.bias.gradient().unwrap().data(),
                ];
                for (gradient, reference) in gradients.iter().zip(references) {
                    let actual = gradient.snapshot().unwrap().read().unwrap();
                    for (&value, &expected) in actual.iter().zip(reference) {
                        assert!(
                            (value - expected).abs() <= 2e-5 * (1.0 + expected.abs()),
                            "gpu={value} cpu={expected}"
                        );
                    }
                }
            };
        compare(&mut layer, &first);
        layer.weight.value_mut().data_mut()[0] += 0.2;
        layer.bias.value_mut().data_mut()[0] -= 0.1;
        layer.weight.zero_gradient();
        layer.bias.zero_gradient();
        let updated = layer.vjp_resident(&resident_input, &resident_seed).unwrap();
        assert!(
            !cached_weight.shares_storage_with(&layer.resident.borrow().as_ref().unwrap().weight)
        );
        compare(&mut layer, &updated);
        for (gradient, original) in first.iter().zip(original_values) {
            assert_eq!(gradient.snapshot().unwrap().read().unwrap(), original);
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[test]
    fn depthwise_resident_forward_reuses_and_refreshes_parameter_uploads() {
        use st_backend_wgpu::resident_tensor::{TensorDevice, TensorError as ResidentTensorError};
        use st_backend_wgpu::runtime::ensure_default_runtime_blocking;

        let runtime = match ensure_default_runtime_blocking("nn.depthwise_resident") {
            Ok((runtime, _)) => runtime,
            Err(error)
                if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() == Ok("1") =>
            {
                panic!("depthwise resident test requires a live WGPU adapter: {error}");
            }
            Err(_) => return,
        };
        let device = TensorDevice::new(runtime).unwrap();
        let mut layer =
            DepthwiseConv2d::new("resident.dw", 2, (3, 3), (1, 1), (1, 1), (1, 1), (3, 3)).unwrap();
        let input = Tensor::from_fn(2, 18, |row, col| {
            ((row * 17 + col * 7) % 23) as f32 * 0.04 - 0.3
        })
        .unwrap();
        let resident_input = device.upload(&[2, 2, 3, 3], input.data()).unwrap();
        let first = layer
            .forward_resident(&resident_input)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        let cached_weight = layer.resident.borrow().as_ref().unwrap().weight.clone();
        let repeated = layer
            .forward_resident(&resident_input)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        assert_eq!(first, repeated);
        assert!(
            cached_weight.shares_storage_with(&layer.resident.borrow().as_ref().unwrap().weight)
        );

        layer.weight.value_mut().data_mut()[0] += 0.25;
        let expected = layer.forward(&input).unwrap();
        let updated = layer
            .forward_resident(&resident_input)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        assert!(
            !cached_weight.shares_storage_with(&layer.resident.borrow().as_ref().unwrap().weight)
        );
        for (&actual, &reference) in updated.iter().zip(expected.data()) {
            assert!((actual - reference).abs() <= 1e-5);
        }
        let cached_weight = layer.resident.borrow().as_ref().unwrap().weight.clone();
        layer.bias.value_mut().data_mut()[0] += 0.1;
        let expected = layer.forward(&input).unwrap();
        let updated = layer
            .forward_resident(&resident_input)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap();
        assert!(
            !cached_weight.shares_storage_with(&layer.resident.borrow().as_ref().unwrap().weight)
        );
        for (&actual, &reference) in updated.iter().zip(expected.data()) {
            assert!((actual - reference).abs() <= 1e-5);
        }
        layer.clear_resident_forward_cache();
        assert!(layer.resident.borrow().is_none());
        let bad = device.upload(&[2, 2, 9], input.data()).unwrap();
        assert!(matches!(
            layer.forward_resident(&bad),
            Err(crate::resident::InferenceError::ResidentTensor(
                ResidentTensorError::ConvolutionShape(_)
            ))
        ));
    }

    #[test]
    fn conv3d_forward_matches_manual_sum() {
        let mut conv = Conv3d::new(
            "conv3",
            1,
            1,
            (2, 2, 2),
            (1, 1, 1),
            (0, 0, 0),
            (1, 1, 1),
            (2, 2, 2),
        )
        .unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 8, (0..8).map(|v| v as f32).collect()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (1, 1));
        assert!((output.data()[0] - 28.0).abs() < 1e-5);
    }

    #[test]
    fn conv3d_backward_propagates_gradients() {
        let mut conv = Conv3d::new(
            "conv3",
            1,
            1,
            (2, 2, 2),
            (1, 1, 1),
            (0, 0, 0),
            (1, 1, 1),
            (2, 2, 2),
        )
        .unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 8, vec![1.0; 8]).unwrap();
        let grad_output = Tensor::from_vec(1, 1, vec![2.0]).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        for value in grad_input.data() {
            assert!((*value - 2.0).abs() < 1e-6);
        }
        let weight_grad = conv.weight.gradient().unwrap();
        for value in weight_grad.data() {
            assert!((*value - 2.0).abs() < 1e-6);
        }
        let bias_grad = conv.bias.gradient().unwrap();
        assert!((bias_grad.data()[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn conv3d_empty_batch_backward_returns_empty_grad_without_updates() {
        let mut conv = Conv3d::new(
            "conv3",
            1,
            1,
            (1, 1, 1),
            (1, 1, 1),
            (0, 0, 0),
            (1, 1, 1),
            (2, 2, 2),
        )
        .unwrap();
        let input = Tensor::from_vec(0, 8, Vec::new()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (0, 8));

        let grad_output = Tensor::from_vec(0, 8, Vec::new()).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        assert!(grad_input.data().is_empty());
        assert!(conv.weight.gradient().is_none());
        assert!(conv.bias.gradient().is_none());
    }

    #[test]
    fn conv4d_forward_preserves_identity_with_unit_kernel() {
        let mut conv = Conv4d::new(
            "conv4",
            1,
            1,
            (1, 1, 1, 1),
            (1, 1, 1, 1),
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (1, 2, 2, 2),
        )
        .unwrap();
        conv.weight.value_mut().data_mut()[0] = 1.0;
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let values: Vec<f32> = (0..8).map(|v| v as f32 - 3.5).collect();
        let input = Tensor::from_vec(1, 8, values.clone()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (1, 8));
        for (out, expected) in output.data().iter().zip(values.iter()) {
            assert!((*out - *expected).abs() < 1e-6);
        }
    }

    #[test]
    fn conv4d_backward_tracks_gradients() {
        let mut conv = Conv4d::new(
            "conv4",
            1,
            1,
            (1, 1, 1, 1),
            (1, 1, 1, 1),
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (1, 2, 2, 2),
        )
        .unwrap();
        conv.weight.value_mut().data_mut()[0] = 1.0;
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 8, vec![0.5; 8]).unwrap();
        let grad_output = Tensor::from_vec(1, 8, vec![1.5; 8]).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        for value in grad_input.data() {
            assert!((*value - 1.5).abs() < 1e-6);
        }
        let weight_grad = conv.weight.gradient().unwrap();
        assert!((weight_grad.data()[0] - 6.0).abs() < 1e-6);
        let bias_grad = conv.bias.gradient().unwrap();
        assert!((bias_grad.data()[0] - 12.0).abs() < 1e-6);
    }

    #[test]
    fn conv4d_empty_batch_backward_returns_empty_grad_without_updates() {
        let mut conv = Conv4d::new(
            "conv4",
            1,
            1,
            (1, 1, 1, 1),
            (1, 1, 1, 1),
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (1, 1, 1, 2),
        )
        .unwrap();
        let input = Tensor::from_vec(0, 2, Vec::new()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (0, 2));

        let grad_output = Tensor::from_vec(0, 2, Vec::new()).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        assert!(grad_input.data().is_empty());
        assert!(conv.weight.gradient().is_none());
        assert!(conv.bias.gradient().is_none());
    }

    #[test]
    fn conv6da_forward_matches_neighbor_sum_without_leech() {
        let mut conv = Conv6da::new("conv6", 1, 1, (1, 2, 2), 24, 0.0).unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (1, 4));
        let expected = [6.0f32, 7.0, 8.0, 9.0];
        for (out, exp) in output.data().iter().zip(expected.iter()) {
            assert!((out - exp).abs() < 1e-5);
        }
    }

    #[test]
    fn conv6da_forward_injects_leech_density() {
        let mut conv = Conv6da::new("conv6", 1, 1, (1, 2, 2), 24, 1.0).unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let output = conv.forward(&input).unwrap();
        let projector = LeechProjector::new(24, 1.0);
        let geodesics = [
            (1.0_f64 * 1.0 + 3.0 * 3.0 + 2.0 * 2.0).sqrt(),
            (2.0_f64 * 2.0 + 4.0 * 4.0 + 1.0 * 1.0).sqrt(),
            (3.0_f64 * 3.0 + 1.0 * 1.0 + 4.0 * 4.0).sqrt(),
            (4.0_f64 * 4.0 + 2.0 * 2.0 + 3.0 * 3.0).sqrt(),
        ];
        let base = [6.0f32, 7.0, 8.0, 9.0];
        for ((out, base_sum), geodesic) in
            output.data().iter().zip(base.iter()).zip(geodesics.iter())
        {
            let expected = *base_sum + projector.enrich(*geodesic) as f32;
            assert!((out - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn conv6da_backward_matches_manual_without_leech() {
        let mut conv = Conv6da::new("conv6", 1, 1, (1, 2, 2), 24, 0.0).unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let grad_output = Tensor::from_vec(1, 4, vec![1.0; 4]).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        let expected_grad_input = [3.0f32; 4];
        for (value, expected) in grad_input.data().iter().zip(expected_grad_input.iter()) {
            assert!((value - expected).abs() < 1e-5);
        }
        let weight_grad = conv.weight.gradient().unwrap();
        let expected_weight = [10.0, 0.0, 0.0, 7.0, 3.0, 6.0, 4.0];
        for (value, expected) in weight_grad.data().iter().zip(expected_weight.iter()) {
            assert!((value - expected).abs() < 1e-5);
        }
        let bias_grad = conv.bias.gradient().unwrap();
        assert!((bias_grad.data()[0] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn conv6da_backward_includes_leech_density_contribution() {
        let mut conv = Conv6da::new("conv6", 1, 1, (1, 1, 1), 24, 2.0).unwrap();
        for value in conv.weight.value_mut().data_mut() {
            *value = 0.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 1, vec![3.0]).unwrap();
        let grad_output = Tensor::from_vec(1, 1, vec![0.5]).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        let projector = LeechProjector::new(24, 2.0);
        let expected = grad_output.data()[0] * projector.enrich(1.0) as f32;
        assert!((grad_input.data()[0] - expected).abs() < 1e-6);
        let weight_grad = conv.weight.gradient().unwrap();
        let grads = weight_grad.data();
        assert!((grads[0] - grad_output.data()[0] * input.data()[0]).abs() < 1e-6);
        for &value in &grads[1..] {
            assert!(value.abs() < 1e-6);
        }
        let bias_grad = conv.bias.gradient().unwrap();
        assert!((bias_grad.data()[0] - grad_output.data()[0]).abs() < 1e-6);
    }

    #[test]
    fn conv6da_parameter_gradients_sum_shared_rows() {
        let mut single = Conv6da::new("conv6", 1, 1, (1, 2, 2), 24, 0.0).unwrap();
        for value in single.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        single.bias.value_mut().data_mut()[0] = 0.0;
        let input_single = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let grad_single = Tensor::from_vec(1, 4, vec![0.5, -0.25, 0.75, -0.5]).unwrap();
        let _ = single.backward(&input_single, &grad_single).unwrap();

        let mut repeated = Conv6da::new("conv6", 1, 1, (1, 2, 2), 24, 0.0).unwrap();
        for value in repeated.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        repeated.bias.value_mut().data_mut()[0] = 0.0;
        let input_repeated =
            Tensor::from_vec(2, 4, vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]).unwrap();
        let grad_repeated =
            Tensor::from_vec(2, 4, vec![0.5, -0.25, 0.75, -0.5, 0.5, -0.25, 0.75, -0.5]).unwrap();
        let _ = repeated.backward(&input_repeated, &grad_repeated).unwrap();

        let single_weight = single.weight.gradient().expect("single weight gradient");
        let repeated_weight = repeated
            .weight
            .gradient()
            .expect("repeated weight gradient");
        let single_bias = single.bias.gradient().expect("single bias gradient");
        let repeated_bias = repeated.bias.gradient().expect("repeated bias gradient");

        for (idx, (&single_value, &repeated_value)) in single_weight
            .data()
            .iter()
            .zip(repeated_weight.data().iter())
            .enumerate()
        {
            let delta = (2.0 * single_value - repeated_value).abs();
            assert!(
                delta <= 1.0e-6,
                "weight gradient mismatch at {idx}: single={single_value} repeated={repeated_value} delta={delta}"
            );
        }
        for (idx, (&single_value, &repeated_value)) in single_bias
            .data()
            .iter()
            .zip(repeated_bias.data().iter())
            .enumerate()
        {
            let delta = (2.0 * single_value - repeated_value).abs();
            assert!(
                delta <= 1.0e-6,
                "bias gradient mismatch at {idx}: single={single_value} repeated={repeated_value} delta={delta}"
            );
        }
    }

    #[test]
    fn conv6da_empty_batch_backward_returns_empty_grad_without_updates() {
        let mut conv = Conv6da::new("conv6", 1, 1, (1, 1, 1), 24, 1.0).unwrap();
        let input = Tensor::from_vec(0, 1, Vec::new()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (0, 1));

        let grad_output = Tensor::from_vec(0, 1, Vec::new()).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        assert!(grad_input.data().is_empty());
        assert!(conv.weight.gradient().is_none());
        assert!(conv.bias.gradient().is_none());
    }

    #[test]
    fn conv6da_accepts_custom_neighbors() {
        let offsets = [(0, 0, 0), (0, 1, 0)];
        let mut conv =
            Conv6da::with_neighbors("conv6", 1, 1, (1, 2, 2), 24, 0.0, &offsets).unwrap();
        assert_eq!(conv.neighbor_count(), offsets.len());
        assert_eq!(conv.neighbor_offsets(), offsets.as_slice());
        for value in conv.weight.value_mut().data_mut() {
            *value = 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (1, 4));
        let grad_output = Tensor::from_vec(1, 4, vec![1.0; 4]).unwrap();
        let _ = conv.backward(&input, &grad_output).unwrap();
        let weight_grad = conv.weight.gradient().unwrap();
        assert_eq!(weight_grad.shape(), (1, offsets.len()));
    }

    #[test]
    fn conv1d_forward_matches_manual() {
        let conv = Conv1d::new("conv", 1, 1, 3, 1, 1, 1).unwrap();
        let input = Tensor::from_vec(1, 5, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape().0, 1);
    }

    #[test]
    fn conv1d_supports_dilation() {
        let mut conv = Conv1d::new("conv", 1, 1, 2, 1, 0, 2).unwrap();
        conv.bias.value_mut().data_mut()[0] = 0.0;
        for weight in conv.weight.value_mut().data_mut() {
            *weight = 1.0;
        }
        let input = Tensor::from_vec(1, 5, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (1, 3));
        assert_eq!(output.data(), &[4.0, 6.0, 8.0]);
    }

    #[test]
    fn conv1d_composite_scale_changes_only_parameter_gradients() {
        let mut vjp = Conv1d::new("conv", 1, 1, 1, 1, 0, 1).unwrap();
        let mut legacy = Conv1d::new("conv", 1, 1, 1, 1, 0, 1).unwrap();
        let input = Tensor::from_vec(2, 2, vec![0.2, -0.1, 0.35, 0.05]).unwrap();
        let seed = Tensor::from_vec(2, 2, vec![0.08, -0.04, 0.06, 0.03]).unwrap();
        let dx = vjp.backward(&input, &seed).unwrap();
        let legacy_dx = legacy
            .backward_with_parameter_gradient_scale(&input, &seed, 0.5)
            .unwrap();
        assert_eq!(dx.data(), legacy_dx.data());
        for (full, scaled) in [
            (
                vjp.weight.gradient().unwrap(),
                legacy.weight.gradient().unwrap(),
            ),
            (
                vjp.bias.gradient().unwrap(),
                legacy.bias.gradient().unwrap(),
            ),
        ] {
            for (&full, &scaled) in full.data().iter().zip(scaled.data()) {
                assert!((scaled - full * 0.5).abs() <= 1e-6);
            }
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn conv1d_forward_forced_wgpu_im2col_matches_cpu_reference_on_edge_tiles() {
        use crate::execution::{push_backend_policy, BackendPolicy};
        use st_core::backend::device_caps::{BackendKind, DeviceCaps};
        use st_tensor::{AttentionBackend, LayerNormBackend, MatmulBackend, SoftmaxBackend};

        let mut conv = Conv1d::new("conv_edge", 2, 5, 3, 2, 1, 1).unwrap();
        for (idx, value) in conv.weight.value_mut().data_mut().iter_mut().enumerate() {
            *value = ((idx as f32 * 0.151).sin() * 0.35) + ((idx % 4) as f32 * 0.017);
        }
        for (idx, value) in conv.bias.value_mut().data_mut().iter_mut().enumerate() {
            *value = idx as f32 * 0.025 - 0.04;
        }
        let input = Tensor::from_fn(17, 2 * 17, |row, col| {
            ((row * 37 + col * 11) % 31) as f32 * 0.021 - 0.18
        })
        .unwrap();
        let cpu_policy = BackendPolicy::explicit(
            DeviceCaps::cpu(),
            MatmulBackend::CpuNaive,
            MatmulBackend::CpuNaive,
            LayerNormBackend::Cpu,
            AttentionBackend::Cpu,
            SoftmaxBackend::Cpu,
        );
        let wgpu_policy = BackendPolicy::explicit(
            BackendKind::Wgpu.default_caps(),
            MatmulBackend::GpuWgpu,
            MatmulBackend::GpuWgpu,
            LayerNormBackend::Cpu,
            AttentionBackend::Cpu,
            SoftmaxBackend::Cpu,
        );
        let cpu = {
            let _guard = push_backend_policy(cpu_policy);
            conv.forward(&input).unwrap()
        };
        let wgpu = {
            let _guard = push_backend_policy(wgpu_policy);
            match conv.forward(&input) {
                Ok(value) => value,
                Err(TensorError::BackendFailure { backend, .. }) if backend == "wgpu" => return,
                Err(error) => panic!("forced WGPU Conv1d::forward failed: {error:?}"),
            }
        };

        assert_eq!(cpu.shape(), wgpu.shape());
        for (idx, (&left, &right)) in cpu.data().iter().zip(wgpu.data().iter()).enumerate() {
            let delta = (left - right).abs();
            assert!(
                delta <= 1e-4,
                "conv1d forward mismatch at {idx}: cpu={left} wgpu={right} delta={delta}"
            );
        }
    }

    #[test]
    fn conv1d_empty_batch_backward_returns_empty_grad_without_updates() {
        let mut conv = Conv1d::new("conv", 1, 1, 3, 1, 1, 1).unwrap();
        let input = Tensor::from_vec(0, 5, Vec::new()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (0, 5));

        let grad_output = Tensor::from_vec(0, 5, Vec::new()).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        assert!(grad_input.data().is_empty());
        assert!(conv.weight.gradient().is_none());
        assert!(conv.bias.gradient().is_none());
    }

    #[test]
    fn conv2d_forward_uses_channel_major_layout() {
        let mut conv =
            Conv2d::new("conv_layout", 1, 2, (1, 1), (1, 1), (0, 0), (1, 1), (2, 2)).unwrap();
        conv.weight
            .value_mut()
            .data_mut()
            .copy_from_slice(&[1.0, 10.0]);
        conv.bias
            .value_mut()
            .data_mut()
            .copy_from_slice(&[0.0, 0.0]);
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let output = conv.forward(&input).unwrap();

        assert_eq!(output.shape(), (1, 8));
        assert_eq!(output.data(), &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn conv2d_wgpu_matches_cpu_path() {
        if !wgpu_dense::is_available() {
            return;
        }
        let mut conv =
            Conv2d::new("conv_gpu", 3, 8, (3, 3), (1, 1), (1, 1), (1, 1), (8, 8)).unwrap();
        for (idx, value) in conv.weight.value_mut().data_mut().iter_mut().enumerate() {
            *value = (idx as f32).sin();
        }
        for (idx, value) in conv.bias.value_mut().data_mut().iter_mut().enumerate() {
            *value = idx as f32 * 0.1;
        }
        let batch = 4;
        let input = Tensor::from_fn(batch, 3 * 8 * 8, |row, col| {
            ((row * 97 + col * 31) % 23) as f32 * 0.05
        })
        .unwrap();
        let (oh, ow) = conv.output_hw().unwrap();
        let cpu = conv.forward_cpu(&input, batch, oh, ow).unwrap();
        let gpu = conv
            .try_forward_wgpu(&input, batch, oh, ow)
            .unwrap()
            .unwrap_or_else(|| panic!("wgpu path unexpectedly unavailable"));
        for (&a, &b) in cpu.data().iter().zip(gpu.data().iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    #[test]
    fn conv2d_resident_matches_host_and_refreshes_parameters() {
        use st_backend_wgpu::resident_tensor::TensorDevice;
        use st_backend_wgpu::runtime::ensure_default_runtime_blocking;

        let runtime = match ensure_default_runtime_blocking("nn.conv2d_resident") {
            Ok((runtime, _)) => runtime,
            Err(error)
                if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() == Ok("1") =>
            {
                panic!("resident Conv2d requires a live WGPU adapter: {error}");
            }
            Err(_) => return,
        };
        let device = TensorDevice::new(runtime).unwrap();
        let mut conv = Conv2d::new(
            "conv.resident",
            2,
            3,
            (2, 3),
            (2, 1),
            (1, 2),
            (2, 1),
            (4, 5),
        )
        .unwrap();
        let host = Tensor::from_fn(2, 2 * 4 * 5, |row, col| {
            ((row * 31 + col * 11) % 47) as f32 * 0.03 - 0.5
        })
        .unwrap();
        let input = device.upload(&[2, 2, 4, 5], host.data()).unwrap();
        let compare = |conv: &Conv2d| {
            let (oh, ow) = conv.output_hw().unwrap();
            let expected = conv.forward_cpu(&host, 2, oh, ow).unwrap();
            let output = conv.forward_resident(&input).unwrap();
            assert_eq!(output.layout().shape(), &[2, 3, oh, ow]);
            let actual = output.snapshot().unwrap().read().unwrap();
            for (&a, &b) in actual.iter().zip(expected.data()) {
                assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} != {b}");
            }
        };
        compare(&conv);
        let cached_weight = conv.resident.borrow().as_ref().unwrap().weight.clone();
        compare(&conv);
        assert!(cached_weight.shares_storage_with(&conv.resident.borrow().as_ref().unwrap().weight));
        conv.weight.value_mut().data_mut()[0] += 0.25;
        compare(&conv);
        assert!(
            !cached_weight.shares_storage_with(&conv.resident.borrow().as_ref().unwrap().weight)
        );
        let cached_weight = conv.resident.borrow().as_ref().unwrap().weight.clone();
        conv.bias.value_mut().data_mut()[0] -= 0.1;
        compare(&conv);
        assert!(
            !cached_weight.shares_storage_with(&conv.resident.borrow().as_ref().unwrap().weight)
        );
        conv.set_dilation((1, 1)).unwrap();
        compare(&conv);
        conv.clear_resident_forward_cache();
        assert!(conv.resident.borrow().is_none());
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn conv2d_wgpu_fused_im2col_and_grad_input_match_cpu_on_edge_tiles() {
        if !wgpu_dense::is_available() {
            return;
        }
        let mut conv = Conv2d::new(
            "conv_edge_gpu",
            2,
            5,
            (3, 2),
            (1, 2),
            (1, 1),
            (1, 1),
            (7, 5),
        )
        .unwrap();
        for (idx, value) in conv.weight.value_mut().data_mut().iter_mut().enumerate() {
            *value = ((idx as f32 * 0.137).sin() * 0.4) - ((idx % 3) as f32 * 0.02);
        }
        for (idx, value) in conv.bias.value_mut().data_mut().iter_mut().enumerate() {
            *value = idx as f32 * 0.037 - 0.05;
        }

        let batch = 4;
        let input = Tensor::from_fn(batch, 2 * 7 * 5, |row, col| {
            ((row * 41 + col * 17) % 29) as f32 * 0.031 - 0.2
        })
        .unwrap();
        let (oh, ow) = conv.output_hw().unwrap();

        let cpu_forward = conv.forward_cpu(&input, batch, oh, ow).unwrap();
        let wgpu_forward = conv
            .try_forward_wgpu(&input, batch, oh, ow)
            .unwrap()
            .unwrap_or_else(|| panic!("wgpu fused im2col path unexpectedly unavailable"));
        assert_eq!(cpu_forward.shape(), wgpu_forward.shape());
        for (idx, (&cpu, &gpu)) in cpu_forward
            .data()
            .iter()
            .zip(wgpu_forward.data().iter())
            .enumerate()
        {
            let delta = (cpu - gpu).abs();
            assert!(
                delta < 1e-4,
                "conv2d forward mismatch at {idx}: cpu={cpu} gpu={gpu} delta={delta}"
            );
        }

        let grad_output = Tensor::from_fn(batch, 5 * oh * ow, |row, col| {
            ((row * 23 + col * 19) % 31) as f32 * 0.013 - 0.12
        })
        .unwrap();
        let grad_matrix = conv
            .grad_output_to_matrix(&grad_output, batch, oh, ow)
            .unwrap();
        let pack = conv.weight.ensure_matmul_pack().unwrap();
        let grad_patches = grad_matrix
            .matmul_prepacked_with_backend(&pack, st_tensor::MatmulBackend::CpuNaive)
            .unwrap();
        let cpu_grad_input = conv.col2im(&grad_patches, batch, oh, ow).unwrap();
        let wgpu_grad_input = conv
            .try_grad_input_wgpu(&grad_matrix, batch, oh, ow)
            .unwrap()
            .unwrap_or_else(|| panic!("wgpu fused grad-input path unexpectedly unavailable"));
        assert_eq!(cpu_grad_input.shape(), wgpu_grad_input.shape());
        for (idx, (&cpu, &gpu)) in cpu_grad_input
            .data()
            .iter()
            .zip(wgpu_grad_input.data().iter())
            .enumerate()
        {
            let delta = (cpu - gpu).abs();
            assert!(
                delta < 1e-4,
                "conv2d grad-input mismatch at {idx}: cpu={cpu} gpu={gpu} delta={delta}"
            );
        }
    }

    #[test]
    fn max_pool_tracks_indices() {
        let pool = MaxPool2d::new(1, (2, 2), (2, 2), (0, 0), (2, 2)).unwrap();
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let out = pool.forward(&input).unwrap();
        assert_eq!(out.data(), &[4.0]);
    }

    #[test]
    fn max_pool2d_backward_routes_gradients() {
        let mut pool = MaxPool2d::new(1, (2, 2), (2, 2), (0, 0), (2, 2)).unwrap();
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let _ = pool.forward(&input).unwrap();
        let grad_output = Tensor::from_vec(1, 1, vec![2.5]).unwrap();
        let grad_input = pool.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.data(), &[0.0, 0.0, 0.0, 2.5]);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn avg_pool2d_forced_wgpu_matches_cpu_reference() {
        use crate::execution::push_backend_policy;
        use st_core::backend::device_caps::DeviceCaps;

        if !wgpu_dense::is_available() {
            return;
        }
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let input = Tensor::from_fn(2, 2 * 4 * 5, |row, col| {
            ((row * 43 + col * 17) % 31) as f32 * 0.037 - 0.42
        })
        .unwrap();
        let cpu_policy = crate::test_backend_policy(DeviceCaps::cpu(), 1);
        let mut cpu_pool = AvgPool2d::new(2, (2, 3), (1, 2), (1, 1), (4, 5)).unwrap();
        let cpu_forward = {
            let _guard = push_backend_policy(cpu_policy);
            cpu_pool.forward(&input).unwrap()
        };
        let grad_output =
            Tensor::from_fn(cpu_forward.shape().0, cpu_forward.shape().1, |row, col| {
                ((row * 29 + col * 13) % 19) as f32 * 0.021 - 0.18
            })
            .unwrap();
        let cpu_grad_input = {
            let _guard = push_backend_policy(cpu_policy);
            cpu_pool.backward(&input, &grad_output).unwrap()
        };

        let wgpu_policy = crate::test_backend_policy(DeviceCaps::wgpu(32, true, 256), 1);
        let mut wgpu_pool = AvgPool2d::new(2, (2, 3), (1, 2), (1, 1), (4, 5)).unwrap();
        let (wgpu_forward, wgpu_grad_input) = {
            let _guard = push_backend_policy(wgpu_policy);
            (
                wgpu_pool.forward(&input).unwrap(),
                wgpu_pool.backward(&input, &grad_output).unwrap(),
            )
        };

        st_tensor::set_thread_meta_observer(previous);
        assert_eq!(cpu_forward.shape(), wgpu_forward.shape());
        for (idx, (&cpu, &wgpu)) in cpu_forward
            .data()
            .iter()
            .zip(wgpu_forward.data().iter())
            .enumerate()
        {
            let delta = (cpu - wgpu).abs();
            assert!(
                delta <= 1e-6,
                "avg-pool forward mismatch at {idx}: cpu={cpu} wgpu={wgpu} delta={delta}"
            );
        }
        assert_eq!(cpu_grad_input.shape(), wgpu_grad_input.shape());
        for (idx, (&cpu, &wgpu)) in cpu_grad_input
            .data()
            .iter()
            .zip(wgpu_grad_input.data().iter())
            .enumerate()
        {
            let delta = (cpu - wgpu).abs();
            assert!(
                delta <= 1e-6,
                "avg-pool backward mismatch at {idx}: cpu={cpu} wgpu={wgpu} delta={delta}"
            );
        }

        let events = events.lock().unwrap();
        assert!(events.iter().any(|(op_name, data)| {
            *op_name == "avg_pool2d_forward" && data["backend"] == "wgpu_dense"
        }));
        assert!(events.iter().any(|(op_name, data)| {
            *op_name == "avg_pool2d_backward" && data["backend"] == "wgpu_dense"
        }));
    }

    #[test]
    fn pool2d_forward_backward_emit_backend_meta() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let mut max_pool = MaxPool2d::new(1, (2, 2), (2, 2), (0, 0), (2, 2)).unwrap();
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let max_out = max_pool.forward(&input).unwrap();
        let _ = max_pool.backward(&input, &max_out).unwrap();

        let mut avg_pool = AvgPool2d::new(1, (2, 2), (2, 2), (0, 0), (2, 2)).unwrap();
        let avg_out = avg_pool.forward(&input).unwrap();
        let _ = avg_pool.backward(&input, &avg_out).unwrap();
        st_tensor::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        for (op_name, kind) in [
            ("max_pool2d_forward", "max_pool2d_forward"),
            ("max_pool2d_backward", "max_pool2d_backward_argmax_scatter"),
            ("avg_pool2d_forward", "avg_pool2d_forward"),
            ("avg_pool2d_backward", "avg_pool2d_backward_scatter"),
        ] {
            let event = events
                .iter()
                .find(|(name, data)| *name == op_name && data["kind"] == kind)
                .unwrap_or_else(|| panic!("{op_name} metadata event"));
            assert_eq!(event.1["backend"], "cpu");
            assert_eq!(event.1["batch"], 1);
            assert_eq!(event.1["channels"], 1);
            assert_eq!(event.1["window_values"], 4);
            assert_eq!(event.1["output_values"], 1);
        }
    }

    #[test]
    fn conv2d_backward_matches_manual_kernel11() {
        let mut conv = Conv2d::new("conv", 1, 1, (1, 1), (1, 1), (0, 0), (1, 1), (2, 2)).unwrap();
        conv.weight.value_mut().data_mut()[0] = 1.5;
        conv.bias.value_mut().data_mut()[0] = 0.0;
        let input = Tensor::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let grad_output = Tensor::from_vec(1, 4, vec![1.0; 4]).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        for &value in grad_input.data() {
            assert!((value - 1.5).abs() < 1e-6);
        }
        let weight_grad = conv.weight.gradient().unwrap();
        assert!((weight_grad.data()[0] - 10.0).abs() < 1e-6);
        let bias_grad = conv.bias.gradient().unwrap();
        assert!((bias_grad.data()[0] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn conv2d_empty_batch_backward_returns_empty_grad_without_updates() {
        let mut conv = Conv2d::new("conv", 1, 1, (1, 1), (1, 1), (0, 0), (1, 1), (2, 2)).unwrap();
        let input = Tensor::from_vec(0, 4, Vec::new()).unwrap();
        let output = conv.forward(&input).unwrap();
        assert_eq!(output.shape(), (0, 4));

        let grad_output = Tensor::from_vec(0, 4, Vec::new()).unwrap();
        let grad_input = conv.backward(&input, &grad_output).unwrap();
        assert_eq!(grad_input.shape(), input.shape());
        assert!(grad_input.data().is_empty());
        assert!(conv.weight.gradient().is_none());
        assert!(conv.bias.gradient().is_none());
    }

    #[test]
    fn conv2d_respects_dilation_configuration() {
        let mut conv = Conv2d::new("conv", 1, 1, (3, 3), (1, 1), (0, 0), (1, 1), (9, 9)).unwrap();
        conv.set_dilation((2, 2)).unwrap();
        assert_eq!(conv.output_hw().unwrap(), (5, 5));
    }

    #[test]
    fn conv2d_backward_bands_matches_backward() {
        use crate::plan::RankPlanner;
        use crate::schedule::{RoundtableConfig, RoundtableSchedule};
        use st_core::backend::device_caps::DeviceCaps;

        let mut conv = Conv2d::new("conv_a", 1, 1, (2, 2), (1, 1), (0, 0), (1, 1), (3, 3)).unwrap();
        let mut conv_bands =
            Conv2d::new("conv_b", 1, 1, (2, 2), (1, 1), (0, 0), (1, 1), (3, 3)).unwrap();

        for (idx, value) in conv.weight.value_mut().data_mut().iter_mut().enumerate() {
            *value = idx as f32 + 1.0;
        }
        conv.bias.value_mut().data_mut()[0] = 0.5;
        conv_bands.weight.load_value(conv.weight.value()).unwrap();
        conv_bands.bias.load_value(conv.bias.value()).unwrap();

        let input =
            Tensor::from_vec(1, 9, vec![0.5, -1.0, 2.0, 1.5, 0.0, -0.5, 2.5, 1.0, -1.5]).unwrap();
        let grad_output = Tensor::from_vec(1, 4, vec![0.8, -0.4, 1.2, -0.6]).unwrap();

        let standard = conv.backward(&input, &grad_output).unwrap();
        let (oh, ow) = conv_bands.output_hw().unwrap();
        let planner = RankPlanner::new(DeviceCaps::cpu());
        let schedule = RoundtableSchedule::new(
            &planner,
            1,
            (conv_bands.out_channels * oh * ow) as u32,
            RoundtableConfig::default(),
        );
        let bands = schedule.split(&grad_output).unwrap();
        let combined = conv_bands.backward_bands(&input, &bands).unwrap();

        assert_eq!(standard.shape(), combined.shape());
        for (&a, &b) in standard.data().iter().zip(combined.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let grad_weight = conv.weight.gradient().unwrap();
        let grad_weight_bands = conv_bands.weight.gradient().unwrap();
        for (&a, &b) in grad_weight
            .data()
            .iter()
            .zip(grad_weight_bands.data().iter())
        {
            assert!((a - b).abs() < 1e-5);
        }

        let grad_bias = conv.bias.gradient().unwrap();
        let grad_bias_bands = conv_bands.bias.gradient().unwrap();
        for (&a, &b) in grad_bias.data().iter().zip(grad_bias_bands.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn conv2d_backward_band_volume_exposes_components() {
        use crate::plan::RankPlanner;
        use crate::schedule::{RoundtableConfig, RoundtableSchedule};
        use st_core::backend::device_caps::DeviceCaps;

        let mut conv_seq =
            Conv2d::new("conv_seq", 1, 1, (2, 2), (1, 1), (0, 0), (1, 1), (3, 3)).unwrap();
        let mut conv_volume =
            Conv2d::new("conv_vol", 1, 1, (2, 2), (1, 1), (0, 0), (1, 1), (3, 3)).unwrap();

        for (idx, value) in conv_seq
            .weight
            .value_mut()
            .data_mut()
            .iter_mut()
            .enumerate()
        {
            *value = (idx + 1) as f32;
        }
        conv_seq.bias.value_mut().data_mut()[0] = -0.3;
        conv_volume
            .weight
            .load_value(conv_seq.weight.value())
            .unwrap();
        conv_volume.bias.load_value(conv_seq.bias.value()).unwrap();

        let input = Tensor::from_vec(
            1,
            9,
            vec![0.75, -0.5, 1.0, 0.25, -1.25, 0.0, 1.5, 0.8, -0.4],
        )
        .unwrap();
        let grad_output = Tensor::from_vec(1, 4, vec![1.0, -0.5, 0.25, 0.75]).unwrap();

        let (oh, ow) = conv_seq.output_hw().unwrap();
        let planner = RankPlanner::new(DeviceCaps::cpu());
        let schedule = RoundtableSchedule::new(
            &planner,
            1,
            (conv_seq.out_channels * oh * ow) as u32,
            RoundtableConfig::default(),
        );
        let bands = schedule.split(&grad_output).unwrap();

        let grad_above = conv_seq.backward(&input, bands.above()).unwrap();
        let grad_here = conv_seq.backward(&input, bands.here()).unwrap();
        let grad_beneath = conv_seq.backward(&input, bands.beneath()).unwrap();

        let volume = conv_volume.backward_band_volume(&input, &bands).unwrap();

        for (&a, &b) in grad_above.data().iter().zip(volume.above().data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (&a, &b) in grad_here.data().iter().zip(volume.here().data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (&a, &b) in grad_beneath
            .data()
            .iter()
            .zip(volume.beneath().data().iter())
        {
            assert!((a - b).abs() < 1e-5);
        }

        let mut expected_sum = grad_above.clone();
        expected_sum.add_scaled(&grad_here, 1.0).unwrap();
        expected_sum.add_scaled(&grad_beneath, 1.0).unwrap();
        let combined = volume.combine().unwrap();
        for (&a, &b) in expected_sum.data().iter().zip(combined.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let seq_weight = conv_seq.weight.gradient().unwrap();
        let vol_weight = conv_volume.weight.gradient().unwrap();
        for (&a, &b) in seq_weight.data().iter().zip(vol_weight.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let seq_bias = conv_seq.bias.gradient().unwrap();
        let vol_bias = conv_volume.bias.gradient().unwrap();
        for (&a, &b) in seq_bias.data().iter().zip(vol_bias.data().iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
