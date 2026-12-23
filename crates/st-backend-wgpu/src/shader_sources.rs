//! Canonical WGSL sources owned by the WGPU backend.
//!
//! Higher layers may specialise these templates, but should not reach into the
//! backend crate's source tree with relative `include_str!` paths.

pub const SOFTMAX_WORKGROUP_WGSL: &str = include_str!("shaders/softmax_workgroup.wgsl");
pub const SOFTMAX_SUBGROUP_WGSL: &str = include_str!("shaders/softmax_subgroup.wgsl");
pub const SOFTMAX_ZSPACE_PROJECTION_WGSL: &str =
    include_str!("shaders/softmax_zspace_projection.wgsl");
pub const SOFTMAX_SPIRAL_CONSENSUS_WGSL: &str =
    include_str!("shaders/softmax_spiral_consensus.wgsl");
pub const FUSED_ATTENTION_ONLINE_WGSL: &str = include_str!("shaders/fused_attention_online.wgsl");

pub const DENSE_MATMUL_WGSL: &str = include_str!("shaders/dense_matmul.wgsl");
pub const ROUNDED_ADD_WGSL: &str = include_str!("shaders/rounded_add.wgsl");
pub const GELU_DERIVATIVE_WGSL: &str = include_str!("shaders/gelu_derivative.wgsl");

pub const NERF_VOLUME_UTILS_WGSL: &str = include_str!("shaders/nerf_volume_utils.wgsl");

pub(crate) fn expand_nerf_raymarch_source(source: &str) -> String {
    source.replace("// ROUNDED_ADD", ROUNDED_ADD_WGSL)
}

/// Both raw and resident entry points share portable, non-reassociated sums.
pub fn nerf_raymarch_source() -> String {
    expand_nerf_raymarch_source(include_str!("shaders/nerf_raymarch.wgsl"))
}

/// Same matrix kernel, with on-device finite guards for high-level inference.
/// Binding 7 is a u32 flag array; uniform word 5 selects the stage's flag.
pub fn checked_dense_matmul_source(
    tile: [u32; 3],
    kernel: MatmulKernel,
    accumulation: MatmulAccumulation,
) -> Result<String, &'static str> {
    let mut source = dense_matmul_source_with_options(tile, false, kernel, accumulation)?;
    let start = source
        .find("fn apply_fusions(")
        .ok_or("missing fusion function")?;
    let end = source[start..]
        .find("@compute")
        .ok_or("missing compute entry")?
        + start;
    source.replace_range(
        start..end,
        include_str!("shaders/dense_checked_fusions.wgsl"),
    );
    Ok(source)
}

/// Private inference-only addressing ABI. Canonical host/training uniforms and
/// loads stay unchanged, including the validation-mask word used by gradients.
pub(crate) fn row_input_dense_source(
    tile: [u32; 3],
    kernel: MatmulKernel,
    accumulation: MatmulAccumulation,
) -> Result<String, &'static str> {
    let mut source = checked_dense_matmul_source(tile, kernel, accumulation)?;
    for (before, after) in [
        (
            "_pad2: f32,",
            "_pad2: f32,\n    input_row_stride: u32,\n    input_offset: u32,",
        ),
        (
            "lhs[a_row * params.inner + a_k]",
            "lhs[params.input_offset + a_row * params.input_row_stride + a_k]",
        ),
    ] {
        if source.matches(before).count() != 1 {
            return Err("missing canonical row-input specialization point");
        }
        source = source.replacen(before, after, 1);
    }
    Ok(source)
}

/// Training reuses the same matrix kernel; only tape storage and RHS addressing differ.
pub fn training_dense_matmul_source(
    tile: [u32; 3],
    kernel: MatmulKernel,
    accumulation: MatmulAccumulation,
    save_preactivation: bool,
    transpose_rhs: bool,
) -> Result<String, &'static str> {
    let mut source = checked_dense_matmul_source(tile, kernel, accumulation)?;
    if transpose_rhs {
        let load = "return rhs_packed[k * params.cols + col];";
        if !source.contains(load) {
            return Err("missing canonical RHS load");
        }
        source = source.replacen(load, "return rhs_packed[col * params.inner + k];", 1);
    }
    if save_preactivation {
        let guard = "record_nonfinite(value, 1u);";
        if !source.contains(guard) {
            return Err("missing checked preactivation");
        }
        source = source.replacen(
            guard,
            "record_nonfinite(value, 1u); preactivation[index] = value;",
            1,
        );
        source.push_str(
            "\n@group(0) @binding(8) var<storage, read_write> preactivation: array<f32>;\n",
        );
    }
    Ok(source)
}

/// Attributes known by the resident training plan, not runtime routing policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrainingMatmulKind {
    Forward { gelu: bool },
    WeightGradient,
    InputGradient,
}

impl TrainingMatmulKind {
    pub(crate) fn flags(self) -> u32 {
        match self {
            Self::Forward { gelu } => 1 | if gelu { 4 } else { 0 },
            Self::WeightGradient => 64,
            Self::InputGradient => 0,
        }
    }

    pub(crate) fn validation_mask(self) -> u32 {
        match self {
            Self::Forward { .. } => 0,
            Self::WeightGradient => 256,
            Self::InputGradient => 512,
        }
    }
}

/// Specialize only resident training. The public dynamic-flags generator and
/// canonical tile loads remain unchanged for host tensors and other clients.
pub(crate) fn training_dense_stage_source(
    tile: [u32; 3],
    kernel: MatmulKernel,
    accumulation: MatmulAccumulation,
    kind: TrainingMatmulKind,
) -> Result<String, &'static str> {
    let mut source = training_dense_matmul_source(
        tile,
        kernel,
        accumulation,
        matches!(kind, TrainingMatmulKind::Forward { gelu: true }),
        kind == TrainingMatmulKind::InputGradient,
    )?;
    for (field, value) in [
        ("params.flags", format!("{}u", kind.flags())),
        (
            "params.validation_mask",
            format!("{}u", kind.validation_mask()),
        ),
        ("params.output_scale", "1.0".to_owned()),
    ] {
        if !source.contains(field) {
            return Err("missing canonical training stage attribute");
        }
        source = source.replace(field, &value);
    }
    Ok(source)
}

/// Accumulation policy is independent of the output tile and thread geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatmulAccumulation {
    #[default]
    Sequential,
    Tiled,
    Compensated,
}

impl std::str::FromStr for MatmulAccumulation {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "sequential" => Ok(Self::Sequential),
            "tiled" => Ok(Self::Tiled),
            "compensated" => Ok(Self::Compensated),
            _ => Err("accumulation must be sequential, tiled, or compensated"),
        }
    }
}

impl MatmulAccumulation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::Tiled => "tiled",
            Self::Compensated => "compensated",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatmulKernel {
    Scalar,
    Register2x2,
}

impl std::str::FromStr for MatmulKernel {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "scalar" => Ok(Self::Scalar),
            "register_2x2" => Ok(Self::Register2x2),
            _ => Err("kernel must be scalar or register_2x2"),
        }
    }
}

impl MatmulKernel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Register2x2 => "register_2x2",
        }
    }

    pub fn outputs_per_thread(self) -> [u32; 2] {
        match self {
            Self::Scalar => [1, 1],
            Self::Register2x2 => [2, 2],
        }
    }

    pub fn workgroup_size(self, [m, n, k]: [u32; 3]) -> Option<[u32; 3]> {
        let [thread_m, thread_n] = self.outputs_per_thread();
        if m == 0 || n == 0 || k == 0 || !m.is_multiple_of(thread_m) || !n.is_multiple_of(thread_n)
        {
            return None;
        }
        Some([n / thread_n, m / thread_m, 1])
    }
}

/// Low-level specializer; callers validate tile and dispatch limits before use.
/// Float32 is shared across host-tensor and resident workloads. Int8 remains an
/// explicit option for the existing approximate host-tensor path only.
pub fn dense_matmul_source(tile: [u32; 3], int8: bool) -> String {
    dense_matmul_source_with_kernel(tile, int8, MatmulKernel::Scalar)
        .expect("caller must validate matmul tile dimensions")
}

pub fn dense_matmul_source_with_kernel(
    tile: [u32; 3],
    int8: bool,
    kernel: MatmulKernel,
) -> Result<String, &'static str> {
    dense_matmul_source_with_options(tile, int8, kernel, MatmulAccumulation::Sequential)
}

pub fn dense_matmul_source_with_options(
    tile: [u32; 3],
    int8: bool,
    kernel: MatmulKernel,
    accumulation: MatmulAccumulation,
) -> Result<String, &'static str> {
    let [m, n, k] = tile;
    let [thread_m, thread_n] = kernel.outputs_per_thread();
    let [wg_x, wg_y, _] = kernel
        .workgroup_size(tile)
        .ok_or("kernel requires positive dimensions and an evenly divisible output tile")?;
    let mut declarations = String::new();
    let mut tile_declarations = String::new();
    let mut tile_finish = String::new();
    let mut accumulate = String::new();
    let mut write_output = String::new();
    for row in 0..thread_m {
        accumulate.push_str(&format!(
            "let a{row} = tile_a[(local_row + {row}u) * TILE_K + k];\n"
        ));
    }
    for col in 0..thread_n {
        accumulate.push_str(&format!(
            "let b{col} = tile_b[k * TILE_N + local_col + {col}u];\n"
        ));
    }
    for row in 0..thread_m {
        for col in 0..thread_n {
            declarations.push_str(&format!("var acc_{row}_{col}: f32 = 0.0;\n"));
            let value = match accumulation {
                MatmulAccumulation::Sequential => {
                    accumulate.push_str(&format!(
                        "acc_{row}_{col} = acc_{row}_{col} + a{row} * b{col};\n"
                    ));
                    format!("acc_{row}_{col}")
                }
                MatmulAccumulation::Tiled => {
                    tile_declarations.push_str(&format!("var partial_{row}_{col}: f32 = 0.0;\n"));
                    accumulate.push_str(&format!(
                        "partial_{row}_{col} = partial_{row}_{col} + a{row} * b{col};\n"
                    ));
                    tile_finish.push_str(&format!(
                        "acc_{row}_{col} = acc_{row}_{col} + partial_{row}_{col};\n"
                    ));
                    format!("acc_{row}_{col}")
                }
                MatmulAccumulation::Compensated => {
                    declarations.push_str(&format!("var correction_{row}_{col}: f32 = 0.0;\n"));
                    // Preserve all three rounding boundaries: a float residual add
                    // regressed the browser cancellation fixture under reassociation.
                    accumulate.push_str(&format!(
                        "let product_{row}_{col} = a{row} * b{col};\n\
                         let total_{row}_{col} = rounded_add(acc_{row}_{col}, product_{row}_{col});\n\
                         let dominant_{row}_{col} = select(product_{row}_{col}, acc_{row}_{col},\n\
                             abs(acc_{row}_{col}) >= abs(product_{row}_{col}));\n\
                         let smaller_{row}_{col} = select(acc_{row}_{col}, product_{row}_{col},\n\
                             abs(acc_{row}_{col}) >= abs(product_{row}_{col}));\n\
                         let error_{row}_{col} = rounded_add(rounded_add(dominant_{row}_{col}, -total_{row}_{col}), smaller_{row}_{col});\n\
                         correction_{row}_{col} = correction_{row}_{col} + error_{row}_{col};\n\
                         acc_{row}_{col} = total_{row}_{col};\n"
                    ));
                    format!("acc_{row}_{col} + correction_{row}_{col}")
                }
            };
            let guard = if row == 0 && col == 0 {
                "in_bounds".to_owned()
            } else {
                format!("global_row + {row}u < params.rows && global_col + {col}u < params.cols")
            };
            write_output.push_str(&format!(
                "if ({guard}) {{\n\
                 let index = (global_row + {row}u) * params.cols + global_col + {col}u;\n\
                 out[index] = apply_fusions({value}, index, global_col + {col}u);\n\
                 }}\n"
            ));
        }
    }
    let rhs_load = if int8 {
        "let stride = (params.inner + 3u) / 4u;
        let base = col * stride + (k >> 2u);
        let word = rhs_packed[base];
        let lane = (k & 3u) * 8u;
        let byte_val = (word >> lane) & 0xFFu;
        let signed_val = bitcast<i32>(byte_val << 24u) >> 24;
        let scale = scales[col];
        return f32(signed_val) * scale;"
    } else {
        "return rhs_packed[k * params.cols + col];"
    };
    Ok(DENSE_MATMUL_WGSL
        .replace(
            "{accumulation_helpers}",
            if accumulation == MatmulAccumulation::Compensated {
                ROUNDED_ADD_WGSL
            } else {
                ""
            },
        )
        .replace("{f16_enable}", "")
        .replace(
            "{rhs_storage_type}",
            if int8 { "array<u32>" } else { "array<f32>" },
        )
        .replace("{rhs_load_body}", rhs_load)
        .replace("{tile_m}", &m.to_string())
        .replace("{tile_n}", &n.to_string())
        .replace("{tile_k}", &k.to_string())
        .replace("{tile_mk}", &format!("{}u", u64::from(m) * u64::from(k)))
        .replace("{tile_nk}", &format!("{}u", u64::from(n) * u64::from(k)))
        .replace("{workgroup_size_x}", &wg_x.to_string())
        .replace("{workgroup_size_y}", &wg_y.to_string())
        .replace("{thread_m}", &thread_m.to_string())
        .replace("{thread_n}", &thread_n.to_string())
        .replace("{accumulator_declarations}", &declarations)
        .replace("{tile_accumulator_declarations}", &tile_declarations)
        .replace("{tile_accumulator_finish}", &tile_finish)
        .replace("{accumulate}", &accumulate)
        .replace("{write_output}", &write_output))
}
