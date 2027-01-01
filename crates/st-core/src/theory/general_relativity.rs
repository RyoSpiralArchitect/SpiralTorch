// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! General relativity helpers for transplanting Lorentzian geometry onto the
//! abstract Z-space manifold described in `docs/general_relativity_zspace.md`.
//!
//! The guide enumerates a concrete workflow:
//! 1. Specify the smooth manifold and its coordinate charts.
//! 2. Introduce a Lorentzian metric and compute its compatible connection.
//! 3. Derive curvature tensors, the Einstein tensor, and diagnostics such as the
//!    Kretschmann invariant.
//! 4. Combine the curvature data with matter models via the Einstein field
//!    equation.
//! 5. Choose coordinate ansätze, topology, and boundary conditions when solving
//!    the system.
//! 6. When augmenting spacetime with extra Z-space parameters, assemble the
//!    product geometry using the helpers in this module.
//!
//! This module mirrors that structure with Rust primitives.  Each step is
//! encoded as a small data type so downstream code can inspect or evolve Z-space
//! geometries without having to re-derive the symbolic machinery.

use core::fmt;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::f64::consts::PI;

use nalgebra::{DMatrix, Matrix4, SymmetricEigen};
use num_complex::Complex64;
use st_tensor::{dlpack::DLManagedTensor, emit_tensor_op, emit_tensor_op_meta, PureResult, Tensor};
use thiserror::Error;

const DIM: usize = 4;
#[path = "curvature_exact.rs"]
mod curvature_exact;
#[path = "weyl_frame.rs"]
mod weyl_frame;

fn matrix4_to_tensor(matrix: &Matrix4<f64>) -> PureResult<Tensor> {
    let mut data = Vec::with_capacity(DIM * DIM);
    for row in 0..DIM {
        for col in 0..DIM {
            data.push(matrix[(row, col)] as f32);
        }
    }
    Tensor::from_vec(DIM, DIM, data)
}

fn dmatrix_to_tensor(matrix: &DMatrix<f64>) -> PureResult<Tensor> {
    let mut data = Vec::with_capacity(matrix.nrows() * matrix.ncols());
    for value in matrix.iter() {
        data.push(*value as f32);
    }
    Tensor::from_vec(matrix.nrows(), matrix.ncols(), data)
}

fn scalar_to_tensor(value: f64) -> PureResult<Tensor> {
    Tensor::from_vec(1, 1, vec![value as f32])
}

#[cfg(test)]
fn levi_civita_symbol(indices: [usize; 4]) -> f64 {
    let mut seen = [false; DIM];
    for &index in &indices {
        if index >= DIM || seen[index] {
            return 0.0;
        }
        seen[index] = true;
    }

    let mut sign = 1.0;
    for i in 0..DIM {
        for j in (i + 1)..DIM {
            if indices[i] > indices[j] {
                sign = -sign;
            }
        }
    }
    sign
}

/// Error raised when the supplied metric fails the Lorentzian checks.
#[derive(Debug, Error, PartialEq)]
pub enum MetricError {
    /// Metric matrix is not symmetric up to numerical tolerance.
    #[error("metric tensor must be symmetric (|g_{{μν}} - g_{{νμ}}| < {0:?})")]
    NonSymmetric(f64),
    /// Metric tensor cannot be inverted, so it is degenerate.
    #[error("metric tensor is degenerate and cannot be inverted")]
    Degenerate,
    /// Signature is not Lorentzian (one negative, three positive directions).
    #[error("metric tensor is not Lorentzian (expected signature (-,+,+,+))")]
    NonLorentzian,
    /// Metric tensor must be square.
    #[error("metric tensor must be square but had shape {rows}×{cols}")]
    NonSquare { rows: usize, cols: usize },
    /// Internal metric must be positive-definite.
    #[error("internal metric tensor must be positive-definite")]
    NonPositiveDefinite,
    /// Mixed block dimensions must match the base and internal spaces.
    #[error(
        "cross-term block must have shape {expected_rows}×{expected_cols} but had {found_rows}×{found_cols}"
    )]
    CrossTermShape {
        expected_rows: usize,
        expected_cols: usize,
        found_rows: usize,
        found_cols: usize,
    },
    /// Warp factor must be strictly positive.
    #[error("warp factor must be strictly positive")]
    InvalidWarpFactor,
}

/// Coordinate chart covering a region of Z-space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatePatch {
    /// Name of the chart (for diagnostics).
    pub name: String,
    /// Coordinate labels (μ = 0,1,2,3).
    pub coordinates: [String; DIM],
}

impl CoordinatePatch {
    /// Creates a new coordinate patch with the supplied labels.
    pub fn new<N: Into<String>, S: Into<String>>(name: N, coordinates: [S; DIM]) -> Self {
        Self {
            name: name.into(),
            coordinates: coordinates.map(Into::into),
        }
    }
}

/// Abstract 4-dimensional manifold used to represent Z-space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZManifold {
    /// Human-readable label for the manifold instance.
    pub name: String,
    /// Coordinate patches covering the manifold.
    pub patches: Vec<CoordinatePatch>,
}

impl ZManifold {
    /// Returns the canonical Z-space manifold with the standard coordinate chart.
    pub fn canonical() -> Self {
        Self {
            name: "Z".into(),
            patches: vec![CoordinatePatch::new("global", ["t", "x", "y", "z"])],
        }
    }

    /// Inserts an additional chart covering a new region.
    pub fn add_patch(&mut self, patch: CoordinatePatch) {
        self.patches.push(patch);
    }

    /// Number of dimensions of the manifold (fixed to 4 here).
    pub fn dimension(&self) -> usize {
        DIM
    }
}

/// Coordinate chart covering the internal Z-space directions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalPatch {
    /// Name of the patch.
    pub name: String,
    /// Coordinate labels for the internal indices A, B, …
    pub coordinates: Vec<String>,
}

impl InternalPatch {
    /// Builds a new internal patch.
    pub fn new<N: Into<String>, S: Into<String>>(name: N, coordinates: Vec<S>) -> Self {
        Self {
            name: name.into(),
            coordinates: coordinates.into_iter().map(Into::into).collect(),
        }
    }
}

/// Internal Z-space regarded as a smooth manifold that augments spacetime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InternalSpace {
    /// Display name of the internal sector.
    pub name: String,
    /// Coordinate charts covering the internal directions.
    pub patches: Vec<InternalPatch>,
}

impl InternalSpace {
    /// Creates a new internal space with a single patch.
    pub fn new<N: Into<String>>(name: N, patch: InternalPatch) -> Self {
        Self {
            name: name.into(),
            patches: vec![patch],
        }
    }

    /// Number of internal dimensions (assumes all patches share the same arity).
    pub fn dimension(&self) -> usize {
        self.patches
            .first()
            .map(|patch| patch.coordinates.len())
            .unwrap_or(0)
    }

    /// Adds an additional patch.
    pub fn add_patch(&mut self, patch: InternalPatch) {
        self.patches.push(patch);
    }
}

/// Lorentzian metric tensor with signature (-,+,+,+).
///
/// Equality includes the scale history used for curvature contractions.
/// Compare [`Self::components`] to check just the displayed coefficients.
#[derive(Clone, Debug, PartialEq)]
pub struct LorentzianMetric {
    components: Matrix4<f64>,
    inverse: Matrix4<f64>,
    signature: [i8; DIM],
    frame: Matrix4<f64>,
    uniform: Option<std::sync::Arc<curvature_exact::UniformMetric>>,
}

#[derive(Clone, Copy)]
enum SymmetryPolicy {
    RequireAll,
    KeepUnverifiedPairs,
}

impl LorentzianMetric {
    fn symmetric_part(
        mut components: Matrix4<f64>,
        policy: SymmetryPolicy,
    ) -> Result<Matrix4<f64>, MetricError> {
        const TOLERANCE: f64 = 1e-12;
        if !components.iter().all(|v| v.is_finite()) {
            return Err(MetricError::Degenerate);
        }
        // Null coordinates can have g_ii=0. Measure symmetry relative
        // to both full axes and keep the original absolute ceiling;
        // g_ii*g_jj and the vanishing entry alone carry no scale here.
        let axis = std::array::from_fn::<_, DIM, _>(|i| {
            (0..DIM)
                .fold(0.0_f64, |s, k| {
                    s.max(components[(i, k)].abs())
                        .max(components[(k, i)].abs())
                })
                .sqrt()
        });
        for i in 0..DIM {
            for j in 0..i {
                let (a, b) = (components[(i, j)], components[(j, i)]);
                if a == b {
                    continue;
                }
                let limit = TOLERANCE * (axis[i] * axis[j]).min(1.0);
                if (a - b).abs() > limit {
                    if matches!(policy, SymmetryPolicy::RequireAll) {
                        return Err(MetricError::NonSymmetric(limit));
                    }
                    continue;
                }
                let mean = (a + b) * 0.5;
                components[(i, j)] = mean;
                components[(j, i)] = mean;
            }
        }
        Ok(components)
    }

    /// Constructs a metric tensor, verifying symmetry, non-degeneracy, and Lorentzian signature.
    /// The absolute symmetry tolerance is 1e-12 times the geometric mean
    /// of the two axes' largest entries, capped at 1e-12.
    pub fn try_new(components: Matrix4<f64>) -> Result<Self, MetricError> {
        const TOLERANCE: f64 = 1e-12;
        let components = Self::symmetric_part(components, SymmetryPolicy::RequireAll)?;

        // Diagonal metrics need only one division per axis. For mixed
        // coordinates defer rounding until after the cofactor quotient.
        let diagonal = components.diagonal();
        let inverse = if components == Matrix4::from_diagonal(&diagonal) {
            Matrix4::from_diagonal(&diagonal.map(f64::recip))
        } else {
            curvature_exact::inverse(&components).ok_or(MetricError::Degenerate)?
        };
        if !inverse.iter().all(|v| v.is_finite()) {
            return Err(MetricError::Degenerate);
        }

        let (frame, signature) =
            weyl_frame::checked_frame(&components, TOLERANCE).ok_or(MetricError::NonLorentzian)?;
        Ok(Self {
            components,
            inverse,
            signature,
            frame,
            uniform: None,
        })
    }

    /// Builds a Lorentzian metric by uniformly scaling the supplied components before validation.
    /// An off-diagonal pair retains the unrounded product only if it
    /// already passes the symmetry check before scaling and its mean
    /// scales to the validated entry. Otherwise contractions use the
    /// displayed value for this pair only. Thus equal displayed matrices
    /// need not be interchangeable when lowering an existing curvature
    /// tensor: the fallback may break its exact antisymmetry and make
    /// Weyl diagnostics unavailable.
    pub fn try_scaled(components: Matrix4<f64>, scale: f64) -> Result<Self, MetricError> {
        let mut metric = Self::try_new(components * scale)?;
        // Validation above is authoritative. Check each original pair
        // separately: a rejected pair must retain its asymmetry as a
        // fallback signal to UniformMetric, not discard another pair's
        // exact product.
        let base = Self::symmetric_part(components, SymmetryPolicy::KeepUnverifiedPairs)?;
        metric.uniform =
            curvature_exact::UniformMetric::scaled(&base, None, scale, &metric.components);
        Ok(metric)
    }

    /// Returns a rescaled copy, preserving the uniform product before
    /// rounding when contracting mixed curvature tensors. A new metric
    /// jet starts at the displayed components; earlier scale factors
    /// are not applied retroactively to its derivatives. Only a continuation
    /// of that scaling path can scale the jet's displayed starting grid;
    /// applying the same factors in a different order is not sufficient,
    /// even if the first products were exact in every component.
    /// A trailing change of units by an exactly reversible positive
    /// power of two does not constrain the next scale factor. A lossy
    /// subnormal conversion does.
    pub fn scaled(&self, scale: f64) -> Result<Self, MetricError> {
        let mut metric = Self::try_new(self.components * scale)?;
        metric.uniform = curvature_exact::UniformMetric::scaled(
            &self.components,
            self.uniform.as_deref(),
            scale,
            &metric.components,
        );
        Ok(metric)
    }

    /// Returns a reference to the metric matrix.
    pub fn components(&self) -> &Matrix4<f64> {
        &self.components
    }

    /// Returns a reference to the inverse metric.
    pub fn inverse(&self) -> &Matrix4<f64> {
        &self.inverse
    }

    fn diagonal_components(&self) -> Option<nalgebra::Vector4<f64>> {
        let d = self.components.diagonal();
        (self.components == Matrix4::from_diagonal(&d)).then_some(d)
    }

    // Apply a single inverse metric entry without pre-rounding its
    // reciprocal for diagonal charts. This matters before tracing Ricci.
    fn inverse_factor(&self) -> impl Fn(usize, usize, f64) -> f64 + '_ {
        let diagonal = self.diagonal_components();
        move |i, j, value| match &diagonal {
            Some(d) if i == j => value / d[i],
            _ => self.inverse[(i, j)] * value,
        }
    }

    /// Columns form an oriented frame with F^T g F = diag(-1,1,1,1).
    /// Column 0 is the observer used by the Weyl diagnostics. The frame
    /// is not unique, particularly for a degenerate spatial eigenspace.
    pub fn orthonormal_frame(&self) -> &Matrix4<f64> {
        &self.frame
    }

    /// Determinant of the metric tensor.
    pub fn determinant(&self) -> f64 {
        curvature_exact::determinant(&self.components)
    }

    /// Computes the invariant volume element \(\sqrt{-g}\).
    pub fn volume_element(&self) -> Option<f64> {
        curvature_exact::volume(&self.components)
    }

    /// Returns the signature encoded as (-1, +1, +1, +1).
    pub fn signature(&self) -> [i8; DIM] {
        self.signature
    }
}

/// Positive-definite metric on the internal Z-space directions.
#[derive(Clone, Debug, PartialEq)]
pub struct InternalMetric {
    components: DMatrix<f64>,
    inverse: DMatrix<f64>,
    learnable: bool,
}

impl InternalMetric {
    /// Constructs an internal metric, enforcing symmetry and positive-definiteness.
    pub fn try_new(components: DMatrix<f64>) -> Result<Self, MetricError> {
        const TOLERANCE: f64 = 1e-12;
        if components.nrows() != components.ncols() {
            return Err(MetricError::NonSquare {
                rows: components.nrows(),
                cols: components.ncols(),
            });
        }

        for i in 0..components.nrows() {
            for j in 0..components.ncols() {
                let diff = components[(i, j)] - components[(j, i)];
                if diff.abs() > TOLERANCE {
                    return Err(MetricError::NonSymmetric(TOLERANCE));
                }
            }
        }

        let Some(inverse) = components.clone().try_inverse() else {
            return Err(MetricError::Degenerate);
        };

        let eigen = SymmetricEigen::new(components.clone());
        if eigen.eigenvalues.iter().any(|value| *value <= TOLERANCE) {
            return Err(MetricError::NonPositiveDefinite);
        }

        Ok(Self {
            components,
            inverse,
            learnable: false,
        })
    }

    /// Volume density \(\sqrt{\det h}\) induced by the positive-definite internal metric.
    pub fn volume_density(&self) -> f64 {
        self.components.determinant().sqrt()
    }

    /// Returns the internal dimension.
    pub fn dimension(&self) -> usize {
        self.components.nrows()
    }

    /// Returns the metric components.
    pub fn components(&self) -> &DMatrix<f64> {
        &self.components
    }

    /// Returns the inverse internal metric.
    pub fn inverse(&self) -> &DMatrix<f64> {
        &self.inverse
    }

    /// Returns whether gradient-based optimisers should treat this block as a parameter.
    pub fn is_learnable(&self) -> bool {
        self.learnable
    }

    /// Marks the internal metric as learnable (or not) for downstream optimisation pipelines.
    pub fn with_learnable(mut self, learnable: bool) -> Self {
        self.learnable = learnable;
        self
    }
}

/// Mixed spacetime/internal block g_{μA} capturing gauge-like interactions.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedBlock {
    components: DMatrix<f64>,
    learnable: bool,
}

impl MixedBlock {
    /// Creates a mixed block with dimension checks.
    pub fn new(
        components: DMatrix<f64>,
        base_dim: usize,
        internal_dim: usize,
    ) -> Result<Self, MetricError> {
        if components.nrows() != base_dim || components.ncols() != internal_dim {
            return Err(MetricError::CrossTermShape {
                expected_rows: base_dim,
                expected_cols: internal_dim,
                found_rows: components.nrows(),
                found_cols: components.ncols(),
            });
        }
        Ok(Self {
            components,
            learnable: false,
        })
    }

    /// Zero mixed block with the requested dimensions.
    pub fn zeros(base_dim: usize, internal_dim: usize) -> Self {
        Self {
            components: DMatrix::zeros(base_dim, internal_dim),
            learnable: false,
        }
    }

    /// Returns g_{μA}.
    pub fn component(&self, mu: usize, a: usize) -> f64 {
        self.components[(mu, a)]
    }

    /// Immutable access to the underlying matrix.
    pub fn components(&self) -> &DMatrix<f64> {
        &self.components
    }

    /// Returns whether the mixed block should be optimised.
    pub fn is_learnable(&self) -> bool {
        self.learnable
    }

    /// Marks the mixed block as learnable (or not).
    pub fn with_learnable(mut self, learnable: bool) -> Self {
        self.learnable = learnable;
        self
    }
}

/// Gauge potential extracted from the mixed block g_{μA}.
#[derive(Clone, Debug, PartialEq)]
pub struct GaugeField {
    components: DMatrix<f64>,
}

impl GaugeField {
    /// Builds a gauge field ensuring it carries four spacetime rows and the expected internal legs.
    pub fn try_new(components: DMatrix<f64>, internal_dim: usize) -> Result<Self, MetricError> {
        if components.nrows() != DIM || components.ncols() != internal_dim {
            return Err(MetricError::CrossTermShape {
                expected_rows: DIM,
                expected_cols: internal_dim,
                found_rows: components.nrows(),
                found_cols: components.ncols(),
            });
        }
        Ok(Self { components })
    }

    /// Number of internal gauge legs.
    pub fn internal_dimension(&self) -> usize {
        self.components.ncols()
    }

    /// Accesses A_μ^{(a)}.
    pub fn component(&self, mu: usize, a: usize) -> f64 {
        self.components[(mu, a)]
    }

    /// Matrix representation of the gauge potential.
    pub fn components(&self) -> &DMatrix<f64> {
        &self.components
    }
}

/// Constant warp factor e^{2A} applied to the spacetime block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpFactor {
    scale: f64,
    learnable: bool,
}

impl WarpFactor {
    /// Builds a warp factor from its multiplier e^{2A}. The input must be strictly positive.
    pub fn from_multiplier(scale: f64) -> Result<Self, MetricError> {
        if scale <= 0.0 {
            return Err(MetricError::InvalidWarpFactor);
        }
        Ok(Self {
            scale,
            learnable: false,
        })
    }

    /// Builds a warp factor from the exponent A so that the multiplier is exp(2A).
    pub fn from_exponent(exponent: f64) -> Result<Self, MetricError> {
        let scale = (2.0 * exponent).exp();
        Self::from_multiplier(scale)
    }

    /// Returns the multiplicative scale applied to the spacetime metric.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns whether gradient-based optimisation should treat the warp as a parameter.
    pub fn is_learnable(&self) -> bool {
        self.learnable
    }

    /// Marks the warp factor as learnable (or not).
    pub fn with_learnable(mut self, learnable: bool) -> Self {
        self.learnable = learnable;
        self
    }
}

/// Combined metric on the product manifold M × Z.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductMetric {
    base: LorentzianMetric,
    internal: InternalMetric,
    mixed: MixedBlock,
    warp: Option<WarpFactor>,
    block: DMatrix<f64>,
}

/// Flags describing which metric blocks participate in optimisation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LearnableFlags {
    /// Whether the warp factor is learnable.
    pub warp: bool,
    /// Whether the mixed g_{μA} block is learnable.
    pub mixed: bool,
    /// Whether the internal h_{AB} block is learnable.
    pub internal: bool,
}

impl ProductMetric {
    /// Constructs the block metric according to
    ///
    /// g^IJ =
    /// ┌                 ┐
    /// │ e^{2A} g_{μν}   g_{μB} │
    /// │ g_{Aν}          h_{AB} │
    /// └                 ┘
    pub fn try_new(
        base: LorentzianMetric,
        internal: InternalMetric,
        mixed: Option<MixedBlock>,
        warp: Option<WarpFactor>,
    ) -> Result<Self, MetricError> {
        let internal_dim = internal.dimension();
        let mixed_block = match mixed {
            Some(block) => block,
            None => MixedBlock::zeros(DIM, internal_dim),
        };

        let mut block = DMatrix::zeros(DIM + internal_dim, DIM + internal_dim);
        let scale = warp.map_or(1.0, |factor| factor.scale());
        let base_components = base.components();
        for mu in 0..DIM {
            for nu in 0..DIM {
                block[(mu, nu)] = scale * base_components[(mu, nu)];
            }
        }

        let internal_components = internal.components();
        for a in 0..internal_dim {
            for b in 0..internal_dim {
                block[(DIM + a, DIM + b)] = internal_components[(a, b)];
            }
        }

        let mixed_components = mixed_block.components();
        for mu in 0..DIM {
            for a in 0..internal_dim {
                let value = mixed_components[(mu, a)];
                block[(mu, DIM + a)] = value;
                block[(DIM + a, mu)] = value;
            }
        }

        Ok(Self {
            base,
            internal,
            mixed: mixed_block,
            warp,
            block,
        })
    }

    /// Total dimension of the product manifold.
    pub fn total_dimension(&self) -> usize {
        DIM + self.internal.dimension()
    }

    /// Returns a reference to the Lorentzian spacetime metric.
    pub fn base(&self) -> &LorentzianMetric {
        &self.base
    }

    /// Returns a reference to the internal metric.
    pub fn internal(&self) -> &InternalMetric {
        &self.internal
    }

    /// Volume density contributed by the internal block.
    pub fn internal_volume_density(&self) -> f64 {
        self.internal.volume_density()
    }

    /// Returns the mixed block g_{μA}.
    pub fn mixed(&self) -> &MixedBlock {
        &self.mixed
    }

    /// Warp factor applied to the spacetime metric block.
    pub fn warp(&self) -> Option<WarpFactor> {
        self.warp
    }

    /// Returns learnable flags for each metric component.
    pub fn learnable_flags(&self) -> LearnableFlags {
        LearnableFlags {
            warp: self.warp.map(|warp| warp.is_learnable()).unwrap_or(false),
            mixed: self.mixed.is_learnable(),
            internal: self.internal.is_learnable(),
        }
    }

    /// Full block matrix representing g^IJ.
    pub fn block_matrix(&self) -> &DMatrix<f64> {
        &self.block
    }

    /// Returns the spacetime block after applying any warp factor.
    pub fn effective_base_metric(&self) -> Result<LorentzianMetric, MetricError> {
        match self.warp {
            Some(warp) => self.base.scaled(warp.scale()),
            None => Ok(self.base.clone()),
        }
    }

    /// Effective 4D Newton constant obtained after compactifying the internal space.
    pub fn effective_newton_constant(
        &self,
        constants: &PhysicalConstants,
        internal_volume: f64,
    ) -> f64 {
        assert!(internal_volume > 0.0, "internal volume must be positive");
        constants.gravitational_constant / internal_volume
    }
}

/// Full product geometry containing the manifolds and their block metric.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductGeometry {
    spacetime: ZManifold,
    internal: InternalSpace,
    metric: ProductMetric,
}

impl ProductGeometry {
    /// Builds a new product geometry from its constituents.
    pub fn new(spacetime: ZManifold, internal: InternalSpace, metric: ProductMetric) -> Self {
        Self {
            spacetime,
            internal,
            metric,
        }
    }

    /// Returns the spacetime manifold M.
    pub fn spacetime(&self) -> &ZManifold {
        &self.spacetime
    }

    /// Returns the internal manifold Z.
    pub fn internal(&self) -> &InternalSpace {
        &self.internal
    }

    /// Returns the block metric on M × Z.
    pub fn metric(&self) -> &ProductMetric {
        &self.metric
    }

    /// Volume density induced by the internal block.
    pub fn internal_volume_density(&self) -> f64 {
        self.metric.internal_volume_density()
    }

    /// Combined dimensionality of the product manifold.
    pub fn total_dimension(&self) -> usize {
        self.metric.total_dimension()
    }
}

/// Result of projecting the product geometry onto an effective four-dimensional theory.
#[derive(Clone, Debug, PartialEq)]
pub struct DimensionalReduction {
    effective_metric: LorentzianMetric,
    gauge_field: GaugeField,
    scalar_moduli: InternalMetric,
    effective_newton_constant: f64,
}

impl DimensionalReduction {
    /// Builds the dimensional reduction summary for a given product geometry.
    pub fn project(
        geometry: &ProductGeometry,
        constants: &PhysicalConstants,
        internal_volume: f64,
    ) -> Result<Self, MetricError> {
        let effective_metric = geometry.metric().effective_base_metric()?;
        let internal_dim = geometry.internal().dimension();
        let gauge_potential =
            GaugeField::try_new(geometry.metric().mixed().components().clone(), internal_dim)?;
        let scalar_moduli = geometry.metric().internal().clone();
        let effective_newton_constant = geometry
            .metric()
            .effective_newton_constant(constants, internal_volume);

        let reduction = Self {
            effective_metric,
            gauge_field: gauge_potential,
            scalar_moduli,
            effective_newton_constant,
        };
        emit_dimensional_reduction_meta(geometry, internal_volume, &reduction);
        Ok(reduction)
    }

    /// Effective four-dimensional metric after applying the warp factor.
    pub fn effective_metric(&self) -> &LorentzianMetric {
        &self.effective_metric
    }

    /// Mixed gauge potential inherited from the g_{μA} block.
    pub fn gauge_field(&self) -> &GaugeField {
        &self.gauge_field
    }

    /// Returns a specific component of the gauge potential.
    pub fn gauge_component(&self, mu: usize, a: usize) -> f64 {
        self.gauge_field.component(mu, a)
    }

    /// Internal scalar moduli derived from the h_{AB} block.
    pub fn scalar_moduli(&self) -> &InternalMetric {
        &self.scalar_moduli
    }

    /// Returns a specific component of the scalar moduli matrix.
    pub fn modulus_component(&self, a: usize, b: usize) -> f64 {
        self.scalar_moduli.components()[(a, b)]
    }

    /// Effective Newton constant after compactification.
    pub fn effective_newton_constant(&self) -> f64 {
        self.effective_newton_constant
    }
}

/// Symmetric energy-momentum tensor living on the full product manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtendedStressEnergy {
    components: DMatrix<f64>,
}

impl ExtendedStressEnergy {
    /// Validates symmetry and dimensionality of the block tensor.
    pub fn try_new(components: DMatrix<f64>, tolerance: f64) -> Result<Self, MetricError> {
        if components.nrows() != components.ncols() {
            return Err(MetricError::NonSquare {
                rows: components.nrows(),
                cols: components.ncols(),
            });
        }

        for i in 0..components.nrows() {
            for j in 0..components.ncols() {
                if (components[(i, j)] - components[(j, i)]).abs() > tolerance {
                    return Err(MetricError::NonSymmetric(tolerance));
                }
            }
        }

        Ok(Self { components })
    }

    /// Builds an empty (vacuum) tensor with the requested dimension.
    pub fn zeros(dimension: usize) -> Self {
        Self {
            components: DMatrix::zeros(dimension, dimension),
        }
    }

    /// Returns the full tensor components.
    pub fn components(&self) -> &DMatrix<f64> {
        &self.components
    }
}

/// Einstein field equation on the product manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct ZRelativityFieldEquation {
    lhs: DMatrix<f64>,
    prefactor: f64,
}

impl ZRelativityFieldEquation {
    /// Creates a new field equation bundle given the left-hand side and coupling prefactor.
    pub fn new(lhs: DMatrix<f64>, prefactor: f64) -> Self {
        Self { lhs, prefactor }
    }

    /// Returns `G^I_J + Λ g^I_J` embedded in block form.
    pub fn lhs(&self) -> &DMatrix<f64> {
        &self.lhs
    }

    /// Coupling prefactor multiplying the stress-energy tensor.
    pub fn prefactor(&self) -> f64 {
        self.prefactor
    }

    /// Computes the residual against an extended energy-momentum tensor.
    pub fn residual(&self, stress_energy: &ExtendedStressEnergy) -> DMatrix<f64> {
        let mut residual = self.lhs.clone();
        let mut scaled = stress_energy.components().clone();
        scaled.scale_mut(self.prefactor);
        residual -= scaled;
        residual
    }
}

/// Tensor bundle exposing every numerical component required by ML pipelines.
#[derive(Clone, Debug)]
pub struct ZRelativityTensorBundle {
    /// Full block metric on M × Z.
    pub block_metric: Tensor,
    /// Effective four-dimensional metric incorporating any warp factor.
    pub effective_metric: Tensor,
    /// Gauge potential inherited from the mixed block.
    pub gauge_field: Tensor,
    /// Scalar moduli derived from the internal metric.
    pub scalar_moduli: Tensor,
    /// Embedded Einstein equations expressed on the product manifold.
    pub field_equation: Tensor,
    /// Optional warp factor provided as a scalar tensor when present.
    pub warp: Option<Tensor>,
    /// Internal volume density \(\sqrt{\det h}\).
    pub internal_volume_density: f32,
    /// Coupling prefactor for stress-energy comparisons.
    pub field_prefactor: f32,
}

/// Fully assembled Z-space relativity model including dimensional reduction data.
#[derive(Clone, Debug, PartialEq)]
pub struct ZRelativityModel {
    /// Product geometry describing the M × Z manifold.
    pub geometry: ProductGeometry,
    /// Four-dimensional GR model living on the spacetime factor.
    pub base_model: GeneralRelativityModel,
    /// Dimensional reduction summary (effective metric, gauge fields, moduli).
    pub reduction: DimensionalReduction,
    /// Embedded field equation on the full product manifold.
    pub field_equations: ZRelativityFieldEquation,
}

impl ZRelativityModel {
    /// Builds the Z-space relativity model from its constituents.
    pub fn assemble(
        geometry: ProductGeometry,
        base_model: GeneralRelativityModel,
        constants: PhysicalConstants,
        internal_volume: f64,
        cosmological_constant: f64,
    ) -> Result<Self, MetricError> {
        let reduction = DimensionalReduction::project(&geometry, &constants, internal_volume)?;
        let total_dim = geometry.metric().block_matrix().nrows();
        let internal_dim = geometry.internal().dimension();
        let mut lhs = DMatrix::zeros(total_dim, total_dim);

        let effective_metric = reduction.effective_metric();
        let g_eff = effective_metric.components();
        for mu in 0..DIM {
            for nu in 0..DIM {
                lhs[(mu, nu)] =
                    base_model.einstein.component(mu, nu) + cosmological_constant * g_eff[(mu, nu)];
            }
        }

        let internal_components = geometry.metric().internal().components();
        for a in 0..internal_dim {
            for b in 0..internal_dim {
                lhs[(DIM + a, DIM + b)] = cosmological_constant * internal_components[(a, b)];
            }
        }

        let mixed_components = geometry.metric().mixed().components();
        for mu in 0..DIM {
            for a in 0..internal_dim {
                let value = cosmological_constant * mixed_components[(mu, a)];
                lhs[(mu, DIM + a)] = value;
                lhs[(DIM + a, mu)] = value;
            }
        }

        let prefactor =
            8.0 * PI * reduction.effective_newton_constant() / constants.speed_of_light.powi(4);
        let field_equations = ZRelativityFieldEquation::new(lhs, prefactor);

        let model = Self {
            geometry,
            base_model,
            reduction,
            field_equations,
        };
        emit_zrelativity_assemble_meta(&model, internal_volume, cosmological_constant);
        Ok(model)
    }

    /// Exposes the block metric as a SpiralTorch tensor for downstream processing.
    pub fn as_tensor(&self) -> PureResult<Tensor> {
        dmatrix_to_tensor(self.geometry.metric().block_matrix())
    }

    /// Converts the block metric to a managed DLPack tensor.
    pub fn to_dlpack(&self) -> PureResult<*mut DLManagedTensor> {
        self.as_tensor()?.to_dlpack()
    }

    /// Tensor view over the gauge field inherited from the mixed block.
    pub fn gauge_tensor(&self) -> PureResult<Tensor> {
        dmatrix_to_tensor(self.reduction.gauge_field().components())
    }

    /// Tensor view over the scalar moduli induced by the internal metric.
    pub fn scalar_moduli_tensor(&self) -> PureResult<Tensor> {
        dmatrix_to_tensor(self.reduction.scalar_moduli().components())
    }

    /// Tensor view over the effective four-dimensional metric after warping.
    pub fn effective_metric_tensor(&self) -> PureResult<Tensor> {
        matrix4_to_tensor(self.reduction.effective_metric().components())
    }

    /// Tensor view over the embedded field equations.
    pub fn field_equation_tensor(&self) -> PureResult<Tensor> {
        dmatrix_to_tensor(self.field_equations.lhs())
    }

    /// Collects every tensor representation alongside compactification scalars.
    pub fn tensor_bundle(&self) -> PureResult<ZRelativityTensorBundle> {
        let warp_tensor = match self.geometry.metric().warp() {
            Some(warp) => Some(scalar_to_tensor(warp.scale())?),
            None => None,
        };

        let bundle = ZRelativityTensorBundle {
            block_metric: self.as_tensor()?,
            effective_metric: self.effective_metric_tensor()?,
            gauge_field: self.gauge_tensor()?,
            scalar_moduli: self.scalar_moduli_tensor()?,
            field_equation: self.field_equation_tensor()?,
            warp: warp_tensor,
            internal_volume_density: self.geometry.internal_volume_density() as f32,
            field_prefactor: self.field_equations.prefactor() as f32,
        };
        emit_zrelativity_tensor_bundle_meta(self, &bundle);
        Ok(bundle)
    }

    /// Returns the learnable flags propagated from the metric construction.
    pub fn learnable_flags(&self) -> LearnableFlags {
        self.geometry.metric().learnable_flags()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct MatrixAbsSummary {
    finite: usize,
    non_finite: usize,
    mean_abs: f64,
    max_abs: f64,
    frobenius_norm: f64,
}

fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn matrix_abs_summary(values: impl IntoIterator<Item = f64>) -> MatrixAbsSummary {
    let mut finite = 0usize;
    let mut non_finite = 0usize;
    let mut abs_total = 0.0;
    let mut max_abs = 0.0;
    let mut square_total = 0.0;
    for value in values {
        if value.is_finite() {
            let abs = value.abs();
            finite += 1;
            abs_total += abs;
            max_abs = f64::max(max_abs, abs);
            square_total += value * value;
        } else {
            non_finite += 1;
        }
    }
    MatrixAbsSummary {
        finite,
        non_finite,
        mean_abs: if finite == 0 {
            0.0
        } else {
            abs_total / finite as f64
        },
        max_abs,
        frobenius_norm: square_total.sqrt(),
    }
}

fn dmatrix_abs_summary(matrix: &DMatrix<f64>) -> MatrixAbsSummary {
    matrix_abs_summary(matrix.iter().copied())
}

fn matrix4_abs_summary(matrix: &Matrix4<f64>) -> MatrixAbsSummary {
    matrix_abs_summary(matrix.iter().copied())
}

fn tensor_value_count(tensor: &Tensor) -> usize {
    let (rows, cols) = tensor.shape();
    rows.saturating_mul(cols)
}

fn emit_dimensional_reduction_meta(
    geometry: &ProductGeometry,
    internal_volume: f64,
    reduction: &DimensionalReduction,
) {
    let total_dim = geometry.total_dimension();
    let internal_dim = geometry.internal().dimension();
    let flags = geometry.metric().learnable_flags();
    let block = dmatrix_abs_summary(geometry.metric().block_matrix());
    let effective = matrix4_abs_summary(reduction.effective_metric().components());
    let gauge = dmatrix_abs_summary(reduction.gauge_field().components());
    let scalar = dmatrix_abs_summary(reduction.scalar_moduli().components());
    let warp_scale = geometry
        .metric()
        .warp()
        .map(|warp| warp.scale())
        .unwrap_or(1.0);

    emit_tensor_op(
        "zrelativity_dimensional_reduction",
        &[total_dim, total_dim],
        &[DIM + internal_dim, DIM + internal_dim],
    );
    emit_tensor_op_meta("zrelativity_dimensional_reduction", || {
        serde_json::json!({
            "backend": "cpu",
            "requested_backend": "auto",
            "kind": "st_core_zrelativity_dimensional_reduction",
            "base_dim": DIM,
            "internal_dim": internal_dim,
            "total_dim": total_dim,
            "spacetime_patches": geometry.spacetime().patches.len(),
            "internal_patches": geometry.internal().patches.len(),
            "has_warp": geometry.metric().warp().is_some(),
            "warp_scale": finite_or_zero(warp_scale),
            "learnable_warp": flags.warp,
            "learnable_mixed": flags.mixed,
            "learnable_internal": flags.internal,
            "internal_volume": finite_or_zero(internal_volume),
            "internal_volume_density": finite_or_zero(geometry.internal_volume_density()),
            "effective_newton_constant": finite_or_zero(reduction.effective_newton_constant()),
            "effective_metric_determinant": finite_or_zero(reduction.effective_metric().determinant()),
            "effective_volume_element": finite_or_zero(
                reduction.effective_metric().volume_element().unwrap_or(0.0)
            ),
            "block_finite": block.finite,
            "block_non_finite": block.non_finite,
            "block_abs_mean": block.mean_abs,
            "block_abs_max": block.max_abs,
            "block_frobenius_norm": block.frobenius_norm,
            "effective_abs_mean": effective.mean_abs,
            "effective_abs_max": effective.max_abs,
            "effective_frobenius_norm": effective.frobenius_norm,
            "gauge_abs_mean": gauge.mean_abs,
            "gauge_abs_max": gauge.max_abs,
            "gauge_frobenius_norm": gauge.frobenius_norm,
            "scalar_abs_mean": scalar.mean_abs,
            "scalar_abs_max": scalar.max_abs,
            "scalar_frobenius_norm": scalar.frobenius_norm,
            "scalar_volume_density": finite_or_zero(reduction.scalar_moduli().volume_density()),
        })
    });
}

fn emit_zrelativity_assemble_meta(
    model: &ZRelativityModel,
    internal_volume: f64,
    cosmological_constant: f64,
) {
    let total_dim = model.geometry.total_dimension();
    let internal_dim = model.geometry.internal().dimension();
    let flags = model.learnable_flags();
    let lhs = dmatrix_abs_summary(model.field_equations.lhs());

    emit_tensor_op(
        "zrelativity_model_assemble",
        &[total_dim, total_dim],
        &[total_dim, total_dim],
    );
    emit_tensor_op_meta("zrelativity_model_assemble", || {
        serde_json::json!({
            "backend": "cpu",
            "requested_backend": "auto",
            "kind": "st_core_zrelativity_model_assemble",
            "base_dim": DIM,
            "internal_dim": internal_dim,
            "total_dim": total_dim,
            "internal_volume": finite_or_zero(internal_volume),
            "cosmological_constant": finite_or_zero(cosmological_constant),
            "field_prefactor": finite_or_zero(model.field_equations.prefactor()),
            "effective_newton_constant": finite_or_zero(
                model.reduction.effective_newton_constant()
            ),
            "learnable_warp": flags.warp,
            "learnable_mixed": flags.mixed,
            "learnable_internal": flags.internal,
            "boundary_conditions": model.base_model.boundary_conditions.len(),
            "spacetime_patches": model.geometry.spacetime().patches.len(),
            "internal_patches": model.geometry.internal().patches.len(),
            "has_warp": model.geometry.metric().warp().is_some(),
            "lhs_rows": model.field_equations.lhs().nrows(),
            "lhs_cols": model.field_equations.lhs().ncols(),
            "lhs_finite": lhs.finite,
            "lhs_non_finite": lhs.non_finite,
            "lhs_abs_mean": lhs.mean_abs,
            "lhs_abs_max": lhs.max_abs,
            "lhs_frobenius_norm": lhs.frobenius_norm,
            "base_scalar_curvature": finite_or_zero(
                model.base_model.diagnostics.scalar_curvature
            ),
            "base_kretschmann": finite_or_zero(model.base_model.diagnostics.kretschmann),
            "base_ricci_square": finite_or_zero(model.base_model.diagnostics.ricci_square),
        })
    });
}

fn emit_zrelativity_tensor_bundle_meta(model: &ZRelativityModel, bundle: &ZRelativityTensorBundle) {
    let total_dim = model.geometry.total_dimension();
    let internal_dim = model.geometry.internal().dimension();
    let flags = model.learnable_flags();
    let block_shape = bundle.block_metric.shape();
    let effective_shape = bundle.effective_metric.shape();
    let gauge_shape = bundle.gauge_field.shape();
    let scalar_shape = bundle.scalar_moduli.shape();
    let field_shape = bundle.field_equation.shape();
    let warp_shape = bundle.warp.as_ref().map(Tensor::shape).unwrap_or((0, 0));
    let tensor_count = 5 + if bundle.warp.is_some() { 1 } else { 0 };
    let total_values = tensor_value_count(&bundle.block_metric)
        + tensor_value_count(&bundle.effective_metric)
        + tensor_value_count(&bundle.gauge_field)
        + tensor_value_count(&bundle.scalar_moduli)
        + tensor_value_count(&bundle.field_equation)
        + bundle.warp.as_ref().map(tensor_value_count).unwrap_or(0);

    emit_tensor_op(
        "zrelativity_tensor_bundle",
        &[total_dim, total_dim],
        &[tensor_count, total_values.max(1)],
    );
    emit_tensor_op_meta("zrelativity_tensor_bundle", || {
        serde_json::json!({
            "backend": "cpu",
            "requested_backend": "auto",
            "kind": "st_core_zrelativity_tensor_bundle",
            "base_dim": DIM,
            "internal_dim": internal_dim,
            "total_dim": total_dim,
            "tensor_count": tensor_count,
            "total_values": total_values,
            "has_warp": bundle.warp.is_some(),
            "learnable_warp": flags.warp,
            "learnable_mixed": flags.mixed,
            "learnable_internal": flags.internal,
            "internal_volume_density": finite_or_zero(bundle.internal_volume_density as f64),
            "field_prefactor": finite_or_zero(bundle.field_prefactor as f64),
            "block_rows": block_shape.0,
            "block_cols": block_shape.1,
            "effective_rows": effective_shape.0,
            "effective_cols": effective_shape.1,
            "gauge_rows": gauge_shape.0,
            "gauge_cols": gauge_shape.1,
            "scalar_rows": scalar_shape.0,
            "scalar_cols": scalar_shape.1,
            "field_rows": field_shape.0,
            "field_cols": field_shape.1,
            "warp_rows": warp_shape.0,
            "warp_cols": warp_shape.1,
        })
    });
}

/// First derivatives of the metric tensor (∂_ρ g_{μν}).
#[derive(Clone, Debug, PartialEq)]
pub struct MetricDerivatives {
    partials: [[[f64; DIM]; DIM]; DIM],
}

impl MetricDerivatives {
    /// Creates a zero derivative field.
    pub fn zero() -> Self {
        Self {
            partials: [[[0.0; DIM]; DIM]; DIM],
        }
    }

    /// Builds the structure from a closure `f(ρ, μ, ν)`.
    ///
    /// For Weyl diagnostics the entries must be finite and exactly
    /// symmetric in the last two indices. Values are stored as given.
    pub fn from_fn<F>(mut f: F) -> Self
    where
        F: FnMut(usize, usize, usize) -> f64,
    {
        let mut partials = [[[0.0; DIM]; DIM]; DIM];
        for (rho, partials_rho) in partials.iter_mut().enumerate() {
            for (mu, partials_mu) in partials_rho.iter_mut().enumerate() {
                for (nu, value) in partials_mu.iter_mut().enumerate() {
                    *value = f(rho, mu, nu);
                }
            }
        }
        Self { partials }
    }

    /// Returns ∂_ρ g_{μν}.
    pub fn partial(&self, rho: usize, mu: usize, nu: usize) -> f64 {
        self.partials[rho][mu][nu]
    }
}

/// Second derivatives of the metric tensor (∂_λ∂_ρ g_{μν}).
#[derive(Clone, Debug, PartialEq)]
pub struct MetricSecondDerivatives {
    partials: [[[[f64; DIM]; DIM]; DIM]; DIM],
}

impl MetricSecondDerivatives {
    /// Zero second-derivative field.
    pub fn zero() -> Self {
        Self {
            partials: [[[[0.0; DIM]; DIM]; DIM]; DIM],
        }
    }

    /// Builds from a closure `f(λ, ρ, μ, ν)`.
    ///
    /// For Weyl diagnostics return finite values, exactly symmetric
    /// within both the derivative pair (first two indices) and the metric
    /// pair (last two indices). No symmetrization is performed.
    pub fn from_fn<F>(mut f: F) -> Self
    where
        F: FnMut(usize, usize, usize, usize) -> f64,
    {
        let mut partials = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for (lambda, partials_lambda) in partials.iter_mut().enumerate() {
            for (rho, partials_rho) in partials_lambda.iter_mut().enumerate() {
                for (mu, partials_mu) in partials_rho.iter_mut().enumerate() {
                    for (nu, value) in partials_mu.iter_mut().enumerate() {
                        *value = f(lambda, rho, mu, nu);
                    }
                }
            }
        }
        Self { partials }
    }

    /// Returns ∂_λ∂_ρ g_{μν}.
    pub fn partial(&self, lambda: usize, rho: usize, mu: usize, nu: usize) -> f64 {
        self.partials[lambda][rho][mu][nu]
    }
}

type Offset = [i8; DIM];

fn sample_metric<F>(
    cache: &mut HashMap<Offset, Matrix4<f64>>,
    metric_fn: &mut F,
    point: [f64; DIM],
    offset: Offset,
    step: f64,
) -> Result<Matrix4<f64>, MetricError>
where
    F: FnMut(&[f64; DIM]) -> Matrix4<f64>,
{
    if let Some(value) = cache.get(&offset) {
        return Ok(*value);
    }

    let mut coords = point;
    for dim in 0..DIM {
        coords[dim] += (offset[dim] as f64) * step;
    }

    let matrix = metric_fn(&coords);
    // Keep both entries until the symmetric differences have been formed.
    LorentzianMetric::symmetric_part(matrix, SymmetryPolicy::RequireAll)?;
    cache.insert(offset, matrix);
    Ok(matrix)
}

/// Approximates metric derivatives via second-order central finite differences.
/// All samples must be finite and symmetric to the same tolerance as the
/// centre; differentiate the symmetric part consistently across the stencil.
pub fn finite_difference_metric_data<F>(
    mut metric_fn: F,
    point: [f64; DIM],
    step: f64,
) -> Result<(LorentzianMetric, MetricDerivatives, MetricSecondDerivatives), MetricError>
where
    F: FnMut(&[f64; DIM]) -> Matrix4<f64>,
{
    assert!(step > 0.0, "finite difference step must be positive");
    if !step.is_finite() {
        return Err(MetricError::Degenerate);
    }

    let base = metric_fn(&point);
    let metric = LorentzianMetric::try_new(base)?;

    let mut cache: HashMap<Offset, Matrix4<f64>> = HashMap::new();
    cache.insert([0_i8; DIM], base);

    let mut first = [[[0.0; DIM]; DIM]; DIM];
    for rho in 0..DIM {
        let mut plus = [0_i8; DIM];
        plus[rho] = 1;
        let g_plus = sample_metric(&mut cache, &mut metric_fn, point, plus, step)?;

        let mut minus = [0_i8; DIM];
        minus[rho] = -1;
        let g_minus = sample_metric(&mut cache, &mut metric_fn, point, minus, step)?;

        first[rho] = curvature_exact::stencil([&g_plus, &g_minus], step, 2);
    }

    let mut second = [[[[0.0; DIM]; DIM]; DIM]; DIM];
    for lambda in 0..DIM {
        for rho in 0..DIM {
            if lambda > rho {
                // Both orders evaluate the same stencil. Reuse it so
                // permuting the two subtractions cannot change a last bit.
                second[lambda][rho] = second[rho][lambda];
            } else if lambda == rho {
                let mut plus = [0_i8; DIM];
                plus[lambda] = 1;
                let g_plus = sample_metric(&mut cache, &mut metric_fn, point, plus, step)?;

                let mut minus = [0_i8; DIM];
                minus[lambda] = -1;
                let g_minus = sample_metric(&mut cache, &mut metric_fn, point, minus, step)?;

                second[lambda][rho] =
                    curvature_exact::stencil([&g_plus, &base, &g_minus, &base], step, 1);
            } else {
                let mut pp = [0_i8; DIM];
                pp[lambda] = 1;
                pp[rho] = 1;
                let g_pp = sample_metric(&mut cache, &mut metric_fn, point, pp, step)?;

                let mut pm = [0_i8; DIM];
                pm[lambda] = 1;
                pm[rho] = -1;
                let g_pm = sample_metric(&mut cache, &mut metric_fn, point, pm, step)?;

                let mut mp = [0_i8; DIM];
                mp[lambda] = -1;
                mp[rho] = 1;
                let g_mp = sample_metric(&mut cache, &mut metric_fn, point, mp, step)?;

                let mut mm = [0_i8; DIM];
                mm[lambda] = -1;
                mm[rho] = -1;
                let g_mm = sample_metric(&mut cache, &mut metric_fn, point, mm, step)?;

                second[lambda][rho] =
                    curvature_exact::stencil([&g_pp, &g_pm, &g_mm, &g_mp], step, 4);
            }
        }
    }

    Ok((
        metric,
        MetricDerivatives { partials: first },
        MetricSecondDerivatives { partials: second },
    ))
}

/// Christoffel symbols Γ^ρ_{μν} of the Levi-Civita connection.
///
/// Equality compares the displayed coefficients and the invalid-input flag,
/// not the underlying metric or the higher-precision connection.
#[derive(Clone, Debug)]
pub struct LeviCivitaConnection {
    coefficients: [[[f64; DIM]; DIM]; DIM],
    metric: LorentzianMetric,
    precision: Option<std::sync::Arc<curvature_exact::Connection>>,
    invalid_jet: bool,
}

impl PartialEq for LeviCivitaConnection {
    fn eq(&self, other: &Self) -> bool {
        self.coefficients == other.coefficients && self.invalid_jet == other.invalid_jet
    }
}

impl LeviCivitaConnection {
    /// Builds the unique torsion-free, metric-compatible connection.
    pub fn from_metric(metric: &LorentzianMetric, derivatives: &MetricDerivatives) -> Self {
        let jet =
            curvature_exact::Jet::capture(metric, derivatives, &MetricSecondDerivatives::zero());
        if let Some(exact) = jet.as_ref().and_then(|jet| jet.connection()) {
            return exact;
        }
        let mut coefficients = [[[0.0; DIM]; DIM]; DIM];
        let inverse_factor = metric.inverse_factor();

        for (rho, coefficients_rho) in coefficients.iter_mut().enumerate() {
            for (mu, coefficients_mu) in coefficients_rho.iter_mut().enumerate() {
                for (nu, value) in coefficients_mu.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for sigma in 0..DIM {
                        let term = derivatives.partial(mu, nu, sigma)
                            + derivatives.partial(nu, mu, sigma)
                            - derivatives.partial(sigma, mu, nu);
                        sum += inverse_factor(rho, sigma, term);
                    }
                    *value = 0.5 * sum;
                }
            }
        }

        Self {
            coefficients,
            metric: metric.clone(),
            precision: None,
            invalid_jet: jet.is_none() && derivatives != &MetricDerivatives::zero(),
        }
    }

    /// Returns Γ^ρ_{μν}.
    pub fn coefficient(&self, rho: usize, mu: usize, nu: usize) -> f64 {
        self.coefficients[rho][mu][nu]
    }

    /// Immutable access to the raw tensor.
    pub fn coefficients(&self) -> &[[[f64; DIM]; DIM]; DIM] {
        &self.coefficients
    }
}

/// Directional derivatives ∂_λ Γ^ρ_{μν}.
///
/// Equality compares the displayed partials, not the metric derivatives
/// retained for computing curvature.
#[derive(Clone, Debug)]
pub struct ConnectionDerivatives {
    partials: [[[[f64; DIM]; DIM]; DIM]; DIM],
    source: DerivativeSource,
}

// A jet supplies the curl, not the metric for later contractions.
#[derive(Clone, Debug)]
enum DerivativeSource {
    CurlFree { invalid_jet: bool },
    Jet(std::sync::Arc<curvature_exact::Jet>),
    Invalid,
}

impl PartialEq for ConnectionDerivatives {
    fn eq(&self, other: &Self) -> bool {
        self.partials == other.partials
    }
}

impl ConnectionDerivatives {
    /// Computes ∂_λ Γ^ρ_{μν} from metric derivatives up to second order.
    pub fn from_metric(
        metric: &LorentzianMetric,
        first: &MetricDerivatives,
        second: &MetricSecondDerivatives,
    ) -> Self {
        if first == &MetricDerivatives::zero() && second == &MetricSecondDerivatives::zero() {
            return Self {
                partials: [[[[0.; DIM]; DIM]; DIM]; DIM],
                source: DerivativeSource::CurlFree { invalid_jet: false },
            };
        }
        let jet = curvature_exact::Jet::capture(metric, first, second);
        if let Some(result) = jet
            .as_ref()
            .and_then(curvature_exact::Jet::connection_partials)
        {
            return result;
        }
        let mut partials = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        let g_inv = metric.inverse();
        let inverse_factor = metric.inverse_factor();

        for (lambda, partials_lambda) in partials.iter_mut().enumerate() {
            // ∂_λ g^{ρσ} = - g^{ρα} g^{σβ} ∂_λ g_{αβ}
            let mut d_inverse = [[0.0; DIM]; DIM];
            for rho in 0..DIM {
                for sigma in 0..DIM {
                    let mut sum = 0.0;
                    for alpha in 0..DIM {
                        for beta in 0..DIM {
                            sum -= g_inv[(rho, alpha)]
                                * g_inv[(sigma, beta)]
                                * first.partial(lambda, alpha, beta);
                        }
                    }
                    d_inverse[rho][sigma] = sum;
                }
            }

            for (rho, partials_rho) in partials_lambda.iter_mut().enumerate() {
                for (mu, partials_mu) in partials_rho.iter_mut().enumerate() {
                    for (nu, value) in partials_mu.iter_mut().enumerate() {
                        let mut sum = 0.0;
                        for (sigma, &inverse_derivative) in d_inverse[rho].iter().enumerate() {
                            let first_sym = first.partial(mu, nu, sigma)
                                + first.partial(nu, mu, sigma)
                                - first.partial(sigma, mu, nu);
                            let second_sym = second.partial(lambda, mu, nu, sigma)
                                + second.partial(lambda, nu, mu, sigma)
                                - second.partial(lambda, sigma, mu, nu);
                            sum += inverse_derivative * first_sym
                                + inverse_factor(rho, sigma, second_sym);
                        }
                        *value = 0.5 * sum;
                    }
                }
            }
        }

        // Only this fallback has literal f64 slots as its source of
        // truth. Non-finite pairs cannot establish a vanishing curl.
        let curl_free = (0..DIM).all(|l| {
            (0..DIM).all(|r| {
                (0..DIM).all(|u| {
                    (0..DIM).all(|v| {
                        let p = partials[l][r][u][v];
                        p.is_finite() && p == partials[v][r][u][l]
                    })
                })
            })
        });
        let source = if curl_free {
            DerivativeSource::CurlFree {
                invalid_jet: jet.is_none(),
            }
        } else {
            jet.map_or(DerivativeSource::Invalid, DerivativeSource::Jet)
        };
        Self { partials, source }
    }

    /// Returns ∂_λ Γ^ρ_{μν}.
    pub fn partial(&self, lambda: usize, rho: usize, mu: usize, nu: usize) -> f64 {
        self.partials[lambda][rho][mu][nu]
    }
}

/// Riemann curvature tensor R^σ_{ μ ν ρ }.
///
/// Equality compares only the displayed components. It does not imply
/// the same input provenance or identical higher-precision contractions.
#[derive(Clone, Debug)]
pub struct RiemannTensor {
    components: [[[[f64; DIM]; DIM]; DIM]; DIM],
    precision: Option<std::sync::Arc<curvature_exact::Contractions>>,
    invalid_jet: bool,
}

impl PartialEq for RiemannTensor {
    fn eq(&self, other: &Self) -> bool {
        self.components == other.components
    }
}

impl RiemannTensor {
    /// Builds the tensor from the Levi-Civita connection.
    /// The connection fixes the contraction metric and the reference
    /// for later uniform changes of units. Borrowed partials supply
    /// only their curl, even when computed from another metric.
    pub fn from_connection(
        connection: &LeviCivitaConnection,
        derivatives: &ConnectionDerivatives,
    ) -> Self {
        // Rounded coefficients alone cannot establish metric symmetry.
        // In particular a malformed connection may round to all zeroes.
        let invalid_jet = match &derivatives.source {
            DerivativeSource::Invalid => true,
            DerivativeSource::CurlFree { invalid_jet } => {
                let invalid = connection.invalid_jet || *invalid_jet;
                if let Some(symbols) = &connection.precision {
                    return Self {
                        invalid_jet: invalid,
                        ..symbols.curvature_from_products(&connection.metric)
                    };
                }
                invalid
            }
            DerivativeSource::Jet(jet) => {
                if !connection.invalid_jet {
                    if let Some(tensor) = jet.contract(connection) {
                        return tensor;
                    }
                }
                connection.invalid_jet
            }
        };
        let curl_free = matches!(derivatives.source, DerivativeSource::CurlFree { .. });
        let mut components = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        let gamma = connection.coefficients();

        for sigma in 0..DIM {
            for mu in 0..DIM {
                for nu in 0..DIM {
                    for rho in 0..DIM {
                        let mut value = if curl_free {
                            0.
                        } else {
                            derivatives.partial(nu, sigma, mu, rho)
                                - derivatives.partial(rho, sigma, mu, nu)
                        };
                        let gamma_sigma = &gamma[sigma];
                        for (lambda, gamma_sigma_lambda) in gamma_sigma.iter().enumerate() {
                            let gamma_lambda = &gamma[lambda];
                            value += gamma_sigma_lambda[nu] * gamma_lambda[mu][rho]
                                - gamma_sigma_lambda[rho] * gamma_lambda[mu][nu];
                        }
                        components[sigma][mu][nu][rho] = value;
                    }
                }
            }
        }

        // Invalid derivatives cannot certify a Weyl spectrum. Still
        // contract the supplied slots before rounding the Ricci entries.
        let precision = curvature_exact::Jet::contract_literal(&connection.metric, &components);
        Self {
            components,
            precision,
            invalid_jet,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_components(components: [[[[f64; DIM]; DIM]; DIM]; DIM]) -> Self {
        Self {
            components,
            precision: None,
            invalid_jet: false,
        }
    }

    /// Returns R^σ_{ μ ν ρ }.
    pub fn component(&self, sigma: usize, mu: usize, nu: usize, rho: usize) -> f64 {
        self.components[sigma][mu][nu][rho]
    }

    /// Immutable access to the raw tensor.
    pub fn components(&self) -> &[[[[f64; DIM]; DIM]; DIM]; DIM] {
        &self.components
    }

    /// Checks whether every component is within a tolerance of zero.
    pub fn is_near_zero(&self, tolerance: f64) -> bool {
        self.components
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(|value| value.abs() <= tolerance)
    }
}
/// Ricci tensor R_{μν} obtained by contracting the Riemann tensor.
///
/// Equality compares only the displayed `f64` components. Two Ricci
/// tensors can round to the same entries yet give different results for
/// [`Self::contracted_square`] because the contraction can use the
/// higher-precision curvature retained by [`Self::from_riemann`].
#[derive(Clone, Debug)]
pub struct RicciTensor {
    components: [[f64; DIM]; DIM],
    precision: Option<std::sync::Arc<curvature_exact::Contractions>>,
    invalid_jet: bool,
}

impl PartialEq for RicciTensor {
    fn eq(&self, other: &Self) -> bool {
        self.components == other.components
    }
}

impl RicciTensor {
    /// Contracts R^σ_{ μ σ ν }.
    pub fn from_riemann(riemann: &RiemannTensor) -> Self {
        if let Some(p) = &riemann.precision {
            return Self {
                components: p.ricci,
                precision: Some(p.clone()),
                invalid_jet: riemann.invalid_jet,
            };
        }
        let mut components = [[0.0; DIM]; DIM];
        for (mu, components_mu) in components.iter_mut().enumerate() {
            for (nu, value) in components_mu.iter_mut().enumerate() {
                *value = curvature_exact::ricci_entry(riemann, mu, nu);
            }
        }
        Self {
            components,
            precision: None,
            invalid_jet: riemann.invalid_jet,
        }
    }

    /// Returns R_{μν}.
    pub fn component(&self, mu: usize, nu: usize) -> f64 {
        self.components[mu][nu]
    }

    /// Immutable access to the raw matrix.
    pub fn components(&self) -> &[[f64; DIM]; DIM] {
        &self.components
    }

    /// Returns whether every component is close to zero within the provided tolerance.
    pub fn is_near_zero(&self, tolerance: f64) -> bool {
        self.components
            .iter()
            .flatten()
            .all(|value| value.abs() <= tolerance)
    }

    /// Computes the scalar curvature R = g^{μν} R_{μν}.
    pub fn scalar_curvature(&self, metric: &LorentzianMetric) -> f64 {
        self.precision
            .as_ref()
            .and_then(|p| p.at(metric))
            .map_or_else(
                || weyl_frame::ricci_trace(self, metric),
                |p| p.scalar_curvature,
            )
    }

    /// Computes R_{μν} R^{μν} for diagnostics.
    pub fn contracted_square(&self, metric: &LorentzianMetric) -> f64 {
        self.precision
            .as_ref()
            .and_then(|p| p.at(metric))
            .map_or_else(
                || weyl_frame::ricci_square(self, metric),
                |p| p.ricci_square,
            )
    }
}

/// Einstein tensor G_{μν} = R_{μν} - ½ R g_{μν}.
#[derive(Clone, Debug, PartialEq)]
pub struct EinsteinTensor {
    components: [[f64; DIM]; DIM],
}

impl EinsteinTensor {
    /// Builds the tensor from Ricci data and the metric.
    pub fn from_ricci(
        ricci: &RicciTensor,
        scalar_curvature: f64,
        metric: &LorentzianMetric,
    ) -> Self {
        if let Some(p) = ricci.precision.as_ref().and_then(|p| p.at(metric)) {
            if p.scalar_curvature == scalar_curvature {
                return Self {
                    components: p.einstein,
                };
            }
        }
        let mut components = [[0.0; DIM]; DIM];
        let g = metric.components();
        for mu in 0..DIM {
            for nu in 0..DIM {
                components[mu][nu] = ricci.component(mu, nu) - 0.5 * scalar_curvature * g[(mu, nu)];
            }
        }
        Self { components }
    }

    /// Returns G_{μν}.
    pub fn component(&self, mu: usize, nu: usize) -> f64 {
        self.components[mu][nu]
    }

    /// Immutable access to the components.
    pub fn components(&self) -> &[[f64; DIM]; DIM] {
        &self.components
    }
}

/// Energy-momentum tensor T_{μν}.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyMomentumTensor {
    components: [[f64; DIM]; DIM],
}

impl EnergyMomentumTensor {
    /// Constructs a symmetric energy-momentum tensor.
    pub fn try_new(components: [[f64; DIM]; DIM], tolerance: f64) -> Result<Self, MetricError> {
        for (mu, row) in components.iter().enumerate() {
            for (nu, value) in row.iter().enumerate() {
                if (*value - components[nu][mu]).abs() > tolerance {
                    return Err(MetricError::NonSymmetric(tolerance));
                }
            }
        }
        Ok(Self { components })
    }

    /// Zero energy-momentum tensor (vacuum solution).
    pub fn zero() -> Self {
        Self {
            components: [[0.0; DIM]; DIM],
        }
    }

    /// Returns T_{μν}.
    pub fn component(&self, mu: usize, nu: usize) -> f64 {
        self.components[mu][nu]
    }

    /// Immutable access to the components.
    pub fn components(&self) -> &[[f64; DIM]; DIM] {
        &self.components
    }
}

/// Physical constants required by the Einstein field equation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalConstants {
    /// Gravitational constant G.
    pub gravitational_constant: f64,
    /// Speed of light c.
    pub speed_of_light: f64,
}

impl PhysicalConstants {
    /// Creates a new set of constants.
    pub fn new(gravitational_constant: f64, speed_of_light: f64) -> Self {
        Self {
            gravitational_constant,
            speed_of_light,
        }
    }

    /// Prefactor 8πG/c⁴ multiplying the energy-momentum tensor.
    pub fn einstein_prefactor(&self) -> f64 {
        8.0 * PI * self.gravitational_constant / self.speed_of_light.powi(4)
    }
}

/// Left-hand side of the Einstein field equation.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldEquation {
    lhs: [[f64; DIM]; DIM],
}

impl FieldEquation {
    /// Builds `G_{μν} + Λ g_{μν}` for a given cosmological constant Λ.
    pub fn vacuum(
        einstein: &EinsteinTensor,
        cosmological_constant: f64,
        metric: &LorentzianMetric,
    ) -> Self {
        let mut lhs = [[0.0; DIM]; DIM];
        let g = metric.components();
        for mu in 0..DIM {
            for nu in 0..DIM {
                lhs[mu][nu] = einstein.component(mu, nu) + cosmological_constant * g[(mu, nu)];
            }
        }
        Self { lhs }
    }

    /// Residual `G_{μν} + Λ g_{μν} - 8πG/(c⁴) T_{μν}`.
    pub fn residual(
        &self,
        energy_momentum: &EnergyMomentumTensor,
        constants: &PhysicalConstants,
    ) -> [[f64; DIM]; DIM] {
        let prefactor = constants.einstein_prefactor();
        let mut residual = [[0.0; DIM]; DIM];
        for (mu, residual_mu) in residual.iter_mut().enumerate() {
            for (nu, value) in residual_mu.iter_mut().enumerate() {
                *value = self.lhs[mu][nu] - prefactor * energy_momentum.component(mu, nu);
            }
        }
        residual
    }
}

/// Coordinate ansatz capturing Z-space symmetries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymmetryAnsatz {
    /// Static, spherically symmetric configuration (Schwarzschild-like).
    StaticSpherical,
    /// Homogeneous and isotropic configuration (FRW-like).
    HomogeneousIsotropic,
    /// Custom ansatz described via free-form text.
    Custom(String),
}

impl SymmetryAnsatz {
    /// Human-readable description.
    pub fn description(&self) -> &str {
        match self {
            SymmetryAnsatz::StaticSpherical => "Static, spherically symmetric metric ansatz",
            SymmetryAnsatz::HomogeneousIsotropic => "Homogeneous and isotropic cosmological ansatz",
            SymmetryAnsatz::Custom(description) => description.as_str(),
        }
    }

    /// Returns a seed metric consistent with the ansatz (using unit parameters).
    pub fn seed_metric(&self) -> Matrix4<f64> {
        match self {
            SymmetryAnsatz::StaticSpherical => Matrix4::new(
                -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ),
            SymmetryAnsatz::HomogeneousIsotropic => Matrix4::new(
                -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ),
            SymmetryAnsatz::Custom(_) => Matrix4::identity(),
        }
    }
}
/// Topological class of the manifold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Topology {
    /// Simply connected ℝ⁴.
    R4,
    /// Product space ℝ³ × S¹.
    R3xS1,
    /// Custom topology with textual description.
    Custom(String),
}

impl fmt::Display for Topology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Topology::R4 => write!(f, "ℝ^4"),
            Topology::R3xS1 => write!(f, "ℝ^3 × S^1"),
            Topology::Custom(description) => write!(f, "{description}"),
        }
    }
}

/// Boundary condition kind applied during solution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoundaryConditionKind {
    /// Asymptotic flatness at spatial infinity.
    AsymptoticallyFlat,
    /// Regularity at a selected radius or hypersurface.
    Regularity,
    /// Periodic boundary (useful for compactified directions).
    Periodic,
    /// Custom constraint described textually.
    Custom(String),
}

impl BoundaryConditionKind {
    /// Human-readable description.
    pub fn description(&self) -> &str {
        match self {
            BoundaryConditionKind::AsymptoticallyFlat => "Asymptotically flat",
            BoundaryConditionKind::Regularity => "Regularity condition",
            BoundaryConditionKind::Periodic => "Periodic boundary",
            BoundaryConditionKind::Custom(description) => description.as_str(),
        }
    }
}

/// Boundary condition specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryCondition {
    /// Kind of boundary condition enforced.
    pub kind: BoundaryConditionKind,
    /// Optional location or hypersurface label.
    pub location: Option<String>,
    /// Additional notes describing the constraint.
    pub notes: Option<String>,
}

impl BoundaryCondition {
    /// Creates a new boundary condition.
    pub fn new<K: Into<BoundaryConditionKind>>(kind: K) -> Self {
        Self {
            kind: kind.into(),
            location: None,
            notes: None,
        }
    }

    /// Adds a location descriptor.
    pub fn with_location<S: Into<String>>(mut self, location: S) -> Self {
        self.location = Some(location.into());
        self
    }

    /// Adds descriptive notes.
    pub fn with_notes<S: Into<String>>(mut self, notes: S) -> Self {
        self.notes = Some(notes.into());
        self
    }
}

impl From<String> for BoundaryConditionKind {
    fn from(value: String) -> Self {
        BoundaryConditionKind::Custom(value)
    }
}

impl<'a> From<&'a str> for BoundaryConditionKind {
    fn from(value: &'a str) -> Self {
        BoundaryConditionKind::Custom(value.to_owned())
    }
}

/// Curvature diagnostics (Kretschmann invariant, etc.).
#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureDiagnostics {
    /// Scalar curvature R.
    pub scalar_curvature: f64,
    /// Ricci contraction R_{μν} R^{μν}.
    pub ricci_square: f64,
    /// Kretschmann invariant R_{μνρσ} R^{μνρσ}.
    pub kretschmann: f64,
    /// Quadratic Weyl invariant C_{μνρσ} C^{μνρσ}.
    pub weyl_square: f64,
    /// Pseudoscalar Weyl invariant C_{μνρσ} (⋆C)^{μνρσ}.
    pub weyl_dual_contraction: f64,
    /// Legacy real channel ½(C·C + C·⋆C), not a Hermitian squared norm.
    pub weyl_self_dual_squared: f64,
    /// Legacy real channel ½(C·C − C·⋆C), not a Hermitian squared norm.
    pub weyl_anti_self_dual_squared: f64,
    /// Self-dual Q = E - iB in the metric's orthonormal frame. Matrix
    /// elements depend on that frame; compare I and J across oriented charts.
    /// For a finite symmetric metric jet the contractions use the coordinate
    /// bivectors before rounding; this displayed matrix uses the numerical
    /// orthonormal frame. Do not recompute the invariants from its rounded
    /// entries near cancellation. Inconsistent fields use the supplied
    /// components, without the metric jet's precision guarantees.
    pub weyl_self_dual_matrix: [[Complex64; 3]; 3],
    /// Weyl tensor represented on the anti-self-dual bivector basis.
    pub weyl_anti_self_dual_matrix: [[Complex64; 3]; 3],
    /// Complex Weyl invariant \(I = \tfrac{1}{2} \mathrm{tr}(C^2)\).
    pub weyl_self_dual_invariant_i: Complex64,
    /// Complex Weyl invariant \(J = -\tfrac{1}{6} \mathrm{tr}(C^3)\).
    pub weyl_self_dual_invariant_j: Complex64,
    /// Algebraic discriminant \(\Delta = I^3 - 27 J^2\) diagnosing Petrov degeneracy.
    pub weyl_self_dual_discriminant: Complex64,
    /// Eigenvalues of the self-dual Weyl matrix on the bivector basis.
    pub weyl_self_dual_eigenvalues: [Complex64; 3],
}

fn sort_roots(roots: &mut [Complex64; 3]) {
    roots.sort_by(|lhs, rhs| {
        lhs.re
            .partial_cmp(&rhs.re)
            .unwrap_or(Ordering::Equal)
            .then_with(|| lhs.im.partial_cmp(&rhs.im).unwrap_or(Ordering::Equal))
    });
}

impl CurvatureDiagnostics {
    fn without_weyl(scalar_curvature: f64, ricci_square: f64, kretschmann: f64) -> Self {
        let invalid = Complex64::new(f64::NAN, f64::NAN);
        Self {
            scalar_curvature,
            ricci_square,
            kretschmann,
            weyl_square: f64::NAN,
            weyl_dual_contraction: f64::NAN,
            weyl_self_dual_squared: f64::NAN,
            weyl_anti_self_dual_squared: f64::NAN,
            weyl_self_dual_matrix: [[invalid; 3]; 3],
            weyl_anti_self_dual_matrix: [[invalid; 3]; 3],
            weyl_self_dual_invariant_i: invalid,
            weyl_self_dual_invariant_j: invalid,
            weyl_self_dual_discriminant: invalid,
            weyl_self_dual_eigenvalues: [invalid; 3],
        }
    }

    /// Computes invariants from the supplied curvature tensors.
    /// K uses all slots of the supplied tensor irrespective of symmetry.
    /// Weyl channels and their eigenvalues are NaN if Ricci, its
    /// contracted square or the scalar disagrees with the contracted tensor,
    /// or if the Riemann
    /// symmetries fail. Inconsistent metric derivatives cannot be
    /// certified by later rounding. For independently rounded tensors
    /// only sums of products allow mixed-chart roundoff.
    pub fn from_fields(
        riemann: &RiemannTensor,
        metric: &LorentzianMetric,
        ricci: &RicciTensor,
        scalar_curvature: f64,
    ) -> Self {
        // A defect may disappear in the antisymmetric difference or
        // in a rounded trace. Neither field may vouch for the other.
        if riemann.invalid_jet || ricci.invalid_jet {
            return Self::without_weyl(
                scalar_curvature,
                ricci.contracted_square(metric),
                curvature_exact::riemann_square(riemann, metric).0,
            );
        }
        // Two jets can have equal exact Ricci entries but start on
        // different sides of a metric rounding. Only the original pair
        // shares its contraction grid by construction.
        if let Some(a) = riemann.precision.as_ref().and_then(|p| p.at(metric)) {
            let shared = riemann
                .precision
                .as_ref()
                .zip(ricci.precision.as_ref())
                .is_some_and(|(r, b)| std::sync::Arc::ptr_eq(r, b));
            let compatible = || {
                let same_tensor = ricci.precision.as_ref().map_or_else(
                    || a.matches_components(&ricci.components),
                    |b| a.same_ricci(b),
                );
                same_tensor
                    && a.scalar_curvature == ricci.scalar_curvature(metric)
                    && a.ricci_square == ricci.contracted_square(metric)
            };
            if a.scalar_curvature == scalar_curvature && (shared || compatible()) {
                return a.diagnostics().clone();
            }
            return Self::without_weyl(
                scalar_curvature,
                ricci.contracted_square(metric),
                a.kretschmann(),
            );
        }
        let expected = RicciTensor::from_riemann(riemann);
        let matches = ricci.precision.as_ref().map_or_else(
            || &expected == ricci,
            |actual| actual.matches_components(&expected.components),
        );
        // A fixed component cutoff is not invariant under changes of units.
        if matches
            && riemann.is_near_zero(0.0)
            && ricci.is_near_zero(0.0)
            && scalar_curvature == 0.0
        {
            return Self {
                scalar_curvature,
                ricci_square: 0.0,
                kretschmann: 0.0,
                weyl_square: 0.0,
                weyl_dual_contraction: 0.0,
                weyl_self_dual_squared: 0.0,
                weyl_anti_self_dual_squared: 0.0,
                weyl_self_dual_matrix: [[Complex64::new(0.0, 0.0); 3]; 3],
                weyl_anti_self_dual_matrix: [[Complex64::new(0.0, 0.0); 3]; 3],
                weyl_self_dual_invariant_i: Complex64::new(0.0, 0.0),
                weyl_self_dual_invariant_j: Complex64::new(0.0, 0.0),
                weyl_self_dual_discriminant: Complex64::new(0.0, 0.0),
                weyl_self_dual_eigenvalues: [Complex64::new(0.0, 0.0); 3],
            };
        }

        let (kretschmann, symmetric) = curvature_exact::riemann_square(riemann, metric);
        // A traceless cubic cannot describe a projection made from
        // unrelated fields, even if the two Ricci traces happen to agree.
        if !symmetric
            || !matches
            || scalar_curvature != expected.scalar_curvature(metric)
            || (ricci.precision.is_some()
                && (scalar_curvature != ricci.scalar_curvature(metric)
                    || expected.contracted_square(metric) != ricci.contracted_square(metric)))
        {
            return Self::without_weyl(
                scalar_curvature,
                ricci.contracted_square(metric),
                kretschmann,
            );
        }

        let projected = weyl_frame::project(riemann, metric, ricci, scalar_curvature);
        let weyl_squared = projected.square;
        let dual_contract = projected.dual_contract;

        let weyl_self_dual_squared = 0.5 * (weyl_squared + dual_contract);
        let weyl_anti_self_dual_squared = 0.5 * (weyl_squared - dual_contract);

        let weyl_self_dual_matrix = projected.matrix;
        let weyl_anti_self_dual_matrix = weyl_self_dual_matrix.map(|row| row.map(|v| v.conj()));
        let (
            weyl_self_dual_invariant_i,
            weyl_self_dual_invariant_j,
            weyl_self_dual_discriminant,
            mut weyl_self_dual_eigenvalues,
        ) = weyl_frame::spectrum_with_residual(weyl_self_dual_matrix, projected.residual);
        sort_roots(&mut weyl_self_dual_eigenvalues);

        let ricci_square = projected.ricci_square;

        Self {
            scalar_curvature,
            ricci_square,
            kretschmann,
            weyl_square: weyl_squared,
            weyl_dual_contraction: dual_contract,
            weyl_self_dual_squared,
            weyl_anti_self_dual_squared,
            weyl_self_dual_matrix,
            weyl_anti_self_dual_matrix,
            weyl_self_dual_invariant_i,
            weyl_self_dual_invariant_j,
            weyl_self_dual_discriminant,
            weyl_self_dual_eigenvalues,
        }
    }
}

/// Bundle describing the GR configuration on Z-space.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralRelativityModel {
    /// Underlying manifold description.
    pub manifold: ZManifold,
    /// Metric tensor.
    pub metric: LorentzianMetric,
    /// Levi-Civita connection.
    pub connection: LeviCivitaConnection,
    /// Riemann curvature.
    pub riemann: RiemannTensor,
    /// Ricci tensor.
    pub ricci: RicciTensor,
    /// Einstein tensor.
    pub einstein: EinsteinTensor,
    /// Curvature diagnostics.
    pub diagnostics: CurvatureDiagnostics,
    /// Coordinate ansatz employed.
    pub symmetry: SymmetryAnsatz,
    /// Topology of the manifold.
    pub topology: Topology,
    /// Boundary conditions enforced when solving the field equations.
    pub boundary_conditions: Vec<BoundaryCondition>,
}

impl GeneralRelativityModel {
    /// Creates a new model from metric derivatives and matter-independent data.
    ///
    /// Weyl diagnostics require finite, exactly symmetric metric
    /// derivatives as described by [`MetricDerivatives::from_fn`] and
    /// [`MetricSecondDerivatives::from_fn`]. A mismatch of even one
    /// representable step makes those diagnostics NaN, not a sign of
    /// zero curvature. Other contractions can still be finite.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        manifold: ZManifold,
        metric: LorentzianMetric,
        first: MetricDerivatives,
        second: MetricSecondDerivatives,
        symmetry: SymmetryAnsatz,
        topology: Topology,
        boundary_conditions: Vec<BoundaryCondition>,
    ) -> Self {
        let connection = LeviCivitaConnection::from_metric(&metric, &first);
        let connection_derivatives = ConnectionDerivatives::from_metric(&metric, &first, &second);
        let riemann = RiemannTensor::from_connection(&connection, &connection_derivatives);
        let ricci = RicciTensor::from_riemann(&riemann);
        let scalar = ricci.scalar_curvature(&metric);
        let einstein = EinsteinTensor::from_ricci(&ricci, scalar, &metric);
        let diagnostics = CurvatureDiagnostics::from_fields(&riemann, &metric, &ricci, scalar);

        Self {
            manifold,
            metric,
            connection,
            riemann,
            ricci,
            einstein,
            diagnostics,
            symmetry,
            topology,
            boundary_conditions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::{DMatrix, DVector, Matrix4, Vector4};
    use num_complex::Complex64;
    use std::sync::{Arc, Mutex};

    fn assign_riemann_component(
        tensor: &mut [[[[f64; DIM]; DIM]; DIM]; DIM],
        mu: usize,
        nu: usize,
        rho: usize,
        sigma: usize,
        value: f64,
    ) {
        tensor[mu][nu][rho][sigma] = value;
        tensor[nu][mu][rho][sigma] = -value;
        tensor[mu][nu][sigma][rho] = -value;
        tensor[nu][mu][sigma][rho] = value;
        tensor[rho][sigma][mu][nu] = value;
        tensor[sigma][rho][mu][nu] = -value;
        tensor[rho][sigma][nu][mu] = -value;
        tensor[sigma][rho][nu][mu] = value;
    }

    fn equivalent_mixed_connections(
        g: &LorentzianMetric,
        diagonal: [f64; 3],
    ) -> [RiemannTensor; 2] {
        let first = MetricDerivatives::zero();
        let other =
            MetricDerivatives::from_fn(|i, j, k| if (i, j, k) == (3, 3, 3) { 2. } else { 0. });
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            if i == j && i != 0 && x == 0 && y == 0 {
                diagonal[i - 1]
            } else {
                0.
            }
        });
        let d = ConnectionDerivatives::from_metric(g, &first, &h);
        // Only Gamma^3_33 differs, so its two quadratic terms cancel.
        let pair = [first, other].map(|dg| {
            RiemannTensor::from_connection(&LeviCivitaConnection::from_metric(g, &dg), &d)
        });
        assert_eq!(pair[0].components(), pair[1].components());
        pair
    }

    #[test]
    fn replay_inconsistent_scaling_cannot_restore_an_unverified_pair() {
        let mut raw = Matrix4::from_diagonal(&Vector4::new(-4., 4., 4., 4.));
        raw[(0, 1)] = 3.;
        raw[(1, 0)] = 3.;
        let g = LorentzianMetric::try_new(raw).unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if (i, j, k, l) == (1, 1, 0, 0) {
                -2.
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&g, &dg),
            &ConnectionDerivatives::from_metric(&g, &dg, &h),
        );
        let ric = RicciTensor::from_riemann(&r);
        let measure = |m: &LorentzianMetric| {
            CurvatureDiagnostics::from_fields(&r, m, &ric, ric.scalar_curvature(m))
        };
        let scale = 0.1;
        let reference = g.scaled(scale).unwrap();
        let same = LorentzianMetric::try_scaled(raw, scale).unwrap();
        assert!(measure(&reference).weyl_square.is_finite());
        assert_eq!(measure(&reference).weyl_square, measure(&same).weyl_square);
        // Only the scaled pair meets the symmetry tolerance. Its
        // displayed mean cannot restore an exact product for this plane.
        raw[(0, 1)] += 2_f64.powi(-40);
        raw[(1, 0)] -= 2_f64.powi(-40);
        assert!(LorentzianMetric::try_new(raw).is_err());
        let rescaled = LorentzianMetric::try_scaled(raw, scale).unwrap();
        assert_eq!(rescaled.components(), reference.components());
        assert!(measure(&rescaled).weyl_square.is_nan());
    }

    #[test]
    fn replay_inconsistent_flat_block_tolerance_is_pair_local() {
        let mut raw = Matrix4::from_diagonal(&Vector4::new(-4., 4., 4., 4.));
        raw[(0, 1)] = 1.;
        raw[(1, 0)] = 1. + 2. * f64::EPSILON;
        let g = LorentzianMetric::try_new(raw).unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if (i, j, k, l) == (1, 1, 0, 0) {
                -2.
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&g, &dg),
            &ConnectionDerivatives::from_metric(&g, &dg, &h),
        );
        let ric = RicciTensor::from_riemann(&r);
        let measure = |m: &LorentzianMetric| {
            CurvatureDiagnostics::from_fields(&r, m, &ric, ric.scalar_curvature(m))
        };
        let scale = 3. / 8.;
        let expected = LorentzianMetric::try_scaled(raw, scale).unwrap();
        let reference = measure(&expected);
        assert!(reference.weyl_square.is_finite());
        raw[(2, 3)] = 2_f64.powi(-40);
        raw[(3, 2)] = -raw[(2, 3)];
        assert!(LorentzianMetric::try_new(raw).is_err());
        let actual = LorentzianMetric::try_scaled(raw, scale).unwrap();
        assert_eq!(actual.components(), expected.components());
        assert_eq!(measure(&actual).weyl_square, reference.weyl_square);
        assert_eq!(
            measure(&actual.scaled(0.1).unwrap()).weyl_square,
            measure(&expected.scaled(0.1).unwrap()).weyl_square
        );
    }

    #[test]
    fn replay_inconsistent_flat_block_does_not_drop_the_curved_planes_scale() {
        let u = f64::EPSILON;
        let mut raw = Matrix4::from_diagonal(&Vector4::new(-1., 1. + u, 1., 1.));
        raw[(2, 3)] = 0.5;
        raw[(3, 2)] = 0.5 + u / 2.;
        let g = LorentzianMetric::try_new(raw).unwrap();
        let dg = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if (i, j, k, l) == (1, 1, 0, 0) {
                -2. * (1. + u)
            } else {
                0.
            }
        });
        let r = RiemannTensor::from_connection(
            &LeviCivitaConnection::from_metric(&g, &dg),
            &ConnectionDerivatives::from_metric(&g, &dg, &h),
        );
        let ric = RicciTensor::from_riemann(&r);
        let measure = |m: &LorentzianMetric| {
            CurvatureDiagnostics::from_fields(&r, m, &ric, ric.scalar_curvature(m))
        };
        let scaled = g.scaled(3.).unwrap();
        let normalized = LorentzianMetric::try_scaled(raw, 3.).unwrap();
        // Keep the scaled-first validation contract, including the
        // actual normalized flat block. It is not a uniform substitute.
        assert_eq!(scaled.components()[(2, 3)], 1.5);
        assert_eq!(normalized.components()[(2, 3)], 1.5 + u);
        assert_eq!(
            normalized.components(),
            LorentzianMetric::try_new(raw * 3.).unwrap().components()
        );
        let reference = measure(&scaled);
        assert_relative_eq!(reference.weyl_square, 4. / 27., max_relative = 1e-14);
        let observed = measure(&normalized);
        assert_eq!(observed.weyl_square, reference.weyl_square);
        assert_eq!(observed.kretschmann, reference.kretschmann);
        let next = measure(&normalized.scaled(0.1).unwrap());
        assert_relative_eq!(next.weyl_square, 400. / 27., max_relative = 1e-14);

        // A genuine mismatch in the 01 block is not a scaling.
        raw[(1, 1)] = 1. + 2. * u;
        let other = LorentzianMetric::try_scaled(raw, 3.).unwrap();
        assert!(measure(&other).weyl_square.is_nan());
    }

    #[test]
    fn replay_inconsistent_equivalent_products_in_an_oblique_chart() {
        let g = LorentzianMetric::try_new(Matrix4::new(
            -1., 0., 0., 0., 0., 2., 3., 0., 0., 3., 9., 0., 0., 0., 0., 1.,
        ))
        .unwrap();
        let [a, b] = equivalent_mixed_connections(&g, [-2., 0., 0.]);
        // Lowering the displayed components alone would form
        // 2 - 3*round(1/3) instead of the exact 1.
        for r in [&a, &b] {
            for source in [&a, &b] {
                let ric = RicciTensor::from_riemann(source);
                let d = CurvatureDiagnostics::from_fields(r, &g, &ric, ric.scalar_curvature(&g));
                assert_relative_eq!(d.weyl_square, 4. / 3., max_relative = 1e-14);
                assert_eq!(d.kretschmann, 4.);
            }
        }
    }

    #[test]
    fn replay_inconsistent_literal_preserves_uniform_units() {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
            .unwrap();
        let m = g.scaled(0.1).unwrap();
        let [a, b] = equivalent_mixed_connections(&g, [-6., 0., 0.]);
        let compute = |r: &RiemannTensor| {
            let ric = RicciTensor::from_riemann(r);
            CurvatureDiagnostics::from_fields(r, &m, &ric, ric.scalar_curvature(&m))
        };
        let expected = compute(&a);
        assert_relative_eq!(expected.weyl_square, 400. / 3., max_relative = 1e-14);
        let actual = compute(&b);
        assert_eq!(actual.weyl_square, expected.weyl_square);
        assert_eq!(actual.kretschmann, expected.kretschmann);
        assert_eq!(actual.ricci_square, expected.ricci_square);
        assert_eq!(actual.scalar_curvature, expected.scalar_curvature);
    }

    #[test]
    fn replay_inconsistent_literal_trace_survives_cancellation() {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
            .unwrap();
        let m = 2f64.powi(53);
        let [a, b] = equivalent_mixed_connections(&g, [-2. * m, -2., 2. * m]);
        let derived = RicciTensor::from_riemann(&a);
        assert_eq!(derived.component(0, 0), 1.);
        assert_eq!(derived.scalar_curvature(&g), -2.);
        let literal = RicciTensor::from_riemann(&b);
        assert_eq!(literal.component(0, 0), 1.);
        assert_eq!(literal.scalar_curvature(&g), -2.);
        let expected = CurvatureDiagnostics::from_fields(&a, &g, &derived, -2.);
        for r in [&a, &b] {
            for ric in [&literal, &derived] {
                let actual = CurvatureDiagnostics::from_fields(r, &g, ric, -2.);
                assert_eq!(actual.weyl_square, expected.weyl_square);
                assert!(actual.weyl_square.is_finite());
            }
        }
    }

    #[test]
    fn replay_inconsistent_recertifies_the_tensor_on_the_diagnostic_chart() {
        let metric = |y| {
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., y, 1.)))
                .unwrap()
        };
        let g = metric(1.);
        let other = metric(2.);
        let dg = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (1, 1, 2) | (1, 2, 1) | (2, 1, 1) => 2.,
            _ => 0.,
        });
        let h = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if (i, j, k, l) == (1, 1, 0, 0) {
                -0.2
            } else {
                0.
            }
        });
        let c = LeviCivitaConnection::from_metric(&g, &dg);
        let [d, e] = [&g, &other]
            .map(|m| ConnectionDerivatives::from_metric(m, &MetricDerivatives::zero(), &h));
        assert_eq!(d, e);
        let [a, b] = [&d, &e].map(|p| RiemannTensor::from_connection(&c, p));
        assert_eq!(a, b);
        let [x, y] = [&a, &b].map(RicciTensor::from_riemann);
        assert_eq!(x, y);
        // -(1 + binary64(0.1)) is not exactly the stored binary64(-1.1).
        assert_eq!(x.component(1, 1), -1.1);
        let s = x.scalar_curvature(&g);
        let expected = CurvatureDiagnostics::from_fields(&a, &g, &x, s);
        assert!(expected.weyl_square.is_finite());
        for r in [&a, &b] {
            for ric in [&x, &y] {
                let diagnostics = CurvatureDiagnostics::from_fields(r, &g, ric, s);
                assert_eq!(diagnostics.weyl_square, expected.weyl_square);
                assert_eq!(diagnostics.ricci_square, expected.ricci_square);
                assert_eq!(diagnostics.kretschmann, expected.kretschmann);
                let bad =
                    CurvatureDiagnostics::from_fields(r, &other, ric, ric.scalar_curvature(&other));
                assert!(bad.kretschmann.is_finite());
                assert!(bad.weyl_square.is_nan());
            }
        }
    }

    #[test]
    fn replay_inconsistent_partials_ratio() {
        check_mixed_planes(3., 0., -8. / 3., 64. / 27.);
    }

    #[test]
    fn replay_inconsistent_partials_integer() {
        check_mixed_planes(1., 2f64.powi(28), -4., 16. / 3.);
    }

    fn check_mixed_planes(axis: f64, m: f64, scalar: f64, weyl: f64) {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., axis, 1., 1.)))
            .unwrap();
        let first = MetricDerivatives::from_fn(|i, j, k| {
            let mut ids = [i, j, k];
            ids.sort_unstable();
            match ids {
                [2, 2, 3] => 2.,
                [0, 0, 1] | [0, 1, 1] => 2. * m,
                _ => 0.,
            }
        });
        let conn = LeviCivitaConnection::from_metric(&g, &first);
        let h = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            if [i, j, k, l] == [1, 1, 0, 0] {
                -2.
            } else {
                0.
            }
        });
        // Add A_j^t D_i + D_i A_j so dGamma stays the same when
        // the first derivatives are restored. The supplied symbols
        // contribute a second plane in both constructions.
        let combined = MetricSecondDerivatives::from_fn(|i, j, k, l| {
            let extra: f64 = (0..DIM)
                .map(|p| {
                    conn.coefficient(p, j, k) * first.partial(i, p, l)
                        + first.partial(i, k, p) * conn.coefficient(p, j, l)
                })
                .sum();
            h.partial(i, j, k, l) + extra
        });
        let mixed = ConnectionDerivatives::from_metric(&g, &MetricDerivatives::zero(), &h);
        let same = ConnectionDerivatives::from_metric(&g, &first, &combined);
        assert_eq!(mixed, same);
        for partials in [same, mixed] {
            let r = RiemannTensor::from_connection(&conn, &partials);
            let rc = RicciTensor::from_riemann(&r);
            let trace = rc.scalar_curvature(&g);
            let d = CurvatureDiagnostics::from_fields(&r, &g, &rc, trace);
            assert_eq!(trace, scalar);
            assert_eq!(d.weyl_square, weyl);
        }
    }

    #[test]
    fn replay_inconsistent_constant_partials_keep_noncommuting_products() {
        // On the spatial plane A1=[0,1/5;1,0], A2=[1/5,0;0,0].
        // Lowering their commutator gives an exact antisymmetric pair.
        // 5 * fl(fl(1/5)^2) does not equal fl(1/5).
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 5., 1., 1.)))
                .unwrap();
        let dg = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (1, 1, 2) | (1, 2, 1) | (2, 1, 1) => 2.,
            _ => 0.,
        });
        let conn = LeviCivitaConnection::from_metric(&metric, &dg);
        let zero = ConnectionDerivatives::from_metric(
            &metric,
            &MetricDerivatives::zero(),
            &MetricSecondDerivatives::zero(),
        );
        // An unrelated nonzero one-dimensional metric jet whose
        // connection partials also vanish exactly.
        let other = ConnectionDerivatives::from_metric(
            &metric,
            &MetricDerivatives::from_fn(|i, j, k| if [i, j, k] == [3; 3] { 2. } else { 0. }),
            &MetricSecondDerivatives::from_fn(
                |i, j, k, l| if [i, j, k, l] == [3; 4] { 4. } else { 0. },
            ),
        );
        assert_eq!(zero, other);
        for partials in [zero, other] {
            let r = RiemannTensor::from_connection(&conn, &partials);
            let ricci = RicciTensor::from_riemann(&r);
            let scalar = ricci.scalar_curvature(&metric);
            let diag = CurvatureDiagnostics::from_fields(&r, &metric, &ricci, scalar);
            assert_eq!(diag.weyl_square, 4. / 1875.);
            assert_eq!(diag.kretschmann, 4. / 625.);
            assert_eq!(scalar, -2. / 25.);
            assert_eq!(r.component(1, 2, 1, 2), -1. / 25.);
            assert_eq!(r.component(2, 1, 1, 2), 1. / 5.);
        }
    }

    #[test]
    fn replay_inconsistent_literal_zero_curl_keeps_trace_but_not_a_certificate() {
        let g = LorentzianMetric::try_scaled(
            Matrix4::from_diagonal(&Vector4::new(-1., 1. / 3., 1., 1.)),
            3.,
        )
        .unwrap();
        let k = 2f64.powi(27);
        let dg = MetricDerivatives::from_fn(|a, b, c| match (a, b, c) {
            (1, 3, 3) | (3, 1, 3) | (3, 3, 1) => 6. * k,
            (0, 0, 2) | (0, 2, 0) | (2, 0, 0) => -6. * k,
            (2, 2, 2) => 24. * k,
            _ => 0.,
        });
        let conn = LeviCivitaConnection::from_metric(&g, &dg);
        let flat =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        // An asymmetric Hessian is not a valid metric jet, but here
        // both literal partial tensors have exactly the same zero curl.
        for (m, entry) in [(&g, 6.), (&flat, 2.)] {
            let partials = ConnectionDerivatives::from_metric(
                m,
                &MetricDerivatives::zero(),
                &MetricSecondDerivatives::from_fn(|a, b, c, d| {
                    if [a, b, c, d] == [1, 2, 1, 2] {
                        entry
                    } else {
                        0.
                    }
                }),
            );
            assert_eq!(partials.partial(1, 2, 2, 1), 1.);
            let r = RiemannTensor::from_connection(&conn, &partials);
            let ric = RicciTensor::from_riemann(&r);
            for (i, q) in [-3., -1., 3., -3.].into_iter().enumerate() {
                assert_eq!(ric.component(i, i), k * k * q);
            }
            for metric in [&g, &g.scaled(0.125).unwrap()] {
                let s = ric.scalar_curvature(metric);
                assert!(CurvatureDiagnostics::from_fields(&r, metric, &ric, s)
                    .weyl_square
                    .is_nan());
                assert_eq!(s, 0.);
            }
        }
    }

    #[test]
    fn replay_inconsistent_borrowed_plane_cannot_rebase_the_other_plane() {
        let x =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1. / 3., 1., 1.)))
                .unwrap();
        let g = x.scaled(3.).unwrap();
        let dg = MetricDerivatives::from_fn(|a, b, c| match (a, b, c) {
            (1, 1, 2) | (1, 2, 1) | (2, 1, 1) => 6.,
            _ => 0.,
        });
        let conn = LeviCivitaConnection::from_metric(&g, &dg);
        let partials = [(&g, 54.), (&x, 18.)].map(|(metric, h)| {
            ConnectionDerivatives::from_metric(
                metric,
                &MetricDerivatives::zero(),
                &MetricSecondDerivatives::from_fn(|a, b, c, d| {
                    if [a, b, c, d] == [3, 3, 0, 0] {
                        h
                    } else {
                        0.
                    }
                }),
            )
        });
        assert_eq!(partials[0], partials[1]);
        // The commutator and the borrowed curl occupy disjoint planes
        // with opposite curvature. Both traces refer to the displayed g.
        for p in &partials {
            let r = RiemannTensor::from_connection(&conn, p);
            let ric = RicciTensor::from_riemann(&r);
            for (scale, metric) in [(1., g.clone()), (2., g.scaled(2.).unwrap())] {
                let s = ric.scalar_curvature(&metric);
                let d = CurvatureDiagnostics::from_fields(&r, &metric, &ric, s);
                assert_eq!(d.weyl_square, 0.);
                assert_eq!(s, 0.);
                assert_eq!(d.kretschmann, 72. / (scale * scale));
            }
        }
    }

    #[test]
    fn replay_inconsistent_foreign_zero_curl_keeps_the_connection_chart() {
        let g = LorentzianMetric::try_scaled(
            Matrix4::from_diagonal(&Vector4::new(-1., 1. / 3., 1., 1.)),
            3.,
        )
        .unwrap();
        assert_eq!(g.components()[(1, 1)], 1.);
        let first = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (1, 1, 2) | (1, 2, 1) | (2, 1, 1) => 6.,
            _ => 0.,
        });
        let connection = LeviCivitaConnection::from_metric(&g, &first);
        let flat =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
                .unwrap();
        // Both literal zero partials and a nonzero, curl-free derivative
        // contribute nothing to R. Neither may rebase the commutator.
        for dd in [0., 2.] {
            let partials = ConnectionDerivatives::from_metric(
                &flat,
                &MetricDerivatives::zero(),
                &MetricSecondDerivatives::from_fn(
                    |i, j, k, l| if [i, j, k, l] == [3; 4] { dd } else { 0. },
                ),
            );
            assert_eq!(partials.partial(3, 3, 3, 3), dd / 2.);
            let r = RiemannTensor::from_connection(&connection, &partials);
            assert_eq!(r.component(1, 2, 1, 2), -9.);
            assert_eq!(r.component(2, 1, 1, 2), 3.);
            let ric = RicciTensor::from_riemann(&r);
            for (scale, metric) in [(1., g.clone()), (2., g.scaled(2.).unwrap())] {
                let s = ric.scalar_curvature(&metric);
                let d = CurvatureDiagnostics::from_fields(&r, &metric, &ric, s);
                assert_eq!(d.weyl_square, 12. / (scale * scale));
                assert_eq!(s, -6. / scale);
                assert_eq!(d.kretschmann, 36. / (scale * scale));
            }
        }
    }

    #[test]
    fn replay_inconsistent_constant_chart_matches_a_cancelling_jet() {
        let g = LorentzianMetric::try_scaled(
            Matrix4::from_diagonal(&Vector4::new(-1., 1. / 3., 1., 1.)),
            3.,
        )
        .unwrap();
        assert_eq!(g.components()[(1, 1)], 1.);
        let first = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (1, 1, 2) | (1, 2, 1) | (2, 1, 1) => 6.,
            _ => 0.,
        });
        let connection = LeviCivitaConnection::from_metric(&g, &first);
        let zero = ConnectionDerivatives::from_metric(
            &g,
            &MetricDerivatives::zero(),
            &MetricSecondDerivatives::zero(),
        );
        let other = ConnectionDerivatives::from_metric(
            &g,
            &MetricDerivatives::from_fn(|i, j, k| if [i, j, k] == [3; 3] { 6. } else { 0. }),
            &MetricSecondDerivatives::from_fn(
                |i, j, k, l| if [i, j, k, l] == [3; 4] { 12. } else { 0. },
            ),
        );
        assert_eq!(zero, other);
        for d in [&other, &zero] {
            let r = RiemannTensor::from_connection(&connection, d);
            assert_eq!(r.component(1, 2, 1, 2), -9.);
            assert_eq!(r.component(2, 1, 1, 2), 3.);
            let ric = RicciTensor::from_riemann(&r);
            for (scale, metric) in [(1., g.clone()), (2., g.scaled(2.).unwrap())] {
                let s = ric.scalar_curvature(&metric);
                let diag = CurvatureDiagnostics::from_fields(&r, &metric, &ric, s);
                assert_eq!(s, -6. / scale);
                assert_eq!(diag.kretschmann, 36. / (scale * scale));
                assert_eq!(diag.weyl_square, 12. / (scale * scale));
            }
        }
    }

    #[test]
    fn replay_inconsistent_literal_uses_the_supplied_connection() {
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 3., 1., 1.)))
            .unwrap();
        let zero = MetricDerivatives::zero();
        let h = MetricSecondDerivatives::from_fn(|i, j, x, y| {
            if (i, j, x, y) == (1, 1, 0, 0) {
                -6.
            } else {
                0.
            }
        });
        let d = ConnectionDerivatives::from_metric(&g, &zero, &h);
        let dg = MetricDerivatives::from_fn(|i, j, k| match (i, j, k) {
            (2, 2, 3) | (2, 3, 2) | (3, 2, 2) => 2.,
            _ => 0.,
        });
        // The extra connection commutator adds a second curved plane.
        let tensor =
            |f| RiemannTensor::from_connection(&LeviCivitaConnection::from_metric(&g, f), &d);
        let original = tensor(&zero);
        let changed = tensor(&dg);
        assert_eq!(original.component(2, 3, 2, 3), 0.);
        assert_eq!(changed.component(2, 3, 2, 3), -1.);
        let ric = RicciTensor::from_riemann(&changed);
        let other = RicciTensor::from_riemann(&original);
        assert_eq!(ric.scalar_curvature(&g), -4.);
        assert_eq!(other.scalar_curvature(&g), -2.);
        let scaled = g.scaled(0.1).unwrap();
        let r = ric.scalar_curvature(&scaled);
        let exact = CurvatureDiagnostics::from_fields(&changed, &scaled, &ric, r);
        assert_relative_eq!(exact.kretschmann, 800., max_relative = 1e-14);
        assert!(exact.weyl_square.is_finite());
        assert!(
            CurvatureDiagnostics::from_fields(&changed, &scaled, &other, r)
                .weyl_square
                .is_nan()
        );
    }

    #[test]
    fn replay_inconsistent_literal_sum_does_not_overflow_before_cancellation() {
        let mut raw = [[[[0.; DIM]; DIM]; DIM]; DIM];
        raw[1][0][1][0] = f64::MAX;
        raw[2][0][2][0] = f64::MAX;
        raw[3][0][3][0] = -f64::MAX;
        let r = RiemannTensor::from_components(raw);
        let ric = RicciTensor::from_riemann(&r);
        assert_eq!(ric.component(0, 0), f64::MAX);
        // An accurate trace never certifies a tensor missing its partners.
        let g = LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.)))
            .unwrap();
        assert!(CurvatureDiagnostics::from_fields(&r, &g, &ric, -f64::MAX)
            .weyl_square
            .is_nan());
    }

    #[test]
    fn replay_inconsistent_volume_outlives_the_determinant() {
        for power in [0, 255, 256, 300, 511, 512] {
            let s = 2f64.powi(power);
            let d = Matrix4::from_diagonal(&Vector4::new(-s, s, s, s));
            let mut light = d;
            light[(0, 0)] = 0.;
            light[(1, 1)] = 0.;
            light[(0, 1)] = -s;
            light[(1, 0)] = -s;
            for g in [d, light] {
                let metric = LorentzianMetric::try_new(g).unwrap();
                assert_eq!(metric.volume_element(), Some(s * s));
                assert_eq!(metric.determinant(), -(s * s) * (s * s));
            }
        }
    }

    #[test]
    fn replay_inconsistent_inverse_survives_overflowing_cofactors() {
        // The inverse exists even when its cofactors, or the determinant
        // itself, are not representable in the units of the displayed grid.
        for power in [0, 342, 510, 1000] {
            let s = 2f64.powi(power);
            let mut g = Matrix4::zeros();
            g[(0, 1)] = -s;
            g[(1, 0)] = -s;
            g[(2, 2)] = s;
            g[(3, 3)] = 1. / 16.;
            let metric = LorentzianMetric::try_new(g).unwrap();
            assert_eq!(metric.inverse() * g, Matrix4::identity());
            assert_eq!(metric.inverse()[(3, 3)], 16.);
            let mut singular = g;
            singular[(3, 3)] = 0.;
            assert!(matches!(
                LorentzianMetric::try_new(singular),
                Err(MetricError::Degenerate)
            ));
        }
    }

    #[test]
    fn replay_inconsistent_frame_does_not_use_a_row_bound_as_an_eigenvalue() {
        // The inverse of the small block has a row sum above 1e12.
        // Its eigenvalues nevertheless have magnitude sqrt(125)*2^-43,
        // above the floor. The last coordinate only changes units.
        for units in [1., 2f64.powi(60), 2f64.powi(510)] {
            for power in [43, 44] {
                let v = 5. * 2f64.powi(-power);
                let mut g = Matrix4::zeros();
                g[(0, 0)] = -2. * v;
                g[(0, 1)] = v;
                g[(1, 0)] = v;
                g[(1, 1)] = 2. * v;
                g[(2, 2)] = 1.;
                g[(2, 3)] = 0.5 * units;
                g[(3, 2)] = 0.5 * units;
                g[(3, 3)] = units * units;
                if power == 44 {
                    assert!(LorentzianMetric::try_new(g).is_err());
                    continue;
                }
                let metric = LorentzianMetric::try_new(g).unwrap();
                let f = metric.orthonormal_frame();
                let eta = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
                assert!((f.transpose() * g * f - eta).norm() < 1e-11);
            }
        }
    }

    #[test]
    fn replay_inconsistent_frame_does_not_confuse_verification_with_signature() {
        for k in [16, 20, 24, 26, 28, 30, 34, 36, 38, 39, 40, 41] {
            for sign in [-1., 1.] {
                let d = 2f64.powi(-k) * sign;
                let mut g = Matrix4::identity();
                g[(0, 0)] = -1.;
                g[(2, 2)] = (1. + d) / 2.;
                g[(3, 3)] = (1. + d) / 2.;
                g[(2, 3)] = (1. - d) / 2.;
                g[(3, 2)] = (1. - d) / 2.;
                if d <= 1e-12 {
                    assert!(LorentzianMetric::try_new(g).is_err());
                    continue;
                }
                let metric = LorentzianMetric::try_new(g).unwrap();
                let f = metric.orthonormal_frame();
                // Verify in the known eigenbasis, without subtracting
                // two quantities of order 1/d to recover a unit length.
                let axes = Matrix4::from_fn(|i, j| match i {
                    2 => (f[(2, j)] + f[(3, j)]) * std::f64::consts::FRAC_1_SQRT_2,
                    3 => (f[(2, j)] - f[(3, j)]) * (d / 2.).sqrt(),
                    _ => f[(i, j)],
                });
                let eta = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
                let gram = axes.transpose() * eta * axes;
                assert!((gram - eta).norm() < 1e-11, "k={k}, gram={gram}");
                assert!(f.determinant() > 0.);
            }
        }
    }

    #[test]
    fn replay_inconsistent_frame_after_rescaling_an_oblique_axis() {
        let eta = Matrix4::from_diagonal(&Vector4::new(-1., 1., 1., 1.));
        for power in [60, 40, 24] {
            let mut j = Matrix4::<f64>::identity();
            j[(0, 0)] = 2.;
            j[(1, 0)] = 1.;
            j[(1, 1)] = 2.0_f64.powi(power);
            let g = j.transpose() * eta * j;
            let metric = LorentzianMetric::try_new(g).unwrap();
            let f = metric.orthonormal_frame();
            let gram = f.transpose() * g * f;
            assert!((gram - eta).norm() < 1e-11, "power={power}, gram={gram}");
            assert!(f.determinant() > 0.0);
        }
    }

    #[test]
    fn lorentzian_metric_supports_scaling() {
        let base = Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0));
        let scaled = LorentzianMetric::try_scaled(base, 3.0).unwrap();
        assert_relative_eq!(scaled.components()[(0, 0)], -3.0, epsilon = 1e-12);
        assert_relative_eq!(scaled.components()[(2, 2)], 3.0, epsilon = 1e-12);

        let metric = LorentzianMetric::try_new(base).unwrap();
        let doubled = metric.scaled(2.0).unwrap();
        assert_relative_eq!(doubled.components()[(1, 1)], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn internal_metric_volume_density_matches_determinant() {
        let diag = DVector::from_vec(vec![1.0, 4.0, 9.0]);
        let matrix = DMatrix::from_diagonal(&diag);
        let internal = InternalMetric::try_new(matrix).unwrap();
        let expected = (1.0_f64 * 4.0 * 9.0).sqrt();
        assert_relative_eq!(internal.volume_density(), expected, epsilon = 1e-12);
    }

    #[test]
    fn ricci_contraction_raises_both_indices_and_keeps_lorentzian_signs() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-4.0, 9.0, 1.0, 1.0)))
                .unwrap();
        let mut ricci = RicciTensor {
            precision: None,
            invalid_jet: false,
            components: [[0.0; DIM]; DIM],
        };
        ricci.components[0][0] = 4.0;
        ricci.components[1][1] = -9.0;
        assert_relative_eq!(ricci.contracted_square(&metric), 2.0, epsilon = 1e-14);
        ricci.components = [[0.0; DIM]; DIM];
        ricci.components[0][1] = 6.0;
        ricci.components[1][0] = 6.0;
        assert_relative_eq!(ricci.contracted_square(&metric), -2.0, epsilon = 1e-14);
    }

    #[test]
    fn minkowski_vacuum_is_flat() {
        let (metric, first, second) = finite_difference_metric_data(
            |_: &[f64; DIM]| Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)),
            [0.0; DIM],
            1e-3,
        )
        .unwrap();
        let connection = LeviCivitaConnection::from_metric(&metric, &first);
        for rho in 0..DIM {
            for mu in 0..DIM {
                for nu in 0..DIM {
                    assert_relative_eq!(connection.coefficient(rho, mu, nu), 0.0, epsilon = 1e-12);
                }
            }
        }

        let connection_derivatives = ConnectionDerivatives::from_metric(&metric, &first, &second);
        for lambda in 0..DIM {
            for rho in 0..DIM {
                for mu in 0..DIM {
                    for nu in 0..DIM {
                        assert_relative_eq!(
                            connection_derivatives.partial(lambda, rho, mu, nu),
                            0.0,
                            epsilon = 1e-12
                        );
                    }
                }
            }
        }

        let riemann = RiemannTensor::from_connection(&connection, &connection_derivatives);
        for sigma in 0..DIM {
            for mu in 0..DIM {
                for nu in 0..DIM {
                    for rho in 0..DIM {
                        assert_relative_eq!(
                            riemann.component(sigma, mu, nu, rho),
                            0.0,
                            epsilon = 1e-12
                        );
                    }
                }
            }
        }

        let ricci = RicciTensor::from_riemann(&riemann);
        for mu in 0..DIM {
            for nu in 0..DIM {
                assert_relative_eq!(ricci.component(mu, nu), 0.0, epsilon = 1e-12);
            }
        }

        let scalar = ricci.scalar_curvature(&metric);
        assert_relative_eq!(scalar, 0.0, epsilon = 1e-12);

        let einstein = EinsteinTensor::from_ricci(&ricci, scalar, &metric);
        for mu in 0..DIM {
            for nu in 0..DIM {
                assert_relative_eq!(einstein.component(mu, nu), 0.0, epsilon = 1e-12);
            }
        }

        let diagnostics = CurvatureDiagnostics::from_fields(&riemann, &metric, &ricci, scalar);
        assert_relative_eq!(diagnostics.kretschmann, 0.0, epsilon = 1e-12);
        assert_relative_eq!(diagnostics.ricci_square, 0.0, epsilon = 1e-12);
        assert_relative_eq!(diagnostics.scalar_curvature, 0.0, epsilon = 1e-12);
        assert_relative_eq!(diagnostics.weyl_square, 0.0, epsilon = 1e-12);
        assert_relative_eq!(diagnostics.weyl_dual_contraction, 0.0, epsilon = 1e-12);
        assert_relative_eq!(diagnostics.weyl_self_dual_squared, 0.0, epsilon = 1e-12);
        assert_relative_eq!(
            diagnostics.weyl_anti_self_dual_squared,
            0.0,
            epsilon = 1e-12
        );

        let field_equation = FieldEquation::vacuum(&einstein, 0.0, &metric);
        let constants = PhysicalConstants::new(6.67430e-11, 299_792_458.0);
        let residual = field_equation.residual(&EnergyMomentumTensor::zero(), &constants);
        for row in residual.iter() {
            for value in row.iter() {
                assert_relative_eq!(*value, 0.0, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn self_dual_decomposition_matches_electric_mode() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();

        // C_0i0i = E_i; the complementary spatial pair carries -E_i.
        let mut weyl_lower = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for (i, e) in [-1.0, 0.5, 0.5].into_iter().enumerate() {
            let (j, k) = ((i + 1) % 3 + 1, (i + 2) % 3 + 1);
            assign_riemann_component(&mut weyl_lower, 0, i + 1, 0, i + 1, e);
            assign_riemann_component(&mut weyl_lower, j, k, j, k, -e);
        }

        let inverse = metric.inverse();
        let mut components = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for sigma in 0..DIM {
            for mu in 0..DIM {
                for nu in 0..DIM {
                    for rho in 0..DIM {
                        let mut sum = 0.0;
                        for alpha in 0..DIM {
                            sum += inverse[(sigma, alpha)] * weyl_lower[alpha][mu][nu][rho];
                        }
                        components[sigma][mu][nu][rho] = sum;
                    }
                }
            }
        }

        let riemann = RiemannTensor::from_components(components);
        let ricci = RicciTensor::from_riemann(&riemann);
        assert!(ricci.is_near_zero(0.0));
        let scalar = ricci.scalar_curvature(&metric);

        let diagnostics = CurvatureDiagnostics::from_fields(&riemann, &metric, &ricci, scalar);

        for row in 0..3 {
            for col in 0..3 {
                let self_diff = diagnostics.weyl_self_dual_matrix[row][col]
                    - diagnostics.weyl_self_dual_matrix[col][row];
                assert!(self_diff.norm() <= 1e-12);
                let anti_diff = diagnostics.weyl_anti_self_dual_matrix[row][col]
                    - diagnostics.weyl_anti_self_dual_matrix[col][row];
                assert!(anti_diff.norm() <= 1e-12);
            }
        }

        let mut self_dual_norm = 0.0;
        let mut anti_self_dual_norm = 0.0;
        for row in 0..3 {
            for col in 0..3 {
                let self_entry = diagnostics.weyl_self_dual_matrix[row][col];
                let anti_entry = diagnostics.weyl_anti_self_dual_matrix[row][col];
                self_dual_norm += (self_entry.conj() * self_entry).re;
                anti_self_dual_norm += (anti_entry.conj() * anti_entry).re;
            }
        }

        assert_relative_eq!(
            diagnostics.weyl_self_dual_squared,
            4.0 * self_dual_norm,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            diagnostics.weyl_anti_self_dual_squared,
            4.0 * anti_self_dual_norm,
            epsilon = 1e-12
        );

        let expected_i = Complex64::new(0.75, 0.0);
        let expected_j = Complex64::new(0.125, 0.0);
        assert!((diagnostics.weyl_self_dual_invariant_i - expected_i).norm() <= 1e-12);
        assert!((diagnostics.weyl_self_dual_invariant_j - expected_j).norm() <= 1e-12);
        assert!(diagnostics.weyl_self_dual_discriminant.norm() <= 1e-12);

        let mut eigenvalues = diagnostics.weyl_self_dual_eigenvalues;
        eigenvalues.sort_by(|lhs, rhs| {
            lhs.re
                .partial_cmp(&rhs.re)
                .unwrap_or(Ordering::Equal)
                .then_with(|| lhs.im.partial_cmp(&rhs.im).unwrap_or(Ordering::Equal))
        });
        let expected_eigenvalues = [
            Complex64::new(-1.0, 0.0),
            Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0),
        ];
        for (value, expected) in eigenvalues.iter().zip(expected_eigenvalues.iter()) {
            assert!((*value - *expected).norm() <= 1e-12);
        }
    }

    #[test]
    fn topology_and_boundary_metadata_round_trip() {
        let mut manifold = ZManifold::canonical();
        manifold.add_patch(CoordinatePatch::new("polar cap", ["t", "r", "θ", "φ"]));

        let boundary = BoundaryCondition::new(BoundaryConditionKind::AsymptoticallyFlat)
            .with_location("r → ∞")
            .with_notes("Demand Minkowski fall-off");

        assert_eq!(manifold.dimension(), 4);
        assert_eq!(manifold.patches.len(), 2);
        assert_eq!(boundary.kind.description(), "Asymptotically flat");
        assert_eq!(boundary.location.as_deref(), Some("r → ∞"));
        assert_eq!(boundary.notes.as_deref(), Some("Demand Minkowski fall-off"));

        let symmetry = SymmetryAnsatz::StaticSpherical;
        assert_eq!(
            symmetry.description(),
            "Static, spherically symmetric metric ansatz"
        );
        let seed = symmetry.seed_metric();
        assert_relative_eq!(seed[(0, 0)], -1.0);
        assert_relative_eq!(seed[(1, 1)], 1.0);

        let topo = Topology::R3xS1;
        assert_eq!(topo.to_string(), "ℝ^3 × S^1");
    }

    #[test]
    fn weyl_self_dual_invariants_match_manual_split() {
        let metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();

        let mut riemann_lower = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        // The symmetric 6x6 pair layout has one extra degree of freedom.
        // Set R0312 = R0213 - R0123 so the first Bianchi identity holds.
        let values = [
            0.125, -0.375, 0.25, -0.5, 0.625, -0.875, 1.0, -1.125, 1.25, -1.375, 1.5, -1.625, -0.5,
            -1.875, 2.0, -2.125, 2.25, -2.375, 2.5, -2.625, 2.75,
        ];
        let mut idx = 0;
        for (i, &(mu, nu)) in pairs.iter().enumerate() {
            for &(rho, sigma) in pairs.iter().skip(i) {
                assign_riemann_component(&mut riemann_lower, mu, nu, rho, sigma, values[idx]);
                idx += 1;
            }
        }

        assert_eq!(
            riemann_lower[0][1][2][3] + riemann_lower[0][2][3][1] + riemann_lower[0][3][1][2],
            0.0
        );

        let g_inv = metric.inverse();
        let mut riemann_components = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for sigma in 0..DIM {
            for mu in 0..DIM {
                for nu in 0..DIM {
                    for rho in 0..DIM {
                        let mut sum = 0.0;
                        for alpha in 0..DIM {
                            sum += g_inv[(sigma, alpha)] * riemann_lower[alpha][mu][nu][rho];
                        }
                        riemann_components[sigma][mu][nu][rho] = sum;
                    }
                }
            }
        }

        let riemann = RiemannTensor::from_components(riemann_components);
        let ricci = RicciTensor::from_riemann(&riemann);
        let scalar = ricci.scalar_curvature(&metric);
        let diagnostics = CurvatureDiagnostics::from_fields(&riemann, &metric, &ricci, scalar);

        let g = metric.components();
        let mut riemann_lower_manual = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for (mu, mu_slice) in riemann_lower_manual.iter_mut().enumerate() {
            for (nu, nu_slice) in mu_slice.iter_mut().enumerate() {
                for (rho, rho_slice) in nu_slice.iter_mut().enumerate() {
                    for (sigma, slot) in rho_slice.iter_mut().enumerate() {
                        let mut sum = 0.0;
                        for alpha in 0..DIM {
                            sum += g[(mu, alpha)] * riemann.component(alpha, nu, rho, sigma);
                        }
                        *slot = sum;
                    }
                }
            }
        }

        let mut weyl_lower = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for mu in 0..DIM {
            for nu in 0..DIM {
                for rho in 0..DIM {
                    for sigma in 0..DIM {
                        let term = riemann_lower_manual[mu][nu][rho][sigma];
                        let trace_adjustment = 0.5
                            * (g[(mu, rho)] * ricci.component(nu, sigma)
                                - g[(mu, sigma)] * ricci.component(nu, rho)
                                - g[(nu, rho)] * ricci.component(mu, sigma)
                                + g[(nu, sigma)] * ricci.component(mu, rho));
                        let scalar_adjustment = (scalar / 6.0)
                            * (g[(mu, rho)] * g[(nu, sigma)] - g[(mu, sigma)] * g[(nu, rho)]);
                        weyl_lower[mu][nu][rho][sigma] =
                            term - trace_adjustment + scalar_adjustment;
                    }
                }
            }
        }

        let mut weyl_all_up = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for mu in 0..DIM {
            for nu in 0..DIM {
                for rho in 0..DIM {
                    for sigma in 0..DIM {
                        let mut sum = 0.0;
                        for alpha in 0..DIM {
                            for beta in 0..DIM {
                                for gamma in 0..DIM {
                                    for delta in 0..DIM {
                                        sum += g_inv[(mu, alpha)]
                                            * g_inv[(nu, beta)]
                                            * g_inv[(rho, gamma)]
                                            * g_inv[(sigma, delta)]
                                            * weyl_lower[alpha][beta][gamma][delta];
                                    }
                                }
                            }
                        }
                        weyl_all_up[mu][nu][rho][sigma] = sum;
                    }
                }
            }
        }

        let volume = metric
            .volume_element()
            .unwrap_or_else(|| metric.determinant().abs().sqrt());
        let mut epsilon_lower = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for (mu, mu_slice) in epsilon_lower.iter_mut().enumerate() {
            for (nu, nu_slice) in mu_slice.iter_mut().enumerate() {
                for (rho, rho_slice) in nu_slice.iter_mut().enumerate() {
                    for (sigma, slot) in rho_slice.iter_mut().enumerate() {
                        *slot = volume * levi_civita_symbol([mu, nu, rho, sigma]);
                    }
                }
            }
        }

        let mut epsilon_mixed = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for mu in 0..DIM {
            for nu in 0..DIM {
                for alpha in 0..DIM {
                    for beta in 0..DIM {
                        let mut sum = 0.0;
                        for rho in 0..DIM {
                            for sigma in 0..DIM {
                                sum += epsilon_lower[mu][nu][rho][sigma]
                                    * g_inv[(rho, alpha)]
                                    * g_inv[(sigma, beta)];
                            }
                        }
                        epsilon_mixed[mu][nu][alpha][beta] = sum;
                    }
                }
            }
        }

        let mut weyl_dual_lower = [[[[0.0; DIM]; DIM]; DIM]; DIM];
        for mu in 0..DIM {
            for nu in 0..DIM {
                for rho in 0..DIM {
                    for sigma in 0..DIM {
                        let mut sum = 0.0;
                        for (alpha, epsilon_alpha) in epsilon_mixed[mu][nu].iter().enumerate() {
                            for (beta, &epsilon_value) in epsilon_alpha.iter().enumerate() {
                                sum += epsilon_value * weyl_lower[alpha][beta][rho][sigma];
                            }
                        }
                        weyl_dual_lower[mu][nu][rho][sigma] = 0.5 * sum;
                    }
                }
            }
        }

        let mut weyl_squared = 0.0;
        let mut dual_contract = 0.0;
        for mu in 0..DIM {
            for nu in 0..DIM {
                for rho in 0..DIM {
                    for sigma in 0..DIM {
                        weyl_squared +=
                            weyl_lower[mu][nu][rho][sigma] * weyl_all_up[mu][nu][rho][sigma];
                        dual_contract +=
                            weyl_dual_lower[mu][nu][rho][sigma] * weyl_all_up[mu][nu][rho][sigma];
                    }
                }
            }
        }

        let manual_self = 0.5 * (weyl_squared + dual_contract);
        let manual_anti = 0.5 * (weyl_squared - dual_contract);

        assert_relative_eq!(
            diagnostics.weyl_self_dual_squared,
            manual_self,
            epsilon = 1e-9
        );
        assert_relative_eq!(
            diagnostics.weyl_anti_self_dual_squared,
            manual_anti,
            epsilon = 1e-9
        );
    }

    #[test]
    fn product_metric_composes_blocks() {
        let base =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();

        let internal =
            InternalMetric::try_new(DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 4.0])).unwrap();
        let mixed = MixedBlock::new(
            DMatrix::from_row_slice(
                DIM,
                internal.dimension(),
                &[0.0, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0],
            ),
            DIM,
            internal.dimension(),
        )
        .unwrap();
        let warp = WarpFactor::from_multiplier(4.0).unwrap();

        let geometry =
            ProductMetric::try_new(base.clone(), internal.clone(), Some(mixed), Some(warp))
                .unwrap();
        assert_eq!(geometry.total_dimension(), DIM + internal.dimension());
        assert_relative_eq!(
            geometry.internal_volume_density(),
            internal.volume_density(),
            epsilon = 1e-12
        );

        let block = geometry.block_matrix();
        assert_eq!(block.nrows(), DIM + internal.dimension());
        assert_eq!(block.ncols(), DIM + internal.dimension());
        assert_relative_eq!(block[(0, 0)], -4.0, epsilon = 1e-12);
        assert_relative_eq!(block[(4, 4)], 1.0, epsilon = 1e-12);
        assert_relative_eq!(block[(5, 5)], 4.0, epsilon = 1e-12);
        assert_relative_eq!(block[(1, 4)], 0.5, epsilon = 1e-12);
        assert_relative_eq!(block[(4, 1)], 0.5, epsilon = 1e-12);
        assert_relative_eq!(block[(2, 5)], -0.5, epsilon = 1e-12);
        assert_relative_eq!(block[(5, 2)], -0.5, epsilon = 1e-12);

        let constants = PhysicalConstants::new(6.67430e-11, 299_792_458.0);
        let volume = (2.0 * PI) * (4.0_f64.sqrt());
        let effective = geometry.effective_newton_constant(&constants, volume);
        assert_relative_eq!(
            effective,
            constants.gravitational_constant / volume,
            epsilon = 1e-16
        );

        let mixed_block = geometry.mixed();
        assert_relative_eq!(mixed_block.component(1, 0), 0.5, epsilon = 1e-12);
        assert_relative_eq!(mixed_block.component(2, 1), -0.5, epsilon = 1e-12);
        assert!(geometry.warp().is_some());
        assert_relative_eq!(geometry.warp().unwrap().scale(), 4.0, epsilon = 1e-12);

        let mut spacetime = ZManifold::canonical();
        spacetime.add_patch(CoordinatePatch::new("static patch", ["t", "r", "θ", "φ"]));
        let mut internal_space = InternalSpace::new(
            "compact Z",
            InternalPatch::new("torus chart", vec!["ψ", "χ"]),
        );
        internal_space.add_patch(InternalPatch::new("alt chart", vec!["u", "v"]));

        let product =
            ProductGeometry::new(spacetime.clone(), internal_space.clone(), geometry.clone());
        assert_eq!(product.total_dimension(), DIM + internal.dimension());
        assert_eq!(product.spacetime().patches.len(), spacetime.patches.len());
        assert_eq!(product.internal().dimension(), internal_space.dimension());
        assert_relative_eq!(
            product.internal_volume_density(),
            internal.volume_density(),
            epsilon = 1e-12
        );
        assert!(product.metric().warp().is_some());
    }

    #[test]
    fn zrelativity_model_projects_effective_theory() {
        let base_metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();
        let spacetime = ZManifold::canonical();
        let base_model = GeneralRelativityModel::new(
            spacetime.clone(),
            base_metric.clone(),
            MetricDerivatives::zero(),
            MetricSecondDerivatives::zero(),
            SymmetryAnsatz::HomogeneousIsotropic,
            Topology::R4,
            vec![BoundaryCondition::new(
                BoundaryConditionKind::AsymptoticallyFlat,
            )],
        );

        let internal =
            InternalMetric::try_new(DMatrix::identity(2, 2)).expect("internal metric should build");
        let warp = WarpFactor::from_multiplier(3.0).unwrap();
        let product_metric =
            ProductMetric::try_new(base_metric.clone(), internal.clone(), None, Some(warp))
                .unwrap();

        let scaled_metric = base_metric.scaled(warp.scale()).unwrap();

        let internal_space =
            InternalSpace::new("compact Z", InternalPatch::new("torus", vec!["ψ", "χ"]));
        let geometry = ProductGeometry::new(spacetime, internal_space, product_metric.clone());

        let constants = PhysicalConstants::new(6.67430e-11, 299_792_458.0);
        let internal_volume = 2.0 * PI;
        let reduction =
            DimensionalReduction::project(&geometry, &constants, internal_volume).unwrap();
        assert_relative_eq!(
            reduction.effective_metric().components()[(0, 0)],
            -3.0,
            epsilon = 1e-12
        );
        assert_eq!(reduction.effective_metric(), &scaled_metric);
        assert_relative_eq!(
            reduction.effective_newton_constant(),
            constants.gravitational_constant / internal_volume,
            epsilon = 1e-16
        );
        assert_eq!(
            reduction.gauge_field().internal_dimension(),
            internal.dimension()
        );
        assert_relative_eq!(reduction.gauge_component(0, 0), 0.0, epsilon = 1e-12);
        assert_eq!(reduction.scalar_moduli().dimension(), internal.dimension());
        assert_relative_eq!(reduction.modulus_component(1, 1), 1.0, epsilon = 1e-12);

        let zr_model = ZRelativityModel::assemble(
            geometry.clone(),
            base_model.clone(),
            constants,
            internal_volume,
            0.0,
        )
        .unwrap();
        assert_eq!(
            zr_model.field_equations.lhs().nrows(),
            geometry.metric().block_matrix().nrows()
        );
        let residual = zr_model
            .field_equations
            .residual(&ExtendedStressEnergy::zeros(
                geometry.metric().block_matrix().nrows(),
            ));
        for value in residual.iter() {
            assert_relative_eq!(*value, 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn learnable_flags_propagate_through_metric() {
        let base_metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();
        let internal = InternalMetric::try_new(DMatrix::identity(2, 2))
            .unwrap()
            .with_learnable(true);
        let mixed = MixedBlock::new(
            DMatrix::from_row_slice(
                DIM,
                internal.dimension(),
                &[0.0, 0.1, -0.1, 0.0, 0.05, -0.05, 0.02, -0.02],
            ),
            DIM,
            internal.dimension(),
        )
        .unwrap()
        .with_learnable(true);
        let warp = WarpFactor::from_multiplier(1.5)
            .unwrap()
            .with_learnable(true);

        let metric = ProductMetric::try_new(
            base_metric,
            internal.clone(),
            Some(mixed.clone()),
            Some(warp),
        )
        .unwrap();
        let flags = metric.learnable_flags();
        assert!(flags.internal);
        assert!(flags.mixed);
        assert!(flags.warp);

        let frozen_metric = ProductMetric::try_new(
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap(),
            internal.with_learnable(false),
            Some(mixed.with_learnable(false)),
            Some(WarpFactor::from_multiplier(2.0).unwrap()),
        )
        .unwrap();
        let frozen_flags = frozen_metric.learnable_flags();
        assert!(!frozen_flags.internal);
        assert!(!frozen_flags.mixed);
        assert!(!frozen_flags.warp);
    }

    #[test]
    fn zrelativity_tensor_bundle_exports_consistent_views() {
        let base_metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();
        let spacetime = ZManifold::canonical();
        let base_model = GeneralRelativityModel::new(
            spacetime.clone(),
            base_metric.clone(),
            MetricDerivatives::zero(),
            MetricSecondDerivatives::zero(),
            SymmetryAnsatz::HomogeneousIsotropic,
            Topology::R4,
            vec![],
        );

        let internal =
            InternalMetric::try_new(DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 3.0]))
                .unwrap()
                .with_learnable(true);
        let mixed = MixedBlock::new(
            DMatrix::from_row_slice(
                DIM,
                internal.dimension(),
                &[0.0, 0.25, -0.25, 0.0, 0.1, -0.1, 0.05, -0.05],
            ),
            DIM,
            internal.dimension(),
        )
        .unwrap()
        .with_learnable(true);
        let warp = WarpFactor::from_multiplier(2.0)
            .unwrap()
            .with_learnable(true);

        let product_metric = ProductMetric::try_new(
            base_metric.clone(),
            internal.clone(),
            Some(mixed),
            Some(warp),
        )
        .unwrap();
        let internal_space =
            InternalSpace::new("compact Z", InternalPatch::new("torus", vec!["ψ", "χ"]));
        let geometry = ProductGeometry::new(spacetime, internal_space, product_metric);
        let constants = PhysicalConstants::new(6.67430e-11, 299_792_458.0);
        let internal_volume = 2.0 * PI;

        let _lock = crate::telemetry::tensor_observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let zr_model = ZRelativityModel::assemble(
            geometry.clone(),
            base_model,
            constants,
            internal_volume,
            0.0,
        )
        .unwrap();

        let bundle = zr_model.tensor_bundle().unwrap();
        st_tensor::set_thread_meta_observer(previous);

        assert_eq!(
            bundle.block_metric.shape(),
            (geometry.total_dimension(), geometry.total_dimension())
        );
        assert_eq!(bundle.effective_metric.shape(), (DIM, DIM));
        assert_eq!(bundle.gauge_field.shape(), (DIM, internal.dimension()));
        assert_eq!(
            bundle.scalar_moduli.shape(),
            (internal.dimension(), internal.dimension())
        );
        assert_eq!(
            bundle.field_equation.shape(),
            (geometry.total_dimension(), geometry.total_dimension())
        );
        assert!(bundle.warp.is_some());
        assert_relative_eq!(bundle.warp.unwrap().data()[0], 2.0_f32, epsilon = 1e-6);
        assert!(bundle.internal_volume_density > 0.0);
        assert!(bundle.field_prefactor >= 0.0);

        let events = events.lock().unwrap();
        let reduction_meta = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "zrelativity_dimensional_reduction"
                    && data["internal_dim"] == 2
                    && data["total_dim"] == 6
                    && data["learnable_warp"] == true
                    && data["learnable_mixed"] == true
                    && data["learnable_internal"] == true
            })
            .expect("zrelativity_dimensional_reduction metadata event");
        assert_eq!(reduction_meta.1["backend"], "cpu");
        assert_eq!(
            reduction_meta.1["kind"],
            "st_core_zrelativity_dimensional_reduction"
        );
        assert_eq!(reduction_meta.1["total_dim"], 6);
        assert_eq!(reduction_meta.1["learnable_warp"], true);
        assert_eq!(reduction_meta.1["learnable_mixed"], true);
        assert_eq!(reduction_meta.1["learnable_internal"], true);
        assert!(reduction_meta.1["gauge_abs_max"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(
            reduction_meta.1["scalar_volume_density"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );

        let assemble_meta = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "zrelativity_model_assemble"
                    && data["kind"] == "st_core_zrelativity_model_assemble"
                    && data["lhs_rows"] == 6
                    && data["lhs_cols"] == 6
                    && data["has_warp"] == true
            })
            .expect("zrelativity_model_assemble metadata event");
        assert_eq!(assemble_meta.1["lhs_rows"], 6);
        assert_eq!(assemble_meta.1["lhs_cols"], 6);
        assert_eq!(assemble_meta.1["has_warp"], true);
        assert!(assemble_meta.1["field_prefactor"].as_f64().unwrap_or(0.0) >= 0.0);

        let bundle_meta = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "zrelativity_tensor_bundle"
                    && data["kind"] == "st_core_zrelativity_tensor_bundle"
                    && data["tensor_count"] == 6
                    && data["block_rows"] == 6
                    && data["block_cols"] == 6
                    && data["gauge_cols"] == 2
            })
            .expect("zrelativity_tensor_bundle metadata event");
        assert_eq!(bundle_meta.1["tensor_count"], 6);
        assert_eq!(bundle_meta.1["block_rows"], 6);
        assert_eq!(bundle_meta.1["block_cols"], 6);
        assert_eq!(bundle_meta.1["gauge_cols"], 2);
        assert_eq!(bundle_meta.1["has_warp"], true);
        assert!(bundle_meta.1["total_values"].as_u64().unwrap_or(0) > 0);
    }

    #[test]
    fn zrelativity_block_metric_exports_dlpack() {
        let base_metric =
            LorentzianMetric::try_new(Matrix4::from_diagonal(&Vector4::new(-1.0, 1.0, 1.0, 1.0)))
                .unwrap();
        let internal = InternalMetric::try_new(DMatrix::identity(1, 1)).unwrap();
        let product_metric =
            ProductMetric::try_new(base_metric.clone(), internal, None, None).unwrap();
        let spacetime = ZManifold::canonical();
        let internal_space = InternalSpace::new("compact", InternalPatch::new("χ", vec!["χ"]));
        let geometry = ProductGeometry::new(spacetime.clone(), internal_space, product_metric);
        let base_model = GeneralRelativityModel::new(
            spacetime,
            base_metric,
            MetricDerivatives::zero(),
            MetricSecondDerivatives::zero(),
            SymmetryAnsatz::StaticSpherical,
            Topology::R4,
            vec![],
        );
        let constants = PhysicalConstants::new(6.67430e-11, 299_792_458.0);
        let zr_model =
            ZRelativityModel::assemble(geometry, base_model, constants, 1.0, 0.0).unwrap();

        let managed = zr_model.to_dlpack().unwrap();
        let tensor = unsafe { Tensor::from_dlpack(managed).unwrap() };
        assert_eq!(tensor.shape(), (DIM + 1, DIM + 1));
    }
}
