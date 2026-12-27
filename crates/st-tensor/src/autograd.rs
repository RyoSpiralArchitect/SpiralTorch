// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2025 Ryo SpiralArchitect

//! Reverse-mode automatic differentiation over [`Tensor`].
//!
//! The graph is immutable, gradients are accumulated explicitly, and a failed
//! backward pass never commits a partial gradient set. Python and WASM clients
//! should expose this contract rather than rebuilding graph semantics.

use crate::{
    ChoicePatch, CrossEntropyConfig, Layout, PackedB, PureResult, Tensor, TensorError,
    TensorUtilBackend, Tile,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

mod mixture;
mod optim;
mod relay;
pub use optim::AutogradSgd;

/// Versioned semantic contract shared by native and binding surfaces.
pub const AUTOGRAD_CONTRACT_VERSION: &str = "spiraltorch.autograd.v1";
/// Crate that owns graph construction and reverse-mode semantics.
pub const AUTOGRAD_SEMANTIC_OWNER: &str = "st-tensor";

static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(1);
static BACKWARD_SERIALIZER: Mutex<()> = Mutex::new(());

/// Structural summary of one connected autodiff graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutogradGraphSummary {
    pub node_count: usize,
    pub operation_count: usize,
    pub leaf_count: usize,
    pub trainable_leaf_count: usize,
    pub max_depth: usize,
}

/// Receipt emitted after an atomic reverse-mode pass commits.
#[derive(Clone, Debug, PartialEq)]
pub struct AutogradBackwardReport {
    pub graph: AutogradGraphSummary,
    pub gradient_node_count: usize,
    pub leaf_gradient_count: usize,
    pub seed_l2: f32,
}

impl AutogradGraphSummary {
    fn contract_map(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut payload = serde_json::Map::new();
        payload.insert(
            "contract_version".to_owned(),
            AUTOGRAD_CONTRACT_VERSION.into(),
        );
        payload.insert("semantic_owner".to_owned(), AUTOGRAD_SEMANTIC_OWNER.into());
        payload.insert("node_count".to_owned(), self.node_count.into());
        payload.insert("operation_count".to_owned(), self.operation_count.into());
        payload.insert("leaf_count".to_owned(), self.leaf_count.into());
        payload.insert(
            "trainable_leaf_count".to_owned(),
            self.trainable_leaf_count.into(),
        );
        payload.insert("max_depth".to_owned(), self.max_depth.into());
        payload
    }

    /// Returns the canonical binding and telemetry payload for this graph.
    pub fn contract_payload(&self) -> serde_json::Value {
        serde_json::Value::Object(self.contract_map())
    }
}

impl AutogradBackwardReport {
    /// Returns the canonical binding and telemetry payload for this pass.
    pub fn contract_payload(&self) -> serde_json::Value {
        let mut payload = self.graph.contract_map();
        payload.insert(
            "gradient_node_count".to_owned(),
            self.gradient_node_count.into(),
        );
        payload.insert(
            "leaf_gradient_count".to_owned(),
            self.leaf_gradient_count.into(),
        );
        payload.insert("seed_l2".to_owned(), self.seed_l2.into());
        serde_json::Value::Object(payload)
    }
}

/// A tensor value attached to an immutable reverse-mode graph node.
#[derive(Clone)]
pub struct AutogradTensor {
    node: Arc<AutogradNode>,
}

/// Reusable packed snapshot of one immutable graph node's right-hand operand.
///
/// Packing does not detach the source: backward still reaches its original
/// graph, including non-leaf operations. After an optimizer replaces a leaf,
/// pack the new leaf explicitly; this handle intentionally retains the old one.
#[derive(Clone, Debug)]
pub struct AutogradPackedRhs {
    source: AutogradTensor,
    packed: PackedB,
}

impl AutogradPackedRhs {
    pub fn source_id(&self) -> u64 {
        self.source.id()
    }

    pub fn shape(&self) -> (usize, usize) {
        self.source.shape()
    }

    pub fn requires_grad(&self) -> bool {
        self.source.requires_grad()
    }
}

struct AutogradNode {
    id: u64,
    value: Tensor,
    requires_grad: bool,
    gradient: Mutex<Option<Tensor>>,
    operation: AutogradOperation,
}

#[derive(Clone)]
enum AutogradOperation {
    Leaf,
    Add {
        lhs: AutogradTensor,
        rhs: AutogradTensor,
    },
    AddRow {
        input: AutogradTensor,
        bias: AutogradTensor,
    },
    Sub {
        lhs: AutogradTensor,
        rhs: AutogradTensor,
    },
    Hadamard {
        lhs: AutogradTensor,
        rhs: AutogradTensor,
    },
    Matmul {
        lhs: AutogradTensor,
        rhs: AutogradTensor,
    },
    Scale {
        input: AutogradTensor,
        factor: f32,
    },
    Transpose {
        input: AutogradTensor,
    },
    GatherRows {
        input: AutogradTensor,
        indices: Arc<[usize]>,
    },
    ScatterAddRows {
        input: AutogradTensor,
        indices: Arc<[usize]>,
    },
    Relu {
        input: AutogradTensor,
    },
    Gelu {
        input: AutogradTensor,
    },
    LayerNormAffine {
        input: AutogradTensor,
        gamma: AutogradTensor,
        beta: AutogradTensor,
        epsilon: f32,
    },
    RowSoftmax {
        input: AutogradTensor,
        probabilities: Tensor,
    },
    RowLogSoftmax {
        input: AutogradTensor,
    },
    CrossEntropyWithLogits {
        input: AutogradTensor,
        labels: Arc<[i64]>,
        config: CrossEntropyConfig,
    },
    CrossedRoleLoss {
        input: AutogradTensor,
        tokens: [usize; 2],
    },
    ScalarObjective {
        input: AutogradTensor,
        derivative: Tensor,
    },
    ChoicePatch {
        state: AutogradTensor,
        routes: AutogradTensor,
        plan: Arc<ChoicePatch>,
    },
    RowEntmax15 {
        input: AutogradTensor,
    },
    ChoiceRelay {
        keys: AutogradTensor,
        routes: AutogradTensor,
    },
    ChoiceCountMixture {
        input: AutogradTensor,
        basis: Arc<mixture::Counts>,
    },
    Sum {
        input: AutogradTensor,
    },
    Mean {
        input: AutogradTensor,
    },
}

impl fmt::Debug for AutogradTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutogradTensor")
            .field("id", &self.id())
            .field("shape", &self.shape())
            .field("requires_grad", &self.requires_grad())
            .field("operation", &self.operation_name())
            .finish()
    }
}

impl PartialEq for AutogradTensor {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for AutogradTensor {}

impl AutogradOperation {
    fn name(&self) -> &'static str {
        match self {
            Self::Leaf => "leaf",
            Self::Add { .. } => "add",
            Self::AddRow { .. } => "add_row",
            Self::Sub { .. } => "sub",
            Self::Hadamard { .. } => "hadamard",
            Self::Matmul { .. } => "matmul",
            Self::Scale { .. } => "scale",
            Self::Transpose { .. } => "transpose",
            Self::GatherRows { .. } => "gather_rows",
            Self::ScatterAddRows { .. } => "scatter_add_rows",
            Self::Relu { .. } => "relu",
            Self::Gelu { .. } => "gelu",
            Self::LayerNormAffine { .. } => "layer_norm_affine",
            Self::RowSoftmax { .. } => "row_softmax",
            Self::RowEntmax15 { .. } => "row_entmax15",
            Self::ChoiceRelay { .. } => "choice_relay",
            Self::ChoiceCountMixture { .. } => "choice_count_mixture",
            Self::RowLogSoftmax { .. } => "row_log_softmax",
            Self::CrossEntropyWithLogits { .. } => "cross_entropy_with_logits",
            Self::CrossedRoleLoss { .. } => "crossed_role_loss",
            Self::ScalarObjective { .. } => "scalar_objective",
            Self::ChoicePatch { .. } => "choice_patch",
            Self::Sum { .. } => "sum",
            Self::Mean { .. } => "mean",
        }
    }

    fn parents(&self) -> Vec<AutogradTensor> {
        match self {
            Self::Leaf => Vec::new(),
            Self::Add { lhs, rhs }
            | Self::Sub { lhs, rhs }
            | Self::Hadamard { lhs, rhs }
            | Self::Matmul { lhs, rhs } => vec![lhs.clone(), rhs.clone()],
            Self::AddRow { input, bias } => vec![input.clone(), bias.clone()],
            Self::ChoicePatch { state, routes, .. } => vec![state.clone(), routes.clone()],
            Self::ChoiceRelay { keys, routes } => vec![keys.clone(), routes.clone()],
            Self::LayerNormAffine {
                input, gamma, beta, ..
            } => vec![input.clone(), gamma.clone(), beta.clone()],
            Self::Scale { input, .. }
            | Self::Transpose { input }
            | Self::GatherRows { input, .. }
            | Self::ScatterAddRows { input, .. }
            | Self::Relu { input }
            | Self::Gelu { input }
            | Self::RowSoftmax { input, .. }
            | Self::RowEntmax15 { input }
            | Self::ChoiceCountMixture { input, .. }
            | Self::RowLogSoftmax { input }
            | Self::CrossEntropyWithLogits { input, .. }
            | Self::CrossedRoleLoss { input, .. }
            | Self::ScalarObjective { input, .. }
            | Self::Sum { input }
            | Self::Mean { input } => vec![input.clone()],
        }
    }

    fn backward(
        &self,
        upstream: &Tensor,
        relay: &mut relay::RelayEdges,
        needed: &dyn Fn(&AutogradTensor) -> bool,
    ) -> PureResult<Vec<(AutogradTensor, Tensor)>> {
        match self {
            Self::Leaf => Ok(Vec::new()),
            Self::Add { lhs, rhs } => Ok(vec![
                (lhs.clone(), upstream.clone()),
                (rhs.clone(), upstream.clone()),
            ]),
            Self::AddRow { input, bias } => {
                let mut gradients = vec![(input.clone(), upstream.clone())];
                if needed(bias) {
                    gradients.push((
                        bias.clone(),
                        Tensor::from_vec(1, bias.shape().1, upstream.try_sum_axis0()?)?,
                    ));
                }
                Ok(gradients)
            }
            Self::Sub { lhs, rhs } => {
                let mut grads = Vec::with_capacity(2);
                if needed(lhs) {
                    grads.push((lhs.clone(), upstream.clone()));
                }
                if needed(rhs) {
                    grads.push((rhs.clone(), upstream.scale(-1.0)?));
                }
                Ok(grads)
            }
            Self::Hadamard { lhs, rhs } => {
                let mut grads = Vec::with_capacity(2);
                if needed(lhs) {
                    grads.push((lhs.clone(), upstream.hadamard(rhs.value())?));
                }
                if needed(rhs) {
                    grads.push((rhs.clone(), upstream.hadamard(lhs.value())?));
                }
                Ok(grads)
            }
            Self::Matmul { lhs, rhs } => {
                let mut grads = Vec::with_capacity(2);
                if needed(lhs) {
                    grads.push((lhs.clone(), upstream.matmul(&rhs.value().transpose())?));
                }
                if needed(rhs) {
                    grads.push((rhs.clone(), lhs.value().transpose().matmul(upstream)?));
                }
                Ok(grads)
            }
            Self::Scale { input, factor } => Ok(vec![(input.clone(), upstream.scale(*factor)?)]),
            Self::Transpose { input } => Ok(vec![(input.clone(), upstream.transpose())]),
            Self::GatherRows { input, indices } => Ok(vec![(
                input.clone(),
                upstream.scatter_add_rows(indices, input.shape().0)?,
            )]),
            Self::ScatterAddRows { input, indices } => {
                Ok(vec![(input.clone(), upstream.gather_rows(indices)?)])
            }
            Self::Relu { input } => {
                let mask = Tensor::from_vec(
                    input.shape().0,
                    input.shape().1,
                    input
                        .value()
                        .data()
                        .iter()
                        .map(|&x| if x > 0.0 { 1.0 } else { 0.0 })
                        .collect(),
                )?;
                Ok(vec![(input.clone(), upstream.hadamard(&mask)?)])
            }
            Self::Gelu { input } => Ok(vec![(
                input.clone(),
                input.value().gelu_backward(upstream)?,
            )]),
            Self::LayerNormAffine {
                input,
                gamma,
                beta,
                epsilon,
            } => {
                let parents = [input, gamma, beta];
                let gradients = input.value().layer_norm_vjp(
                    gamma.value(),
                    upstream,
                    *epsilon,
                    1.0,
                    TensorUtilBackend::Cpu,
                    parents.map(needed),
                )?;
                Ok(parents
                    .into_iter()
                    .zip(gradients)
                    .filter_map(|(parent, gradient)| {
                        gradient.map(|gradient| (parent.clone(), gradient))
                    })
                    .collect())
            }
            Self::RowSoftmax {
                input,
                probabilities,
            } => {
                let (rows, cols) = input.shape();
                let mut gradient = Vec::with_capacity(input.value().len());
                let upstream = upstream.to_layout(crate::Layout::RowMajor)?;
                if cols > 0 {
                    for (probabilities, seed) in probabilities
                        .data()
                        .chunks_exact(cols)
                        .zip(upstream.data().chunks_exact(cols))
                    {
                        // The stored f32 probabilities need not sum to exactly
                        // one. Form mass*g_i - dot before rounding: a tiny
                        // probability can carry a very large cotangent.
                        use crate::choice_sum::Sum;
                        let mut mass = Sum::default();
                        let mut dot = Sum::default();
                        for (&p, &g) in probabilities.iter().zip(seed) {
                            mass.add(f64::from(p));
                            dot.add(f64::from(p) * f64::from(g));
                        }
                        let denom = mass.total().powi(2);
                        let mut residual = Sum::default();
                        for (&p, &g) in probabilities.iter().zip(seed) {
                            residual.clear();
                            residual.add_scaled(&mass, f64::from(g));
                            residual.add_scaled(&dot, -1.);
                            gradient.push((f64::from(p) * residual.total() / denom) as f32);
                        }
                    }
                }
                Ok(vec![(
                    input.clone(),
                    Tensor::from_vec(rows, cols, gradient)?,
                )])
            }
            Self::RowEntmax15 { input } => Ok(vec![(
                input.clone(),
                input.value().row_entmax15_backward(upstream)?,
            )]),
            Self::ChoiceRelay { keys, routes } => relay.backward(keys, routes, upstream, needed),
            Self::ChoiceCountMixture { input, basis } => Ok(vec![(
                input.clone(),
                basis.backward(input.value(), upstream)?,
            )]),
            Self::RowLogSoftmax { input } => Ok(vec![(
                input.clone(),
                input.value().row_log_softmax_backward(upstream)?,
            )]),
            Self::CrossEntropyWithLogits {
                input,
                labels,
                config,
            } => Ok(vec![(
                input.clone(),
                input
                    .value()
                    .cross_entropy_with_logits_backward(labels, *config, upstream)?,
            )]),
            Self::CrossedRoleLoss { input, tokens } => Ok(vec![(
                input.clone(),
                input
                    .value()
                    .crossed_role_loss_backward(*tokens, upstream)?,
            )]),
            Self::ScalarObjective { input, derivative } => {
                let seed = scalar_value(upstream, "autograd_objective_seed")?;
                Ok(vec![(input.clone(), derivative.scale(seed)?)])
            }
            Self::ChoicePatch {
                state,
                routes,
                plan,
            } => {
                let (dx, dr) = plan.backward_for(
                    state.value(),
                    routes.value(),
                    upstream,
                    needed(state),
                    needed(routes),
                )?;
                let mut parents = Vec::with_capacity(2);
                if let Some(dx) = dx {
                    parents.push((state.clone(), dx));
                }
                if let Some(dr) = dr {
                    parents.push((routes.clone(), dr));
                }
                Ok(parents)
            }
            Self::Sum { input } => {
                let seed = scalar_value(upstream, "autograd_sum_seed")?;
                let gradient = Tensor::from_vec(
                    input.shape().0,
                    input.shape().1,
                    vec![seed; input.value().len()],
                )?;
                Ok(vec![(input.clone(), gradient)])
            }
            Self::Mean { input } => {
                let seed = scalar_value(upstream, "autograd_mean_seed")?;
                let len = input.value().len();
                if len == 0 {
                    return Err(TensorError::EmptyInput("autograd mean input"));
                }
                let gradient = Tensor::from_vec(
                    input.shape().0,
                    input.shape().1,
                    vec![seed / len as f32; len],
                )?;
                Ok(vec![(input.clone(), gradient)])
            }
        }
    }
}

impl AutogradTensor {
    /// Captures a row-major immutable value. Trainable leaves accumulate gradients.
    /// Foreign and shared mutable buffers are isolated; unique native buffers are reused.
    pub fn from_tensor(value: Tensor, requires_grad: bool) -> PureResult<Self> {
        let value = if value.layout() == Layout::RowMajor {
            value
        } else {
            value.to_layout(Layout::RowMajor)?
        };
        validate_finite_tensor("autograd_leaf", &value)?;
        Ok(Self::from_node(
            value,
            requires_grad,
            AutogradOperation::Leaf,
        ))
    }

    /// Creates a trainable leaf.
    pub fn variable(value: Tensor) -> PureResult<Self> {
        Self::from_tensor(value, true)
    }

    /// Creates a non-trainable leaf.
    pub fn constant(value: Tensor) -> PureResult<Self> {
        Self::from_tensor(value, false)
    }

    fn from_node(value: Tensor, requires_grad: bool, operation: AutogradOperation) -> Self {
        Self {
            node: Arc::new(AutogradNode {
                id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
                value: value.into_snapshot(),
                requires_grad,
                gradient: Mutex::new(None),
                operation,
            }),
        }
    }

    fn from_operation(value: Tensor, operation: AutogradOperation) -> PureResult<Self> {
        validate_finite_tensor("autograd_forward", &value)?;
        let requires_grad = operation
            .parents()
            .iter()
            .any(AutogradTensor::requires_grad);
        if requires_grad {
            Ok(Self::from_node(value, true, operation))
        } else {
            Ok(Self::from_node(value, false, AutogradOperation::Leaf))
        }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.node.id
    }

    #[inline]
    pub fn value(&self) -> &Tensor {
        &self.node.value
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.value().shape()
    }

    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.node.requires_grad
    }

    #[inline]
    pub fn operation_name(&self) -> &'static str {
        self.node.operation.name()
    }

    /// Returns a detached leaf that shares the immutable tensor buffer.
    pub fn detach(&self) -> PureResult<Self> {
        Self::constant(self.value().clone())
    }

    /// Returns the currently accumulated gradient, if any.
    pub fn grad(&self) -> Option<Tensor> {
        let _serial = backward_lock();
        self.gradient_locked()
    }

    /// One projected update of a probability leaf using its accumulated
    /// gradient. The result is a fresh trainable leaf, not another tape
    /// operation. This leaf and any old graphs remain unchanged.
    pub fn choice_mirror_step(
        &self,
        rate: f32,
        geometry: crate::ChoiceMirrorGeometry,
    ) -> PureResult<Self> {
        if !self.requires_grad() || !matches!(self.node.operation, AutogradOperation::Leaf) {
            return Err(TensorError::InvalidValue {
                label: "choice mirror step needs a trainable probability leaf",
            });
        }
        let gradient = self.grad().ok_or(TensorError::InvalidValue {
            label: "choice mirror leaf has no gradient",
        })?;
        let next = self.value().choice_mirror_step(&gradient, rate, geometry)?;
        Self::variable(next)
    }

    /// Clears only this node's accumulated gradient.
    pub fn zero_grad(&self) {
        let _serial = backward_lock();
        *lock_gradient(&self.node.gradient) = None;
    }

    /// Clears gradients for every node reachable from this output.
    pub fn zero_grad_graph(&self) {
        let _serial = backward_lock();
        for node in self.topological_order() {
            *lock_gradient(&node.node.gradient) = None;
        }
    }

    pub fn add(&self, rhs: &Self) -> PureResult<Self> {
        let value = self.value().add(rhs.value())?;
        Self::from_operation(
            value,
            AutogradOperation::Add {
                lhs: self.clone(),
                rhs: rhs.clone(),
            },
        )
    }

    /// Row LayerNorm with trainable `(1, cols)` gamma and beta. Affine VJPs
    /// sum rows without introducing a second batch average. Forward follows
    /// Tensor dispatch; backward uses the shared centered-f64 CPU VJP.
    pub fn layer_norm_affine(&self, gamma: &Self, beta: &Self, epsilon: f32) -> PureResult<Self> {
        let value = self
            .value()
            .layer_norm_affine(gamma.value(), beta.value(), epsilon)?;
        Self::from_operation(
            value,
            AutogradOperation::LayerNormAffine {
                input: self.clone(),
                gamma: gamma.clone(),
                beta: beta.clone(),
                epsilon,
            },
        )
    }

    /// Broadcasts a trainable 1 x cols bias over the input rows.
    /// The bias VJP sums rows; it does not introduce an implicit batch average.
    pub fn add_row(&self, bias: &Self) -> PureResult<Self> {
        if bias.shape() != (1, self.shape().1) {
            return Err(TensorError::ShapeMismatch {
                left: bias.shape(),
                right: (1, self.shape().1),
            });
        }
        let mut value = self.value().clone();
        value.add_row_inplace(bias.value().data())?;
        Self::from_operation(
            value,
            AutogradOperation::AddRow {
                input: self.clone(),
                bias: bias.clone(),
            },
        )
    }

    /// Row gather with an immutable integer-ID snapshot and scatter-add VJP.
    /// Repeated IDs sum their contributions; no batch averaging is introduced.
    /// Graph execution uses the stable CPU implementation.
    pub fn gather_rows(&self, indices: &[usize]) -> PureResult<Self> {
        Self::from_operation(
            self.value().gather_rows(indices)?,
            AutogradOperation::GatherRows {
                input: self.clone(),
                indices: indices.into(),
            },
        )
    }

    /// Sum rows into a new table, with gather as its first-order VJP.
    pub fn scatter_add_rows(&self, indices: &[usize], output_rows: usize) -> PureResult<Self> {
        Self::from_operation(
            self.value().scatter_add_rows(indices, output_rows)?,
            AutogradOperation::ScatterAddRows {
                input: self.clone(),
                indices: indices.into(),
            },
        )
    }

    /// ReLU with derivative zero at the origin.
    pub fn relu(&self) -> PureResult<Self> {
        Self::from_operation(
            self.value().relu()?,
            AutogradOperation::Relu {
                input: self.clone(),
            },
        )
    }

    /// GELU using the same tanh approximation as the Tensor and neural layer kernels.
    pub fn gelu(&self) -> PureResult<Self> {
        let mut value = self.value().clone();
        value.gelu_inplace();
        Self::from_operation(
            value,
            AutogradOperation::Gelu {
                input: self.clone(),
            },
        )
    }

    /// Row-wise softmax with the full coupled vector-Jacobian product.
    pub fn row_softmax(&self) -> PureResult<Self> {
        let value = self.value().row_softmax()?.into_snapshot();
        Self::from_operation(
            value.clone(),
            AutogradOperation::RowSoftmax {
                input: self.clone(),
                probabilities: value,
            },
        )
    }

    /// Row-wise 1.5-entmax with compact support and a coupled pullback.
    pub fn row_entmax15(&self) -> PureResult<Self> {
        Self::from_operation(
            self.value().row_entmax15()?,
            AutogradOperation::RowEntmax15 {
                input: self.clone(),
            },
        )
    }

    /// Resolve three distinct slots and return a differentiable transfer
    /// matrix. Both keys and routes take weights rather than logits.
    pub fn choice_relay(&self, routes: &Self) -> PureResult<Self> {
        Self::from_operation(
            self.value().choice_relay(routes.value())?,
            AutogradOperation::ChoiceRelay {
                keys: self.clone(),
                routes: routes.clone(),
            },
        )
    }

    /// Stable row log-probabilities with the coupled VJP owned by st-tensor.
    pub fn row_log_softmax(&self) -> PureResult<Self> {
        Self::from_operation(
            self.value().row_log_softmax()?,
            AutogradOperation::RowLogSoftmax {
                input: self.clone(),
            },
        )
    }

    /// Mix candidate edits in independent probability components. Candidate
    /// scores may be per row or shared; gradients flow to both inputs.
    pub fn choice_patch(&self, routes: &Self, plan: &ChoicePatch) -> PureResult<Self> {
        let value = plan.apply(self.value(), routes.value())?;
        Self::from_operation(
            value,
            AutogradOperation::ChoicePatch {
                state: self.clone(),
                routes: routes.clone(),
                plan: Arc::new(plan.clone()),
            },
        )
    }

    /// Attach a first-order scalar objective implemented by a downstream crate.
    ///
    /// The evaluator runs once on this immutable value. It must return the
    /// scalar and its full derivative with respect to the input, without a
    /// backward seed. Only the derivative snapshot is retained, never the
    /// evaluator or its captures. Other differentiable inputs are not tracked.
    pub fn scalar_objective(
        &self,
        evaluate: impl FnOnce(&Tensor) -> PureResult<(f32, Tensor)>,
    ) -> PureResult<Self> {
        let (loss, derivative) = evaluate(self.value())?;
        if derivative.shape() != self.shape() {
            return Err(TensorError::ShapeMismatch {
                left: derivative.shape(),
                right: self.shape(),
            });
        }
        let derivative = if derivative.layout() == Layout::RowMajor {
            derivative.into_snapshot()
        } else {
            derivative.to_layout(Layout::RowMajor)?
        };
        validate_finite_tensor("autograd_objective_derivative", &derivative)?;
        Self::from_operation(
            Tensor::from_vec(1, 1, vec![loss])?,
            AutogradOperation::ScalarObjective {
                input: self.clone(),
                derivative,
            },
        )
    }

    /// Integer-label logits loss. Captures labels and configuration by value.
    pub fn cross_entropy_with_logits(
        &self,
        labels: &[i64],
        config: CrossEntropyConfig,
    ) -> PureResult<Self> {
        Self::from_operation(
            self.value().cross_entropy_with_logits(labels, config)?,
            AutogradOperation::CrossEntropyWithLogits {
                input: self.clone(),
                labels: labels.into(),
                config,
            },
        )
    }

    /// One crossed cue-by-layout training quartet; compose with ordinary CE
    /// to also supervise the full vocabulary in the same backward pass.
    pub fn crossed_role_loss(&self, tokens: [usize; 2]) -> PureResult<Self> {
        Self::from_operation(
            self.value().crossed_role_loss(tokens)?,
            AutogradOperation::CrossedRoleLoss {
                input: self.clone(),
                tokens,
            },
        )
    }

    pub fn sub(&self, rhs: &Self) -> PureResult<Self> {
        let value = self.value().sub(rhs.value())?;
        Self::from_operation(
            value,
            AutogradOperation::Sub {
                lhs: self.clone(),
                rhs: rhs.clone(),
            },
        )
    }

    pub fn hadamard(&self, rhs: &Self) -> PureResult<Self> {
        let value = self.value().hadamard(rhs.value())?;
        Self::from_operation(
            value,
            AutogradOperation::Hadamard {
                lhs: self.clone(),
                rhs: rhs.clone(),
            },
        )
    }

    pub fn matmul(&self, rhs: &Self) -> PureResult<Self> {
        let value = self.value().matmul(rhs.value())?;
        Self::from_operation(
            value,
            AutogradOperation::Matmul {
                lhs: self.clone(),
                rhs: rhs.clone(),
            },
        )
    }

    /// Packs this immutable node for repeated use as a matmul right-hand side.
    pub fn prepack_rhs(&self) -> PureResult<AutogradPackedRhs> {
        Ok(AutogradPackedRhs {
            source: self.clone(),
            packed: PackedB::from_tensor(self.value(), Tile::col_major())?,
        })
    }

    /// Uses the Tensor prepacked dispatch while retaining ordinary matmul gradients.
    /// The packed source is a snapshot, not a live cache of optimizer parameters.
    pub fn matmul_prepacked(&self, rhs: &AutogradPackedRhs) -> PureResult<Self> {
        let value = self.value().matmul_prepacked(&rhs.packed)?;
        Self::from_operation(
            value,
            AutogradOperation::Matmul {
                lhs: self.clone(),
                rhs: rhs.source.clone(),
            },
        )
    }

    pub fn scale(&self, factor: f32) -> PureResult<Self> {
        let value = self.value().scale(factor)?;
        Self::from_operation(
            value,
            AutogradOperation::Scale {
                input: self.clone(),
                factor,
            },
        )
    }

    pub fn transpose(&self) -> PureResult<Self> {
        Self::from_operation(
            self.value().transpose(),
            AutogradOperation::Transpose {
                input: self.clone(),
            },
        )
    }

    pub fn sum(&self) -> PureResult<Self> {
        let value = self.value().data().iter().try_fold(0.0f64, |sum, &value| {
            let next = sum + value as f64;
            next.is_finite()
                .then_some(next)
                .ok_or(TensorError::NonFiniteValue {
                    label: "autograd_sum",
                    value: next as f32,
                })
        })?;
        let value = value as f32;
        if !value.is_finite() {
            return Err(TensorError::NonFiniteValue {
                label: "autograd_sum",
                value,
            });
        }
        Self::from_operation(
            Tensor::from_vec(1, 1, vec![value])?,
            AutogradOperation::Sum {
                input: self.clone(),
            },
        )
    }

    pub fn mean(&self) -> PureResult<Self> {
        if self.value().is_empty() {
            return Err(TensorError::EmptyInput("autograd mean input"));
        }
        let sum = self
            .value()
            .data()
            .iter()
            .map(|&value| value as f64)
            .sum::<f64>();
        let value = (sum / self.value().len() as f64) as f32;
        if !value.is_finite() {
            return Err(TensorError::NonFiniteValue {
                label: "autograd_mean",
                value,
            });
        }
        Self::from_operation(
            Tensor::from_vec(1, 1, vec![value])?,
            AutogradOperation::Mean {
                input: self.clone(),
            },
        )
    }

    pub fn dot(&self, rhs: &Self) -> PureResult<Self> {
        self.hadamard(rhs)?.sum()
    }

    pub fn mean_squared_error(&self, target: &Self) -> PureResult<Self> {
        let residual = self.sub(target)?;
        residual.hadamard(&residual)?.mean()
    }

    pub fn zeros_like(tensor: &Self) -> PureResult<Self> {
        Self::constant(Tensor::zeros(tensor.shape().0, tensor.shape().1)?)
    }

    pub fn item_f32(&self) -> PureResult<f32> {
        if self.shape() != (1, 1) {
            return Err(TensorError::InvalidValue {
                label: "item() requires a scalar 1 x 1 tensor; read the tensor values instead",
            });
        }
        scalar_value(self.value(), "autograd_item")
    }

    /// Computes a side-effect-free vector-Jacobian product with respect to `input`.
    ///
    /// A tracked input that is not connected to this output has derivative zero.
    /// Existing accumulated gradients are neither read nor modified.
    pub fn vector_jacobian_product(&self, input: &Self, seed: &Tensor) -> PureResult<Tensor> {
        let seed = self.prepare_backward_seed(seed)?;
        let gradient = {
            let _deferred_observers = crate::observability::defer_tensor_observers();
            let _serial = backward_lock();
            let topology = self.topological_order();
            let mut gradients = self.local_gradients(&topology, &seed, Some(input.id()))?;
            match gradients.remove(&input.id()) {
                Some(gradient) => gradient,
                None => Tensor::zeros(input.shape().0, input.shape().1)?,
            }
        };
        crate::emit_tensor_op(
            "autograd_vjp",
            &[seed.shape().0, seed.shape().1],
            &[input.shape().0, input.shape().1],
        );
        Ok(gradient)
    }

    /// Runs reverse mode with an implicit scalar seed of one.
    pub fn backward(&self) -> PureResult<AutogradBackwardReport> {
        let (rows, cols) = self.shape();
        if (rows, cols) != (1, 1) {
            return Err(TensorError::NonScalarBackward { rows, cols });
        }
        let seed = Tensor::from_vec(1, 1, vec![1.0])?;
        self.backward_with_grad(&seed)
    }

    /// Runs an atomic vector-Jacobian product with an explicit output seed.
    pub fn backward_with_grad(&self, seed: &Tensor) -> PureResult<AutogradBackwardReport> {
        let seed = self.prepare_backward_seed(seed)?;
        let report = {
            let _deferred_observers = crate::observability::defer_tensor_observers();
            let _serial = backward_lock();
            self.backward_locked(&seed)?
        };
        self.emit_backward_report(&seed, &report);
        Ok(report)
    }

    fn prepare_backward_seed(&self, seed: &Tensor) -> PureResult<Tensor> {
        if seed.shape() != self.shape() {
            return Err(TensorError::ShapeMismatch {
                left: seed.shape(),
                right: self.shape(),
            });
        }
        validate_finite_tensor("autograd_backward_seed", seed)?;
        seed.to_layout(Layout::RowMajor)
    }

    fn backward_locked(&self, seed: &Tensor) -> PureResult<AutogradBackwardReport> {
        let topology = self.topological_order();
        let local_gradients = self.local_gradients(&topology, seed, None)?;

        // Build every next value before mutating any node, preserving failure atomicity.
        let mut prepared = Vec::new();
        for node in &topology {
            if !node.requires_grad() {
                continue;
            }
            let Some(delta) = local_gradients.get(&node.id()) else {
                continue;
            };
            let next = match node.gradient_locked() {
                Some(existing) => existing.add(delta)?,
                None => delta.clone(),
            };
            validate_finite_tensor("autograd_committed_gradient", &next)?;
            prepared.push((node.clone(), next.into_snapshot()));
        }

        for (node, gradient) in &prepared {
            *lock_gradient(&node.node.gradient) = Some(gradient.clone());
        }

        let graph = self.graph_summary();
        let leaf_gradient_count = prepared
            .iter()
            .filter(|(node, _)| matches!(node.node.operation, AutogradOperation::Leaf))
            .count();
        let report = AutogradBackwardReport {
            graph,
            gradient_node_count: prepared.len(),
            leaf_gradient_count,
            seed_l2: stable_l2(seed),
        };
        Ok(report)
    }

    fn local_gradients(
        &self,
        topology: &[AutogradTensor],
        seed: &Tensor,
        target: Option<u64>,
    ) -> PureResult<HashMap<u64, Tensor>> {
        // A single-input VJP only needs paths from that input to the
        // output. A sibling derivative can be out of range even when the
        // requested derivative is small. Full backward still checks both.
        let paths = target.map(|input| {
            let mut paths = HashSet::from([input]);
            for node in topology {
                if node
                    .node
                    .operation
                    .parents()
                    .iter()
                    .any(|p| paths.contains(&p.id()))
                {
                    paths.insert(node.id());
                }
            }
            paths
        });
        let needed = |node: &AutogradTensor| {
            node.requires_grad() && paths.as_ref().is_none_or(|p| p.contains(&node.id()))
        };
        let mut local_gradients = HashMap::<u64, Tensor>::new();
        if target == Some(self.id()) {
            local_gradients.insert(self.id(), seed.clone());
            return Ok(local_gradients);
        }
        if !needed(self) {
            return Ok(local_gradients);
        }
        let mut relay = relay::RelayEdges::new(topology);
        if !relay.accumulate(self, seed)? {
            local_gradients.insert(self.id(), seed.clone());
        }

        for node in topology.iter().rev() {
            if !needed(node) {
                continue;
            }
            if relay.visit(node, target, &needed, &mut local_gradients)? {
                continue;
            }
            if target != Some(node.id()) {
                if let Some(upstream) = local_gradients.get(&node.id()).cloned() {
                    for (parent, gradient) in node
                        .node
                        .operation
                        .backward(&upstream, &mut relay, &needed)?
                    {
                        if needed(&parent) && !relay.accumulate(&parent, &gradient)? {
                            accumulate_gradient(&mut local_gradients, &parent, gradient)?;
                        }
                    }
                }
            }
        }
        Ok(local_gradients)
    }

    fn emit_backward_report(&self, seed: &Tensor, report: &AutogradBackwardReport) {
        crate::emit_tensor_op(
            "autograd_backward",
            &[seed.shape().0, seed.shape().1],
            &[self.shape().0, self.shape().1],
        );
        crate::emit_tensor_op_meta("autograd_backward", || report.contract_payload());
    }

    pub fn graph_summary(&self) -> AutogradGraphSummary {
        let mut summary = AutogradGraphSummary::default();
        let mut depths = HashMap::<u64, usize>::new();
        let mut stack = vec![(self.clone(), 0usize)];
        while let Some((node, depth)) = stack.pop() {
            if depths.get(&node.id()).is_some_and(|seen| *seen >= depth) {
                continue;
            }
            let first_visit = depths.insert(node.id(), depth).is_none();
            if first_visit {
                summary.node_count += 1;
                if matches!(node.node.operation, AutogradOperation::Leaf) {
                    summary.leaf_count += 1;
                    if node.requires_grad() {
                        summary.trainable_leaf_count += 1;
                    }
                } else {
                    summary.operation_count += 1;
                }
            }
            summary.max_depth = summary.max_depth.max(depth);
            for parent in node.node.operation.parents() {
                stack.push((parent, depth.saturating_add(1)));
            }
        }
        summary
    }

    fn topological_order(&self) -> Vec<AutogradTensor> {
        let mut topology = Vec::new();
        let mut visited = HashSet::<u64>::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                topology.push(node);
                continue;
            }
            if !visited.insert(node.id()) {
                continue;
            }
            stack.push((node.clone(), true));
            let mut parents = node.node.operation.parents();
            parents.reverse();
            for parent in parents {
                stack.push((parent, false));
            }
        }
        topology
    }

    fn gradient_locked(&self) -> Option<Tensor> {
        lock_gradient(&self.node.gradient).clone()
    }
}

fn accumulate_gradient(
    gradients: &mut HashMap<u64, Tensor>,
    node: &AutogradTensor,
    gradient: Tensor,
) -> PureResult<()> {
    if gradient.shape() != node.shape() {
        return Err(TensorError::ShapeMismatch {
            left: gradient.shape(),
            right: node.shape(),
        });
    }
    validate_finite_tensor("autograd_backward_gradient", &gradient)?;
    let gradient = if let Some(existing) = gradients.get(&node.id()) {
        let accumulated = existing.add(&gradient)?;
        validate_finite_tensor("autograd_backward_accumulation", &accumulated)?;
        accumulated
    } else {
        gradient
    };
    gradients.insert(node.id(), gradient);
    Ok(())
}

fn backward_lock() -> MutexGuard<'static, ()> {
    BACKWARD_SERIALIZER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_gradient(gradient: &Mutex<Option<Tensor>>) -> MutexGuard<'_, Option<Tensor>> {
    gradient
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn scalar_value(tensor: &Tensor, label: &'static str) -> PureResult<f32> {
    if tensor.shape() != (1, 1) {
        return Err(TensorError::NonScalarBackward {
            rows: tensor.shape().0,
            cols: tensor.shape().1,
        });
    }
    let value = tensor.data()[0];
    if !value.is_finite() {
        return Err(TensorError::NonFiniteValue { label, value });
    }
    Ok(value)
}

fn validate_finite_tensor(label: &'static str, tensor: &Tensor) -> PureResult<()> {
    if let Some(&value) = tensor.data().iter().find(|value| !value.is_finite()) {
        return Err(TensorError::NonFiniteValue { label, value });
    }
    Ok(())
}

fn stable_l2(tensor: &Tensor) -> f32 {
    tensor
        .data()
        .iter()
        .map(|&value| {
            let value = value as f64;
            value * value
        })
        .sum::<f64>()
        .sqrt()
        .min(f32::MAX as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn tensor(rows: usize, cols: usize, values: Vec<f32>) -> Tensor {
        Tensor::from_vec(rows, cols, values).expect("valid test tensor")
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "gradient mismatch at {index}: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn scalar_objective_captures_row_major_derivative_once_and_obeys_upstream() {
        let x = AutogradTensor::variable(tensor(2, 2, vec![1., 2., 3., 4.])).unwrap();
        let mut calls = 0;
        let loss = x
            .scalar_objective(|value| {
                calls += 1;
                Ok((15., value.to_layout(Layout::ColMajor)?))
            })
            .unwrap();
        assert_eq!(loss.operation_name(), "scalar_objective");
        assert_eq!(loss.value().data(), &[15.]);
        let both = loss.add(&x.sum().unwrap()).unwrap();
        both.backward_with_grad(&tensor(1, 1, vec![-2.])).unwrap();
        loss.backward().unwrap();
        assert_eq!(calls, 1);
        assert_eq!(x.grad().unwrap().data(), &[-3., -4., -5., -6.]);
        let constant = AutogradTensor::constant(x.value().clone()).unwrap();
        let objective = constant.scalar_objective(|v| Ok((10., v.clone()))).unwrap();
        assert!(!objective.requires_grad());
        assert_eq!(objective.operation_name(), "leaf");
    }

    #[test]
    fn scalar_objective_rejects_bad_derivatives_and_never_partially_commits() {
        let x = AutogradTensor::variable(tensor(1, 2, vec![2., 3.])).unwrap();
        assert!(matches!(
            x.scalar_objective(|v| Ok((0., v.transpose()))),
            Err(TensorError::ShapeMismatch { .. })
        ));
        assert!(x.scalar_objective(|v| Ok((f32::NAN, v.clone()))).is_err());
        assert!(x
            .scalar_objective(|_| Ok((0., tensor(1, 2, vec![f32::INFINITY, 0.]))))
            .is_err());
        x.sum().unwrap().backward().unwrap();
        let loss = x
            .scalar_objective(|_| Ok((0., tensor(1, 2, vec![0., f32::MAX]))))
            .unwrap();
        assert!(loss.backward_with_grad(&tensor(1, 1, vec![2.])).is_err());
        assert!(loss.grad().is_none());
        assert_eq!(x.grad().unwrap().data(), &[1., 1.]);
    }

    #[test]
    fn backward_requires_explicit_seed_for_non_scalar_output() {
        let variable = AutogradTensor::variable(tensor(1, 2, vec![1.0, 2.0])).unwrap();
        let error = variable.backward().unwrap_err();
        assert_eq!(error, TensorError::NonScalarBackward { rows: 1, cols: 2 });
        assert!(variable.grad().is_none());
    }

    #[test]
    fn branching_graph_accumulates_every_path_once() {
        let variable = AutogradTensor::variable(tensor(1, 3, vec![-2.0, 0.5, 3.0])).unwrap();
        let square = variable.hadamard(&variable).unwrap();
        let linear = variable.scale(3.0).unwrap();
        let loss = square.add(&linear).unwrap().sum().unwrap();

        let report = loss.backward().unwrap();

        assert_close(variable.grad().unwrap().data(), &[-1.0, 4.0, 9.0], 1e-6);
        assert_eq!(report.graph.trainable_leaf_count, 1);
        assert_eq!(report.leaf_gradient_count, 1);
    }

    #[test]
    fn prepacked_matmul_retains_nonleaf_source_and_reused_gradients() {
        let lhs =
            AutogradTensor::variable(tensor(2, 3, vec![1.0, 2.0, -1.0, 0.5, -2.0, 3.0])).unwrap();
        let base =
            AutogradTensor::variable(tensor(3, 2, vec![2.0, -1.0, 0.0, 3.0, 1.5, 2.0])).unwrap();
        let rhs = base.scale(0.5).unwrap();
        let packed = rhs.prepack_rhs().unwrap();
        assert_eq!(packed.source_id(), rhs.id());
        assert_eq!(packed.shape(), (3, 2));
        assert!(packed.requires_grad());
        assert_eq!(
            packed.clone().packed.as_slice().as_ptr(),
            packed.packed.as_slice().as_ptr()
        );
        let expected = lhs.matmul(&rhs).unwrap();
        let first = lhs.matmul_prepacked(&packed).unwrap();
        let second = lhs.matmul_prepacked(&packed).unwrap();
        assert_eq!(first.operation_name(), "matmul");
        assert_close(first.value().data(), expected.value().data(), 1e-6);
        let report = first
            .add(&second)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        assert_eq!(report.leaf_gradient_count, 2);
        assert_close(
            lhs.grad().unwrap().data(),
            &[1.0, 3.0, 3.5, 1.0, 3.0, 3.5],
            1e-6,
        );
        assert_close(
            base.grad().unwrap().data(),
            &[1.5, 1.5, 0.0, 0.0, 2.0, 2.0],
            1e-6,
        );
    }

    #[test]
    fn prepacked_matmul_handles_shared_leaf_empty_and_invalid_shapes() {
        let x = AutogradTensor::variable(tensor(1, 1, vec![2.0])).unwrap();
        let packed = x.prepack_rhs().unwrap();
        x.matmul_prepacked(&packed).unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().data(), &[4.0]);
        let invalid = AutogradTensor::constant(tensor(1, 2, vec![1.0, 2.0])).unwrap();
        assert!(invalid.matmul_prepacked(&packed).is_err());
        assert_eq!(x.grad().unwrap().data(), &[4.0]);
        for (rows, inner, cols) in [(0, 3, 2), (2, 0, 3), (2, 3, 0)] {
            let lhs = AutogradTensor::variable(Tensor::zeros(rows, inner).unwrap()).unwrap();
            let rhs = AutogradTensor::variable(Tensor::zeros(inner, cols).unwrap()).unwrap();
            let output = lhs.matmul_prepacked(&rhs.prepack_rhs().unwrap()).unwrap();
            assert_eq!(output.shape(), (rows, cols));
            output.sum().unwrap().backward().unwrap();
            assert_eq!(lhs.grad().unwrap().shape(), (rows, inner));
            assert_eq!(rhs.grad().unwrap().shape(), (inner, cols));
        }
    }

    #[test]
    fn prepacked_matmul_is_an_explicit_optimizer_snapshot() {
        let x = AutogradTensor::constant(tensor(1, 1, vec![2.0])).unwrap();
        let weight = AutogradTensor::variable(tensor(1, 1, vec![3.0])).unwrap();
        let packed = weight.prepack_rhs().unwrap();
        let mut optimizer = AutogradSgd::new(vec![weight.clone()], 0.5).unwrap();
        x.matmul_prepacked(&packed).unwrap().backward().unwrap();
        optimizer.step().unwrap();
        let updated = optimizer.parameter(0).unwrap();
        let refreshed = updated.prepack_rhs().unwrap();
        assert_ne!(packed.source_id(), refreshed.source_id());
        assert_eq!(x.matmul_prepacked(&packed).unwrap().value().data(), &[6.0]);
        let output = x.matmul_prepacked(&refreshed).unwrap();
        assert_eq!(output.value().data(), &[4.0]);
        output.backward().unwrap();
        assert_eq!(weight.grad().unwrap().data(), &[2.0]);
        assert_eq!(updated.grad().unwrap().data(), &[2.0]);
    }

    #[test]
    fn constant_matmul_factor_never_receives_an_overflowing_unused_gradient() {
        let x = AutogradTensor::variable(tensor(2, 1, vec![1., 1.])).unwrap();
        let rhs = AutogradTensor::constant(tensor(1, 1, vec![0.25])).unwrap();
        let seed = tensor(2, 1, vec![3e38; 2]);
        let y = x.matmul(&rhs).unwrap();
        y.backward_with_grad(&seed).unwrap();
        assert_eq!(x.grad().unwrap().data(), &[7.5e37; 2]);
        assert!(rhs.grad().is_none());
    }

    #[test]
    fn matmul_backward_matches_closed_form() {
        let lhs =
            AutogradTensor::variable(tensor(2, 3, vec![1.0, 2.0, -1.0, 0.5, -2.0, 3.0])).unwrap();
        let rhs =
            AutogradTensor::variable(tensor(3, 2, vec![2.0, -1.0, 0.0, 3.0, 1.5, 2.0])).unwrap();
        let loss = lhs.matmul(&rhs).unwrap().sum().unwrap();

        loss.backward().unwrap();

        assert_close(
            lhs.grad().unwrap().data(),
            &[1.0, 3.0, 3.5, 1.0, 3.0, 3.5],
            1e-6,
        );
        assert_close(
            rhs.grad().unwrap().data(),
            &[1.5, 1.5, 0.0, 0.0, 2.0, 2.0],
            1e-6,
        );
    }

    #[test]
    fn repeated_backward_accumulates_and_graph_zeroing_clears() {
        let variable = AutogradTensor::variable(tensor(1, 2, vec![2.0, -4.0])).unwrap();
        let loss = variable.hadamard(&variable).unwrap().mean().unwrap();
        loss.backward().unwrap();
        loss.backward().unwrap();
        assert_close(variable.grad().unwrap().data(), &[4.0, -8.0], 1e-6);

        loss.zero_grad_graph();
        assert!(variable.grad().is_none());
        assert!(loss.grad().is_none());
    }

    #[test]
    fn backward_failure_does_not_commit_partial_gradients() {
        let variable = AutogradTensor::variable(tensor(1, 1, vec![1e-38])).unwrap();
        let output = variable.scale(f32::MAX).unwrap();
        let seed = tensor(1, 1, vec![2.0]);

        let error = output.backward_with_grad(&seed).unwrap_err();

        assert!(matches!(error, TensorError::NonFiniteValue { .. }));
        assert!(variable.grad().is_none());
        assert!(output.grad().is_none());
    }

    #[test]
    fn mean_squared_error_matches_finite_difference() {
        let prediction_values = vec![0.5, -0.25, 1.5];
        let target_values = vec![0.1, 0.5, -0.5];
        let prediction = AutogradTensor::variable(tensor(1, 3, prediction_values.clone())).unwrap();
        let target = AutogradTensor::constant(tensor(1, 3, target_values.clone())).unwrap();
        let loss = prediction.mean_squared_error(&target).unwrap();
        loss.backward().unwrap();
        let gradient = prediction.grad().unwrap();

        let epsilon = 1e-3;
        let mut finite_difference = Vec::new();
        for index in 0..prediction_values.len() {
            let mut plus = prediction_values.clone();
            let mut minus = prediction_values.clone();
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let objective = |values: &[f32]| {
                values
                    .iter()
                    .zip(&target_values)
                    .map(|(prediction, target)| (prediction - target).powi(2))
                    .sum::<f32>()
                    / values.len() as f32
            };
            finite_difference.push((objective(&plus) - objective(&minus)) / (2.0 * epsilon));
        }
        assert_close(gradient.data(), &finite_difference, 2e-4);
    }

    #[test]
    fn vector_jacobian_product_is_side_effect_free() {
        let variable = AutogradTensor::variable(tensor(1, 2, vec![2.0, -3.0])).unwrap();
        let output = variable.hadamard(&variable).unwrap();
        let seed = tensor(1, 2, vec![0.5, -2.0]);

        let gradient = output.vector_jacobian_product(&variable, &seed).unwrap();

        assert_close(gradient.data(), &[2.0, 12.0], 1e-6);
        assert!(variable.grad().is_none());
        assert!(output.grad().is_none());
    }

    #[test]
    fn disconnected_vector_jacobian_product_is_zero_not_stale() {
        let connected = AutogradTensor::variable(tensor(1, 2, vec![1.0, -2.0])).unwrap();
        let output = connected.hadamard(&connected).unwrap();
        let disconnected = AutogradTensor::variable(tensor(1, 2, vec![4.0, 5.0])).unwrap();
        disconnected
            .scale(3.0)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();

        let gradient = output
            .vector_jacobian_product(&disconnected, &tensor(1, 2, vec![1.0, 1.0]))
            .unwrap();

        assert_eq!(gradient.data(), &[0.0, 0.0]);
        assert_eq!(disconnected.grad().unwrap().data(), &[3.0, 3.0]);
    }

    #[test]
    fn concurrent_backward_calls_accumulate_without_lost_updates() {
        let variable = AutogradTensor::variable(tensor(1, 2, vec![1.0, -2.0])).unwrap();
        let loss = variable.hadamard(&variable).unwrap().sum().unwrap();
        let mut threads = Vec::new();
        for _ in 0..4 {
            let loss = loss.clone();
            threads.push(std::thread::spawn(move || loss.backward().unwrap()));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_close(variable.grad().unwrap().data(), &[8.0, -16.0], 1e-6);
    }

    #[test]
    fn backward_emits_versioned_rust_owned_metadata() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));
        let variable = AutogradTensor::variable(tensor(1, 1, vec![2.0])).unwrap();
        variable.hadamard(&variable).unwrap().backward().unwrap();
        crate::set_thread_meta_observer(previous);

        let events = events.lock().unwrap();
        let event = events
            .iter()
            .find(|(name, _)| *name == "autograd_backward")
            .expect("autograd metadata event");
        assert_eq!(event.1["contract_version"], AUTOGRAD_CONTRACT_VERSION);
        assert_eq!(event.1["semantic_owner"], AUTOGRAD_SEMANTIC_OWNER);
        assert_eq!(event.1["trainable_leaf_count"], 1);
    }

    #[test]
    fn backward_observer_can_reenter_gradient_reads() {
        let variable = AutogradTensor::variable(tensor(1, 1, vec![2.0])).unwrap();
        let observed_gradient = Arc::new(Mutex::new(None));
        let captured_gradient = Arc::clone(&observed_gradient);
        let observed_variable = variable.clone();
        let previous = crate::set_thread_meta_observer(Some(Arc::new(move |event| {
            if event.op_name == "autograd_backward" {
                *captured_gradient.lock().unwrap() = observed_variable
                    .grad()
                    .map(|gradient| gradient.data().to_vec());
            }
        })));

        variable.hadamard(&variable).unwrap().backward().unwrap();
        crate::set_thread_meta_observer(previous);

        assert_eq!(*observed_gradient.lock().unwrap(), Some(vec![4.0]));
    }
}
