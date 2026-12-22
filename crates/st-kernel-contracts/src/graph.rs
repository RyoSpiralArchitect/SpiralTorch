//! Validated sequential graph and parameter ownership shared by all clients.
use crate::{
    layout::{NdLayout, NdLayoutError},
    normalization::{validate_epsilon, LayerNormError, LayerNormShape},
    pointwise::{PointwiseChain, PointwiseError},
    topos_resonator::ToposResonatorKernel,
};
use thiserror::Error;

pub mod normalized_linear_trace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterRole {
    Weight,
    Bias,
    Gain,
    Gate,
}

impl ParameterRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Bias => "bias",
            Self::Gain => "gain",
            Self::Gate => "gate",
        }
    }
}

/// Exact is a mathematical VJP. ModuleCompatible retains the legacy row
/// average for Scaler gain and LayerNorm gain/bias, but not Linear or Topos gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphGradientPolicy {
    Exact,
    ModuleCompatible,
}

impl GraphGradientPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::ModuleCompatible => "module_compatible",
        }
    }
}

impl std::str::FromStr for GraphGradientPolicy {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "exact" => Ok(Self::Exact),
            "module_compatible" => Ok(Self::ModuleCompatible),
            _ => Err("gradient_policy must be 'exact' or 'module_compatible'"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GraphParameter {
    pub role: ParameterRole,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GraphStage {
    Linear {
        weight: usize,
        bias: usize,
        gelu: bool,
    },
    Pointwise {
        chain: PointwiseChain,
        parameters: Vec<usize>,
    },
    LayerNorm {
        gain: usize,
        bias: usize,
        epsilon: f32,
    },
    ToposResonator {
        gate: usize,
        kernel: ToposResonatorKernel,
        /// Bound the expanded activation, not just the trainable gate.
        max_volume: usize,
    },
}

impl GraphStage {
    /// Parameters consumed by one shape-preserving pointwise execution stage.
    pub fn pointwise_parameters(&self) -> Option<&[usize]> {
        match self {
            Self::Pointwise { parameters, .. } => Some(parameters),
            Self::ToposResonator { gate, .. } => Some(std::slice::from_ref(gate)),
            _ => None,
        }
    }
}

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("graph needs 1..=4096 stages and at most 8192 parameter slots")]
    Budget,
    #[error("graph input must be nonempty, contiguous, offset zero and rank >= 1")]
    Input,
    #[error("invalid graph parameter slot {0}")]
    Parameter(usize),
    #[error("invalid graph stage {0}")]
    Stage(usize),
    #[error("graph parameters must have exactly one owner; tying is not supported yet")]
    Ownership,
    #[error("graph shapes must fit the shared u32 address space")]
    AddressSpace,
    #[error(transparent)]
    Layout(#[from] NdLayoutError),
    #[error(transparent)]
    Pointwise(#[from] PointwiseError),
    #[error(transparent)]
    LayerNorm(#[from] LayerNormError),
    #[error(transparent)]
    Topos(#[from] crate::topos_resonator::ToposKernelError),
}

/// Construction validates all stages/values before a backend allocates resources.
#[derive(Clone, Debug)]
pub struct GraphDefinition {
    layouts: Vec<NdLayout>,
    stages: Vec<GraphStage>,
    parameters: Vec<GraphParameter>,
    owners: Vec<usize>,
}

fn portable(layout: &NdLayout) -> Result<(), GraphError> {
    for &n in layout
        .shape()
        .iter()
        .chain(layout.strides())
        .chain([&layout.len()])
    {
        u32::try_from(n).map_err(|_| GraphError::AddressSpace)?;
    }
    Ok(())
}

impl GraphDefinition {
    pub fn new(
        input: NdLayout,
        stages: Vec<GraphStage>,
        parameters: Vec<GraphParameter>,
    ) -> Result<Self, GraphError> {
        if input.is_empty() || input.rank() == 0 || !input.is_contiguous() || input.offset() != 0 {
            return Err(GraphError::Input);
        }
        if stages.is_empty() || stages.len() > 4096 || parameters.len() > 8192 {
            return Err(GraphError::Budget);
        }
        portable(&input)?;
        let mut parameter_layouts = Vec::new();
        for (id, p) in parameters.iter().enumerate() {
            let layout = NdLayout::contiguous(&p.shape)?;
            let rank = if p.role == ParameterRole::Weight {
                2
            } else {
                1
            };
            if layout.rank() != rank
                || layout.is_empty()
                || layout.len() != p.values.len()
                || p.values.iter().any(|v| !v.is_finite())
            {
                return Err(GraphError::Parameter(id));
            }
            portable(&layout)?;
            parameter_layouts.push(layout);
        }
        let mut owners = vec![usize::MAX; parameters.len()];
        let mut layouts = vec![input];
        for (index, stage) in stages.iter().enumerate() {
            let input = layouts.last().unwrap();
            let mut claim = |id: usize| -> Result<(), GraphError> {
                let owner = owners.get_mut(id).ok_or(GraphError::Parameter(id))?;
                if *owner != usize::MAX {
                    return Err(GraphError::Ownership);
                }
                *owner = index;
                Ok(())
            };
            let output = match stage {
                GraphStage::Linear { weight, bias, .. } => {
                    claim(*weight)?;
                    claim(*bias)?;
                    let w = &parameters[*weight];
                    let b = &parameters[*bias];
                    if w.role != ParameterRole::Weight
                        || b.role != ParameterRole::Bias
                        || w.shape[0] != *input.shape().last().unwrap()
                        || b.shape != [w.shape[1]]
                    {
                        return Err(GraphError::Stage(index));
                    }
                    let mut shape = input.shape().to_vec();
                    *shape.last_mut().unwrap() = w.shape[1];
                    NdLayout::contiguous(&shape)?
                }
                GraphStage::Pointwise {
                    chain,
                    parameters: ids,
                } => {
                    let mut operands = vec![input.clone()];
                    for &id in ids {
                        claim(id)?;
                        if parameters[id].role == ParameterRole::Gate {
                            return Err(GraphError::Stage(index));
                        }
                        operands.push(parameter_layouts[id].clone());
                    }
                    chain.validate_layouts(&operands)?;
                    input.clone()
                }
                GraphStage::LayerNorm {
                    gain,
                    bias,
                    epsilon,
                } => {
                    claim(*gain)?;
                    claim(*bias)?;
                    let g = &parameters[*gain];
                    let b = &parameters[*bias];
                    if g.role != ParameterRole::Gain
                        || b.role != ParameterRole::Bias
                        || b.shape != g.shape
                    {
                        return Err(GraphError::Stage(index));
                    }
                    validate_epsilon(*epsilon)?;
                    LayerNormShape::new(input.shape(), &g.shape)?;
                    input.clone()
                }
                GraphStage::ToposResonator {
                    gate, max_volume, ..
                } => {
                    claim(*gate)?;
                    let g = &parameters[*gate];
                    if g.role != ParameterRole::Gate
                        || g.shape != [*input.shape().last().unwrap()]
                        || *max_volume == 0
                        || input.len() > *max_volume
                    {
                        return Err(GraphError::Stage(index));
                    }
                    u32::try_from(*max_volume).map_err(|_| GraphError::AddressSpace)?;
                    input.clone()
                }
            };
            portable(&output)?;
            layouts.push(output);
        }
        if owners.contains(&usize::MAX) {
            return Err(GraphError::Ownership);
        }
        Ok(Self {
            layouts,
            stages,
            parameters,
            owners,
        })
    }
    pub fn input_layout(&self) -> &NdLayout {
        &self.layouts[0]
    }
    pub fn output_layout(&self) -> &NdLayout {
        self.layouts.last().unwrap()
    }
    pub fn layouts(&self) -> &[NdLayout] {
        &self.layouts
    }
    pub fn stages(&self) -> &[GraphStage] {
        &self.stages
    }
    pub fn parameters(&self) -> &[GraphParameter] {
        &self.parameters
    }
    pub fn parameter_owners(&self) -> &[usize] {
        &self.owners
    }

    /// Word counts in forward-capture order: forward guards, prediction guard,
    /// bound parameters, then the input and every lowered stage output.
    pub fn forward_diagnostic_lengths(&self) -> impl Iterator<Item = usize> + '_ {
        // Construction limits a graph to 4096 stages.
        [self.stages.len() + 4, 1]
            .into_iter()
            .chain(self.parameters.iter().map(|p| p.values.len()))
            .chain(self.layouts.iter().map(|layout| layout.len()))
    }

    /// Whether the module-compatible update averages this owned parameter over rows.
    /// `parameter` must be an existing parameter ID of this validated graph.
    pub fn module_compatible_row_average(&self, parameter: usize) -> bool {
        let role = self.parameters[parameter].role;
        match self.stages[self.owners[parameter]] {
            GraphStage::Linear { .. } => false,
            GraphStage::Pointwise { .. } => role == ParameterRole::Gain,
            GraphStage::LayerNorm { .. } => true,
            GraphStage::ToposResonator { .. } => false,
        }
    }

    /// Return a new graph with adjacent, composable pointwise stages joined.
    /// Parameter IDs, values, roles and operation order are unchanged. Stage IDs
    /// (including diagnostics and parameter owners) refer to the returned graph.
    ///
    /// A later rhs=0 references that stage's original activation, not this
    /// chain's input, so it is a hard boundary. Input/step budgets also leave a
    /// boundary intact; this never splits or downgrades an existing stage.
    pub fn fuse_pointwise(&self, max_inputs: usize) -> Result<Self, GraphError> {
        if !(1..=16).contains(&max_inputs) {
            return Err(PointwiseError::Budget.into());
        }
        let mut stages: Vec<GraphStage> = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            if let (
                Some(GraphStage::Pointwise {
                    chain: left,
                    parameters: left_ids,
                }),
                GraphStage::Pointwise {
                    chain: right,
                    parameters: right_ids,
                },
            ) = (stages.last_mut(), stage)
            {
                let offset = left_ids.len();
                let inputs = left.input_count() + right.input_count() - 1;
                if inputs <= max_inputs
                    && left.steps().len() + right.steps().len() <= 256
                    && right.steps().iter().all(|step| step.rhs != Some(0))
                {
                    let mut steps = left.steps().to_vec();
                    steps.extend(right.steps().iter().map(|step| {
                        crate::pointwise::PointwiseStep {
                            op: step.op,
                            rhs: step.rhs.map(|slot| slot + offset),
                        }
                    }));
                    *left = PointwiseChain::new(inputs, steps)?;
                    left_ids.extend_from_slice(right_ids);
                    continue;
                }
            }
            stages.push(stage.clone());
        }
        Self::new(self.input_layout().clone(), stages, self.parameters.clone())
    }

    pub fn with_values(&self, values: Vec<Vec<f32>>) -> Result<Self, GraphError> {
        if values.len() != self.parameters.len() {
            return Err(GraphError::Ownership);
        }
        let parameters = self
            .parameters
            .iter()
            .zip(values)
            .map(|(p, values)| GraphParameter {
                role: p.role,
                shape: p.shape.clone(),
                values,
            })
            .collect();
        Self::new(self.input_layout().clone(), self.stages.clone(), parameters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{elementwise::ElementwiseOp, pointwise::PointwiseStep};

    #[test]
    fn layer_norm_stage_validates_affine_ownership_shape_and_epsilon() {
        let input = NdLayout::contiguous(&[2, 3, 4]).unwrap();
        let gain = GraphParameter {
            role: ParameterRole::Gain,
            shape: vec![4],
            values: vec![1.; 4],
        };
        let bias = GraphParameter {
            role: ParameterRole::Bias,
            shape: vec![4],
            values: vec![0.; 4],
        };
        let stage = GraphStage::LayerNorm {
            gain: 0,
            bias: 1,
            epsilon: 1e-5,
        };
        let graph = GraphDefinition::new(
            input.clone(),
            vec![stage.clone()],
            vec![gain.clone(), bias.clone()],
        )
        .unwrap();
        assert_eq!(graph.output_layout(), &input);
        assert_eq!(graph.parameter_owners(), &[0, 0]);
        assert!(graph.forward_diagnostic_lengths().eq([5, 1, 4, 4, 24, 24]));
        assert!(graph.module_compatible_row_average(0));
        assert!(graph.module_compatible_row_average(1));
        assert!(matches!(
            GraphDefinition::new(
                input.clone(),
                vec![GraphStage::LayerNorm {
                    gain: 0,
                    bias: 1,
                    epsilon: f32::NAN,
                }],
                vec![gain.clone(), bias.clone()]
            ),
            Err(GraphError::LayerNorm(LayerNormError::Epsilon))
        ));
        assert!(GraphDefinition::new(
            input.clone(),
            vec![stage.clone()],
            vec![
                GraphParameter {
                    shape: vec![3],
                    values: vec![1.; 3],
                    ..gain.clone()
                },
                bias.clone()
            ]
        )
        .is_err());
        assert!(GraphDefinition::new(
            input.clone(),
            vec![stage.clone()],
            vec![bias.clone(), gain.clone()]
        )
        .is_err());
        assert!(GraphDefinition::new(input, vec![stage.clone(), stage], vec![gain, bias]).is_err());
    }

    #[test]
    fn module_row_average_depends_on_the_owner_stage() {
        let linear = GraphDefinition::new(
            NdLayout::contiguous(&[2, 3]).unwrap(),
            vec![GraphStage::Linear {
                weight: 0,
                bias: 1,
                gelu: false,
            }],
            vec![
                GraphParameter {
                    role: ParameterRole::Weight,
                    shape: vec![3, 2],
                    values: vec![1.; 6],
                },
                GraphParameter {
                    role: ParameterRole::Bias,
                    shape: vec![2],
                    values: vec![0.; 2],
                },
            ],
        )
        .unwrap();
        assert!(!linear.module_compatible_row_average(0));
        assert!(!linear.module_compatible_row_average(1));
        let pointwise = graph(
            vec![pointwise(vec![0], &[(ElementwiseOp::Multiply, Some(1))])],
            &[1.],
        );
        assert!(pointwise.module_compatible_row_average(0));
    }

    fn pointwise(ids: Vec<usize>, steps: &[(ElementwiseOp, Option<usize>)]) -> GraphStage {
        GraphStage::Pointwise {
            chain: PointwiseChain::new(
                ids.len() + 1,
                steps
                    .iter()
                    .map(|&(op, rhs)| PointwiseStep { op, rhs })
                    .collect(),
            )
            .unwrap(),
            parameters: ids,
        }
    }

    fn graph(stages: Vec<GraphStage>, gains: &[f32]) -> GraphDefinition {
        GraphDefinition::new(
            NdLayout::contiguous(&[2, 3, 1]).unwrap(),
            stages,
            gains
                .iter()
                .map(|&value| GraphParameter {
                    role: ParameterRole::Gain,
                    shape: vec![1],
                    values: vec![value],
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn fusion_rebases_rhs_and_preserves_parameter_ids_and_reverse_chain() {
        use ElementwiseOp::{Add, Multiply, Relu};
        let source = graph(
            vec![
                pointwise(
                    vec![1],
                    &[(Multiply, Some(1)), (Add, Some(0)), (Relu, None)],
                ),
                pointwise(vec![0], &[(Multiply, Some(1)), (Add, Some(1))]),
            ],
            &[0.75, -0.25],
        );
        let fused = source.fuse_pointwise(3).unwrap();
        assert_eq!(source.stages().len(), 2);
        assert_eq!(fused.stages().len(), 1);
        assert_eq!(source.parameter_owners(), &[1, 0]);
        assert_eq!(fused.parameter_owners(), &[0, 0]);
        for (a, b) in source.parameters().iter().zip(fused.parameters()) {
            assert_eq!((a.role, &a.shape, &a.values), (b.role, &b.shape, &b.values));
        }
        let GraphStage::Pointwise { chain, parameters } = &fused.stages()[0] else {
            panic!()
        };
        assert_eq!(parameters, &[1, 0]);
        assert_eq!(chain.steps()[3].rhs, Some(2));
        assert_eq!(chain.steps()[4].rhs, Some(2));
        let GraphStage::Pointwise { chain: left, .. } = &source.stages()[0] else {
            panic!()
        };
        let GraphStage::Pointwise { chain: right, .. } = &source.stages()[1] else {
            panic!()
        };
        for x in [-3_f32, -1e-10, -0., 0., 1e-10, 2., 11.] {
            let intermediate = (x * -0.25 + x).max(0.);
            for cotangent in [-2., 0., 0.375] {
                let rhs = right.vjp_scalar(&[intermediate, 0.75], cotangent).unwrap();
                let lhs = left.vjp_scalar(&[x, -0.25], rhs[0]).unwrap();
                assert_eq!(
                    chain.vjp_scalar(&[x, -0.25, 0.75], cotangent).unwrap(),
                    vec![lhs[0], lhs[1], rhs[1]]
                );
            }
        }
        let again = fused.fuse_pointwise(3).unwrap();
        let GraphStage::Pointwise { chain: again, .. } = &again.stages()[0] else {
            panic!()
        };
        assert_eq!(chain.steps(), again.steps());
    }

    #[test]
    fn fusion_preserves_residual_and_resource_boundaries() {
        use ElementwiseOp::{Add, Multiply, Relu};
        let source = graph(
            vec![
                pointwise(vec![0], &[(Multiply, Some(1))]),
                pointwise(vec![], &[(Add, Some(0)), (Relu, None)]),
                pointwise(vec![1], &[(Multiply, Some(1))]),
                pointwise(vec![2], &[(Multiply, Some(1))]),
            ],
            &[2., 3., 4.],
        );
        let fused = source.fuse_pointwise(2).unwrap();
        assert_eq!(fused.stages().len(), 3);
        let GraphStage::Pointwise { chain, parameters } = &fused.stages()[1] else {
            panic!()
        };
        assert_eq!(parameters, &[1]);
        assert_eq!(chain.steps().len(), 3);
        assert_eq!(chain.steps()[0].rhs, Some(0));
        assert!(source.fuse_pointwise(0).is_err());
        assert!(source.fuse_pointwise(17).is_err());
        let long = graph(
            vec![
                pointwise(vec![], &vec![(Relu, None); 256]),
                pointwise(vec![], &[(Relu, None)]),
            ],
            &[],
        );
        assert_eq!(long.fuse_pointwise(3).unwrap().stages().len(), 2);
    }

    #[test]
    fn fusion_keeps_forward_and_adjoint_overflow_checks_before_masking() {
        use ElementwiseOp::{Multiply, Relu};
        for (x, gains, cotangent) in [(-2., vec![f32::MAX], 1.), (0., vec![0., f32::MAX], 2.)] {
            let mut stages: Vec<_> = gains
                .iter()
                .enumerate()
                .map(|(id, _)| pointwise(vec![id], &[(Multiply, Some(1))]))
                .collect();
            if x != 0. {
                stages.push(pointwise(vec![], &[(Relu, None)]));
            }
            // A zero gain can mask an overflowing adjoint; neither forward nor
            // reverse intermediates may lose their original finite checks.
            let fused = graph(stages, &gains).fuse_pointwise(3).unwrap();
            let GraphStage::Pointwise { chain, .. } = &fused.stages()[0] else {
                panic!()
            };
            let inputs: Vec<_> = std::iter::once(x).chain(gains).collect();
            assert!(matches!(
                chain.vjp_scalar(&inputs, cotangent),
                Err(PointwiseError::NonFinite)
            ));
        }
    }

    #[test]
    fn client_names_are_canonical_and_policy_is_explicit() {
        for policy in [
            GraphGradientPolicy::Exact,
            GraphGradientPolicy::ModuleCompatible,
        ] {
            assert_eq!(policy.as_str().parse(), Ok(policy));
        }
        for invalid in ["", "auto", "EXACT", " exact", "exact ", "module-compatible"] {
            assert!(invalid.parse::<GraphGradientPolicy>().is_err());
        }
        assert_eq!(ParameterRole::Weight.as_str(), "weight");
        assert_eq!(ParameterRole::Bias.as_str(), "bias");
        assert_eq!(ParameterRole::Gain.as_str(), "gain");
    }
    fn scaler() -> GraphStage {
        GraphStage::Pointwise {
            chain: PointwiseChain::new(
                2,
                vec![PointwiseStep {
                    op: ElementwiseOp::Multiply,
                    rhs: Some(1),
                }],
            )
            .unwrap(),
            parameters: vec![0],
        }
    }
    #[test]
    fn graph_owns_all_parameters_and_validates_before_allocation() {
        let shape = NdLayout::contiguous(&[2, 3, 4]).unwrap();
        let gain = GraphParameter {
            role: ParameterRole::Gain,
            shape: vec![4],
            values: vec![1.; 4],
        };
        let graph =
            GraphDefinition::new(shape.clone(), vec![scaler()], vec![gain.clone()]).unwrap();
        assert_eq!(graph.output_layout().shape(), &[2, 3, 4]);
        assert_eq!(graph.parameter_owners(), &[0]);
        assert!(
            GraphDefinition::new(shape.clone(), vec![scaler(), scaler()], vec![gain.clone()])
                .is_err()
        );
        assert!(
            GraphDefinition::new(shape.clone(), vec![scaler()], vec![gain.clone(), gain]).is_err()
        );
        assert!(graph.with_values(vec![vec![f32::NAN; 4]]).is_err());
        assert!(graph.with_values(vec![vec![1.; 3]]).is_err());
        assert_eq!(
            graph.with_values(vec![vec![2.; 4]]).unwrap().parameters()[0].values,
            vec![2.; 4]
        );
    }
}
