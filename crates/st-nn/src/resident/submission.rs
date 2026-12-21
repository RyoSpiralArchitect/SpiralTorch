//! The decoder, attention and geometry graphs share the same queue boundaries.
//! Only native tests substitute split submissions; no runtime mode or fallback.
use st_backend_wgpu::{
    resident_tensor::{attention::AttentionSpec, ResidentTensor, TensorError},
    resident_training::{
        graph::{
            GraphForward, ResidentGraphAutograd, ResidualAttentionGraphs, ResidualAttentionPass,
        },
        TrainingError,
    },
};

pub(crate) trait GraphSubmission {
    // Both geometry and block zero can see the same bad sum. Checking that
    // their inputs agree would not check the store that produced it.
    fn embedding_sum(
        &mut self,
        token: &ResidentTensor,
        position: &ResidentTensor,
    ) -> Result<ResidentTensor, TensorError> {
        token.residual_add(position)
    }

    fn bind(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError>;

    fn block(
        &mut self,
        graphs: ResidualAttentionGraphs<'_>,
        input: &ResidentTensor,
        spec: AttentionSpec,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<ResidualAttentionPass, TrainingError>;
}

pub(crate) struct Joined;

impl GraphSubmission for Joined {
    fn bind(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError> {
        graph.forward_with_input(input)
    }

    fn block(
        &mut self,
        graphs: ResidualAttentionGraphs<'_>,
        input: &ResidentTensor,
        spec: AttentionSpec,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<ResidualAttentionPass, TrainingError> {
        graphs.forward(input, spec, z_bias, pair_bias)
    }
}
