//! The decoder, attention and geometry graphs share the same queue boundaries.
//! Only native tests substitute split submissions; no runtime mode or fallback.
use st_backend_wgpu::{
    resident_tensor::ResidentTensor,
    resident_training::{
        graph::{GraphForward, ResidentGraphAutograd},
        TrainingError,
    },
};

pub(crate) trait GraphSubmission {
    fn bind(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
    ) -> Result<GraphForward, TrainingError>;

    fn residual(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
        branch: &ResidentTensor,
    ) -> Result<(GraphForward, ResidentTensor), TrainingError>;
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

    fn residual(
        &mut self,
        graph: &mut ResidentGraphAutograd,
        input: &ResidentTensor,
        branch: &ResidentTensor,
    ) -> Result<(GraphForward, ResidentTensor), TrainingError> {
        graph.forward_residual(input, branch)
    }
}
