//! One ordered submission for the four reusable graphs in a residual attention block.
use super::*;
use crate::resident_tensor::attention::AttentionSpec;

/// The four workspaces must be distinct, with parameter bindings already installed.
pub struct ResidualAttentionGraphs<'a> {
    pub pre: &'a mut ResidentGraphAutograd,
    pub qkv: &'a mut ResidentGraphAutograd,
    pub projection: &'a mut ResidentGraphAutograd,
    pub feed: &'a mut ResidentGraphAutograd,
}

/// The graph tapes cover their respective stages, not the two residual additions
/// or attention itself. The head views share the owning QKV prediction.
pub struct ResidualAttentionPass {
    pub pre: GraphForward,
    pub qkv: GraphForward,
    pub heads: [ResidentTensor; 3],
    pub merged: ResidentTensor,
    pub projection: GraphForward,
    pub feed: GraphForward,
    pub prediction: ResidentTensor,
}

impl ResidualAttentionGraphs<'_> {
    /// Submit pre, QKV, attention, output projection and the feed residual pair
    /// together. A preparation error drops the encoder and leaves all four
    /// previous tapes current. Numerical validity still requires a guarded read.
    pub fn forward(
        self,
        input: &ResidentTensor,
        spec: AttentionSpec,
        z_bias: Option<&ResidentTensor>,
        pair_bias: Option<&ResidentTensor>,
    ) -> Result<ResidualAttentionPass, TrainingError> {
        let [batch, _, time, _] = spec.query_shape();
        if !matches!(input.layout().shape(), [b, t, _] if (*b, *t) == (batch, time)) {
            return Err(DenseError::InvalidLayout.into());
        }
        let pre_generation = self.pre.next_input_generation(input)?;
        let pre_submission = self.pre.next_submission()?;
        let mut encoder = input
            .device()
            .runtime()
            .context()
            .device()
            .create_command_encoder(&Default::default());
        let bound = input.contiguous_into(&mut encoder)?;
        let pre = self.pre.encode_forward(&mut encoder, Some(&bound))?;

        let qkv_generation = self.qkv.next_input_generation(&pre)?;
        let qkv_submission = self.qkv.next_submission()?;
        let qkv = self.qkv.encode_forward(&mut encoder, Some(&pre))?;
        let heads = qkv.self_attention_heads(spec)?;
        let merged =
            ResidentTensor::merged_attention_into(&mut encoder, &heads, spec, z_bias, pair_bias)?;

        // The tail performs the only submit. Until it returns successfully,
        // both earlier predictions are private to this unsubmitted encoder.
        let (projection, feed, prediction) =
            self.feed
                .submit_projected_residual(encoder, input, self.projection, &merged)?;
        let qkv = self
            .qkv
            .record_forward(qkv_submission, qkv, Some((qkv_generation, pre.clone())));
        let pre = self
            .pre
            .record_forward(pre_submission, pre, Some((pre_generation, bound)));
        Ok(ResidualAttentionPass {
            pre,
            qkv,
            heads,
            merged,
            projection,
            feed,
            prediction,
        })
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
