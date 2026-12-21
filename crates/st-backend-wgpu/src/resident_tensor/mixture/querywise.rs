//! Query-local routing reuses the checked wide-reduction mixture kernels.
use super::*;

#[derive(Clone, Debug)]
pub struct ResidentQuerywiseMixture {
    spec: QuerywiseMixtureSpec,
    grouped: ResidentHeadwiseMixture,
    output: ResidentTensor,
    weights: ResidentTensor,
}

#[derive(Clone, Debug)]
pub struct ResidentQuerywiseMixtureVjp {
    components: ResidentTensor,
    logits: ResidentTensor,
}

impl ResidentQuerywiseMixtureVjp {
    pub fn components(&self) -> &ResidentTensor {
        &self.components
    }
    pub fn logits(&self) -> &ResidentTensor {
        &self.logits
    }

    /// [B,Q,H*K] cotangent for the linear router. This is a view when
    /// forward used querywise_mixture_from_projection.
    pub fn projection_gradient(&self) -> Result<ResidentTensor, TensorError> {
        let shape = self.logits.layout.shape();
        self.logits.permute(&[0, 2, 1, 3])?.contiguous()?.reshape(&[
            shape[0],
            shape[2],
            shape[1] * shape[3],
        ])
    }
}

impl ResidentTensor {
    /// Mix [B,H,Q,S,K] components with [B,H,Q,K] logits, yielding [B,H,Q,S].
    /// Values and VJPs stay resident. No causal mask or claim about causal
    /// logit provenance is implicit; the attention/router producer owns both.
    pub fn querywise_mixture(
        &self,
        logits: &Self,
    ) -> Result<ResidentQuerywiseMixture, TensorError> {
        self.mix_queries(logits, false)
    }

    /// Mix [B,H,Q,S,K] directly from a [B,Q,H*K] linear projection.
    /// A contiguous, zero-offset projection needs no packing kernel. Weights
    /// and logit gradients retain logical [B,H,Q,K] axes; the latter is a
    /// transposed view onto the projection-order derivative.
    pub fn querywise_mixture_from_projection(
        &self,
        projection: &Self,
    ) -> Result<ResidentQuerywiseMixture, TensorError> {
        self.mix_queries(projection, true)
    }

    fn mix_queries(
        &self,
        logits: &Self,
        projected: bool,
    ) -> Result<ResidentQuerywiseMixture, TensorError> {
        let shape = <[usize; 5]>::try_from(self.layout.shape()).map_err(|_| MixtureError::Shape)?;
        let spec = QuerywiseMixtureSpec::new(shape)?;
        let [batch, heads, queries, keys, _] = shape;
        let plan = if projected {
            if logits.layout.shape() != spec.projection_shape() {
                return Err(MixtureError::Length.into());
            }
            MixturePlan::Projection(spec)
        } else {
            if logits.layout.shape() != spec.logits_shape() {
                return Err(MixtureError::Length.into());
            }
            MixturePlan::Grouped(spec.grouped_spec())
        };
        let grouped = self.mixture_with_dispatch(logits, plan, issue)?;
        let output = grouped.output().reshape(&[batch, heads, queries, keys])?;
        let weights = grouped.weights().reshape(&spec.logits_shape())?;
        Ok(ResidentQuerywiseMixture {
            spec,
            grouped,
            output,
            weights,
        })
    }
}

impl ResidentQuerywiseMixture {
    pub fn output(&self) -> &ResidentTensor {
        &self.output
    }
    pub fn weights(&self) -> &ResidentTensor {
        &self.weights
    }
    /// Component derivatives retain all five axes; logit derivatives reduce
    /// over keys only and retain batch/head/query identity.
    pub fn backward(
        &self,
        seed: &ResidentTensor,
    ) -> Result<ResidentQuerywiseMixtureVjp, TensorError> {
        if seed.layout.shape() != self.output.layout.shape() {
            return Err(MixtureError::Length.into());
        }
        let grouped = self.grouped.backward_with_dispatch(seed, issue)?;
        let [batch, heads, queries, _, count] = self.spec.shape();
        let logits = match self.grouped.plan {
            MixturePlan::Grouped(_) => grouped.logits().reshape(&self.spec.logits_shape())?,
            MixturePlan::Projection(_) => grouped
                .logits()
                .reshape(&[batch, queries, heads, count])?
                .permute(&[0, 2, 1, 3])?,
        };
        Ok(ResidentQuerywiseMixtureVjp {
            components: grouped.components().reshape(&self.spec.shape())?,
            logits,
        })
    }
}
