//! A shared cue plus a route-conditioned displacement, both in the history's input space.
use super::*;
use crate::causal_lm::paired_token_gap;
mod contrast;
mod margin;
mod site;
pub use contrast::CausalLmNormalizedRoleContrast;
pub use margin::CausalLmRoleMarginProposal;
pub use site::{CausalLmRoleMarginGradient, CausalLmRoleSite};

#[derive(Debug, Serialize)]
pub struct CausalLmRoleCueGradient<S> {
    pub score: S,
    pub shared_gradient: Vec<f32>,
    pub role_gradient: Vec<f32>,
}

impl<S> CausalLmRoleCueGradient<S> {
    fn collect(score: S, lanes: impl Iterator<Item = (f64, f64)>) -> CausalLmResult<Self> {
        let (shared_gradient, role_gradient): (Vec<_>, Vec<_>) =
            lanes.map(|(b, d)| (b as f32, d as f32)).unzip();
        if !shared_gradient
            .iter()
            .chain(&role_gradient)
            .all(|x| x.is_finite())
        {
            return Err("role cue gradient exceeds finite f32".into());
        }
        Ok(Self {
            score,
            shared_gradient,
            role_gradient,
        })
    }
}

impl NativeCausalLmKeyedReadout {
    fn role_route(&self) -> CausalLmResult<CausalLmPreparedCueRoute> {
        self.route
            .ok_or_else(|| "role cues require a token-routed readout".into())
    }

    fn role_query(&self, shared: &[f32], role: &[f32]) -> CausalLmResult<Vec<f32>> {
        let s = self.role_route()?.scale;
        if shared.len() != self.width() || role.len() != self.width() {
            return Err("both role cue vectors must have hidden width".into());
        }
        let q: Vec<_> = shared
            .iter()
            .zip(role)
            .map(|(&b, &d)| d.mul_add(s, b))
            .collect();
        if !q.iter().all(|x| x.is_finite()) {
            return Err("non-finite shared-plus-role cue".into());
        }
        Ok(q)
    }

    /// Inference from one prefix. The input marker chooses s; no candidate IDs or labels are read.
    pub fn role_cue_logits(
        &self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
    ) -> CausalLmResult<Vec<f32>> {
        let q = self.role_query(shared, role)?;
        Ok(self.project(&q, gain)?.1.data().to_vec())
    }

    fn role_lane_vjp(
        &self,
        q: &[f32],
        h: &Tensor,
        gain: f32,
        seed: &Tensor,
    ) -> CausalLmResult<Vec<f64>> {
        if gain == 0. || seed.data().iter().all(|x| *x == 0.) {
            return Ok(vec![0.; self.width()]);
        }
        let residual = self.residual_pullback(h, seed)?;
        self.history_pullback(q, &residual, gain)
    }

    fn history_pullback(
        &self,
        q: &[f32],
        residual: &Tensor,
        gain: f32,
    ) -> CausalLmResult<Vec<f64>> {
        let mut dx = Vec::with_capacity(self.width());
        self.history()?
            .visit_scaled_cue_vjp(q, residual.data(), f64::from(gain), |v| dx.push(v))?;
        Ok(dx)
    }

    /// Full-vocabulary CE control, differentiated only into the two external vectors.
    pub fn role_cue_nll_gradient(
        &self,
        shared: &[f32],
        role: &[f32],
        target: usize,
        gain: f32,
    ) -> CausalLmResult<CausalLmRoleCueGradient<TargetClassScore>> {
        TargetClassScore::validate_domain(self.model.config.vocabulary, target)?;
        let s = f64::from(self.role_route()?.scale);
        let q = self.role_query(shared, role)?;
        let (h, z) = self.project(&q, gain)?;
        let score = TargetClassScore::from_logits(z.data(), target)?;
        let seed = z.cross_entropy_with_logits_backward(
            &[i64::try_from(target)?],
            Default::default(),
            &Tensor::from_vec(1, 1, vec![1.])?,
        )?;
        let g = self.role_lane_vjp(&q, &h, gain, &seed)?;
        CausalLmRoleCueGradient::collect(score, g.into_iter().map(|x| (x, s * x)))
    }

    fn gap_pullback(
        &self,
        q: &[f32],
        h: &Tensor,
        gain: f32,
        tokens: [usize; 2],
        seed: f32,
    ) -> CausalLmResult<Vec<f64>> {
        if seed == 0. || gain == 0. {
            return Ok(vec![0.; self.width()]);
        }
        self.role_lane_vjp(q, h, gain, &self.gap_seed(tokens, seed)?)
    }

    // Ordered IDs have already been validated by the public objective.
    fn gap_seed(&self, tokens: [usize; 2], seed: f32) -> CausalLmResult<Tensor> {
        let v = self.model.config.vocabulary;
        let mut row = vec![0.; v];
        row[tokens[0]] = seed;
        row[tokens[1]] = -seed;
        Ok(Tensor::from_vec(1, v, row)?)
    }

    /// Train one shared and one role vector against opposite token choices without decoding again.
    /// Callers supply the matched prefixes; the readouts verify their snapshot, site and input axis,
    /// not that the text differs only by instruction. Each lane keeps its own KV/history.
    pub fn paired_role_cue_gradient(
        &self,
        other: &Self,
        shared: &[f32],
        role: &[f32],
        tokens: [usize; 2],
        gain: f32,
        objective: CausalLmPairedGapObjective,
    ) -> CausalLmResult<CausalLmRoleCueGradient<CausalLmPairedGapReport>> {
        let (a, b) = (&self.model, &other.model);
        let (s, t) = (self.role_route()?, other.role_route()?);
        if self.slot != other.slot
            || s.selector != t.selector
            || a.base_model_identity() != b.base_model_identity()
            || a.lora_artifact_id() != b.lora_artifact_id()
            || a.geometry_artifact_id() != b.geometry_artifact_id()
            || a.readout_accumulator != b.readout_accumulator
            || a.forward_storage != b.forward_storage
            || (a.forward_storage != CausalLmForwardStorage::OriginalPacked
                && self.use_existing_pack != other.use_existing_pack)
        {
            return Err(
                "paired role cues need the same model, site, route and readout arithmetic".into(),
            );
        }
        let v = a.config.vocabulary;
        paired_token_gap::validate(v, tokens, objective)?;
        let lane = |r: &Self| -> CausalLmResult<_> {
            let q = r.role_query(shared, role)?;
            let (h, z) = r.project(&q, gain)?;
            Ok((q, h, tokens.map(|i| z.data()[i])))
        };
        let (q, h, z) = lane(self)?;
        let (q2, h2, z2) = lane(other)?;
        let score = paired_token_gap::selected_score([z, z2], tokens, objective)?;
        let [u, w] = paired_token_gap::training_seeds(&score)?;
        let g = self.gap_pullback(&q, &h, gain, tokens, u)?;
        let g2 = other.gap_pullback(&q2, &h2, gain, tokens, w)?;
        CausalLmRoleCueGradient::collect(
            score,
            g.into_iter()
                .zip(g2)
                .map(|(x, y)| (x + y, f64::from(s.scale) * x + f64::from(t.scale) * y)),
        )
    }
}
