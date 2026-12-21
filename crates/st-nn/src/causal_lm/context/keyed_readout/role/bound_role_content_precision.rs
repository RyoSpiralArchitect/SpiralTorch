//! Separate rounding in the post-normalization content contrast from the head.
use super::super::{bound_readout_identity::readout_id, shift};
use super::*;
use crate::causal_lm::context::keyed_readout::expansion::Partials;

/// Reference logits for the two observed tokens, in binding order.
#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleContentPrecisionArm {
    /// Stored operands, with neither mix addition nor row shift rounded to f32.
    pub unrounded_logits: [f64; 2],
    /// Actual f32 role mix, with its scaled shift accumulated in f64.
    pub rounded_mix_logits: [f64; 2],
    /// Actual f32 row shift, projected using a compensated f64 reference.
    pub rounded_row_logits: [f64; 2],
    /// The preceding f64 values cast to f32, losslessly widened for JSON.
    pub reference_cast_logits: [f64; 2],
}

/// Read-only comparison before multiplying by any continuation release scale.
#[derive(Debug, Serialize)]
pub struct CausalLmBoundRoleContentPrecision {
    pub schema: &'static str,
    pub artifact_id: String,
    pub readout_id: String,
    pub tokens: [usize; 2],
    pub route_scale: f64,
    pub accumulator: CausalLmReadoutAccumulator,
    pub muted: CausalLmBoundRoleContentPrecisionArm,
    pub forward: CausalLmBoundRoleContentPrecisionArm,
    /// Negates only the fixed term; the learned role is unchanged.
    pub opposite: CausalLmBoundRoleContentPrecisionArm,
}

impl NativeCausalLmBoundRoleArtifact {
    /// At the first decision, project the primary fixed contrast onto the two bound token
    /// rows of the vocabulary head, before any companion or direct-logit adjustment.
    /// No target IDs, full-vocabulary projection, decoder replay, gradient, or parameter update.
    /// Compare the reference cast to deployed logits only when those adjustments are inactive.
    pub fn normalized_content_precision(
        &self,
        readout: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<CausalLmBoundRoleContentPrecision> {
        self.validate_origin(readout)?;
        if self.payload.site != CausalLmRoleSite::Normalized {
            return Err("content precision needs the normalized role site".into());
        }
        let contrast = self
            .payload
            .content_contrast
            .ok_or("content precision needs an active content contrast")?
            .decode()?;
        let (view, _) = readout.layout();
        let tokens = readout.bound_token_ids();
        // Two bound positions may contain the same token; this is not a pairwise gap objective.
        let weights = [
            view.output_weight_row(tokens[0])?,
            view.output_weight_row(tokens[1])?,
        ];
        let scale = view.role_route()?.scale;
        let gain = f32::from_bits(self.payload.gain_bits);
        let row = view.normalized_role_row(&view.cued_row(&self.shared, gain)?)?;
        let learned = match &self.payload.prefix_rotation {
            Some(r) => {
                let mut v = r.prior(readout)?;
                let (_, _, features) = self.prefix_rotation_observation(readout)?;
                add_content_to_mix(&mut v, &readout.mix_with_features(&self.role, &features)?)?;
                v
            }
            None => readout.mix(&self.role)?,
        };
        let fixed = contrast.displacement(readout)?;
        let opposite: Vec<_> = fixed.iter().map(|&x| -x).collect();
        let mix = self.mixed_role(readout, &self.role)?;
        let extra = mix.at_decision(0).row_displacement(readout, 1.)?;
        Ok(CausalLmBoundRoleContentPrecision {
            schema: "spiraltorch.bound_role_content_precision.v1",
            artifact_id: self.artifact_id().to_owned(),
            readout_id: readout_id(readout)?,
            tokens,
            route_scale: f64::from(scale),
            accumulator: self.payload.runtime.readout_accumulator,
            muted: probe_arm(
                &row,
                &learned,
                &vec![0.; learned.len()],
                weights,
                scale,
                extra.as_deref(),
            )?,
            forward: probe_arm(&row, &learned, &fixed, weights, scale, extra.as_deref())?,
            opposite: probe_arm(&row, &learned, &opposite, weights, scale, extra.as_deref())?,
        })
    }
}

fn add_scaled(sum: &mut Partials, a: f32, b: f32, scale: f32) {
    let product = f64::from(a) * f64::from(b);
    let scale = f64::from(scale);
    let high = product * scale;
    // The two-f32 product is exact; retain the third product's remainder.
    sum.add(high);
    sum.add(product.mul_add(scale, -high));
}

fn probe_arm(
    row: &Tensor,
    learned: &[f32],
    direction: &[f32],
    weights: [&[f32]; 2],
    scale: f32,
    extra: Option<&[f32]>,
) -> CausalLmResult<CausalLmBoundRoleContentPrecisionArm> {
    let mut mixed = learned.to_vec();
    add_content_to_mix(&mut mixed, direction)?;
    let mut shifted = Tensor::from_vec(1, mixed.len(), row.data().to_vec())?;
    shift(&mut shifted, &mixed, scale)?;
    if let Some(extra) = extra {
        shift(&mut shifted, extra, 1.)?;
    }
    let projected = weights.map(|w| {
        let (mut ideal, mut mix, mut actual) = (
            Partials::default(),
            Partials::default(),
            Partials::default(),
        );
        for (i, &v) in w.iter().enumerate() {
            let base = f64::from(v) * f64::from(row.data()[i]);
            ideal.add(base);
            add_scaled(&mut ideal, v, learned[i], scale);
            add_scaled(&mut ideal, v, direction[i], scale);
            mix.add(base);
            add_scaled(&mut mix, v, mixed[i], scale);
            if let Some(extra) = extra {
                let d = f64::from(v) * f64::from(extra[i]);
                ideal.add(d);
                mix.add(d);
            }
            actual.add(f64::from(v) * f64::from(shifted.data()[i]));
        }
        [ideal.total(), mix.total(), actual.total()]
    });
    let rounded = projected.map(|x| x[2]);
    let cast = rounded.map(|x| f64::from(x as f32));
    if projected
        .iter()
        .flatten()
        .chain(&cast)
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite content precision reference".into());
    }
    Ok(CausalLmBoundRoleContentPrecisionArm {
        unrounded_logits: projected.map(|x| x[0]),
        rounded_mix_logits: projected.map(|x| x[1]),
        rounded_row_logits: rounded,
        reference_cast_logits: cast,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_separates_mix_and_row_midpoint_rounding() {
        let row = Tensor::from_vec(1, 2, vec![0., 1.]).unwrap();
        let half_ulp = 2f32.powi(-24);
        let report = probe_arm(
            &row,
            &[1., 0.],
            &[half_ulp, half_ulp],
            [&[1., 0.], &[0., 1.]],
            1.,
            None,
        )
        .unwrap();
        let ideal = 1. + f64::from(half_ulp);
        assert_eq!(report.unrounded_logits, [ideal, ideal]);
        assert_eq!(report.rounded_mix_logits, [1., ideal]);
        assert_eq!(report.rounded_row_logits, [1., 1.]);
        assert_eq!(report.reference_cast_logits, [1., 1.]);
    }
}
