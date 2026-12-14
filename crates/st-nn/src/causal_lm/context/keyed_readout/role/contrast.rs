use super::super::expansion::Partials;
use super::margin::norm;
use super::*;

/// Ideal change of one ordered logit margin at the post-LayerNorm role site.
/// All values describe the linear map on stored weights, not rounded inference.
#[derive(Debug, Serialize)]
pub struct CausalLmNormalizedRoleContrast {
    pub tokens: [usize; 2],
    pub route_scale: f64,
    /// Direction of steepest increase, before unit normalization.
    pub axis: Vec<f64>,
    pub axis_l2: f64,
    pub displacement_l2: f64,
    pub predicted_margin_change: f64,
    pub max_gain_at_same_l2: f64,
}

impl NativeCausalLmKeyedReadout {
    /// Compare a role displacement with the best direction at the same L2 length.
    /// Reads only two output weight rows and the frozen prefix route; no decoder
    /// replay, vocabulary projection, backward pack or parameter update.
    pub fn normalized_role_contrast(
        &self,
        displacement: &[f32],
        tokens: [usize; 2],
    ) -> CausalLmResult<CausalLmNormalizedRoleContrast> {
        let scale = self.role_route()?.scale;
        let rows = self.output_weight_rows(tokens)?;
        if displacement.len() != rows[0].len() || !displacement.iter().all(|v| v.is_finite()) {
            return Err("role displacement must be a finite hidden-width vector".into());
        }
        Ok(contrast(rows, displacement, scale, tokens))
    }

    pub(super) fn output_weight_rows(&self, tokens: [usize; 2]) -> CausalLmResult<[&[f32]; 2]> {
        let head = &self.model.head;
        paired_token_gap::validate(head.cols(), tokens, CausalLmPairedGapObjective::Rank)?;
        Ok([
            self.output_weight_row(tokens[0])?,
            self.output_weight_row(tokens[1])?,
        ])
    }

    pub(super) fn output_weight_row(&self, id: usize) -> CausalLmResult<&[f32]> {
        let head = &self.model.head;
        let width = head.inner();
        if id >= head.cols()
            || head.layout() != st_tensor::PackedLayout::ColMajor
            || width == 0
            || head.cols().checked_mul(width) != Some(head.as_slice().len())
        {
            return Err("expected contiguous vocabulary weight rows".into());
        }
        Ok(&head.as_slice()[id * width..(id + 1) * width])
    }
}

pub(super) fn projected_gap([preferred, alternative]: [&[f32]; 2], displacement: &[f32]) -> f64 {
    let mut change = Partials::default();
    for ((&a, &b), &d) in preferred.iter().zip(alternative).zip(displacement) {
        let (a, b, d) = (f64::from(a), f64::from(b), f64::from(d));
        // Each f32-by-f32 product is exact in f64. Differencing the rounded
        // axis first could discard a small term that survives cancellation.
        change.add(a * d);
        change.add(-b * d);
    }
    change.total()
}

fn contrast(
    [preferred, alternative]: [&[f32]; 2],
    displacement: &[f32],
    scale: f32,
    tokens: [usize; 2],
) -> CausalLmNormalizedRoleContrast {
    let scale = f64::from(scale);
    let axis: Vec<_> = preferred
        .iter()
        .zip(alternative)
        .map(|(&a, &b)| scale * (f64::from(a) - f64::from(b)))
        .collect();
    let axis_l2 = norm(axis.iter().copied());
    let displacement_l2 = norm(displacement.iter().copied().map(f64::from));
    CausalLmNormalizedRoleContrast {
        tokens,
        route_scale: scale,
        axis,
        axis_l2,
        displacement_l2,
        predicted_margin_change: scale * projected_gap([preferred, alternative], displacement),
        max_gain_at_same_l2: axis_l2 * displacement_l2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_preserves_a_small_change_between_cancelling_large_terms() {
        let large = 2f32.powi(100);
        let r = contrast([&[large, 0.], &[1., large]], &[1., 1.], -0.5, [2, 0]);
        assert_eq!(r.axis.iter().sum::<f64>(), 0.);
        assert_eq!(r.predicted_margin_change, 0.5);
    }
}
