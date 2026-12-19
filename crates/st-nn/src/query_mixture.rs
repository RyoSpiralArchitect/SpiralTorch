// SPDX-License-Identifier: AGPL-3.0-or-later
//! Query-local mixtures of geometry scores. The caller owns masking and
//! causal provenance for the raw mix. The opt-in causal read masks keys
//! structurally after mixing and can differentiate Q/K/V and routing inputs.

mod causal;
mod metric_pair;
pub(crate) use causal::{check_read_budget, checked_step};
pub use causal::{
    CausalRead, CausalReadGradients, CausalReadPlan, ProjectedRouter, RouterError, RouterGradients,
};
pub(crate) use metric_pair::MetricHistory;
pub use metric_pair::{
    MetricPairError, MetricPairGradients, MetricPairLearningError, MetricPairParameters,
    MetricPairPlan,
};

pub use st_kernel_contracts::mixture::{
    MixtureError, QuerywiseMixtureForward, QuerywiseMixtureSpec, QuerywiseProjectionVjp,
};
use st_kernel_contracts::pointwise::BroadcastAdjoint;

/// Maximum component input length on the copying Python and WASM surfaces.
/// Coordinates and Q/K/V are bounded independently.
pub const MAX_VALUES: usize = 1 << 20;

/// Validate dimensions and enforce the shared budget before copying values.
pub fn bounded_spec(shape: [usize; 5]) -> Result<QuerywiseMixtureSpec, &'static str> {
    let spec = QuerywiseMixtureSpec::new(shape)
        .map_err(|_| "expected nonempty portable [B,H,Q,S,K] with 2..=8 components")?;
    if spec.len() > MAX_VALUES {
        return Err("query mixture exceeds the component value budget");
    }
    Ok(spec)
}

/// Route with an optional shared `[H,K]` logit table. As in the byte decoder's
/// query graph, add it to each packed `[B,Q,H*K]` row *before* the softmax.
/// Consume the client's projection copy so the broadcast needs no extra buffer.
pub fn projected_mixture(
    spec: QuerywiseMixtureSpec,
    components: &[f32],
    mut projection: Vec<f32>,
    shared_logits: Option<&[f32]>,
) -> Result<QuerywiseMixtureForward, MixtureError> {
    if let Some(table) = shared_logits {
        spec.validate_lengths(components.len(), projection.len())?;
        let width = spec.projection_shape()[2];
        if table.len() != width {
            return Err(MixtureError::Length);
        }
        for row in projection.chunks_exact_mut(width) {
            for (value, offset) in row.iter_mut().zip(table) {
                *value += offset;
            }
        }
    }
    // The kernel checks the combined logits, including overflow of finite inputs.
    QuerywiseMixtureForward::from_projection(spec, components, &projection)
}

/// Pull back the additive table from `[B,Q,H*K]` to `[H,K]`. Use the same
/// reduction tree as the resident pointwise add, not a sequential sum or mean.
/// Also valid at a zero table when no shared logits were supplied.
pub fn sum_for_shared_logits(
    spec: QuerywiseMixtureSpec,
    projection_gradient: &[f32],
) -> Result<Vec<f32>, MixtureError> {
    if projection_gradient.len() != spec.router_len() {
        return Err(MixtureError::Length);
    }
    let shape = spec.projection_shape();
    BroadcastAdjoint::new(&shape, &[shape[2]])
        .map_err(|_| MixtureError::Shape)?
        .reduce(projection_gradient)
        .map_err(|_| MixtureError::NonFinite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_logits_are_added_before_routing_and_reduced_after_the_local_vjp() {
        let spec = bounded_spec([2, 2, 3, 2, 3]).unwrap();
        let x: Vec<_> = (0..spec.len()).map(|i| (i % 7) as f32 - 3.).collect();
        let p: Vec<_> = (0..spec.router_len())
            .map(|i| (i % 5) as f32 / 8.)
            .collect();
        let seed: Vec<_> = (0..spec.output_len())
            .map(|i| (i % 3) as f32 - 1.)
            .collect();
        let table = [0.25, -0.5, 0., 0., -0.125, 0.75];
        let run = |t: &[f32]| projected_mixture(spec, &x, p.clone(), Some(t)).unwrap();
        let forward = run(&table);
        let grad = forward.backward_projection(&seed).unwrap();
        let shared = sum_for_shared_logits(spec, &grad.projection).unwrap();
        assert_eq!(shared.len(), table.len());
        let loss = |t: &[f32]| {
            run(t)
                .output()
                .iter()
                .zip(&seed)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        for (i, &actual) in shared.iter().enumerate() {
            let (mut plus, mut minus) = (table, table);
            plus[i] += 0.002;
            minus[i] -= 0.002;
            let numeric = (loss(&plus) - loss(&minus)) / 0.004;
            assert!((numeric - f64::from(actual)).abs() < 0.001, "channel {i}");
        }
        let plain = projected_mixture(spec, &x, p, None).unwrap();
        assert_ne!(forward.weights(), plain.weights());
    }

    #[test]
    fn shared_pullback_preserves_the_resident_tree_and_rejects_overflow() {
        let spec = bounded_spec([1, 1, 257, 1, 2]).unwrap();
        let mut local = vec![0.; spec.router_len()];
        // Lane zero cancels lane 128 before meeting lane one. The last
        // query lives in the second workgroup.
        local[0] = 2f32.powi(100);
        local[2] = 1.;
        local[128 * 2] = -local[0];
        local[256 * 2] = 2.;
        assert_eq!(sum_for_shared_logits(spec, &local).unwrap(), [3., 0.]);
        local[0] = f32::MAX;
        local[128 * 2] = f32::MAX;
        assert_eq!(
            sum_for_shared_logits(spec, &local),
            Err(MixtureError::NonFinite)
        );
        assert_eq!(
            sum_for_shared_logits(spec, &local[1..]),
            Err(MixtureError::Length)
        );
        let spec = bounded_spec([1, 1, 1, 1, 2]).unwrap();
        let run = |t: &[f32]| projected_mixture(spec, &[1., 2.], vec![f32::MAX, 0.], Some(t));
        assert_eq!(run(&[1.]).unwrap_err(), MixtureError::Length);
        assert_eq!(run(&[0., f32::NAN]).unwrap_err(), MixtureError::NonFinite);
        assert_eq!(run(&[f32::MAX, 0.]).unwrap_err(), MixtureError::NonFinite);
    }

    #[test]
    fn copies_are_bounded_by_the_five_axis_input() {
        let spec = bounded_spec([1, 8, 128, 256, 4]).unwrap();
        assert_eq!(spec.len(), MAX_VALUES);
        assert_eq!(spec.projection_shape(), [1, 128, 32]);
        assert!(bounded_spec([1, 8, 128, 257, 4]).is_err());
        assert!(bounded_spec([usize::MAX, 2, 1, 1, 2]).is_err());
        assert!(bounded_spec([1, 1, 1, 1, 0]).is_err());
    }
}
