//! Project the fixed content contrast only on its observed output columns.
use super::bound_role_companion::LinkedColumns;
use super::bound_role_release::scaled_role;
use super::*;

#[derive(Clone)]
pub(super) struct BoundRoleMix {
    pub(super) full: Vec<f32>,
    pub(super) observed: Option<ObservedContent>,
    pub(super) linked: Option<LinkedColumns>,
}

#[derive(Clone)]
pub(super) struct ObservedContent {
    pub(super) learned: Vec<f32>,
    pub(super) tokens: [usize; 2],
    pub(super) prefix_steps: Option<usize>,
}

pub(super) struct DecisionMix<'m> {
    full: &'m [f32],
    observed: Option<&'m ObservedContent>,
    completed: usize,
    linked: Option<LinkedColumns>,
}

#[derive(Clone, Default)]
pub(super) struct BoundRoleProjectionScratch {
    full: Vec<f32>,
    learned: Vec<f32>,
}

impl BoundRoleMix {
    pub(super) fn at_decision(&self, completed: usize) -> DecisionMix<'_> {
        DecisionMix {
            completed,
            linked: self.linked,
            full: &self.full,
            observed: self
                .observed
                .as_ref()
                .filter(|o| o.prefix_steps.is_none_or(|n| completed < n)),
        }
    }
}

impl DecisionMix<'_> {
    pub(super) fn project_at<'a>(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        shared: &'a [f32],
        gain: f32,
        site: CausalLmRoleSite,
        scale: Option<f32>,
        scratch: &mut BoundRoleProjectionScratch,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let readout = view.layout().0;
        let full = scaled_role(self.full, scale, &mut scratch.full)?;
        let (ctx, mut logits) = if let Some(observed) = self.observed {
            debug_assert_eq!(site, CausalLmRoleSite::Normalized);
            let learned = scaled_role(&observed.learned, scale, &mut scratch.learned)?;
            readout.project_observed_content(shared, gain, learned, full, observed.tokens)
        } else {
            readout.role_project_at(shared, full, gain, site)
        }?;
        if let Some(linked) = self.linked {
            linked.apply(view, self.completed, scale, logits.data_mut())?;
        }
        Ok((ctx, logits))
    }
}

impl NativeCausalLmKeyedReadout {
    fn project_observed_content<'a>(
        &self,
        shared: &'a [f32],
        gain: f32,
        learned: &[f32],
        full: &[f32],
        tokens: [usize; 2],
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let scale = self.role_route()?.scale;
        let residual = self.cued_row(shared, gain)?;
        let mut base = self.normalized_role_row(&residual)?;
        let selected = if scale != 0. && learned != full {
            let mut active = Tensor::from_vec(1, self.width(), base.data().to_vec())?;
            shift(&mut active, full, scale)?;
            // Preserve the pinned F32 or F64 reduction, not the diagnostic cast.
            let weights = self.output_weight_rows(tokens)?;
            let rows = Tensor::from_vec(2, self.width(), weights.concat())?;
            let packed = PackedB::from_tensor_transpose(&rows, st_tensor::Tile::col_major())?;
            let precision = self.model.readout_accumulator.forward_precision();
            let z = precision.multiply(&active, &packed)?;
            Some([z.data()[0], z.data()[1]])
        } else {
            None
        };
        shift(&mut base, learned, scale)?;
        let mut logits = self.head_logits(&base)?;
        if let Some(selected) = selected {
            for (id, value) in tokens.into_iter().zip(selected) {
                logits.data_mut()[id] = value;
            }
        }
        // Both rows receive the learned displacement after normalization.
        // Its pullback therefore still uses the same head weights at every ID.
        Ok((
            RoleProjection {
                query: Cow::Borrowed(shared),
                residual,
            },
            logits,
        ))
    }
}
