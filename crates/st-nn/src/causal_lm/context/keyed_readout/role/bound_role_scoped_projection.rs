//! Project the fixed content contrast only on its observed output columns.
use super::bound_role_companion::LinkedColumns;
use super::bound_role_content::add_content_to_mix;
use super::bound_role_release::scaled_role;
use super::bound_role_rotation::Frame;
use super::decision_landmarks::StoredLandmarks;
use super::source_plane::StoredSourcePlane;
use super::suffix_readout::{StoredSuffixReadout, SuccessorBasis};
use super::*;

#[derive(Clone)]
pub(super) struct BoundRoleMix {
    pub(super) source_plane: Option<StoredSourcePlane>,
    pub(super) suffix_readout: Option<StoredSuffixReadout>,
    pub(super) landmarks: Option<std::sync::Arc<StoredLandmarks>>,
    pub(super) rotation: Option<LiveRotation>,
    pub(super) full: Vec<f32>,
    pub(super) observed: Option<ObservedContent>,
    pub(super) linked: Option<LinkedColumns>,
}

#[derive(Clone)]
pub(super) struct LiveRotation {
    pub(super) frame: Frame,
    pub(super) prior: Vec<f32>,
    pub(super) residual: Vec<f32>,
    pub(super) fixed: Option<Vec<f32>>,
}

#[derive(Clone)]
pub(super) struct ObservedContent {
    pub(super) learned: Vec<f32>,
    pub(super) tokens: [usize; 2],
    pub(super) prefix_steps: Option<usize>,
}

pub(super) struct DecisionMix<'m> {
    source_plane: Option<StoredSourcePlane>,
    suffix_readout: Option<StoredSuffixReadout>,
    landmarks: Option<&'m StoredLandmarks>,
    rotation: Option<&'m LiveRotation>,
    full: &'m [f32],
    observed: Option<&'m ObservedContent>,
    completed: usize,
    linked: Option<LinkedColumns>,
}

#[derive(Clone, Default)]
pub(super) struct BoundRoleProjectionScratch {
    features: Vec<f32>,
    full: Vec<f32>,
    learned: Vec<f32>,
}

impl BoundRoleProjectionScratch {
    pub(super) fn features_for<'a>(
        &'a self,
        view: &'a NativeCausalLmBoundRoleReadout,
    ) -> &'a [f32] {
        if self.features.is_empty() {
            view.features()
        } else {
            &self.features
        }
    }
}

impl BoundRoleMix {
    pub(super) fn at_decision(&self, completed: usize) -> DecisionMix<'_> {
        DecisionMix {
            source_plane: self.source_plane.filter(|_| completed == 0),
            suffix_readout: self.suffix_readout.filter(|s| s.applies_at(completed)),
            landmarks: self.landmarks.as_deref(),
            rotation: self.rotation.as_ref(),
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

pub(super) struct DirectGainRow {
    pub(super) logits: Tensor,
    pub(super) columns: [(usize, f64); 2],
    pub(super) weight: f64,
    pub(super) deployed: f64,
}

impl DecisionMix<'_> {
    pub(super) fn projected_stop_mass(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<Option<(usize, f64)>> {
        if self.completed == 0 {
            return Ok(None);
        }
        self.suffix_readout
            .map(|s| s.projected_stop_mass(view, self.completed))
            .transpose()
            .map(Option::flatten)
    }

    pub(super) fn continuation_basis(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<crate::causal_lm::span_response_route::ContinuationBasis> {
        if self.completed == 0 {
            return Ok(Default::default());
        }
        self.suffix_readout
            .map(|s| s.projected_continuation_basis(view, self.completed))
            .transpose()
            .map(Option::unwrap_or_default)
    }

    pub(super) fn active_projected_onset(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
    ) -> CausalLmResult<bool> {
        Ok(
            matches!(self.successor_terms(view, 1.)?, Some((SuccessorBasis::Logit(_), w, g)) if w > 0. && g > 0.),
        )
    }

    fn successor_terms(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        strength: f32,
    ) -> CausalLmResult<Option<(SuccessorBasis, f64, f64)>> {
        let Some((slot, w)) = self
            .suffix_readout
            .and_then(|s| s.successor.map(|p| (s, p.weight())))
            .filter(|(_, w)| *w != 0. && strength != 0.)
        else {
            return Ok(None);
        };
        let Some(basis) = slot.successor_basis(view, self.completed)? else {
            return Ok(None);
        };
        let trust = slot
            .successor_trust
            .map(|g| g.signal(slot, view, self.completed))
            .transpose()?
            .map_or(1., |s| s.gain);
        // A projected onset is local to this first source row. Never amplify its trust gate.
        let weight = if self.completed == 0 {
            f64::from(w) + f64::from(view.projected_onset_ticks) / 1024.
        } else {
            f64::from(w)
        };
        Ok(Some((basis, weight, trust)))
    }

    // Suppress only the direct successor, keeping all other role operations.
    // Unlike gain inspection, a zero coefficient still has a learnable basis.
    pub(super) fn direct_fit_row(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        shared: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
        scratch: &mut BoundRoleProjectionScratch,
    ) -> CausalLmResult<(Tensor, [(usize, f64); 2])> {
        let columns = match self
            .suffix_readout
            .map(|s| s.successor_basis(view, self.completed))
            .transpose()?
            .flatten()
        {
            Some(SuccessorBasis::Logit(columns)) => columns,
            Some(SuccessorBasis::Embedding(_)) => {
                return Err("expected a direct-logit successor".into())
            }
            None => [(0, 0.); 2],
        };
        let (_, logits) = self.project_with_term(view, shared, gain, site, None, scratch, None)?;
        Ok((logits, columns))
    }

    pub(super) fn direct_gain_row(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        shared: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
        forced: f64,
    ) -> CausalLmResult<DirectGainRow> {
        if !(0. ..=1.).contains(&forced) {
            return Err("successor gain must be finite and in [0,1]".into());
        }
        let Some((SuccessorBasis::Logit(columns), weight, deployed)) =
            self.successor_terms(view, 1.)?
        else {
            return Err("this decision has no active direct-logit successor".into());
        };
        if weight <= 0. {
            return Err(
                "successor competition requires a positive direct-logit coefficient".into(),
            );
        }
        let term = (forced != 0.).then_some((SuccessorBasis::Logit(columns), weight * forced));
        let (_, logits) = self.project_with_term(
            view,
            shared,
            gain,
            site,
            None,
            &mut BoundRoleProjectionScratch::default(),
            term,
        )?;
        Ok(DirectGainRow {
            logits,
            columns,
            weight,
            deployed,
        })
    }

    fn deployed_successor(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        strength: f32,
    ) -> CausalLmResult<Option<(SuccessorBasis, f64)>> {
        Ok(self
            .successor_terms(view, strength)?
            .and_then(|(basis, weight, gain)| (gain != 0.).then_some((basis, weight * gain))))
    }

    pub(super) fn row_displacement(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        strength: f32,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        let successor = self.deployed_successor(view, strength)?;
        self.row_displacement_with_term(view, strength, successor.as_ref())
    }

    fn row_displacement_with_term(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        strength: f32,
        successor: Option<&(SuccessorBasis, f64)>,
    ) -> CausalLmResult<Option<Vec<f32>>> {
        let mut extra = self
            .landmarks
            .map(|l| l.displacement(view.layout().0.last.data(), self.completed, strength))
            .transpose()?
            .flatten();
        if strength != 0. {
            let plane = self
                .source_plane
                .map(|x| x.displacement(view))
                .transpose()?
                .flatten();
            let taps = self
                .suffix_readout
                .map(|x| x.displacement_at(view, self.completed))
                .transpose()?
                .flatten();
            let content = successor.and_then(|(basis, w)| basis.hidden_shift(*w as f32));
            for shift in plane.into_iter().chain(taps).chain(content) {
                if let Some(ref mut row) = extra {
                    add_content_to_mix(row, &shift)?;
                    if row.iter().all(|&x| x == 0.) {
                        extra = None;
                    }
                } else {
                    extra = Some(shift);
                }
            }
        }
        Ok(extra)
    }

    pub(super) fn project_at<'a>(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        shared: &'a [f32],
        gain: f32,
        site: CausalLmRoleSite,
        scale: Option<f32>,
        scratch: &mut BoundRoleProjectionScratch,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let successor = self.deployed_successor(view, scale.unwrap_or(1.))?;
        self.project_with_term(view, shared, gain, site, scale, scratch, successor)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_with_term<'a>(
        &self,
        view: &NativeCausalLmBoundRoleReadout,
        shared: &'a [f32],
        gain: f32,
        site: CausalLmRoleSite,
        scale: Option<f32>,
        scratch: &mut BoundRoleProjectionScratch,
        successor: Option<(SuccessorBasis, f64)>,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let readout = view.layout().0;
        scratch.features.clear();
        let live_learned;
        let live_full;
        let (full, learned): (&[f32], Option<&[f32]>) = if let Some(r) = self.rotation {
            r.frame.features(view, &mut scratch.features)?;
            let delta = view.mix_with_features(&r.residual, &scratch.features)?;
            let mut row = r.prior.clone();
            add_content_to_mix(&mut row, &delta)?;
            live_learned = row;
            if let Some(fixed) = &r.fixed {
                let mut full = live_learned.clone();
                add_content_to_mix(&mut full, fixed)?;
                live_full = full;
                (&live_full, Some(&live_learned))
            } else {
                (&live_learned, Some(&live_learned))
            }
        } else {
            (self.full, self.observed.map(|o| o.learned.as_slice()))
        };
        let full = scaled_role(full, scale, &mut scratch.full)?;
        let strength = scale.unwrap_or(1.);

        let extra = self.row_displacement_with_term(view, strength, successor.as_ref())?;
        let (ctx, mut logits) = if let Some(observed) = self.observed {
            debug_assert_eq!(site, CausalLmRoleSite::Normalized);
            let learned = scaled_role(
                learned.ok_or("missing learned role row")?,
                scale,
                &mut scratch.learned,
            )?;
            readout.project_normalized_roles(
                shared,
                gain,
                learned,
                full,
                Some(observed.tokens),
                extra.as_deref(),
                strength,
            )
        } else {
            readout.role_project_with_post_norm(
                shared,
                full,
                gain,
                site,
                extra.as_deref().map(|row| (row, strength)),
            )
        }?;
        if let Some(linked) = self.linked {
            linked.apply(view, self.completed, scale, logits.data_mut())?;
        }
        if let Some((basis, w)) = successor {
            if w != 0. {
                basis.shift_logits(logits.data_mut(), w * f64::from(strength))?;
            }
        }
        if view.projected_stop_ticks != 0 && strength != 0. {
            if let Some((id, mass)) = self.projected_stop_mass(view)? {
                if mass != 0. {
                    let z = &mut logits.data_mut()[id];
                    *z = crate::causal_lm::span_crossover::shifted(
                        *z,
                        f64::from(view.projected_stop_ticks) / 1024. * f64::from(strength),
                        mass,
                    );
                    if !z.is_finite() {
                        return Err("nonfinite projected endpoint score".into());
                    }
                }
            }
        }
        if let Some(knob) = view
            .projected_continuation
            .filter(|_| strength != 0. && self.completed != 0)
        {
            self.continuation_basis(view)?
                .apply(logits.data_mut(), knob, f64::from(strength))?;
        }
        Ok((ctx, logits))
    }
}

impl NativeCausalLmKeyedReadout {
    #[allow(clippy::too_many_arguments)]
    fn project_normalized_roles<'a>(
        &self,
        shared: &'a [f32],
        gain: f32,
        learned: &[f32],
        full: &[f32],
        tokens: Option<[usize; 2]>,
        extra: Option<&[f32]>,
        strength: f32,
    ) -> CausalLmResult<(RoleProjection<'a>, Tensor)> {
        let scale = self.role_route()?.scale;
        let residual = self.cued_row(shared, gain)?;
        let mut base = self.normalized_role_row(&residual)?;
        let selected = if let Some(tokens) = tokens.filter(|_| scale != 0. && learned != full) {
            let mut active = Tensor::from_vec(1, self.width(), base.data().to_vec())?;
            shift(&mut active, full, scale)?;
            if let Some(extra) = extra {
                shift(&mut active, extra, strength)?;
            }
            // Preserve the pinned F32 or F64 reduction, not the diagnostic cast.
            let weights = self.output_weight_rows(tokens)?;
            let rows = Tensor::from_vec(2, self.width(), weights.concat())?;
            let packed = PackedB::from_tensor_transpose(&rows, st_tensor::Tile::col_major())?;
            let precision = self.model.readout_accumulator.forward_precision();
            let z = precision.multiply(&active, &packed)?;
            Some((tokens, [z.data()[0], z.data()[1]]))
        } else {
            None
        };
        shift(&mut base, learned, scale)?;
        if let Some(extra) = extra {
            shift(&mut base, extra, strength)?;
        }
        let mut logits = self.head_logits(&base)?;
        if let Some((tokens, selected)) = selected {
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
