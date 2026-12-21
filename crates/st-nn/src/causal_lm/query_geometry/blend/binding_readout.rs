// SPDX-License-Identifier: AGPL-3.0-or-later
//! One frozen item readout for both full prefixes and soft KV forks.
use super::super::checkpoint::digest;
use super::*;
mod cue_curve;
mod cue_response;
mod cue_swap;
mod record_boundary;
use cue_curve::{CueCurve, LagCurves};
pub use cue_curve::{QueryCueLagSupport, QueryCueStatus, QueryCueSupport};
pub use cue_response::QueryCueResponse;
use cue_swap::CueSwap;
use record_boundary::{Boundary, Direction};
pub use record_boundary::{QueryFieldRule, QueryRecordBoundary, QuerySourceRule};

const MAGIC: &[u8; 8] = b"STQBRO01";
const MASS_MAGIC: &[u8; 8] = b"STQBRO02";
const CUE_MAGIC: &[u8; 8] = b"STQBRO03";
const CURVE_MAGIC: &[u8; 8] = b"STQBRO04";
const ADAPTIVE_MAGIC: &[u8; 8] = b"STQBRO05";
const EXCESS_MAGIC: &[u8; 8] = b"STQBRO06";
const RECORD_MAGIC: &[u8; 8] = b"STQBRO11";
const FEEDBACK_MAGIC: &[u8; 8] = b"STQBRO12";
const RESPONSE_MAGIC: &[u8; 8] = b"STQBRO13";
const ALIAS_MAGIC: &[u8; 8] = b"STQBRO14";
const PIN: usize = 71;
const HEADER: usize = MAGIC.len() + PIN;
const ITEM_BYTES: usize = 12;

#[derive(Clone, Copy, PartialEq)]
enum MassFit {
    Original,
    Guarded,
    CueMatch,
    Adaptive,
    Excess,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CueWeight {
    Off,
    Match,
    Excess,
}

/// Which spelling receives the fitted log-odds increment in each named pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum QueryRecordAlias {
    Mentioned = 1,
    PairFirst = 2,
}

impl QueryRecordAlias {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "mentioned" => Ok(Self::Mentioned),
            "pair_first" => Ok(Self::PairFirst),
            _ => Err("expected mentioned or pair_first record alias rule".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mentioned => "mentioned",
            Self::PairFirst => "pair_first",
        }
    }
}

/// Holds a clone of the immutable blend (sharing its weights), the checked
/// attention head, ordered token IDs and one fitted offset per item. The
/// input to every read is a prefix or raw cache, never an adjusted logit row.
#[derive(Clone, Debug)]
pub struct QueryBindingReadout {
    blend: QueryGeometryBlend,
    pairs: Vec<usize>,
    parameters: Vec<f32>,
    offsets: Vec<f32>,
    item_mass_gain: f32,
    item_mass_mix: f32,
    cue_weight: CueWeight,
    cue_curve: Option<CueCurve>,
    lag_curves: LagCurves,
    cue_swap: Option<CueSwap>,
    record_contrast: Option<(usize, f32)>,
    record_mass_mix: f32,
    cue_response: Option<(QueryCueResponse, f32)>,
    record_alias: Option<(QueryRecordAlias, f32)>,
    boundary: Option<Boundary>,
    direction: Option<Direction>,
    query_fallback: Option<Direction>,
}

impl QueryBindingReadout {
    pub(super) const RESPONSE_MIXES: [f32; 4] = [0.25, 0.5, 0.75, 1.];

    pub const MAX_CHECKPOINT_BYTES: usize = Boundary::BYTES
        + Direction::MAX_BYTES
        + Direction::MAX_FALLBACK_BYTES
        + ALIAS_MAGIC.len()
        + 5
        + RESPONSE_MAGIC.len()
        + 5
        + FEEDBACK_MAGIC.len()
        + 4
        + RECORD_MAGIC.len()
        + 8
        + CueSwap::MAX_BYTES
        + LagCurves::MAX_BYTES
        + HEADER
        + 16
        + 4 * MAX_VALUES
        + ITEM_BYTES * (MAX_VALUES / 2);

    pub(super) fn new(
        blend: &QueryGeometryBlend,
        pairs: Vec<usize>,
        parameters: Vec<f32>,
        offsets: Vec<f32>,
    ) -> CausalLmResult<Self> {
        blend.binding_expert()?;
        blend.check_attention_parameters(&parameters)?;
        blend.pair_contrast_count(1, &pairs)?;
        // Fitted offsets are anchored at zero. A disabled head can never
        // acquire a prior, even through a structurally valid checkpoint.
        if pairs.len() > MAX_VALUES
            || pairs.len() < 4
            || offsets.len() != pairs.len() / 2
            || !offsets.contains(&0.)
            || !offsets.iter().all(|v| (0.0..=8.0).contains(v))
            || (parameters.last() == Some(&0.) && offsets.iter().any(|&v| v != 0.))
        {
            return Err("invalid calibrated binding readout".into());
        }
        Ok(Self {
            blend: blend.clone(),
            pairs,
            parameters,
            offsets,
            item_mass_gain: 0.,
            item_mass_mix: 0.,
            cue_weight: CueWeight::Off,
            cue_curve: None,
            lag_curves: LagCurves::default(),
            cue_swap: None,
            record_contrast: None,
            record_mass_mix: 0.,
            cue_response: None,
            record_alias: None,
            boundary: None,
            direction: None,
            query_fallback: None,
        })
    }

    pub fn pairs(&self) -> &[usize] {
        &self.pairs
    }
    pub fn parameters(&self) -> &[f32] {
        &self.parameters
    }
    pub fn offsets(&self) -> &[f32] {
        &self.offsets
    }

    /// Zero for a mass-preserving readout. Otherwise this is the maximum
    /// additive log-odds change for all selected tokens together.
    pub fn item_mass_gain(&self) -> f32 {
        self.item_mass_gain
    }

    /// Weight on the doubled rapidity response. Zero keeps the linear margin.
    pub fn item_mass_mix(&self) -> f32 {
        self.item_mass_mix
    }

    /// True only when the fitted lift depends on a strict-prefix Q match.
    pub fn uses_cue_match(&self) -> bool {
        self.cue_weight != CueWeight::Off
    }

    /// True only when the lift uses positive evidence above the midpoint.
    pub fn uses_cue_excess(&self) -> bool {
        self.cue_weight == CueWeight::Excess
    }

    /// Fit a single confidence-dependent lift on separate calibration rows.
    /// Supply at least one target inside and one outside the ordered pairs.
    /// A failed improvement check returns the original mass-preserving policy.
    pub fn calibrate_item_mass(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.mass_fit(ids, shape, targets, cue, MassFit::Original)
    }

    /// Bound the search before fitting, in addition to the original checks.
    /// With cue matching, attenuate the lift by the strongest positive
    /// squared Q projection strictly before the cue. This is not an identity
    /// check and does not guarantee abstention on unseen prompts.
    pub fn calibrate_guarded_item_mass(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        match_cue: bool,
    ) -> CausalLmResult<Self> {
        let mode = if match_cue {
            MassFit::CueMatch
        } else {
            MassFit::Guarded
        };
        self.mass_fit(ids, shape, targets, cue, mode)
    }

    /// Compare the guarded linear lift with four monotone blends towards
    /// tanh(2 atanh(x)). Requires an unlifted readout and a fitted cue curve.
    /// This affects item vs. non-item odds, not the within-item assignment.
    pub fn calibrate_adaptive_item_mass(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.mass_fit(ids, shape, targets, cue, MassFit::Adaptive)
    }

    /// Fit the adaptive response with max(2*r - 1, 0) instead of r, where
    /// r is the calibrated cue match. Use balanced cue examples. This veto
    /// only suppresses the extra item lift; it never masks the base output.
    pub fn calibrate_excess_item_mass(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.mass_fit(ids, shape, targets, cue, MassFit::Excess)
    }

    fn mass_fit(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        mode: MassFit,
    ) -> CausalLmResult<Self> {
        let cols = self.blend.pair_mass_logit_count(1)?;
        let weight = match mode {
            MassFit::Original | MassFit::Guarded => CueWeight::Off,
            MassFit::CueMatch | MassFit::Adaptive => CueWeight::Match,
            MassFit::Excess => CueWeight::Excess,
        };
        let match_cue = weight != CueWeight::Off;
        self.check_cue_swap(cue)?;
        if self.cue_swap.is_some() && !match_cue {
            return Err("cue swap requires a cue-conditioned lift".into());
        }
        let adaptive = matches!(mode, MassFit::Adaptive | MassFit::Excess);
        if adaptive && !self.has_cue_calibration() {
            return Err("adaptive item mass requires a calibrated cue curve".into());
        }
        if self.has_cue_calibration() && !match_cue {
            return Err("cue calibration requires guarded mass fitting with cue matching".into());
        }
        if self.record_contrast.is_some() {
            return Err("fit item mass before record contrast".into());
        }
        if self.item_mass_gain != 0.
            || ids.len() != self.input_count(shape)?
            || targets.len() != shape[0]
            || targets.iter().any(|&t| t >= cols)
        {
            return Err("expected an unlifted readout and one vocabulary target per row".into());
        }
        let mut selected = vec![false; cols];
        for &id in &self.pairs {
            selected[id] = true;
        }
        if !targets.iter().any(|&t| selected[t]) || !targets.iter().any(|&t| !selected[t]) {
            return Err("item mass calibration requires both item and non-item targets".into());
        }
        let (raw, mut matches) = self.blend.binding_read(
            ids,
            shape,
            &self.pairs,
            cue,
            &self.parameters,
            match_cue.then(|| self.cue_scope()),
        )?;
        if let Some(ref mut projections) = matches {
            self.pool_cue_swap(ids, shape, cue, projections)?;
        }
        let matches = self.map_matches(matches, weight)?;
        let read = self.correct(raw)?;
        let mut fitted = self.clone();
        if self.parameters.last() != Some(&0.) {
            (fitted.item_mass_gain, fitted.item_mass_mix) = self.fit_item_mass_response(
                &read.logits,
                targets,
                &selected,
                matches.as_deref(),
                mode != MassFit::Original,
                adaptive,
            )?;
            if fitted.item_mass_gain > 0. {
                fitted.cue_weight = weight;
            }
        }
        Ok(fitted)
    }

    /// Optional final transfer of log odds between two named items.
    pub fn record_contrast_gain(&self) -> f32 {
        self.record_contrast.map_or(0., |(_, g)| g)
    }

    pub fn record_item_offset(&self) -> Option<usize> {
        self.record_contrast.map(|(offset, _)| offset)
    }

    fn check_record_offset(&self, offset: usize) -> CausalLmResult<()> {
        let [start, span] = self
            .cue_swap()
            .ok_or("record contrast requires a cue swap")?;
        let valid_field = match self.cue_sites() {
            Some([first, _]) => first - start != offset,
            None => self.cue_route_weight().is_some() && !self.cue_route_fields().contains(&offset),
        };
        if !self.has_cue_calibration()
            || self.parameters.last() == Some(&0.)
            || offset >= span
            || self.record_contrast.is_some()
            || self.cue_response.is_some()
            || !valid_field
        {
            return Err(
                "expected an active head, calibrated site or route, and distinct item field".into(),
            );
        }
        Ok(())
    }

    /// Fit on adjacent matched prompts. The same offset in each
    /// record must contain one of the two target items (either alias).
    /// The head, cue calibration and optional common lift stay frozen.
    pub fn calibrate_record_contrast(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        item_offset: usize,
    ) -> CausalLmResult<Self> {
        self.check_record_offset(item_offset)?;
        self.check_cue_swap(cue)?;
        self.blend
            .matched_items(ids, shape, targets, &self.pairs, cue)?;
        let raw = self.blend.binding_read(
            ids,
            shape,
            &self.pairs,
            cue,
            &self.parameters,
            Some(self.cue_scope()),
        )?;
        let (mut read, matches) = self.base_read(ids, shape, cue, raw)?;
        let deltas = self.record_deltas(
            ids,
            shape[1],
            cue,
            item_offset,
            matches.as_ref().ok_or("missing record matches")?,
        )?;
        let gain = self.fit_record_gain(&mut read.logits, ids, targets, item_offset, &deltas)?;
        let mut fitted = self.clone();
        if gain > 0. {
            fitted.record_contrast = Some((item_offset, gain));
        }
        Ok(fitted)
    }

    /// Fraction of the single common lift determined after record contrast.
    /// Zero retains the original order of operations, including f32 rounding.
    pub fn record_mass_mix(&self) -> f32 {
        self.record_mass_mix
    }

    fn check_record_mass(&self) -> CausalLmResult<()> {
        if self.record_contrast.is_none()
            || !self.uses_cue_match()
            || self.record_mass_mix != 0.
            || self.cue_response.is_some()
            || self.record_alias.is_some()
        {
            return Err(
                "expected active record contrast and cue lift without mass feedback".into(),
            );
        }
        Ok(())
    }

    /// Fit one bounded interpolation on fresh item and non-item targets.
    /// Do not change the head, cue policy, record gain or item gain.
    pub fn calibrate_record_mass(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
    ) -> CausalLmResult<Self> {
        self.check_record_mass()?;
        self.fit_lift_segment(ids, shape, targets, cue, None)
    }

    fn fit_lift_segment(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        response: Option<QueryCueResponse>,
    ) -> CausalLmResult<Self> {
        self.check_cue_swap(cue)?;
        let cols = self.blend.pair_mass_logit_count(1)?;
        if ids.len() != self.input_count(shape)?
            || targets.len() != shape[0]
            || targets.iter().any(|&t| t >= cols)
        {
            return Err("expected one vocabulary target per lift calibration row".into());
        }
        let mut selected = vec![false; cols];
        for &id in &self.pairs {
            selected[id] = true;
        }
        if !targets.iter().any(|&t| selected[t]) || !targets.iter().any(|&t| !selected[t]) {
            return Err("lift calibration needs item and non-item targets".into());
        }
        let raw = self.blend.binding_read(
            ids,
            shape,
            &self.pairs,
            cue,
            &self.parameters,
            self.read_scope(),
        )?;
        let (mut read, matches) = self.unlifted_read(ids, shape, cue, raw)?;
        let matches = matches.ok_or("missing record matches")?;
        let deltas = self.lift_deltas(ids, shape[1], cue, &matches)?;
        // Check the rounded result against the actual prior, including the
        // legacy lift-before-transfer order when feedback is off.
        let mut baseline = read.logits.clone();
        if self.record_mass_mix == 0. {
            self.apply_item_mass(&mut baseline, Some(&matches.scores))?;
            if let Some((offset, gain)) = self.record_contrast {
                self.apply_record_contrast(&mut baseline, ids, offset, &deltas, gain)?;
            }
        }
        let shifts =
            self.record_mass_shifts(&mut read.logits, ids, &deltas, &matches.scores, response)?;
        if self.record_mass_mix > 0. {
            // After feedback the first endpoint already includes its mix.
            baseline.data_mut().copy_from_slice(read.logits.data());
            self.apply_record_mix(&mut baseline, &shifts, 0.)?;
        }
        let mut fitted = self.clone();
        let mix = self.fit_record_mix(&read.logits, &baseline, &shifts, targets, &selected)?;
        if let Some(kind) = response {
            fitted.cue_response = (mix > 0.).then_some((kind, mix));
        } else {
            fitted.record_mass_mix = mix;
        }
        Ok(fitted)
    }

    fn lift_deltas(
        &self,
        ids: &[usize],
        steps: usize,
        cue: usize,
        matches: &CueProjections,
    ) -> CausalLmResult<Vec<f32>> {
        match self.record_item_offset() {
            Some(offset) => self.record_deltas(ids, steps, cue, offset, matches),
            None => Ok(Vec::new()),
        }
    }

    fn read_scope(&self) -> Option<CueScope> {
        (self.uses_cue_match() || self.record_contrast.is_some()).then(|| self.cue_scope())
    }

    fn unlifted_read(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        (read, mut matches): (QueryGeometryRead, Option<CueProjections>),
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        if let Some(ref mut projections) = matches {
            self.pool_cue_swap(ids, shape, cue, projections)?;
            self.map_scores(projections);
            self.cue_weight.apply(&mut projections.scores);
        }
        Ok((self.correct(read)?, matches))
    }

    fn base_read(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        raw: (QueryGeometryRead, Option<CueProjections>),
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        let (mut read, matches) = self.unlifted_read(ids, shape, cue, raw)?;
        if self.item_mass_gain > 0. {
            self.apply_item_mass(
                &mut read.logits,
                matches.as_ref().map(|p| p.scores.as_slice()),
            )?;
        }
        Ok((read, matches))
    }

    pub fn record_alias_rule(&self) -> Option<QueryRecordAlias> {
        self.record_alias.map(|(rule, _)| rule)
    }

    pub fn record_alias_gain(&self) -> f32 {
        self.record_alias.map_or(0., |(_, gain)| gain)
    }

    /// Fit a final within-item spelling choice on new prompts, including
    /// non-item targets. Both input records must name distinct known items.
    pub fn calibrate_record_aliases(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        rule: QueryRecordAlias,
    ) -> CausalLmResult<Self> {
        let cols = self.blend.pair_mass_logit_count(1)?;
        if self.record_contrast.is_none() || self.record_alias.is_some() {
            return Err("expected active record contrast without alias calibration".into());
        }
        if ids.len() != self.input_count(shape)?
            || targets.len() != shape[0]
            || targets.iter().any(|&t| t >= cols)
        {
            return Err("expected one vocabulary target per alias calibration row".into());
        }
        let read = self.forward(ids, shape, cue)?;
        let gain = self.fit_record_alias_gain(&read.logits, ids, targets, rule)?;
        let mut fitted = self.clone();
        if gain > 0. {
            fitted.record_alias = Some((rule, gain));
        }
        Ok(fitted)
    }

    fn finish(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        raw: (QueryGeometryRead, Option<CueProjections>),
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        let (mut read, matches) = self.finish_records(ids, shape, cue, raw)?;
        if let Some(policy) = self.boundary {
            let matches = matches.as_ref().ok_or("missing boundary scores")?;
            self.apply_boundary(&mut read.logits, ids, cue, matches, policy)?;
        }
        Ok((read, matches))
    }

    fn finish_records(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        raw: (QueryGeometryRead, Option<CueProjections>),
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        let (mut read, matches) = self.finish_items(ids, shape, cue, raw)?;
        if let Some((rule, gain)) = self.record_alias {
            self.apply_record_aliases(&mut read.logits, ids, rule, gain)?;
        }
        Ok((read, matches))
    }

    fn finish_items(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
        raw: (QueryGeometryRead, Option<CueProjections>),
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        if self.record_mass_mix > 0. || self.cue_response.is_some() {
            let (mut read, matches) = self.unlifted_read(ids, shape, cue, raw)?;
            let matches = matches.ok_or("missing record matches")?;
            let deltas = self.lift_deltas(ids, shape[1], cue, &matches)?;
            let shifts = self.record_mass_shifts(
                &mut read.logits,
                ids,
                &deltas,
                &matches.scores,
                self.cue_response(),
            )?;
            let mix = self
                .cue_response
                .map_or(self.record_mass_mix, |(_, mix)| mix);
            self.apply_record_mix(&mut read.logits, &shifts, mix)?;
            return Ok((read, Some(matches)));
        }
        let (mut read, matches) = self.base_read(ids, shape, cue, raw)?;
        if let Some((offset, gain)) = self.record_contrast {
            let deltas = self.record_deltas(
                ids,
                shape[1],
                cue,
                offset,
                matches.as_ref().ok_or("missing record matches")?,
            )?;
            self.apply_record_contrast(&mut read.logits, ids, offset, &deltas, gain)?;
        }
        Ok((read, matches))
    }

    pub fn input_count(&self, shape: [usize; 2]) -> CausalLmResult<usize> {
        self.blend.input_count(shape, true)
    }

    /// Largest single read up to the requested row count that passes the
    /// decoder and scan shape budgets. Does not split calibration data.
    pub fn read_batch_size(&self, rows: usize, steps: usize, cue: usize) -> CausalLmResult<usize> {
        if rows == 0 {
            return Err("expected a positive read batch".into());
        }
        self.check_cue_swap(cue)?;
        let check = |n| {
            self.input_count([n, steps])?;
            self.blend.check_binding_scan([n, steps], &self.pairs, cue)
        };
        check(1)?;
        let (mut lo, mut hi) = (1, rows);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if check(mid).is_ok() {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Ok(lo)
    }

    /// The cue may move when prompt format or prefix length changes.
    pub fn forward(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<QueryGeometryRead> {
        self.forward_parts(ids, shape, cue).map(|(read, _)| read)
    }

    /// Return the ordinary prediction, effective lift weights and selected
    /// prefix lags in one read. Lags identify the matched site, not a proof
    /// that the queried person occupies the requested role.
    pub fn forward_with_cue(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<(QueryGeometryRead, Vec<f32>, Vec<usize>)> {
        if !self.uses_cue_match() {
            return Err("cue lift weights require an active cue-conditioned lift".into());
        }
        let (read, matches) = self.forward_parts(ids, shape, cue)?;
        let mut matches = matches.ok_or("missing binding cue projections")?;
        for score in &mut matches.scores {
            *score = self.effective_cue_weight(*score);
        }
        Ok((read, matches.scores, matches.lags))
    }

    fn forward_parts(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        let result = self.start_read(ids, shape, cue)?;
        self.finish(ids, shape, cue, result)
    }

    fn start_read(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        cue: usize,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        self.check_cue_swap(cue)?;
        self.blend.binding_read(
            ids,
            shape,
            &self.pairs,
            cue,
            &self.parameters,
            self.read_scope(),
        )
    }

    /// Read a soft cache from this blend or its clone. This does not update
    /// either the raw logits or KV history, including on repeated reads.
    pub fn cached(
        &self,
        context: &QueryGeometryBlendContext,
        cue: usize,
    ) -> CausalLmResult<QueryGeometryRead> {
        let other = context.binding_blend();
        // A changed axis can share selector parameters. Frame transport can
        // change expert weights without changing those parameters either.
        if !Arc::ptr_eq(&self.blend.parameters, &other.parameters)
            || self.blend.selector != other.selector
            || !self.blend.experts.iter().zip(&other.experts).all(|(a, b)| {
                Arc::ptr_eq(&a.model, &b.model)
                    && Arc::ptr_eq(&a.parameters, &b.parameters)
                    && a.config == b.config
                    && a.features == b.features
                    && a.source == b.source
                    && a.self_bias == b.self_bias
            })
        {
            return Err("expected a cache from the binding readout's blend".into());
        }
        self.check_cue_swap(cue)?;
        let result = context.binding_read(&self.pairs, cue, &self.parameters, self.read_scope())?;
        let ids = context.token_ids();
        self.finish(ids, [1, ids.len()], cue, result)
            .map(|(read, _)| read)
    }

    /// Compact companion to a blend checkpoint. Save the returned digest
    /// separately. No KV, prompts, labels or model weights are serialized.
    /// A directional reader does include the caller's reference token IDs.
    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let (_, blend_id) = self.blend.checkpoint()?;
        let mut bytes = Vec::with_capacity(
            HEADER + 16 + 4 * self.parameters.len() + ITEM_BYTES * self.offsets.len(),
        );
        let lifted = self.item_mass_gain > 0.;
        if let Some(field) = &self.query_fallback {
            field.encode_fallback(&mut bytes);
        }
        if let Some(direction) = &self.direction {
            direction.encode(&mut bytes);
        }
        if let Some(boundary) = self.boundary {
            boundary.encode(&mut bytes)?;
        }
        if let Some((rule, gain)) = self.record_alias {
            bytes.extend_from_slice(ALIAS_MAGIC);
            bytes.push(rule as u8);
            bytes.extend_from_slice(&gain.to_le_bytes());
        }
        if let Some((kind, mix)) = self.cue_response {
            bytes.extend_from_slice(RESPONSE_MAGIC);
            bytes.push(kind as u8);
            bytes.extend_from_slice(&mix.to_le_bytes());
        }
        if self.record_mass_mix > 0. {
            bytes.extend_from_slice(FEEDBACK_MAGIC);
            bytes.extend_from_slice(&self.record_mass_mix.to_le_bytes());
        }
        if let Some((offset, gain)) = self.record_contrast {
            bytes.extend_from_slice(RECORD_MAGIC);
            bytes.extend_from_slice(&u32::try_from(offset)?.to_le_bytes());
            bytes.extend_from_slice(&gain.to_le_bytes());
        }
        if let Some(swap) = &self.cue_swap {
            swap.encode(&mut bytes)?;
        }
        self.lag_curves.encode(&mut bytes)?;
        bytes.extend_from_slice(if self.uses_cue_excess() {
            EXCESS_MAGIC
        } else if self.item_mass_mix > 0. {
            ADAPTIVE_MAGIC
        } else if self.has_cue_calibration() {
            CURVE_MAGIC
        } else if self.uses_cue_match() {
            CUE_MAGIC
        } else if lifted {
            MASS_MAGIC
        } else {
            MAGIC
        });
        bytes.extend_from_slice(blend_id.as_bytes());
        if lifted || self.has_cue_calibration() {
            bytes.extend_from_slice(&self.item_mass_gain.to_le_bytes());
        }
        if let Some(curve) = self.cue_curve {
            bytes.extend_from_slice(&curve.slope.to_le_bytes());
            bytes.extend_from_slice(&curve.intercept.to_le_bytes());
            if self.item_mass_mix > 0. || self.uses_cue_excess() {
                bytes.extend_from_slice(&self.item_mass_mix.to_le_bytes());
            }
        }
        for v in &self.parameters {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for (&[a, b], offset) in self.pairs.as_chunks::<2>().0.iter().zip(&self.offsets) {
            bytes.extend_from_slice(&u32::try_from(a)?.to_le_bytes());
            bytes.extend_from_slice(&u32::try_from(b)?.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let pin = digest(&bytes);
        Ok((bytes, pin))
    }
}

impl QueryGeometryBlend {
    /// Restore the companion on this exact blend. The expected digest must
    /// come from a trusted source independent of the supplied payload.
    pub fn restore_binding_readout(
        &self,
        bytes: &[u8],
        expected_id: &str,
    ) -> CausalLmResult<QueryBindingReadout> {
        let count = self.binding_attention_parameter_count()?;
        if bytes.len() > QueryBindingReadout::MAX_CHECKPOINT_BYTES
            || expected_id.len() != PIN
            || digest(bytes) != expected_id
        {
            return Err("invalid binding readout size, header or digest".into());
        }
        let positions = self.experts[0].model.config.positions;
        let (mut fallback, bytes) = Direction::decode_fallback(bytes)?;
        let (direction, bytes) = Direction::decode(bytes)?;
        let (boundary, bytes) = Boundary::decode(bytes)?;
        let (alias, bytes) = if let Some(rest) = bytes.strip_prefix(ALIAS_MAGIC) {
            let (header, body) = rest.split_at_checked(5).ok_or("truncated record alias")?;
            let rule = match header[0] {
                1 => QueryRecordAlias::Mentioned,
                2 => QueryRecordAlias::PairFirst,
                _ => return Err("invalid record alias rule".into()),
            };
            let gain = f32::from_le_bytes(header[1..].try_into()?);
            if !(gain > 0. && gain <= 8.) {
                return Err("invalid record alias gain".into());
            }
            (Some((rule, gain)), body)
        } else {
            (None, bytes)
        };
        let (response, bytes) = QueryCueResponse::decode(bytes)?;
        let (feedback, bytes) = if let Some(rest) = bytes.strip_prefix(FEEDBACK_MAGIC) {
            let (word, body) = rest
                .split_at_checked(4)
                .ok_or("truncated record mass feedback")?;
            let mix = f32::from_le_bytes(word.try_into()?);
            if !(mix > 0. && mix <= 1.) || !body.starts_with(RECORD_MAGIC) {
                return Err("invalid record mass feedback".into());
            }
            (Some(mix), body)
        } else {
            (None, bytes)
        };
        let (contrast, bytes) = if let Some(rest) = bytes.strip_prefix(RECORD_MAGIC) {
            let (header, bytes) = rest
                .split_at_checked(8)
                .ok_or("truncated record contrast")?;
            let words = header.as_chunks::<4>().0;
            let offset = u32::from_le_bytes(words[0]) as usize;
            let gain = f32::from_le_bytes(words[1]);
            if !(gain > 0. && gain <= 8.) {
                return Err("invalid record contrast gain".into());
            }
            (Some((offset, gain)), bytes)
        } else {
            (None, bytes)
        };
        let (cue_swap, bytes) = CueSwap::decode(bytes, positions)?;
        let (lag_curves, bytes) = LagCurves::decode(bytes, positions)?;
        let excess = bytes.starts_with(EXCESS_MAGIC);
        let adaptive = excess || bytes.starts_with(ADAPTIVE_MAGIC);
        let curved = adaptive || bytes.starts_with(CURVE_MAGIC);
        let uses_cue_match = curved || bytes.starts_with(CUE_MAGIC);
        let has_gain = uses_cue_match || bytes.starts_with(MASS_MAGIC);
        let params_at = HEADER
            + if adaptive {
                16
            } else if curved {
                12
            } else if has_gain {
                4
            } else {
                0
            };
        let start = params_at + 4 * count;
        if bytes.len() < start + 2 * ITEM_BYTES
            || (cue_swap.is_some() && bytes.starts_with(MASS_MAGIC))
            || (!curved && lag_curves.lags().next().is_some())
            || !(bytes.len() - start).is_multiple_of(ITEM_BYTES)
            || !(has_gain || bytes.starts_with(MAGIC))
        {
            return Err("invalid binding readout size, header or digest".into());
        }
        let items = (bytes.len() - start) / ITEM_BYTES;
        if 2 * items > self.pair_mass_logit_count(1)?.min(MAX_VALUES)
            || &bytes[MAGIC.len()..HEADER] != self.checkpoint()?.1.as_bytes()
        {
            return Err("binding readout does not match blend".into());
        }
        let params = bytes[params_at..start]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let mut pairs = Vec::with_capacity(items * 2);
        let mut offsets = Vec::with_capacity(items);
        for triple in bytes[start..].as_chunks::<ITEM_BYTES>().0 {
            let words = triple.as_chunks::<4>().0;
            pairs.push(u32::from_le_bytes(words[0]) as usize);
            pairs.push(u32::from_le_bytes(words[1]) as usize);
            offsets.push(f32::from_le_bytes(words[2]));
        }
        let mut readout = QueryBindingReadout::new(self, pairs, params, offsets)?;
        readout.lag_curves = lag_curves;
        readout.cue_swap = cue_swap;
        if readout.cue_route_weight().is_some()
            && (!curved || readout.lag_curves.lags().next().is_some())
        {
            return Err("cue route requires a pooled cue curve".into());
        }
        if has_gain {
            let words = bytes[HEADER..params_at].as_chunks::<4>().0;
            let gain = f32::from_le_bytes(words[0]);
            if curved {
                readout.cue_curve = Some(CueCurve::checked(
                    f32::from_le_bytes(words[1]),
                    f32::from_le_bytes(words[2]),
                )?);
            }
            // Only 04 can preserve a fitted curve before the lift is active.
            if adaptive {
                let mix = f32::from_le_bytes(words[3]);
                // 06 carries the evidence rule even when the linear margin wins.
                if !(QueryBindingReadout::RESPONSE_MIXES.contains(&mix)
                    || (excess && mix.to_bits() == 0))
                {
                    return Err("invalid adaptive item mass mix".into());
                }
                readout.item_mass_mix = mix;
            }
            let curve_only = curved && !adaptive && gain.to_bits() == 0;
            if !curve_only {
                if !(gain > 0. && gain <= 8.)
                    || readout.parameters.last() == Some(&0.)
                    || readout.pairs.len() == self.pair_mass_logit_count(1)?
                {
                    return Err("invalid item mass gain or disabled head".into());
                }
                readout.item_mass_gain = gain;
                readout.cue_weight = if excess {
                    CueWeight::Excess
                } else if uses_cue_match {
                    CueWeight::Match
                } else {
                    CueWeight::Off
                };
            }
        }
        if let Some((offset, _)) = contrast {
            readout.check_record_offset(offset)?;
            readout.record_contrast = contrast;
        }
        if let Some(mix) = feedback {
            readout.check_record_mass()?;
            readout.record_mass_mix = mix;
        }
        if let Some(response) = response {
            readout.check_cue_response()?;
            readout.cue_response = Some(response);
        }
        if alias.is_some() && readout.record_contrast.is_none() {
            return Err("record alias calibration requires record contrast".into());
        }
        readout.record_alias = alias;
        if let Some(policy) = boundary {
            readout.check_boundary(policy.reject)?;
            readout.boundary = Some(policy);
        }
        if let Some(mut direction) = direction {
            direction.prepare_for(&readout)?;
            if let Some(field) = &mut fallback {
                field.prepare_for(&readout)?;
                direction.check_fallback(field)?;
            }
            readout.direction = Some(direction);
            readout.query_fallback = fallback;
        } else if fallback.is_some() {
            return Err("query fallback requires primary references".into());
        }
        Ok(readout)
    }
}
