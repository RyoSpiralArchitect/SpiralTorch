//! Compact, pre-admission observations. Never recover a prior by subtracting rounded scores.
use super::*;

#[derive(Clone)]
pub(super) struct Projected {
    pub(super) candidate_ids: [usize; 3],
    pub(super) scores: [f64; 3],
    pub(super) lanes: [[f64; 2]; 3],
    pub(super) complete: bool,
    pub(super) scoped: bool,
    pub(super) residual: Option<CausalLmSpanResidualDecision>,
    pub(super) feature_work: Option<CausalLmSpanMarkerWork>,
    pub(super) governor_support: Option<[[f64; 2]; 3]>,
}

pub(in super::super) struct PolarityProjection {
    projected: Projected,
    governors: [[Option<usize>; 2]; 3],
}

impl NativeCausalLmSpanKeySelector {
    pub(in super::super) fn admit_polarity_source(&self) -> CausalLmResult<()> {
        if !self
            .wire
            .support
            .as_ref()
            .is_some_and(support::Stored::uses_carrier)
            || self.polarity_source_selector_id().is_some()
        {
            return Err("prepare polarity queries on the original signed carrier fit".into());
        }
        Ok(())
    }
    pub(in super::super) fn polarity_projection(
        &self,
        model: &NativeCausalLm,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
        cache: Option<&marker_cache::Local>,
    ) -> CausalLmResult<PolarityProjection> {
        let mut governors = [[None; 2]; 3];
        // Governor membership is read in the raw carrier frame, before orientation can erase a marker.
        let (projected, _, _) = self.project(
            model,
            c,
            fields,
            mask,
            cache,
            (Coordinates::Carrier, |_, m| {
                governors = support::Stored::governors(c, fields, m);
            }),
        )?;
        Ok(PolarityProjection {
            projected,
            governors,
        })
    }
}
impl PolarityProjection {
    pub(in super::super) fn decision(
        &self,
        selector: &NativeCausalLmSpanKeySelector,
    ) -> CausalLmResult<CausalLmSpanKeyDecision> {
        let mut p = self.projected.clone();
        let support = selector
            .wire
            .support
            .as_ref()
            .ok_or("missing fitted carrier")?;
        p.governor_support = Some(support.control_prepared(
            self.governors,
            p.governor_support.ok_or("missing projected carrier")?,
        ));
        // Signed-carrier validation excludes trained scope-null gates; all other admission is live.
        selector.finish_projection(p, None, None).map(|(d, _)| d)
    }
}
