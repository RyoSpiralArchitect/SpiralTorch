//! Build a bounded vocabulary-free decoder probe independently in each declaration field.
use super::*;

pub(super) const WINDOW: usize = 8;
const MAX_BLOCK_TOKENS: usize = 131_072;
const MAX_DENSE_VALUES: usize = 8_388_608;

#[derive(Default, Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Feature {
    #[default]
    TokenEmbedding,
    CausalHidden,
    MaskedHidden,
    CausalDelta,
    MaskedDelta,
    LocalScopeEffect,
    GovernorCarrierDelta,
    LocalModifierCarrier,
    LocalGovernorInteraction,
    LocalPolarizedCarrier,
    LocalPolarizedGoverned,
}
impl Feature {
    pub(super) fn polar(self) -> bool {
        matches!(
            self,
            Self::LocalPolarizedCarrier | Self::LocalPolarizedGoverned
        )
    }
    pub(super) fn parameter_width(self, width: usize) -> usize {
        if self == Self::LocalPolarizedGoverned {
            2 * width
        } else {
            width
        }
    }
    pub(super) fn is_scope_contrast(self) -> bool {
        matches!(
            self,
            Self::LocalModifierCarrier
                | Self::LocalGovernorInteraction
                | Self::LocalPolarizedCarrier
                | Self::LocalPolarizedGoverned
        )
    }
    pub(super) fn is_scope(self) -> bool {
        self == Self::LocalScopeEffect || self.is_scope_contrast()
    }
    pub(super) fn is_embedding(&self) -> bool {
        *self == Self::TokenEmbedding
    }
    fn masked(self) -> bool {
        matches!(self, Self::MaskedHidden | Self::MaskedDelta)
    }
    fn delta(self) -> bool {
        matches!(
            self,
            Self::CausalDelta
                | Self::MaskedDelta
                | Self::LocalScopeEffect
                | Self::GovernorCarrierDelta
                | Self::LocalModifierCarrier
                | Self::LocalGovernorInteraction
                | Self::LocalPolarizedCarrier
                | Self::LocalPolarizedGoverned
        )
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::TokenEmbedding => "token_embedding",
            Self::CausalHidden => "causal_hidden",
            Self::MaskedHidden => "masked_hidden",
            Self::CausalDelta => "causal_delta",
            Self::MaskedDelta => "masked_delta",
            Self::LocalScopeEffect => "local_scope_effect",
            Self::GovernorCarrierDelta => "governor_carrier_delta",
            Self::LocalModifierCarrier => "local_modifier_carrier",
            Self::LocalGovernorInteraction => "local_governor_interaction",
            Self::LocalPolarizedCarrier => "local_polarized_carrier",
            Self::LocalPolarizedGoverned => "local_polarized_governed",
        }
    }
    pub(super) fn parse(name: &str) -> CausalLmResult<Self> {
        [
            Self::TokenEmbedding,
            Self::CausalHidden,
            Self::MaskedHidden,
            Self::CausalDelta,
            Self::MaskedDelta,
            Self::GovernorCarrierDelta,
        ]
        .into_iter()
        .find(|f| f.name() == name)
        .ok_or_else(|| "invalid span marker feature source".into())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanMarkerWork {
    pub windows: usize,
    pub tokens: usize,
    pub block_tokens: usize,
}
impl CausalLmSpanMarkerWork {
    // Distinct cases decode independently: only deduplicate within a table.
    fn charge(&mut self, work: &Self, width: usize) -> CausalLmResult<()> {
        if !work.valid() {
            return Err("invalid contextual marker work".into());
        }
        let total = Self {
            windows: self.windows.saturating_add(work.windows),
            tokens: self.tokens.saturating_add(work.tokens),
            block_tokens: self.block_tokens.saturating_add(work.block_tokens),
        };
        if !total.valid()
            || total
                .block_tokens
                .checked_mul(width)
                .is_none_or(|n| n > 32 * 1024 * 1024)
        {
            return Err("contextual marker fit or query exceeds its decoder work budget".into());
        }
        *self = total;
        Ok(())
    }

    pub(super) fn valid(&self) -> bool {
        self.windows <= 128 * 6 * 2
            && self.tokens >= self.windows
            && self.tokens <= self.windows * WINDOW
            && self.block_tokens >= self.tokens
            && self.block_tokens <= MAX_BLOCK_TOKENS
            && if self.tokens == 0 {
                self.block_tokens == 0
            } else {
                self.block_tokens % self.tokens == 0
            }
    }
}

fn unit(x: &[f32], origin: Option<&[f32]>) -> CausalLmResult<Vec<f32>> {
    unit_from(x.len(), |i| {
        f64::from(x[i]) - origin.map_or(0., |o| f64::from(o[i]))
    })
}

pub(super) fn unit_from(width: usize, at: impl Fn(usize) -> f64) -> CausalLmResult<Vec<f32>> {
    let sum = (0..width)
        .map(|i| {
            let v = at(i);
            v * v
        })
        .sum::<f64>();
    if !sum.is_finite() {
        return Err("nonfinite span selector feature".into());
    }
    let len = libm::sqrt(sum);
    Ok((0..width)
        .map(|i| if len == 0. { 0. } else { (at(i) / len) as f32 })
        .collect())
}

/// Only tokens since the last declared candidate can modify the current governor.
pub(super) fn local_start(field: &[usize], at: usize, names: [usize; 3]) -> usize {
    let lo = at.saturating_sub(WINDOW);
    field[lo..at]
        .iter()
        .rposition(|id| names.contains(id))
        .map_or(lo, |i| lo + i + 1)
}

fn key(
    field: &[usize],
    at: usize,
    candidates: [usize; 3],
    feature: Feature,
    mask: usize,
) -> Option<Vec<usize>> {
    let &marker = at.checked_sub(1).and_then(|i| field.get(i))?;
    if candidates.contains(&marker) {
        return None;
    }
    if feature.is_embedding() {
        return Some(vec![marker]);
    }
    if feature == Feature::GovernorCarrierDelta {
        // Both forwards end at the same grammar token; only its predecessor changes.
        return Some(vec![marker, mask]);
    }
    if feature.is_scope() {
        let start = local_start(field, at, candidates);
        return (at - start >= 2).then(|| {
            let phrase = &field[start..at];
            if matches!(
                feature,
                Feature::LocalModifierCarrier | Feature::LocalPolarizedCarrier
            ) {
                modifier::carrier(phrase, mask)
            } else {
                phrase.to_vec()
            }
        });
    }
    let mut window = field[at.saturating_sub(WINDOW)..at].to_vec();
    let n = window.len() - 1;
    for id in &mut window[..n] {
        if feature.masked() || candidates.contains(id) {
            *id = mask;
        }
    }
    Some(window)
}

pub(super) struct Table {
    pub(super) rows: Vec<Vec<f32>>,
    ids: BTreeMap<Vec<usize>, usize>,
    pub(super) source: Feature,
}
impl Table {
    pub(super) fn new(width: usize, source: Feature) -> Self {
        Self {
            rows: vec![vec![0.; source.parameter_width(width)]],
            ids: BTreeMap::new(),
            source,
        }
    }
    pub(super) fn markers(
        &mut self,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        mask: usize,
    ) -> [[usize; 2]; 3] {
        let names = c.map(|h| h.id);
        c.map(|h| {
            std::array::from_fn(|side| {
                let Some(k) = key(fields[side], h.offsets[side], names, self.source, mask) else {
                    return 0;
                };
                let next = self.ids.len() + 1;
                *self.ids.entry(k).or_insert(next)
            })
        })
    }
    /// Native/WASM use the same bounded operations. Do not run a decoder until
    /// all dimensions and the total frozen feature work have been admitted.
    pub(super) fn materialize(
        &mut self,
        model: &NativeCausalLm,
        mask: usize,
    ) -> CausalLmResult<Option<CausalLmSpanMarkerWork>> {
        self.materialize_cached(model, mask, None)
    }
    pub(super) fn materialize_cached(
        &mut self,
        model: &NativeCausalLm,
        mask: usize,
        cache: Option<&marker_cache::Local>,
    ) -> CausalLmResult<Option<CausalLmSpanMarkerWork>> {
        if self.source.is_embedding() {
            self.rows.resize_with(self.ids.len() + 1, Vec::new);
            for (k, &i) in &self.ids {
                self.rows[i] = unit(model.token.gather_rows(k)?.data(), None)?;
            }
            return Ok(None);
        }
        let mut states = self.windows(mask);
        let work = self.admit_windows(model, &states, &mut CausalLmSpanMarkerWork::default())?;
        self.decode(model, mask, cache, &mut states)?;
        Ok(Some(work))
    }

    fn neutral(source: Feature, k: &[usize], mask: usize) -> Vec<usize> {
        let mut v = k.to_vec();
        if source == Feature::GovernorCarrierDelta {
            v[0] = mask;
        } else if source.is_scope() {
            let n = v.len() - 1;
            v[..n].fill(mask);
        } else {
            *v.last_mut().unwrap() = mask;
        }
        v
    }
    fn windows(&self, mask: usize) -> BTreeMap<Vec<usize>, Vec<f32>> {
        let neutral = |k: &[usize]| Self::neutral(self.source, k, mask);
        let mut states = BTreeMap::<Vec<usize>, Vec<f32>>::new();
        for k in self.ids.keys() {
            states.entry(k.clone()).or_default();
            if self.source.delta() {
                states.entry(neutral(k)).or_default();
            }
            if matches!(
                self.source,
                Feature::LocalGovernorInteraction | Feature::LocalPolarizedGoverned
            ) {
                let carrier = modifier::carrier(k, mask);
                states.entry(neutral(&carrier)).or_default();
                states.entry(carrier).or_default();
            }
        }
        states
    }

    pub(super) fn preflight(
        &self,
        model: &NativeCausalLm,
        mask: usize,
        total: &mut CausalLmSpanMarkerWork,
    ) -> CausalLmResult<()> {
        if !self.source.is_embedding() {
            self.admit_windows(model, &self.windows(mask), total)?;
        }
        Ok(())
    }

    fn admit_windows(
        &self,
        model: &NativeCausalLm,
        states: &BTreeMap<Vec<usize>, Vec<f32>>,
        total: &mut CausalLmSpanMarkerWork,
    ) -> CausalLmResult<CausalLmSpanMarkerWork> {
        let width = model.config.width;
        let tokens = states.keys().map(Vec::len).sum::<usize>();
        let block_tokens = tokens
            .checked_mul(model.config.layers)
            .ok_or("contextual marker work overflow")?;
        let work = CausalLmSpanMarkerWork {
            windows: states.len(),
            tokens,
            block_tokens,
        };
        if states.len() * width + (self.ids.len() + 1) * self.source.parameter_width(width)
            > MAX_DENSE_VALUES
        {
            return Err("contextual marker fit or query exceeds its decoder work budget".into());
        }
        for k in states.keys() {
            model.context_input_count([1, k.len()])?;
        }
        total.charge(&work, width)?;
        Ok(work)
    }

    fn decode(
        &mut self,
        model: &NativeCausalLm,
        mask: usize,
        cache: Option<&marker_cache::Local>,
        states: &mut BTreeMap<Vec<usize>, Vec<f32>>,
    ) -> CausalLmResult<()> {
        for (k, row) in states.iter_mut() {
            // Even hits go through the logical work and model input admission above.
            if let Some(c) = cache {
                if let Some(hit) = c.get(k)? {
                    *row = hit;
                    continue;
                }
            }
            let h = model.decode_hidden(k, [1, k.len()])?;
            let last = h.gather_rows(&[k.len() - 1])?;
            let z = model.final_norm.forward(&last, model.config.norm_epsilon)?;
            *row = z.data().to_vec();
            if let Some(c) = cache {
                c.store(k, row)?;
            }
        }
        self.rows.resize_with(self.ids.len() + 1, Vec::new);
        let neutral = |k: &[usize]| Self::neutral(self.source, k, mask);
        for (k, &i) in &self.ids {
            self.rows[i] = if self.source == Feature::LocalPolarizedGoverned {
                let carrier = modifier::carrier(k, mask);
                let mut row = unit(&states[&carrier], Some(&states[&neutral(&carrier)]))?;
                row.extend(unit(&states[k], Some(&states[&neutral(k)]))?);
                row
            } else if self.source == Feature::LocalGovernorInteraction {
                let carrier = modifier::carrier(k, mask);
                modifier::interaction(
                    &states[k],
                    &states[&neutral(k)],
                    &states[&carrier],
                    &states[&neutral(&carrier)],
                )?
            } else {
                let origin = self.source.delta().then(|| states[&neutral(k)].as_slice());
                unit(&states[k], origin)?
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aggregate_marker_work_charges_each_execution_before_decode() {
        let mut total = CausalLmSpanMarkerWork::default();
        let case = CausalLmSpanMarkerWork {
            windows: 6,
            tokens: 48,
            block_tokens: 576,
        };
        for _ in 0..75 {
            total.charge(&case, 768).unwrap();
        }
        let before = total.clone();
        assert!(total.charge(&case, 768).is_err());
        assert_eq!(total, before);
        let mut total = CausalLmSpanMarkerWork::default();
        let case = CausalLmSpanMarkerWork {
            windows: 12,
            tokens: 12,
            block_tokens: 12,
        };
        for _ in 0..128 {
            total.charge(&case, 1).unwrap();
        }
        assert!(total.charge(&case, 1).is_err());
    }

    #[test]
    fn fixed_carrier_keeps_only_this_keys_ordered_modifiers() {
        let names = [8, 10, 12];
        let feature = Feature::LocalModifierCarrier;
        let a = [18, 31, 8, 23, 24, 32, 10, 33, 12];
        let b = [99, 77, 8, 23, 24, 55, 10, 33, 12];
        assert_eq!(key(&a, 6, names, feature, 1), Some(vec![23, 24, 1]));
        assert_eq!(key(&a, 6, names, feature, 1), key(&b, 6, names, feature, 1));
        assert_eq!(
            key(&a, 6, names, Feature::LocalGovernorInteraction, 1),
            Some(vec![23, 24, 32])
        );
        assert_eq!(key(&a, 8, names, feature, 1), None);
        assert_eq!(key(&[10, 8], 1, names, feature, 1), None);
        assert!(Feature::parse(feature.name()).is_err());
    }
    #[test]
    fn windows_end_at_the_marker_mask_candidate_names_and_bound_left_context() {
        let ids = [8, 10, 12];
        let field = [11, 15, 8, 3, 10, 4, 5, 7, 9, 12, 19];
        assert_eq!(
            key(&field, 9, ids, Feature::CausalHidden, 25).unwrap(),
            [15, 25, 3, 25, 4, 5, 7, 9]
        );
        assert_eq!(
            key(&field, 9, ids, Feature::MaskedHidden, 25).unwrap(),
            [25, 25, 25, 25, 25, 25, 25, 9]
        );
        assert_eq!(
            key(&field, 9, ids, Feature::TokenEmbedding, 25).unwrap(),
            [9]
        );
        assert_eq!(
            key(&field, 9, ids, Feature::GovernorCarrierDelta, 25).unwrap(),
            [9, 25]
        );
        assert!(key(&field, 3, ids, Feature::GovernorCarrierDelta, 25).is_none());
        assert!(key(&field, 0, ids, Feature::CausalDelta, 25).is_none());
        assert!(key(&field, 3, ids, Feature::CausalDelta, 25).is_none());
        assert!(!CausalLmSpanMarkerWork {
            windows: 1,
            tokens: 4,
            block_tokens: 5
        }
        .valid());
    }
}
