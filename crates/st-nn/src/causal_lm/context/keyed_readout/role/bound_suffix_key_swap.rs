//! A matched supervised pair is constructed from a single observed wire, not asserted by ID.
use super::*;

pub struct NativeCausalLmSuffixKeySwapPair {
    cases: [NativeCausalLmPreparedBoundRoleContinuation; 2],
    keys: [usize; 2],
    slots: [usize; 2],
    values: [usize; 2],
}

impl NativeCausalLmBoundRolePrefix {
    /// Build two natural-coordinate examples differing only in declared key order.
    /// The caller supplies both supervised targets. Neither is supplied to inference.
    pub fn prepare_suffix_key_swap_pair(
        &self,
        ids: &[usize],
        route: CausalLmTokenCueRoute,
        keys: [usize; 2],
        slots: [usize; 2],
        targets: [usize; 2],
    ) -> CausalLmResult<NativeCausalLmSuffixKeySwapPair> {
        self.suffix_input_count(ids.len(), route)?;
        let witnesses = StoredSuffixReadout::witnesses_for(keys, slots)?;
        let tail = ids
            .len()
            .checked_sub(4)
            .ok_or("missing terminal value slots")?;
        let cue = route.position - self.token_count();
        let [i, j] = keys.map(|k| cue.checked_add(k).unwrap_or(usize::MAX));
        if j >= tail || ids[i] == ids[j] || ids[tail + witnesses[0]] != ids[tail + witnesses[1]] {
            return Err("key swap requires distinct pre-tail keys and matching witnesses".into());
        }
        let values = slots.map(|s| ids[tail + s]);
        if values[0] == values[1] || (targets != values && targets != [values[1], values[0]]) {
            return Err("expected opposite next-token targets from the two observed values".into());
        }
        let left = self.bind_suffix(ids, route)?;
        NativeCausalLmSuffixPositionPair::admit_views(&left)?;
        let mut swapped = ids.to_vec();
        swapped.swap(i, j);
        let right = self.bind_suffix(&swapped, route)?;
        let prepare = |v: NativeCausalLmBoundRoleReadout, t| {
            v.prepare_continuation(&CausalLmBoundRoleContinuationPlan {
                targets: vec![CausalLmBoundRoleContinuationTarget {
                    token_id: t,
                    foil_id: None,
                }],
            })
        };
        Ok(NativeCausalLmSuffixKeySwapPair {
            cases: [prepare(left, targets[0])?, prepare(right, targets[1])?],
            keys,
            slots,
            values,
        })
    }
}
impl NativeCausalLmSuffixKeySwapPair {
    pub const MAX_PAIRS: usize = NativeCausalLmSuffixPositionPair::MAX_PAIRS;
    pub fn preparation_ids(&self) -> [&str; 2] {
        self.cases.each_ref().map(|c| c.preparation_id())
    }
}

pub(super) struct PairSpec {
    pub(super) strength: f64,
    pub(super) order: Vec<usize>,
    pub(super) values: Vec<[usize; 2]>,
    pub(super) signs: Vec<f64>,
}

impl NativeCausalLmBoundRoleArtifact {
    /// Train against CE plus a smooth penalty on a two-value logit preference
    /// common to both key orders. A right-row permutation is an explicit control;
    /// all CE rows stay in their original order and are used exactly once.
    pub fn propose_suffix_key_swap_step(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        max_distance: f64,
        strength: f64,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.key_swap_step(pairs, max_distance, strength, right_order, None)
    }

    /// Constrain batch value-set mass against the actual same-radius ordinary
    /// CE candidate. Neither the candidate set nor the targets enter inference.
    pub fn propose_suffix_mass_guard_step(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        max_distance: f64,
        strength: f64,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.key_swap_step(
            pairs,
            max_distance,
            strength,
            right_order,
            Some(CausalLmSuffixMassSearch::Fixed),
        )
    }
    /// Measure a bounded set of directions at the same radius. Search visits use training rows only.
    pub fn propose_suffix_mass_search_step(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        max_distance: f64,
        strength: f64,
        search: CausalLmSuffixMassSearch,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        self.key_swap_step(pairs, max_distance, strength, right_order, Some(search))
    }
    fn key_swap_step(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        max_distance: f64,
        strength: f64,
        right_order: Option<&[usize]>,
        guarded: Option<CausalLmSuffixMassSearch>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        let (cases, spec) = self.key_swap_bank(pairs, strength, right_order)?;
        self.suffix_step_inner(
            &cases,
            max_distance,
            SuffixObjective::KeySwaps(spec, guarded, None),
        )
    }

    pub(super) fn key_swap_bank<'a>(
        &self,
        pairs: &[&'a NativeCausalLmSuffixKeySwapPair],
        strength: f64,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<(
        Vec<&'a NativeCausalLmPreparedBoundRoleContinuation>,
        PairSpec,
    )> {
        if !(1..=NativeCausalLmSuffixKeySwapPair::MAX_PAIRS).contains(&pairs.len())
            || !(0.0..=1.0).contains(&strength)
            || right_order.is_some_and(|v| v.len() != pairs.len())
        {
            return Err("invalid key swap pair count, strength or permutation length".into());
        }
        self.admit_suffix_work(2 * pairs.len())?;
        let slot = self
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        let order =
            right_order.map_or_else(|| (0..pairs.len()).collect::<Vec<_>>(), |v| v.to_vec());
        let mut used = vec![false; pairs.len()];
        let mut physical = HashSet::new();
        let mut cases = Vec::with_capacity(2 * pairs.len());
        let mut signs = Vec::with_capacity(pairs.len());
        for (pair, &j) in pairs.iter().zip(&order) {
            if j >= pairs.len() || std::mem::replace(&mut used[j], true) {
                return Err("right order must be a bijection".into());
            }
            if !slot.has_key_layout(pair.keys, pair.slots) {
                return Err("pair and readout key/value layouts differ".into());
            }
            let other = pairs[j].values;
            signs.push(if pair.values == other {
                1.
            } else if pair.values == [other[1], other[0]] {
                -1.
            } else {
                return Err("crossed rows must compare the same unordered value IDs".into());
            });
            for c in &pair.cases {
                let view = c.point(1)?.0;
                if !physical.insert(view.preparation_digests().0) {
                    return Err("duplicate physical key swap row".into());
                }
                cases.push(c);
            }
        }
        let spec = PairSpec {
            strength,
            order,
            values: pairs.iter().map(|p| p.values).collect(),
            signs,
        };
        Ok((cases, spec))
    }
}
