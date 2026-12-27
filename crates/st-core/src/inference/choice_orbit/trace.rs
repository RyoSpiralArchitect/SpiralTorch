// SPDX-License-Identifier: AGPL-3.0-or-later

//! Projected histories. Follow a few initial IDs through arbitrarily many
//! edits without storing frames or merging branches when positions coincide.

use super::MAX_ORBIT_SIZE;
use serde::Serialize;
use st_tensor::{AutogradTensor, Layout, PureResult, TensorError};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceTraceError {
    #[error("expected 2..=64 slots, 1..=64 paths and an in-range watch slot")]
    Size,
    #[error("starts must be nonempty, distinct initial IDs below width")]
    Starts,
    #[error("expected one shared permutation or one map per path, not both")]
    Maps,
    #[error("map {0} must send each slot (or holder role) to a distinct in-range destination")]
    Permutation(usize),
    #[error("expected distinct tracked initial IDs in {0}")]
    Ids(&'static str),
    #[error("gather orders require all initial IDs to be tracked")]
    Partial,
    #[error("include_hits requires a watch slot")]
    MissingWatch,
    #[error("choice trace step exceeds u32")]
    Overflow,
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceTraceSpec {
        pub width: usize,
        /// Start slots are permanent object IDs. Their order labels all frame columns.
        pub starts: Vec<usize>,
        pub paths: usize,
        /// Latch first arrival at this fixed slot (including step zero).
        pub watch: Option<usize>,
    }
}

super::wire::named_request! {
    #[derive(Debug, Default)]
    pub struct ChoiceTraceEdit {
        /// A single forward permutation for all paths.
        pub shared: Option<Vec<usize>>,
        /// Otherwise, one forward permutation per path, in the original order.
        pub maps: Option<Vec<Vec<usize>>>,
        /// If supplied, permute roles within this subset of tracked objects.
        /// Role i's current object moves to the pre-edit position of role map[i].
        pub holders: Option<Vec<usize>>,
    }
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceTraceQuery {
        pub ids: Vec<usize>,
        #[serde(default)]
        pub include_hits: bool,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ChoiceTrace {
    width: usize,
    starts: Vec<usize>,
    watch: Option<usize>,
    step: u32,
    positions: Vec<Vec<usize>>,
    first_hits: Option<Vec<Vec<Option<u32>>>>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct ChoiceTraceOutcome {
    pub positions: Vec<usize>,
    pub first_hits: Option<Vec<Option<u32>>>,
}

/// Groups for one query, not a replay log. Keep the requested IDs and
/// their order, watch ID and step alongside this table when archiving it.
#[derive(Debug, Serialize)]
pub struct ChoiceTraceOutcomes {
    outcomes: Vec<ChoiceTraceOutcome>,
    path_to_outcome: Vec<usize>,
}

/// One label, its original path IDs, and the corresponding readout column.
#[derive(Debug, Serialize)]
pub struct ChoiceWeightedOutcome {
    pub outcome: ChoiceTraceOutcome,
    pub paths: Vec<usize>,
    /// One f32 result per input law, widened exactly for JSON consumers.
    pub probabilities: Vec<f64>,
}

fn distinct(ids: &[usize], width: usize) -> bool {
    if ids.is_empty() || ids.len() > width {
        return false;
    }
    let mut seen = [false; MAX_ORBIT_SIZE];
    ids.iter()
        .all(|&id| id < width && !std::mem::replace(&mut seen[id], true))
}

impl ChoiceTraceSpec {
    pub fn build(self) -> Result<ChoiceTrace, ChoiceTraceError> {
        if !(2..=MAX_ORBIT_SIZE).contains(&self.width)
            || !(1..=MAX_ORBIT_SIZE).contains(&self.paths)
            || self.watch.is_some_and(|id| id >= self.width)
        {
            return Err(ChoiceTraceError::Size);
        }
        if !distinct(&self.starts, self.width) {
            return Err(ChoiceTraceError::Starts);
        }
        let first_hits = self.watch.map(|slot| {
            let hits = self
                .starts
                .iter()
                .map(|&id| (id == slot).then_some(0))
                .collect();
            vec![hits; self.paths]
        });
        Ok(ChoiceTrace {
            width: self.width,
            positions: vec![self.starts.clone(); self.paths],
            starts: self.starts,
            watch: self.watch,
            step: 0,
            first_hits,
        })
    }
}

impl ChoiceTrace {
    pub fn step(&self) -> u32 {
        self.step
    }

    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    pub fn positions(&self) -> &[Vec<usize>] {
        &self.positions
    }

    pub fn first_hits(&self) -> Option<&[Vec<Option<u32>>]> {
        self.first_hits.as_deref()
    }

    fn columns(&self, ids: &[usize], field: &'static str) -> Result<Vec<usize>, ChoiceTraceError> {
        if !distinct(ids, self.width) {
            return Err(ChoiceTraceError::Ids(field));
        }
        ids.iter()
            .map(|id| {
                self.starts
                    .iter()
                    .position(|k| k == id)
                    .ok_or(ChoiceTraceError::Ids(field))
            })
            .collect()
    }

    /// The source is unchanged, so a saved prefix can be forked or reused on error.
    pub fn advance(&self, edit: ChoiceTraceEdit) -> Result<Self, ChoiceTraceError> {
        let maps = match (&edit.shared, &edit.maps) {
            (Some(p), None) => std::slice::from_ref(p),
            (None, Some(rows)) if rows.len() == self.positions.len() => rows.as_slice(),
            _ => return Err(ChoiceTraceError::Maps),
        };
        let roles = edit
            .holders
            .as_deref()
            .map(|h| self.columns(h, "holders"))
            .transpose()?;
        let width = roles.as_ref().map_or(self.width, Vec::len);
        for (i, map) in maps.iter().enumerate() {
            if map.len() != width || !distinct(map, width) {
                return Err(ChoiceTraceError::Permutation(i));
            }
        }
        let mut next = self.clone();
        next.step = self.step.checked_add(1).ok_or(ChoiceTraceError::Overflow)?;
        for (path, dest) in next.positions.iter_mut().enumerate() {
            let map = if edit.shared.is_some() {
                &maps[0]
            } else {
                &maps[path]
            };
            let src = &self.positions[path];
            if let Some(cols) = &roles {
                // All reads are from the same pre-edit branch, including cycles.
                for (i, &col) in cols.iter().enumerate() {
                    dest[col] = src[cols[map[i]]];
                }
            } else {
                for (slot, &old) in dest.iter_mut().zip(src) {
                    *slot = map[old];
                }
            }
            if let (Some(slot), Some(hits)) = (self.watch, &mut next.first_hits) {
                for (&at, hit) in dest.iter().zip(&mut hits[path]) {
                    if at == slot && hit.is_none() {
                        *hit = Some(next.step);
                    }
                }
            }
        }
        Ok(next)
    }

    /// Inverse orders for gathering a canonical vector by destination slot.
    pub fn gather_orders(&self) -> Result<Vec<Vec<usize>>, ChoiceTraceError> {
        if self.starts.len() != self.width {
            return Err(ChoiceTraceError::Partial);
        }
        Ok(self
            .positions
            .iter()
            .map(|row| {
                let mut inverse = vec![0; self.width];
                for (&slot, &origin) in row.iter().zip(&self.starts) {
                    inverse[slot] = origin;
                }
                inverse
            })
            .collect())
    }

    /// Enumerate distinct tuples before taking any weighted average.
    pub fn outcomes(
        &self,
        query: ChoiceTraceQuery,
    ) -> Result<ChoiceTraceOutcomes, ChoiceTraceError> {
        let cols = self.columns(&query.ids, "ids")?;
        if query.include_hits && self.watch.is_none() {
            return Err(ChoiceTraceError::MissingWatch);
        }
        let keys: Vec<_> = self
            .positions
            .iter()
            .enumerate()
            .map(|(i, row)| ChoiceTraceOutcome {
                positions: cols.iter().map(|&k| row[k]).collect(),
                first_hits: self
                    .first_hits
                    .as_ref()
                    .filter(|_| query.include_hits)
                    .map(|hits| cols.iter().map(|&k| hits[i][k]).collect()),
            })
            .collect();
        let mut outcomes = keys.clone();
        outcomes.sort_unstable();
        outcomes.dedup();
        let path_to_outcome = keys
            .iter()
            .map(|k| outcomes.binary_search(k).expect("known outcome"))
            .collect();
        Ok(ChoiceTraceOutcomes {
            outcomes,
            path_to_outcome,
        })
    }
}

impl ChoiceTraceOutcomes {
    pub fn outcomes(&self) -> &[ChoiceTraceOutcome] {
        &self.outcomes
    }

    pub fn path_to_outcome(&self) -> &[usize] {
        &self.path_to_outcome
    }

    /// Inspect up to 64 laws without pairing compressed labels to raw path
    /// weights. This snapshot does not replace readout() for differentiation.
    pub fn weighted(&self, laws: &AutogradTensor) -> PureResult<Vec<ChoiceWeightedOutcome>> {
        let rows = laws.shape().0;
        if !(1..=MAX_ORBIT_SIZE).contains(&rows) {
            return Err(TensorError::InvalidValue {
                label: "weighted outcomes need 1..=64 laws",
            });
        }
        let mixed = self.readout(laws)?.value().to_layout(Layout::RowMajor)?;
        let mut columns: Vec<_> = self
            .outcomes
            .iter()
            .cloned()
            .map(|outcome| ChoiceWeightedOutcome {
                outcome,
                paths: vec![],
                probabilities: Vec::with_capacity(rows),
            })
            .collect();
        for (path, &column) in self.path_to_outcome.iter().enumerate() {
            columns[column].paths.push(path);
        }
        for row in mixed.data().chunks_exact(columns.len()) {
            for (record, &v) in columns.iter_mut().zip(row) {
                record.probabilities.push(f64::from(v));
            }
        }
        Ok(columns)
    }

    /// Each row is a law over the *original* paths. The returned columns are
    /// compact and ordered like outcomes(), not a product of marginal slots.
    pub fn readout(&self, laws: &AutogradTensor) -> PureResult<AutogradTensor> {
        let mut counts = vec![vec![0; self.outcomes.len()]; self.path_to_outcome.len()];
        for (row, &k) in counts.iter_mut().zip(&self.path_to_outcome) {
            row[k] = 1;
        }
        laws.choice_count_mixture(&counts)
    }
}

#[cfg(test)]
mod tests;
