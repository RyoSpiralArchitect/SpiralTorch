// SPDX-License-Identifier: AGPL-3.0-or-later

//! Sharp event counts over *all* pairings of two observed inventories.
//! Neither independence nor a restricted weave menu is an evidence constraint.

use super::MAX_ORBIT_SIZE;
use serde::Serialize;
use std::collections::VecDeque;
use thiserror::Error;

mod limited;
pub use limited::{
    ChoiceCellLimit, ChoiceCellQuestion, ChoiceEventQuestion, ChoiceEventQuestionError,
    ChoiceEventQuestionReason, ChoiceEventQuestionRequest, ChoiceEventRange, ChoiceEventSplit,
    ChoiceLimitError, ChoiceLimitObstruction, ChoiceLimitedEventBounds, ChoiceLimitedEventRequest,
    ChoiceLimitedEventWitness,
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceEventError {
    #[error("event bounds need two histograms of 2..=64 counts")]
    Size,
    #[error("event bounds need equal, positive inventory totals")]
    Total,
    #[error("event must have one boolean per left/right pair, in left-major order")]
    Shape,
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceEventRequest {
        pub left: Vec<u32>,
        pub right: Vec<u32>,
        /// True exactly where a pairing counts towards the event.
        pub event: Vec<Vec<bool>>,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceEventWitness {
    /// Event count (not its complement), including for the minimum.
    pub count: u64,
    /// An actual pairing, indexed by left ID then right ID.
    pub table: Vec<Vec<u32>>,
    /// A weighted vertex cover of the event (maximum) or its complement
    /// (minimum). Sum the original counts at these IDs for the upper bound.
    pub cover_left: Vec<usize>,
    pub cover_right: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct ChoiceEventBounds {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub total: u64,
    pub minimum: ChoiceEventWitness,
    pub maximum: ChoiceEventWitness,
}

fn inventory_total(
    left: &[u32],
    right: &[u32],
    event: &[Vec<bool>],
) -> Result<u64, ChoiceEventError> {
    let n = left.len();
    let m = right.len();
    if !(2..=MAX_ORBIT_SIZE).contains(&n) || !(2..=MAX_ORBIT_SIZE).contains(&m) {
        return Err(ChoiceEventError::Size);
    }
    let total: u64 = left.iter().copied().map(u64::from).sum();
    if total == 0 || total != right.iter().copied().map(u64::from).sum::<u64>() {
        return Err(ChoiceEventError::Total);
    }
    if event.len() != n || event.iter().any(|row| row.len() != m) {
        return Err(ChoiceEventError::Shape);
    }
    Ok(total)
}

impl ChoiceEventRequest {
    /// Counts refer to one population seen from two sides, not samples
    /// from populations of different sizes. Zero-count IDs are allowed.
    pub fn evaluate(&self) -> Result<ChoiceEventBounds, ChoiceEventError> {
        let total = inventory_total(&self.left, &self.right, &self.event)?;
        Ok(ChoiceEventBounds {
            contract_version: "spiraltorch.choice_event_bounds.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            total,
            minimum: self.extremum(total, false),
            maximum: self.extremum(total, true),
        })
    }

    fn extremum(&self, total: u64, wanted: bool) -> ChoiceEventWitness {
        let n = self.left.len();
        let m = self.right.len();
        let source = n + m;
        let sink = source + 1;
        // Capacities stay below 2^38 + 1. Never expand a count into copies.
        let mut cap = vec![vec![0_u64; sink + 1]; sink + 1];
        for (i, row) in self.event.iter().enumerate() {
            cap[source][i] = self.left[i].into();
            for (j, &hit) in row.iter().enumerate() {
                if hit == wanted {
                    cap[i][n + j] = total + 1;
                }
            }
        }
        for (j, &count) in self.right.iter().enumerate() {
            cap[n + j][sink] = count.into();
        }
        let mut flow = 0;
        let mut parent = vec![usize::MAX; sink + 1];
        let mut queue = VecDeque::new();
        loop {
            parent.fill(usize::MAX);
            parent[source] = source;
            queue.clear();
            queue.push_back(source);
            while let Some(u) = queue.pop_front() {
                if u == sink {
                    break;
                }
                for (v, &remaining) in cap[u].iter().enumerate() {
                    if remaining != 0 && parent[v] == usize::MAX {
                        parent[v] = u;
                        queue.push_back(v);
                    }
                }
            }
            if parent[sink] == usize::MAX {
                break;
            }
            let mut sent = total;
            let mut v = sink;
            while v != source {
                let u = parent[v];
                sent = sent.min(cap[u][v]);
                v = u;
            }
            v = sink;
            while v != source {
                let u = parent[v];
                cap[u][v] -= sent;
                cap[v][u] += sent;
                v = u;
            }
            flow += sent;
        }

        // Every remaining left/right pair is outside the matched event,
        // or it would be another augmenting path. Complete the inventory
        // without changing the optimum. The last search gives its cut.
        let mut table = vec![vec![0; m]; n];
        for (i, row) in table.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                let rest = cap[source][i].min(cap[n + j][sink]);
                cap[source][i] -= rest;
                cap[n + j][sink] -= rest;
                *entry = (cap[n + j][i] + rest) as u32; // At most the left count.
            }
        }
        ChoiceEventWitness {
            count: if wanted { flow } else { total - flow },
            table,
            cover_left: (0..n).filter(|&i| parent[i] == usize::MAX).collect(),
            cover_right: (0..m).filter(|&j| parent[n + j] != usize::MAX).collect(),
        }
    }
}

#[cfg(test)]
mod tests;
