// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tight integer bounds when a second observation constrains some cells.
//! The unconstrained vertex-cover proof does not apply to capped edges.

use super::{inventory_total, ChoiceEventError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod network;
mod question;
pub use question::{
    ChoiceCellQuestion, ChoiceEventQuestion, ChoiceEventQuestionError, ChoiceEventQuestionReason,
    ChoiceEventQuestionRequest, ChoiceEventRange, ChoiceEventSplit,
};
#[cfg(test)]
mod tests;
use network::Network;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ChoiceLimitError {
    #[error(transparent)]
    Inventory(#[from] ChoiceEventError),
    #[error("give one or more distinct cell limits, at most one per cell")]
    Size,
    #[error(
        "limit {0} needs a new in-range row/column pair and at least one endpoint, lower <= upper"
    )]
    Cell(usize),
}

fn endpoint<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    u32::deserialize(d).map(Some)
}

#[derive(Clone, Debug)]
pub struct ChoiceCellLimit {
    pub row: usize,
    pub column: usize,
    pub lower: Option<u32>,
    pub upper: Option<u32>,
}

use super::super::wire::named_fields;

impl<'de> Deserialize<'de> for ChoiceCellLimit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            row: usize,
            column: usize,
            #[serde(default, deserialize_with = "endpoint")]
            lower: Option<u32>,
            #[serde(default, deserialize_with = "endpoint")]
            upper: Option<u32>,
        }
        let Fields {
            row,
            column,
            lower,
            upper,
        } = named_fields(d, "a named row, column and lower or upper limit")?;
        Ok(Self {
            row,
            column,
            lower,
            upper,
        })
    }
}

super::super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoiceLimitedEventRequest {
        pub left: Vec<u32>,
        pub right: Vec<u32>,
        pub event: Vec<Vec<bool>>,
        pub limits: Vec<ChoiceCellLimit>,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceLimitedEventWitness {
    /// Event count, including for the maximum which minimizes non-events.
    pub count: u64,
    pub table: Vec<Vec<u32>>,
    /// For unit cost c, reduced cost = c + left[i] - right[j].
    /// It must be nonnegative below the cap and nonpositive above the floor.
    pub left_potential: Vec<i32>,
    pub right_potential: Vec<i32>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ChoiceLimitObstruction {
    /// A set of mandatory pairs already overspends this inventory.
    Lower {
        axis: &'static str,
        index: usize,
        required: u64,
        available: u64,
    },
    /// Source-side row/column IDs in the network after reserving minima.
    /// The cut cannot pass the remaining inventory.
    Cut {
        rows: Vec<usize>,
        columns: Vec<usize>,
        required: u64,
        available: u64,
    },
}

#[derive(Debug, Serialize)]
pub struct ChoiceLimitedEventBounds {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub total: u64,
    pub feasible: bool,
    pub obstruction: Option<ChoiceLimitObstruction>,
    pub minimum: Option<ChoiceLimitedEventWitness>,
    pub maximum: Option<ChoiceLimitedEventWitness>,
}

struct Inventory {
    lower: Vec<Vec<u32>>,
    upper: Vec<Vec<u32>>,
    rows: Vec<u64>,
    columns: Vec<u64>,
}

fn reserve(
    axis: &'static str,
    values: &[u32],
    reserved: Vec<u64>,
) -> Result<Vec<u64>, ChoiceLimitObstruction> {
    values
        .iter()
        .zip(reserved)
        .enumerate()
        .map(|(index, (&value, required))| {
            let available = u64::from(value);
            available
                .checked_sub(required)
                .ok_or(ChoiceLimitObstruction::Lower {
                    axis,
                    index,
                    required,
                    available,
                })
        })
        .collect()
}

#[derive(Clone)]
struct CellBounds {
    lower: Vec<Vec<u32>>,
    upper: Vec<Vec<u32>>,
}

impl CellBounds {
    fn new(n: usize, m: usize, limits: &[ChoiceCellLimit]) -> Result<Self, ChoiceLimitError> {
        if limits.len() > n * m {
            return Err(ChoiceLimitError::Size);
        }
        let mut lower = vec![vec![0; m]; n];
        let mut upper = vec![vec![u32::MAX; m]; n];
        let mut seen = vec![vec![false; m]; n];
        for (k, limit) in limits.iter().enumerate() {
            let (i, j) = (limit.row, limit.column);
            let lo = limit.lower.unwrap_or(0);
            let hi = limit.upper.unwrap_or(u32::MAX);
            if i >= n
                || j >= m
                || seen[i][j]
                || (limit.lower.is_none() && limit.upper.is_none())
                || lo > hi
            {
                return Err(ChoiceLimitError::Cell(k));
            }
            seen[i][j] = true;
            lower[i][j] = lo;
            upper[i][j] = hi;
        }
        Ok(Self { lower, upper })
    }
}

impl ChoiceLimitedEventRequest {
    pub fn evaluate(&self) -> Result<ChoiceLimitedEventBounds, ChoiceLimitError> {
        let total = inventory_total(&self.left, &self.right, &self.event)?;
        if self.limits.is_empty() {
            return Err(ChoiceLimitError::Size);
        }
        let cells = CellBounds::new(self.left.len(), self.right.len(), &self.limits)?;
        let ends = cells.solve(&self.left, &self.right, &self.event);
        let mut result = ChoiceLimitedEventBounds {
            contract_version: "spiraltorch.choice_limited_event_bounds.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            total,
            feasible: ends.is_ok(),
            obstruction: None,
            minimum: None,
            maximum: None,
        };
        match ends {
            Ok((min, max)) => {
                result.minimum = Some(min);
                result.maximum = Some(max);
            }
            Err(reason) => result.obstruction = Some(reason),
        }
        Ok(result)
    }
}

impl CellBounds {
    fn solve(
        self,
        left: &[u32],
        right: &[u32],
        event: &[Vec<bool>],
    ) -> Result<(ChoiceLimitedEventWitness, ChoiceLimitedEventWitness), ChoiceLimitObstruction>
    {
        let Self { lower, upper } = self;
        let mut rows = vec![0_u64; left.len()];
        let mut columns = vec![0_u64; right.len()];
        for (i, row) in lower.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                rows[i] += u64::from(value);
                columns[j] += u64::from(value);
            }
        }
        let inventory = Inventory {
            lower,
            upper,
            rows: reserve("left", left, rows)?,
            columns: reserve("right", right, columns)?,
        };
        Ok((
            inventory.extreme(event, false)?,
            inventory.extreme(event, true)?,
        ))
    }
}

impl Inventory {
    fn extreme(
        &self,
        event: &[Vec<bool>],
        maximize: bool,
    ) -> Result<ChoiceLimitedEventWitness, ChoiceLimitObstruction> {
        let n = self.rows.len();
        let m = self.columns.len();
        let source = n + m;
        let mut net = Network::new(source);
        for (i, &supply) in self.rows.iter().enumerate() {
            net.link(source, i, supply, 0);
            for (j, &hit) in event[i].iter().enumerate() {
                let cap = self.upper[i][j] - self.lower[i][j];
                // For the maximum, minimize the count of non-events.
                net.link(i, n + j, u64::from(cap), i32::from(hit != maximize));
            }
        }
        for (j, &demand) in self.columns.iter().enumerate() {
            net.link(n + j, source + 1, demand, 0);
        }
        let required = self.rows.iter().sum();
        net.solve(required)
            .map_err(|(side, available)| ChoiceLimitObstruction::Cut {
                rows: (0..n).filter(|&i| side[i]).collect(),
                columns: (0..m).filter(|&j| side[n + j]).collect(),
                required,
                available,
            })?;
        let mut table = self.lower.clone();
        let mut count = 0;
        for (i, row) in table.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += net.used(i, n + j) as u32; // At most upper - lower.
                if event[i][j] {
                    count += u64::from(*value);
                }
            }
        }
        Ok(ChoiceLimitedEventWitness {
            count,
            table,
            left_potential: net.potentials[..n].to_vec(),
            right_potential: net.potentials[n..n + m].to_vec(),
        })
    }
}
