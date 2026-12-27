// SPDX-License-Identifier: AGPL-3.0-or-later
//! Value-only checkpoints. The application supplies the ordered identities;
//! no serialization of autograd, future edit plans, or permissions outside a chain.
use super::{invalid, row_major, AutogradTensor, ChoiceLedger, PureResult, Tensor, MAX_SIZE};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const VERSION: &str = "spiraltorch.choice_ledger.v1";

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ChoiceLedgerAxes {
    pub row_ids: Vec<String>,
    pub column_ids: Vec<String>,
}

impl ChoiceLedgerAxes {
    fn check(&self, shape: (usize, usize)) -> PureResult<()> {
        if self.row_ids.len() != shape.0
            || self.column_ids.len() != shape.1
            || !(1..=MAX_SIZE).contains(&shape.0)
            || !(2..=MAX_SIZE).contains(&shape.1)
        {
            return Err(invalid(
                "ledger handoff needs ordered IDs for 1..=64 rows and 2..=64 columns",
            ));
        }
        for axis in [&self.row_ids, &self.column_ids] {
            let mut seen = BTreeSet::new();
            for id in axis {
                if id.trim().is_empty() || id.len() > 64 || !seen.insert(id) {
                    return Err(invalid(
                        "ledger IDs must be unique per axis, nonblank and at most 64 UTF-8 bytes",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Portable, unsigned data for a trusted handoff. Row-major u32 bits preserve
/// all finite f32 values, including the sign of zero, across JSON runtimes.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ChoiceLedgerSnapshot {
    pub contract_version: String,
    #[serde(deserialize_with = "named_axes")]
    pub axes: ChoiceLedgerAxes,
    pub write_mask: Vec<bool>,
    pub logit_bits: Vec<u32>,
}

// Struct derives also accept positional sequences. Do not silently interpret
// two anonymous arrays as named axes in the portable checkpoint.
fn named_axes<'de, D: serde::Deserializer<'de>>(d: D) -> Result<ChoiceLedgerAxes, D::Error> {
    struct NamedAxes;
    impl<'de> serde::de::Visitor<'de> for NamedAxes {
        type Value = ChoiceLedgerAxes;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an object with row_ids and column_ids")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(self, m: M) -> Result<Self::Value, M::Error> {
            ChoiceLedgerAxes::deserialize(serde::de::value::MapAccessDeserializer::new(m))
        }
    }
    d.deserialize_map(NamedAxes)
}

impl ChoiceLedger {
    /// Fork this branch with a narrower policy. It is never legal to unlock
    /// a sealed row here. This preserves gradient history, unlike detach.
    pub fn restrict(&self, write_mask: Vec<bool>) -> PureResult<Self> {
        if write_mask.len() != self.write_mask().len()
            || write_mask
                .iter()
                .zip(self.write_mask())
                .any(|(new, old)| *new && !*old)
        {
            return Err(invalid(
                "ledger restriction must keep the same rows and cannot unlock a row",
            ));
        }
        Ok(Self {
            write_mask: write_mask.into(),
            ..self.clone()
        })
    }

    /// The caller attests to the current row and column order at export time.
    pub fn snapshot(&self, axes: ChoiceLedgerAxes) -> PureResult<ChoiceLedgerSnapshot> {
        axes.check(self.state.shape())?;
        let values = row_major(self.state.value(), "choice ledger snapshot logits")?;
        Ok(ChoiceLedgerSnapshot {
            contract_version: VERSION.into(),
            axes,
            write_mask: self.write_mask().to_vec(),
            logit_bits: values.data().iter().map(|v| v.to_bits()).collect(),
        })
    }

    /// Start a new constant history. Require independently supplied axis and
    /// policy expectations; never infer or broaden them from the saved data.
    pub fn from_snapshot(
        snapshot: ChoiceLedgerSnapshot,
        expected: &ChoiceLedgerAxes,
        write_mask: &[bool],
    ) -> PureResult<Self> {
        if snapshot.contract_version != VERSION {
            return Err(invalid("unsupported ledger version"));
        }
        let dimensions = (snapshot.write_mask.len(), snapshot.axes.column_ids.len());
        snapshot.axes.check(dimensions)?;
        if *expected != snapshot.axes {
            return Err(invalid(
                "ledger row or column IDs differ from expected order",
            ));
        }
        if write_mask != snapshot.write_mask {
            return Err(invalid("ledger write_mask differs from expected policy"));
        }
        let (rows, cols) = dimensions;
        if snapshot.logit_bits.len() != rows * cols {
            return Err(invalid("ledger logit_bits length differs from axes"));
        }
        let values: Vec<_> = snapshot
            .logit_bits
            .into_iter()
            .map(f32::from_bits)
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("ledger logit_bits must encode finite f32 values"));
        }
        let state = AutogradTensor::constant(Tensor::from_vec(rows, cols, values)?)?;
        Self::new(&state, snapshot.write_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChoicePatch, ChoicePatchGeometry};

    fn axes() -> ChoiceLedgerAxes {
        ChoiceLedgerAxes {
            row_ids: vec!["frozen".into(), "draft".into()],
            column_ids: vec!["a".into(), "b".into()],
        }
    }

    #[test]
    fn exact_roundtrip_drops_graph_but_not_policy_or_next_update() -> PureResult<()> {
        let initial = AutogradTensor::variable(Tensor::from_vec(
            2,
            2,
            vec![-0., f32::from_bits(1), 4., -0.1],
        )?)?;
        let origin = ChoiceLedger::new(&initial, vec![false, true])?;
        let plan = ChoicePatch::new(vec![vec![0, 1], vec![1, 0]], ChoicePatchGeometry::Root)?;
        let route = AutogradTensor::variable(Tensor::from_vec(1, 2, vec![1., 0.])?)?;
        let branch = origin.advance(&route, plan.clone())?;
        let saved = branch.snapshot(axes())?;
        assert_eq!(&saved.logit_bits[..2], &[1 << 31, 1]);
        let raw = serde_json::to_string(&saved).unwrap();
        let mut positional = serde_json::to_value(&saved).unwrap();
        positional["axes"] = serde_json::json!([["frozen", "draft"], ["a", "b"]]);
        assert!(serde_json::from_value::<ChoiceLedgerSnapshot>(positional).is_err());
        let other = ChoiceLedger::from_snapshot(
            serde_json::from_str(&raw).unwrap(),
            &axes(),
            origin.write_mask(),
        )?;
        assert!(!other.state().requires_grad());
        assert_eq!(other.snapshot(axes())?, saved);
        let x = branch.advance(&route, plan.clone())?;
        let y = other.advance(&route, plan)?;
        assert_eq!(x.snapshot(axes())?, y.snapshot(axes())?);
        let closed = y.restrict(vec![false, false])?;
        assert!(closed.state().requires_grad());
        assert!(closed.restrict(vec![false, true]).is_err());
        assert!(closed.restrict(vec![false]).is_err());
        assert_eq!(y.write_mask(), &[false, true]);
        Ok(())
    }

    #[test]
    fn handoff_rejects_relabelled_or_malformed_frames() -> PureResult<()> {
        let state = AutogradTensor::constant(Tensor::zeros(2, 2)?)?;
        let ledger = ChoiceLedger::new(&state, vec![false, true])?;
        let original = ledger.snapshot(axes())?;
        let good = [false, true];
        let reject = |saved| assert!(ChoiceLedger::from_snapshot(saved, &axes(), &good).is_err());
        let mut bad = original.clone();
        bad.axes.row_ids.reverse();
        reject(bad);
        let mut bad = original.clone();
        bad.axes.column_ids.reverse();
        reject(bad);
        let mut bad = original.clone();
        bad.contract_version.push('2');
        reject(bad);
        let mut bad = original.clone();
        bad.write_mask[0] = true;
        reject(bad);
        let mut bad = original.clone();
        bad.logit_bits.pop();
        reject(bad);
        for v in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
            let mut bad = original.clone();
            bad.logit_bits[0] = v.to_bits();
            reject(bad);
        }
        for id in [" ".into(), "frozen".into(), "x".repeat(65)] {
            let mut malformed = axes();
            malformed.row_ids[1] = id;
            assert!(ledger.snapshot(malformed).is_err());
        }
        Ok(())
    }
}
