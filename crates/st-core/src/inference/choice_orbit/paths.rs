// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compose each possible history before taking a readout. Two sequences
//! with identical one-step marginals can imply different final relations.

use super::{ChoiceTransport, ChoiceTransportError, MAX_ORBIT_SIZE};
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ChoicePathError {
    #[error("expected 1..=64 paths, 1..=63 edits, 2..=64 IDs, at most 4096 path-frame-ID cells")]
    Size,
    #[error("path {0} has a different edit count")]
    Length(usize),
    #[error("invalid choice path {path}: {source}")]
    Transition {
        path: usize,
        source: ChoiceTransportError,
    },
}

super::wire::named_request! {
    #[derive(Debug)]
    pub struct ChoicePathRequest {
        /// paths[h][t][i] is the destination of local ID i at step t of hypothesis h.
        pub paths: Vec<Vec<Vec<usize>>>,
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceFrontier {
    /// Each row maps initial IDs to current IDs. Pass these to a choice
    /// patch on the *initial* logits, not on the previous frontier.
    pub candidates: Vec<Vec<usize>>,
    /// Some(id) iff every declared path sends that initial ID to id.
    /// No probability or majority threshold can erase a dissenting path.
    pub unanimous: Vec<Option<usize>>,
}

#[derive(Debug, Serialize)]
pub struct ChoicePathReport {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    /// Includes the common initial frame. Candidate row order never changes.
    pub frames: Vec<ChoiceFrontier>,
}

impl ChoicePathRequest {
    /// Preserve path identities and multiplicities, even after reconvergence.
    /// This does not discover histories, infer their probabilities, or check
    /// whether a supplied hypothesis is true.
    pub fn evaluate(self) -> Result<ChoicePathReport, ChoicePathError> {
        let count = self.paths.len();
        let steps = self.paths.first().map_or(0, Vec::len);
        let width = self
            .paths
            .first()
            .and_then(|path| path.first())
            .map_or(0, Vec::len);
        if !(1..=MAX_ORBIT_SIZE).contains(&count)
            || !(1..MAX_ORBIT_SIZE).contains(&steps)
            || !(2..=MAX_ORBIT_SIZE).contains(&width)
            || count * (steps + 1) * width > MAX_ORBIT_SIZE * MAX_ORBIT_SIZE
        {
            return Err(ChoicePathError::Size);
        }
        let mut frames = (0..=steps)
            .map(|_| ChoiceFrontier {
                candidates: Vec::with_capacity(count),
                unanimous: vec![None; width],
            })
            .collect::<Vec<_>>();
        for (path, edits) in self.paths.iter().enumerate() {
            if edits.len() != steps {
                return Err(ChoicePathError::Length(path));
            }
            let orders = ChoiceTransport::inverse_orders(edits, width)
                .map_err(|source| ChoicePathError::Transition { path, source })?;
            for (frame, order) in frames.iter_mut().zip(orders) {
                let mut forward = vec![0; width];
                for (slot, origin) in order.into_iter().enumerate() {
                    forward[origin] = slot;
                    if path == 0 {
                        frame.unanimous[origin] = Some(slot);
                    } else if frame.unanimous[origin] != Some(slot) {
                        frame.unanimous[origin] = None;
                    }
                }
                frame.candidates.push(forward);
            }
        }
        Ok(ChoicePathReport {
            contract_version: "spiraltorch.choice_paths.v1",
            semantic_owner: "st-core::inference::choice_orbit",
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_step_marginals_do_not_imply_matching_facts() {
        let a = vec![1, 2, 0, 3];
        let b = vec![2, 0, 1, 3];
        let initial = vec![0, 1, 2, 3];
        let closed = ChoicePathRequest {
            paths: vec![vec![a.clone(), b.clone()], vec![b.clone(), a.clone()]],
        }
        .evaluate()
        .unwrap();
        let repeated = ChoicePathRequest {
            paths: vec![vec![a.clone(), a.clone()], vec![b.clone(), b.clone()]],
        }
        .evaluate()
        .unwrap();
        let partial = vec![None, None, None, Some(3)];
        assert_eq!(
            closed.frames[0].candidates,
            [initial.clone(), initial.clone()]
        );
        assert_eq!(closed.frames[1].candidates, [a.clone(), b.clone()]);
        assert_eq!(closed.frames[1].unanimous, partial);
        assert_eq!(closed.frames[2].candidates, [initial.clone(), initial]);
        assert_eq!(
            closed.frames[2].unanimous,
            [Some(0), Some(1), Some(2), Some(3)]
        );
        assert_eq!(repeated.frames[2].candidates, [b, a]);
        assert_eq!(repeated.frames[2].unanimous, partial);
    }

    #[test]
    fn preserve_branch_order_and_dissent_with_noncommuting_edits() {
        let a = vec![1, 2, 0, 3];
        let b = vec![0, 2, 3, 1];
        let x = vec![a.clone(), b.clone()];
        let p = ChoicePathRequest {
            paths: vec![x.clone(), vec![b, a], x],
        }
        .evaluate()
        .unwrap();
        assert_eq!(
            p.frames[2].candidates,
            [vec![2, 3, 0, 1], vec![1, 0, 3, 2], vec![2, 3, 0, 1]]
        );
        assert_eq!(p.frames[2].unanimous, [None; 4]);
    }

    #[test]
    fn reject_empty_overlong_ragged_or_nonbijective_histories() {
        let id = vec![0, 1];
        for paths in [
            vec![],
            vec![vec![]],
            vec![vec![id.clone()], vec![]],
            vec![vec![id.clone()], vec![vec![0, 1, 2]]],
            vec![vec![id.clone(), vec![0, 0]]],
            vec![vec![id.clone(); 64]],
            vec![vec![id.clone()]; 65],
            vec![vec![id.clone(); 63]; 33],
        ] {
            assert!(ChoicePathRequest { paths }.evaluate().is_err());
        }
        assert!(ChoicePathRequest {
            paths: vec![vec![id; 63]; 32]
        }
        .evaluate()
        .is_ok());
    }
}
