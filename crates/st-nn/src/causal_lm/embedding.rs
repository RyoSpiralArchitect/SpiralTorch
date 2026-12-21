// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{CausalLmResult, NativeCausalLm, Tensor};

impl NativeCausalLm {
    // Keep both bounds checks even when the selected table ignores one.
    pub(super) fn valid_embedding_rows(
        &self,
        ids: &[usize],
        [batch, steps]: [usize; 2],
        offset: usize,
    ) -> bool {
        batch.checked_mul(steps) == Some(ids.len())
            && offset
                .checked_add(steps)
                .is_some_and(|end| end <= self.config.positions)
            && ids.iter().all(|&id| id < self.config.vocabulary)
    }
}

/// Frozen input to an auxiliary coordinate map. The decoder always uses
/// the sum, even when its metric sees only one of the two tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CausalEmbeddingSource {
    #[default]
    Combined,
    Token,
    Position,
}

impl CausalEmbeddingSource {
    pub const MAX_KEY_BYTES: usize = 8;

    pub fn key(self) -> &'static str {
        match self {
            Self::Combined => "combined",
            Self::Token => "token",
            Self::Position => "position",
        }
    }

    pub(super) fn gather_at(
        self,
        model: &NativeCausalLm,
        ids: &[usize],
        shape: [usize; 2],
        offset: usize,
    ) -> CausalLmResult<Tensor> {
        match self {
            Self::Combined => model.embed_at(ids, shape, offset),
            _ if !model.valid_embedding_rows(ids, shape, offset) => {
                Err("invalid metric chart rows or token IDs".into())
            }
            Self::Token => Ok(model.token.gather_rows(ids)?),
            Self::Position => {
                let rows: Vec<_> = (0..ids.len()).map(|row| offset + row % shape[1]).collect();
                Ok(model.position.gather_rows(&rows)?)
            }
        }
    }
}

impl std::str::FromStr for CausalEmbeddingSource {
    type Err = &'static str;

    fn from_str(key: &str) -> Result<Self, Self::Err> {
        match key {
            "combined" => Ok(Self::Combined),
            "token" => Ok(Self::Token),
            "position" => Ok(Self::Position),
            _ => Err("expected chart source combined, token or position"),
        }
    }
}
