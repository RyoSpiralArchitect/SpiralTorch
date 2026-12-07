// SPDX-License-Identifier: AGPL-3.0-or-later
//! One candidate transform shared by full reports, sampling, and greedy ID-only decoding.
use super::{
    checked_add, checked_mul, ngram_repression::FollowerIndex, require_derived_finite,
    CandidateScope, ResolvedZSpaceGenerationControlConfig, ZSpaceGenerationControlError,
};
use std::collections::HashMap;

pub(in crate::inference) struct CandidateRepression<'c> {
    config: &'c ResolvedZSpaceGenerationControlConfig,
    counts: HashMap<u64, usize>,
    last: Option<u64>,
    followers: FollowerIndex,
    pub(super) token_window_len: usize,
    pub(super) ngram_window_len: usize,
}

impl<'c> CandidateRepression<'c> {
    pub(in crate::inference) fn new(
        history: &[u64],
        config: &'c ResolvedZSpaceGenerationControlConfig,
        candidates: CandidateScope,
    ) -> Self {
        let tokens = &history[history.len().saturating_sub(config.repression_window)..];
        let window = if config.ngram_window == 0 {
            config.repression_window
        } else {
            config.ngram_window
        };
        let prefix = &history[history.len().saturating_sub(window)..];
        let mut counts = HashMap::<u64, usize>::new();
        for &id in tokens.iter().filter(|&&id| candidates.includes(id)) {
            *counts.entry(id).or_default() += 1;
        }
        Self {
            config,
            counts,
            last: tokens.last().copied(),
            followers: FollowerIndex::build(prefix, config, candidates),
            token_window_len: tokens.len(),
            ngram_window_len: prefix.len(),
        }
    }

    pub(in crate::inference) fn adjust(
        &self,
        id: u64,
        logit: f64,
    ) -> Result<(f64, f64, f64), ZSpaceGenerationControlError> {
        let count = self.counts.get(&id).copied().unwrap_or(0) as f64;
        let mut penalty = checked_mul(
            "token_repression_penalty",
            self.config.repression_strength,
            count,
        )?;
        if self.last == Some(id) {
            penalty = checked_add(
                "last_token_repression_penalty",
                penalty,
                self.config.last_token_repression,
            )?;
        }
        let phrase = self
            .followers
            .penalty(id, self.config.ngram_repression_strength)?;
        penalty = checked_add("total_repression_penalty", penalty, phrase)?;
        Ok((
            require_derived_finite("adjusted_logit", logit - penalty)?,
            penalty,
            phrase,
        ))
    }
}
