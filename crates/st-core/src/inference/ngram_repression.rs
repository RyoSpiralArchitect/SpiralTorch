// SPDX-License-Identifier: AGPL-3.0-or-later
//! Index the tokens that followed earlier occurrences of the current unfinished phrase.
use super::{checked_mul, ResolvedZSpaceGenerationControlConfig, ZSpaceGenerationControlError};
use std::collections::HashMap;

#[cfg(test)]
thread_local! { static WEIGHT_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

fn decay_weight(decay: f64, distance: usize) -> f64 {
    #[cfg(test)]
    WEIGHT_EVALUATIONS.with(|n| n.set(n.get() + 1));
    decay.powf(distance as f64)
}

#[derive(Clone, Copy)]
pub(in crate::inference) enum CandidateScope {
    Empty,
    One(u64),
    Many,
}

impl CandidateScope {
    pub(in crate::inference) fn from_ids(mut ids: impl ExactSizeIterator<Item = u64>) -> Self {
        match ids.len() {
            0 => Self::Empty,
            1 => Self::One(ids.next().unwrap()),
            _ => Self::Many,
        }
    }

    pub(super) fn includes(self, token: u64) -> bool {
        match self {
            Self::Empty => false,
            Self::One(only) => only == token,
            Self::Many => true,
        }
    }
}

#[derive(Default)]
pub(super) struct FollowerIndex(HashMap<u64, f64>);

impl FollowerIndex {
    pub(super) fn build(
        history: &[u64],
        config: &ResolvedZSpaceGenerationControlConfig,
        candidates: CandidateScope,
    ) -> Self {
        let n = config.ngram_size;
        let mut index = Self::default();
        if matches!(candidates, CandidateScope::Empty)
            || config.ngram_repression_strength <= 0.
            || n < 2
            || history.len() < n
        {
            return index;
        }
        // Resolved decay is in [0,1]; each per-token sum is bounded by the history length.
        // Chronological addition preserves the exact old rounding, including overlapping matches.
        visit_followers(history, n, |token, distance| {
            if candidates.includes(token) {
                *index.0.entry(token).or_default() += decay_weight(config.ngram_decay, distance);
            }
        });
        index
    }

    pub(super) fn penalty(
        &self,
        token: u64,
        strength: f64,
    ) -> Result<f64, ZSpaceGenerationControlError> {
        // Multiplication can overflow even with finite strength. Do it only for requested
        // candidates, in their original order, just like the unindexed implementation.
        match self.0.get(&token) {
            Some(&mass) => checked_mul("ngram_repression_penalty", strength, mass),
            None => Ok(0.),
        }
    }
}

fn advance<T: Eq>(pattern: &[T], borders: &[usize], mut matched: usize, token: &T) -> usize {
    loop {
        if pattern[matched] == *token {
            return matched + 1;
        }
        if matched == 0 {
            return 0;
        }
        matched = borders[matched - 1];
    }
}

fn visit_followers<T: Copy + Eq>(history: &[T], n: usize, mut visit: impl FnMut(T, usize)) {
    let m = n - 1;
    let pattern = &history[history.len() - m..];
    let last = history.len() - 1;
    if m == 1 || history.len() - m <= 2 {
        // A bigram (or just one or two possible starts) needs no border table.
        for (start, w) in history.windows(n).enumerate() {
            if w[..m] == *pattern {
                visit(w[m], last - (start + m));
            }
        }
        return;
    }
    let mut borders = vec![0; m];
    for i in 1..m {
        borders[i] = advance(pattern, &borders, borders[i - 1], &pattern[i]);
    }
    let mut matched = 0;
    for (i, t) in history[..last].iter().enumerate() {
        matched = advance(pattern, &borders, matched, t);
        if matched == m {
            visit(history[i + 1], last - (i + 1));
            matched = borders[m - 1];
        }
    }
}

#[cfg(test)]
#[path = "ngram_repression_tests.rs"]
mod tests;
