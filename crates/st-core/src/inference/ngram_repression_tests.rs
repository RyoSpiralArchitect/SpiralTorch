use super::super::{
    apply_zspace_generation_control, checked_add, require_derived_finite,
    ZSpaceGenerationControlConfig as Config, ZSpaceGenerationControlRequest as Request,
};
use super::*;
use std::cell::Cell;

fn scan_candidate(
    recent_tokens: &[u64],
    candidate_token: u64,
    config: &ResolvedZSpaceGenerationControlConfig,
) -> Result<f64, ZSpaceGenerationControlError> {
    if config.ngram_size <= 1
        || config.ngram_repression_strength <= 0.0
        || recent_tokens.len() < config.ngram_size
    {
        return Ok(0.0);
    }

    let prefix_size = config.ngram_size - 1;
    let prefix = &recent_tokens[recent_tokens.len() - prefix_size..];
    let latest_start = recent_tokens.len() - config.ngram_size;
    let mut weighted_matches = 0.0;
    for start in 0..=latest_start {
        let candidate_matches = recent_tokens[start..start + prefix_size] == *prefix
            && recent_tokens[start + prefix_size] == candidate_token;
        if !candidate_matches {
            continue;
        }
        let distance = latest_start - start;
        let weight = require_derived_finite(
            "ngram_decay_weight",
            config.ngram_decay.powf(distance as f64),
        )?;
        weighted_matches = checked_add("ngram_weighted_matches", weighted_matches, weight)?;
    }
    checked_mul(
        "ngram_repression_penalty",
        config.ngram_repression_strength,
        weighted_matches,
    )
}

#[test]
fn indexed_weights_are_bitwise_equal_to_per_candidate_scans() {
    for len in 0..=9 {
        for mask in 0..1usize << len {
            let history: Vec<_> = (0..len)
                .map(|i| if mask & (1 << i) == 0 { 7 } else { u64::MAX })
                .collect();
            for n in 0..=len + 1 {
                for decay in [0., -0., 0.625, 0.99997, 1.] {
                    let c = Config {
                        ngram_size: n,
                        ngram_decay: decay,
                        ngram_repression_strength: 1.75,
                        ..Default::default()
                    }
                    .resolve()
                    .unwrap();
                    let index = FollowerIndex::build(&history, &c, CandidateScope::Many);
                    for id in [u64::MAX, 0, 7, 7] {
                        assert_eq!(
                            index
                                .penalty(id, c.ngram_repression_strength)
                                .unwrap()
                                .to_bits(),
                            scan_candidate(&history, id, &c).unwrap().to_bits()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn singleton_shortlist_skips_unrequested_followers_before_weighting() {
    use crate::inference::token_decoding::{
        greedy_token_id_f32, prepare_token_candidates_f32, sample_token_id_f32,
        TokenDecodingConfig, TokenDistribution, TokenSelection,
    };
    let history: Vec<usize> = (1..8191).flat_map(|id| [0, id]).chain([0, 1, 0]).collect();
    let control = Config {
        ngram_size: 2,
        ngram_window: history.len(),
        ngram_decay: 0.99997,
        ngram_repression_strength: 1.75,
        ..Default::default()
    };
    for (id, evaluations) in [(1, 2), (8192, 0)] {
        let mut logits = vec![0.; 8193];
        logits[id] = 1.;
        let mut config = TokenDecodingConfig {
            distribution: TokenDistribution::ZSpace {
                config: control.clone(),
            },
            top_k: Some(1),
            ..Default::default()
        };
        WEIGHT_EVALUATIONS.with(|n| {
            n.set(0);
            assert_eq!(greedy_token_id_f32(&logits, &history, &config).unwrap(), id);
            assert_eq!(n.replace(0), evaluations);
            assert_eq!(
                prepare_token_candidates_f32(&logits, &history, &config)
                    .unwrap()
                    .token_ids(),
                [id]
            );
            assert_eq!(n.replace(0), evaluations);
            config.selection = TokenSelection::Sample;
            assert_eq!(
                sample_token_id_f32(&logits, &history, &config, 0.5).unwrap(),
                id
            );
            assert_eq!(n.replace(0), evaluations);
        });
    }
}

#[test]
fn windows_overlap_and_unrequested_followers_cannot_cause_candidate_errors() {
    let req = Request {
        logits: vec![0., 0.],
        token_ids: vec![1, 1],
        recent_tokens: vec![1; 9],
        config: Config {
            ngram_size: 3,
            ngram_window: 5,
            ngram_decay: 0.5,
            ngram_repression_strength: 2.,
            repression_strength: 0.,
            last_token_repression: 0.,
            ..Default::default()
        },
    };
    assert_eq!(
        apply_zspace_generation_control(req.clone())
            .unwrap()
            .ngram_repression_penalties,
        [3.5; 2]
    );
    let mut huge = req;
    huge.config.ngram_repression_strength = f64::MAX;
    huge.token_ids = vec![0, 7];
    assert_eq!(
        apply_zspace_generation_control(huge.clone())
            .unwrap()
            .ngram_repression_penalties,
        [0.; 2]
    );
    huge.token_ids[1] = 1;
    assert_eq!(
        apply_zspace_generation_control(huge.clone()).unwrap_err(),
        ZSpaceGenerationControlError::NonFiniteDerived {
            field: "ngram_repression_penalty"
        }
    );
    huge.logits.clear();
    huge.token_ids.clear();
    assert!(apply_zspace_generation_control(huge)
        .unwrap()
        .probabilities
        .is_empty());
}

thread_local! {static COMPARISONS:Cell<usize>=const{Cell::new(0)};}
#[derive(Clone, Copy, Eq)]
struct Counted(u8);
impl PartialEq for Counted {
    fn eq(&self, other: &Self) -> bool {
        COMPARISONS.with(|x| x.set(x.get() + 1));
        self.0 == other.0
    }
}

#[test]
fn long_border_mismatches_and_overlaps_stay_linear_in_history() {
    for n in [2, 3, 33, 1025, 8192, 16383, 16384] {
        let mut h = vec![Counted(0); 16384];
        for i in (0..h.len()).step_by(97) {
            h[i] = Counted(1);
        }
        let mut visits = 0;
        COMPARISONS.with(|c| c.set(0));
        visit_followers(&h, n, |_, _| visits += 1);
        let work = COMPARISONS.with(Cell::get);
        assert!(
            work > 0 && work <= 2 * (h.len() + n - 1),
            "{work} comparisons for n={n}"
        );
        assert!(visits <= h.len() - n + 1);
    }
}
