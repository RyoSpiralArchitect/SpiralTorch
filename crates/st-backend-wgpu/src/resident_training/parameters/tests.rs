use super::*;

pub(super) mod stores;

fn active_adamw(count: usize, revision: u64) -> ParameterSubmission {
    let step = st_kernel_contracts::adamw::AdamWStep::new(0.1, 0.0).unwrap();
    ParameterSubmission::adamw(&vec![step; count], revision, |_| false)
}

const FIRST_EXHAUSTED: u64 = u32::MAX as u64 + 1;

#[test]
fn coverage_fits_small_bindings_and_changes_only_at_mask_boundaries() {
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 4096,
        ..Default::default()
    };
    let mut words = receipt_words(342).unwrap();
    for _ in 0..342 {
        assert_eq!(reserve_coverage(&mut words, 257).unwrap(), 0);
    }
    assert_eq!(words, 344);
    storage_limit(words, &limits).unwrap();
    assert!(storage_limit(344 + 2 * 342, &limits).is_err());
    for (groups, extra) in [(1, 0), (9, 0), (10, 1), (32, 1), (33, 3), (64, 3), (65, 4)] {
        for len in [(groups - 1) * GROUP_SIZE + 1, groups * GROUP_SIZE] {
            let mut size = 5;
            let offset = reserve_coverage(&mut size, len).unwrap();
            assert_eq!(offset, if extra == 0 { 0 } else { 5 });
            assert_eq!(size, 5 + extra);
        }
    }
    assert_eq!(INLINE_MASK, 0x07fc_0000);
}

#[test]
fn group_scratch_is_never_part_of_a_receipt() {
    let mut words = receipt_words(3).unwrap();
    assert_eq!(words, 5);
    assert_eq!(reserve_coverage(&mut words, GROUP_SIZE).unwrap(), 0);
    assert_eq!(reserve_coverage(&mut words, 32 * GROUP_SIZE).unwrap(), 5);
    assert_eq!(
        reserve_coverage(&mut words, 32 * GROUP_SIZE + 1).unwrap(),
        6
    );
    assert_eq!(words, 9);
    assert!(receipt_words(usize::MAX).is_err());
    let mut overflow = usize::MAX;
    assert!(reserve_coverage(&mut overflow, INLINE_GROUPS * GROUP_SIZE + 1).is_err());
    let done = PREPARED | COMMITTED;
    let valid = [done, done, 2, PREPARED].map(u32::to_le).to_vec();
    let decode = |segments: &[Vec<u32>]| {
        ResidentParameterUpdateReadback::decode(segments, &ParameterSubmission::sgd(2, 17))
    };
    assert_eq!(decode(&[valid.clone(), vec![0]]).unwrap(), 17);
    let mut extra = valid.clone();
    extra.extend([4u32.to_le(), 6u32.to_le()]);
    for parts in [
        vec![],
        vec![valid.clone()],
        vec![valid.clone(), vec![]],
        vec![extra, vec![0]],
    ] {
        assert!(matches!(
            decode(&parts),
            Err(TrainingError::InvalidReadback)
        ));
    }
    for bad in [
        PREPARED,
        COMMITTED,
        done | EXCESS_GROUPS,
        done | INLINE_MASK,
    ] {
        // Even when a prior numerical error matches the decision, a missing
        // or extra group cannot be reported as a verified rollback.
        let mut receipt = valid.clone();
        receipt[0] |= INVALID_TENSOR_FLAG.to_le();
        receipt[3] |= (INVALID_TENSOR_FLAG | (bad & (EXCESS_GROUPS | INLINE_MASK))).to_le();
        receipt[1] = bad.to_le();
        assert!(matches!(
            decode(&[receipt.clone(), vec![0]]),
            Err(TrainingError::InvalidReadback)
        ));
        let scalar = [receipt, vec![0], vec![0], vec![0]];
        assert!(matches!(
            ResidentParameterScalarReadback::decode(&scalar, &ParameterSubmission::sgd(2, 17), 1),
            Err(TrainingError::InvalidReadback)
        ));
    }
}

#[test]
fn both_receipts_require_the_same_completed_revision() {
    let valid = [(PREPARED | COMMITTED), 1, PREPARED]
        .map(u32::to_le)
        .to_vec();
    for guard in [
        vec![],
        vec![1u32.to_le()],
        vec![INVALID_TENSOR_FLAG.to_le()],
        vec![(INVALID_TENSOR_FLAG | 1).to_le()],
        vec![0, 0],
    ] {
        let plain = [valid.clone(), guard.clone()];
        let scalar = [valid.clone(), vec![0], vec![0], guard];
        assert!(matches!(
            ResidentParameterUpdateReadback::decode(&plain, &ParameterSubmission::sgd(1, 5)),
            Err(TrainingError::InvalidReadback)
        ));
        assert!(matches!(
            ResidentParameterScalarReadback::decode(&scalar, &ParameterSubmission::sgd(1, 5), 1),
            Err(TrainingError::InvalidReadback)
        ));
    }
    let rejected = [
        PREPARED | COMMITTED | INVALID_TENSOR_FLAG,
        1,
        PREPARED | INVALID_TENSOR_FLAG,
    ]
    .map(u32::to_le);
    assert!(matches!(
        validate_retired_update(
            &rejected,
            &ParameterSubmission::sgd(1, 5),
            &[INVALID_TENSOR_FLAG.to_le()]
        ),
        Err(TrainingError::Rejected { .. })
    ));
    assert!(matches!(
        validate_retired_update(&rejected, &ParameterSubmission::sgd(1, 5), &[1u32.to_le()]),
        Err(TrainingError::InvalidReadback)
    ));
}

#[test]
fn update_receipts_require_both_phases_for_every_tensor_and_a_matching_decision() {
    let done = PREPARED | COMMITTED;
    let valid = [done, done, done, 3, PREPARED];
    let decode = |words: [u32; 5]| {
        validate_update(
            bytemuck::cast_slice(&words.map(u32::to_le)),
            &ParameterSubmission::sgd(3, 5),
        )
    };
    assert!(decode(valid).is_ok());
    assert!(matches!(
        decode([0; 5]),
        Err(TrainingError::InvalidReadback)
    ));
    for i in 0..3 {
        for missing in [PREPARED, COMMITTED, done] {
            let mut incomplete = valid;
            incomplete[i] &= !missing;
            assert!(matches!(
                decode(incomplete),
                Err(TrainingError::InvalidReadback)
            ));
        }
    }
    for trailer in [[0, 0], [2, PREPARED], [3, 0], [3, done], [3, PREPARED | 1]] {
        let mut malformed = valid;
        malformed[3..].copy_from_slice(&trailer);
        assert!(matches!(
            decode(malformed),
            Err(TrainingError::InvalidReadback)
        ));
    }
    for size in [0, 8, 16, 19, 21, 24] {
        assert!(matches!(
            validate_update(&vec![0; size], &ParameterSubmission::sgd(3, 1)),
            Err(TrainingError::InvalidReadback)
        ));
    }
    assert!(matches!(
        validate_update(&[0; 8], &ParameterSubmission::sgd(0, 1)),
        Err(TrainingError::InvalidReadback)
    ));
}

#[test]
fn clock_exhaustion_does_not_claim_non_finite_training_values() {
    let clock = st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK;
    let done = PREPARED | COMMITTED;
    let message = |flags| {
        let receipt = [done, done | flags, 2, PREPARED | flags].map(u32::to_le);
        let submission = if flags & ADAMW_REJECTION_FLAGS == 0 {
            ParameterSubmission::sgd(2, 1)
        } else {
            active_adamw(2, FIRST_EXHAUSTED)
        };
        let err = validate_update(bytemuck::cast_slice(&receipt), &submission).unwrap_err();
        assert!(matches!(err, TrainingError::Rejected { stage: 1, flags: f } if f == flags));
        err.to_string()
    };
    assert_eq!(
        message(clock),
        "training update rejected at stage 1, mask 0x20000; no parameters were committed"
    );
    assert_eq!(
        message(clock | INVALID_TENSOR_FLAG),
        "training update rejected at stage 1, mask 0x80020000; no parameters were committed"
    );
    for flag in [
        st_kernel_contracts::adamw::ADAMW_INVALID_INPUT,
        st_kernel_contracts::adamw::ADAMW_INVALID_ARITHMETIC,
    ] {
        assert!(message(flag).starts_with("training update rejected at stage 1,"));
    }
    assert_eq!(
        message(INVALID_TENSOR_FLAG),
        "inherited guard (possible non-finite training value) at stage 1, mask 0x80000000; no parameters were committed"
    );
    assert_eq!(
        message(st_kernel_contracts::sgd::SGD_INVALID_GRADIENT),
        "non-finite training value at stage 1, mask 0x1000; no parameters were committed"
    );
    let dense = [clock, 0, clock].map(u32::to_le);
    let err = crate::resident_training::readback::validation_flags(bytemuck::cast_slice(&dense), 1)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "training update rejected at stage 0, mask 0x20000; no parameters were committed"
    );
}

#[test]
fn update_receipts_preserve_first_error_but_check_later_stages() {
    let done = PREPARED | COMMITTED;
    let first = st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK;
    let mut rejected = [
        done,
        done | first,
        done | INVALID_TENSOR_FLAG,
        3,
        PREPARED | first | INVALID_TENSOR_FLAG,
    ];
    let decode = |words: [u32; 5]| {
        validate_update(
            bytemuck::cast_slice(&words.map(u32::to_le)),
            &active_adamw(3, FIRST_EXHAUSTED),
        )
    };
    assert!(
        matches!(decode(rejected), Err(TrainingError::Rejected { stage: 1, flags }) if flags == first)
    );
    rejected[2] &= !COMMITTED;
    assert!(matches!(
        decode(rejected),
        Err(TrainingError::InvalidReadback)
    ));
    rejected[2] = done;
    assert!(matches!(
        decode(rejected),
        Err(TrainingError::InvalidReadback)
    ));
}

#[test]
fn malformed_parameter_masks_do_not_produce_rejection_evidence() {
    let done = PREPARED | COMMITTED;
    let sgd = st_kernel_contracts::sgd::SGD_INVALID_GRADIENT;
    let adamw = st_kernel_contracts::adamw::ADAMW_INVALID_INPUT;
    let invalid = |flags: &[u32]| {
        let count = flags.len();
        let mut receipt: Vec<_> = flags.iter().map(|&f| (done | f).to_le()).collect();
        let vote = flags.iter().fold(PREPARED, |v, &f| v | f);
        receipt.extend([(count as u32).to_le(), vote.to_le()]);
        let words = [receipt.clone(), vec![0], vec![0], vec![0]];
        for submission in [
            ParameterSubmission::sgd(count, 3),
            active_adamw(count, FIRST_EXHAUSTED),
        ] {
            assert!(matches!(
                ResidentParameterUpdateReadback::decode(&[receipt.clone(), vec![0]], &submission),
                Err(TrainingError::InvalidReadback)
            ));
            assert!(matches!(
                ResidentParameterScalarReadback::decode_observing_rejection(
                    &words,
                    &submission,
                    ScalarSnapshotLayout::Scalar(1),
                    |_| { panic!("unknown or mixed optimizer masks cannot establish a rejection") }
                ),
                Err(TrainingError::InvalidReadback)
            ));
        }
    };
    for bit in 0..12 {
        invalid(&[1 << bit]);
        invalid(&[sgd, INVALID_TENSOR_FLAG | (1 << bit)]);
    }
    invalid(&[sgd | adamw]);
    invalid(&[sgd, adamw]);
    let clock = st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK;
    let arithmetic = st_kernel_contracts::adamw::ADAMW_INVALID_ARITHMETIC;
    invalid(&[clock | arithmetic]);
    invalid(&[adamw, clock | arithmetic | INVALID_TENSOR_FLAG]);

    // An input rejection can precede either branch on another lane. The vote
    // may contain both clock and arithmetic bits from different slots.
    let receipt = [
        done | clock | adamw,
        done | arithmetic | adamw,
        2,
        PREPARED | clock | arithmetic | adamw,
    ]
    .map(u32::to_le);
    assert!(matches!(
        validate_retired_update(&receipt, &active_adamw(2, FIRST_EXHAUSTED), &[0]),
        Err(TrainingError::Rejected { stage: 0, flags }) if flags == (clock | adamw)
    ));
}

#[test]
fn parameter_receipts_bind_optimizer_revision_and_frozen_rates() {
    use st_kernel_contracts::adamw::{
        AdamWStep, ADAMW_EXHAUSTED_CLOCK as CLOCK, ADAMW_INVALID_ARITHMETIC as ARITHMETIC,
        ADAMW_INVALID_INPUT as INPUT,
    };
    use st_kernel_contracts::sgd::SGD_INVALID_GRADIENT;

    let check = |submission: &ParameterSubmission, slot: usize, flags: u32, plausible: bool| {
        let mut receipt = vec![PREPARED | COMMITTED; submission.count];
        receipt[slot] |= flags;
        receipt.extend([submission.count as u32, PREPARED | flags]);
        let receipt: Vec<_> = receipt.into_iter().map(u32::to_le).collect();
        let plain =
            ResidentParameterUpdateReadback::decode(&[receipt.clone(), vec![0]], submission);
        let mut observed = None;
        let words = [receipt, vec![0], vec![0], vec![0]];
        let scalar = ResidentParameterScalarReadback::decode_observing_rejection(
            &words,
            submission,
            ScalarSnapshotLayout::Scalar(1),
            |summary| observed = Some(summary),
        );
        for error in [plain.unwrap_err(), scalar.unwrap_err()] {
            if plausible {
                assert!(matches!(error, TrainingError::Rejected { stage, flags: f }
                    if stage == slot && f == flags));
            } else {
                assert!(matches!(error, TrainingError::InvalidReadback));
            }
        }
        assert_eq!(
            observed.map(|s| s.attempted_revision),
            plausible.then_some(submission.revision)
        );
    };
    let sgd = ParameterSubmission::sgd(1, FIRST_EXHAUSTED);
    check(&sgd, 0, ARITHMETIC, false);
    check(&sgd, 0, CLOCK, false);
    check(
        &active_adamw(1, FIRST_EXHAUSTED),
        0,
        SGD_INVALID_GRADIENT,
        false,
    );
    for revision in [7, FIRST_EXHAUSTED - 1] {
        check(&active_adamw(1, revision), 0, CLOCK, false);
    }

    let active = AdamWStep::new(0.1, 0.0).unwrap();
    let frozen = AdamWStep::new(0.0, 0.0).unwrap();
    let mut steps = [active, frozen];
    let submission = ParameterSubmission::adamw(&steps, FIRST_EXHAUSTED, |_| false);
    steps.swap(0, 1);
    let later = ParameterSubmission::adamw(&steps, FIRST_EXHAUSTED + 1, |_| false);
    for flags in [CLOCK, ARITHMETIC] {
        check(&submission, 0, flags, true);
        check(&submission, 1, flags, false);
        check(&later, 0, flags, false);
        check(&later, 1, flags, true);
    }
    check(&submission, 1, INPUT, true);
    check(&submission, 1, INVALID_TENSOR_FLAG, true);
    let one = ParameterSubmission::adamw(&[active], 1, |_| true);
    check(&one, 0, INPUT | ARITHMETIC, false);
    let mixed = ParameterSubmission::adamw(&[active; 2], FIRST_EXHAUSTED, |i| i == 1);
    for flags in [CLOCK, ARITHMETIC] {
        check(&mixed, 0, INPUT | flags, true);
        check(&mixed, 1, INPUT | flags, false);
        check(&mixed, 1, INVALID_TENSOR_FLAG | flags, true);
    }
}

#[test]
fn retired_output_guard_requires_an_inherited_vote() {
    let done = PREPARED | COMMITTED;
    let inherited = INVALID_TENSOR_FLAG;
    for (flags, submission) in [
        (0x1000, ParameterSubmission::sgd(1, 7)),
        (
            st_kernel_contracts::adamw::ADAMW_EXHAUSTED_CLOCK,
            active_adamw(1, FIRST_EXHAUSTED),
        ),
    ] {
        let receipt = [done | flags, 1, PREPARED | flags].map(u32::to_le).to_vec();
        let guard = vec![inherited.to_le()];
        assert!(matches!(
            ResidentParameterUpdateReadback::decode(&[receipt.clone(), guard.clone()], &submission),
            Err(TrainingError::InvalidReadback)
        ));
        let mut words = [receipt, vec![0], vec![0], guard];
        assert!(matches!(
            ResidentParameterScalarReadback::decode_observing_rejection(
                &words,
                &submission,
                ScalarSnapshotLayout::Scalar(1),
                |_| { panic!("a contradictory guard must not produce rejection evidence") }
            ),
            Err(TrainingError::InvalidReadback)
        ));
        // A numerical rejection can still leave a clean copy of old values.
        words[3][0] = 0;
        assert!(matches!(
            ResidentParameterScalarReadback::decode(&words, &submission, 1),
            Err(TrainingError::Rejected { stage: 0, flags: f }) if f == flags
        ));
    }
    // The inherited bit may come from a later slot than the first rejection.
    let receipt = [
        done | 0x1000,
        done | inherited,
        2,
        PREPARED | 0x1000 | inherited,
    ]
    .map(u32::to_le);
    assert!(matches!(
        validate_retired_update(
            &receipt,
            &ParameterSubmission::sgd(2, 7),
            &[inherited.to_le()]
        ),
        Err(TrainingError::Rejected {
            stage: 0,
            flags: 0x1000
        })
    ));
}

#[test]
fn rejected_scalar_summary_is_bound_to_the_complete_receipt() {
    let done = PREPARED | COMMITTED;
    let other = st_kernel_contracts::adamw::ADAMW_INVALID_ARITHMETIC;
    let mut words = vec![
        [
            done | INVALID_TENSOR_FLAG,
            done | other,
            done | INVALID_TENSOR_FLAG,
            3,
            PREPARED | INVALID_TENSOR_FLAG | other,
        ]
        .map(u32::to_le)
        .to_vec(),
        vec![1.0f32.to_bits().to_le()],
        vec![0, 0, INVALID_TENSOR_FLAG.to_le()],
        vec![0],
    ];
    let mut observed = None;
    let result = ResidentParameterScalarReadback::decode_observing_rejection(
        &words,
        &active_adamw(3, 7),
        ScalarSnapshotLayout::Scalar(3),
        |summary| observed = Some(summary),
    );
    assert!(matches!(
        result,
        Err(TrainingError::Rejected {
            stage: 0,
            flags: INVALID_TENSOR_FLAG
        })
    ));
    let summary = observed.unwrap();
    assert_eq!(
        summary,
        ParameterRejectionSummary {
            attempted_revision: 7,
            parameter_count: 3,
            inherited_count: 2,
            other_flags: other,
            scalar_finite: true,
            scalar_guard_clear: false,
            output_guard_clear: true,
            cross_entropy: None,
            graph: None,
        }
    );
    words[1][0] = f32::NAN.to_bits().to_le();
    words[2][2] = 0;
    words[3][0] = INVALID_TENSOR_FLAG.to_le();
    let mut second = None;
    let result = ResidentParameterScalarReadback::decode_observing_rejection(
        &words,
        &active_adamw(3, 9),
        ScalarSnapshotLayout::Scalar(3),
        |summary| second = Some(summary),
    );
    assert!(matches!(result, Err(TrainingError::Rejected { .. })));
    assert_eq!(
        second.unwrap(),
        ParameterRejectionSummary {
            attempted_revision: 9,
            scalar_finite: false,
            scalar_guard_clear: true,
            output_guard_clear: false,
            ..summary
        }
    );
    let unobserved = |words: &[Vec<u32>]| {
        ResidentParameterScalarReadback::decode_observing_rejection(
            words,
            &active_adamw(3, 7),
            ScalarSnapshotLayout::Scalar(3),
            |_| panic!("only a validated rejection may produce evidence"),
        )
    };
    assert!(matches!(
        unobserved(&[]),
        Err(TrainingError::InvalidReadback)
    ));
    // A later missing commit invalidates even a plausible first rejection.
    words[0][2] &= !COMMITTED.to_le();
    assert!(matches!(
        unobserved(&words),
        Err(TrainingError::InvalidReadback)
    ));
    words[0] = [done, done, done, 3, PREPARED].map(u32::to_le).to_vec();
    words[3][0] = 0;
    assert!(matches!(
        unobserved(&words),
        Err(TrainingError::Tensor(TensorError::NonFinite))
    ));
    words[1][0] = 2.5f32.to_bits().to_le();
    assert_eq!(unobserved(&words).unwrap(), (7, 2.5));
}

#[test]
fn ce_rejection_exposes_pre_capture_words_only_with_a_valid_vote() {
    let bad = INVALID_TENSOR_FLAG;
    let mut words = vec![
        [PREPARED | COMMITTED | bad, 1, PREPARED | bad]
            .map(u32::to_le)
            .to_vec(),
        vec![0],
        vec![bad.to_le()],
        vec![0],
        [bad | 2, bad, 0].map(u32::to_le).to_vec(),
    ];
    let submission = ParameterSubmission::sgd(1, 2);
    let mut observed = None;
    let rejected = ResidentParameterScalarReadback::decode_observing_rejection(
        &words,
        &submission,
        ScalarSnapshotLayout::CrossEntropy,
        |summary| observed = Some(summary),
    );
    assert!(matches!(rejected, Err(TrainingError::Rejected { stage: 0, flags }) if flags == bad));
    let summary = observed.unwrap();
    assert!(!summary.scalar_guard_clear && summary.scalar_finite);
    assert_eq!(
        summary.cross_entropy,
        Some(CrossEntropyGuardWords {
            local: bad | 2,
            prediction: bad,
            target: 0,
        })
    );
    assert!(summary
        .to_string()
        .ends_with("ce_local=0x80000002, ce_prediction=0x80000000, ce_target=0x0"));
    let malformed = |data: &[Vec<u32>], layout| {
        assert!(matches!(
            ResidentParameterScalarReadback::decode_observing_rejection(
                data,
                &submission,
                layout,
                |_| panic!("untrusted receipt")
            ),
            Err(TrainingError::InvalidReadback)
        ));
    };
    use ScalarSnapshotLayout::{CrossEntropy, Scalar};
    malformed(&words, Scalar(1));
    for len in 0..5 {
        malformed(&words[..len], CrossEntropy);
    }
    words[0][2] = PREPARED.to_le();
    malformed(&words, CrossEntropy);
    words[0][2] = (PREPARED | bad).to_le();
    words[3][0] = 1u32.to_le();
    malformed(&words, CrossEntropy);
    words[3][0] = 0;
    for len in [0, 1, 2, 4] {
        words[4] = vec![0; len];
        malformed(&words, CrossEntropy);
    }
}

#[test]
fn contradictory_ce_sources_never_hide_a_validated_rejection() {
    let bad = INVALID_TENSOR_FLAG;
    for (guard, target) in [(0, bad), (bad, 0)] {
        let words = [
            [PREPARED | COMMITTED | bad, 1, PREPARED | bad]
                .map(u32::to_le)
                .to_vec(),
            vec![0],
            vec![guard.to_le()],
            vec![0],
            vec![0, 0, target.to_le()],
        ];
        let mut observed = None;
        let result = ResidentParameterScalarReadback::decode_observing_rejection(
            &words,
            &ParameterSubmission::sgd(1, 2),
            ScalarSnapshotLayout::CrossEntropy,
            |summary| observed = Some(summary),
        );
        assert!(matches!(result, Err(TrainingError::Rejected { stage: 0, flags }) if flags == bad));
        let summary = observed.unwrap();
        assert_eq!(summary.scalar_guard_clear, guard == 0);
        assert_eq!(summary.cross_entropy.unwrap().target, target);
    }
}

#[test]
fn ce_acceptance_requires_clear_sources_and_clear_summary() {
    let mut words = vec![
        [PREPARED | COMMITTED, 1, PREPARED].map(u32::to_le).to_vec(),
        vec![1.25f32.to_bits().to_le()],
        vec![0],
        vec![0],
        vec![0; 3],
    ];
    let read = |data: &[Vec<u32>]| {
        ResidentParameterScalarReadback::decode_observing_rejection(
            data,
            &ParameterSubmission::sgd(1, 3),
            ScalarSnapshotLayout::CrossEntropy,
            |_| panic!("no rejection"),
        )
    };
    assert_eq!(read(&words).unwrap(), (3, 1.25));
    for i in 0..3 {
        words[4][i] = 1u32.to_le();
        assert!(matches!(read(&words), Err(TrainingError::InvalidReadback)));
        words[4][i] = 0;
    }
    words[2][0] = INVALID_TENSOR_FLAG.to_le();
    assert!(matches!(
        read(&words),
        Err(TrainingError::Tensor(TensorError::NonFinite))
    ));
}

#[test]
fn graph_ce_requires_the_complete_prefix_and_independent_prediction() {
    let words = [
        [PREPARED | COMMITTED, 1, PREPARED].map(u32::to_le).to_vec(),
        vec![1.25f32.to_bits().to_le()],
        vec![0],
        vec![0],
        vec![0; 3],
        vec![0; 6],
        vec![0],
    ];
    let read = |data: &[Vec<u32>], n| {
        ResidentParameterScalarReadback::decode_observing_rejection(
            data,
            &ParameterSubmission::sgd(1, 3),
            ScalarSnapshotLayout::GraphCrossEntropy(n),
            |_| panic!("no verified rejection"),
        )
    };
    assert_eq!(read(&words, 6).unwrap(), (3, 1.25));
    for (slot, word) in words.iter().enumerate() {
        for size in [word.len() - 1, word.len() + 1] {
            let mut malformed = words.clone();
            malformed[slot].resize(size, 0);
            assert!(matches!(
                read(&malformed, 6),
                Err(TrainingError::InvalidReadback)
            ));
        }
        assert!(matches!(
            read(&words[..slot], 6),
            Err(TrainingError::InvalidReadback)
        ));
    }
    for slot in 4..=6 {
        for i in 0..words[slot].len() {
            let mut bad = words.clone();
            bad[slot][i] = 1u32.to_le();
            assert!(matches!(read(&bad, 6), Err(TrainingError::InvalidReadback)));
        }
    }
    let mut too_short = words.clone();
    too_short[5].resize(4, 0);
    assert!(matches!(
        read(&too_short, 4),
        Err(TrainingError::InvalidReadback)
    ));
    assert!(matches!(
        read(&words, usize::MAX),
        Err(TrainingError::InvalidReadback)
    ));
}

#[test]
fn graph_ce_preserves_rejection_priority_and_independent_sources() {
    let bad = INVALID_TENSOR_FLAG;
    for (stages, raw, expected) in [(1, vec![1], 0), (2, vec![1, 2], 2), (3, vec![1, 2, 4], 6)] {
        let mut prefix = raw;
        prefix.extend([8u32, 16, 32, 64]);
        let words = [
            [PREPARED | COMMITTED | bad, 1, PREPARED | bad]
                .map(u32::to_le)
                .to_vec(),
            vec![0],
            vec![bad.to_le()],
            vec![0],
            vec![0, bad.to_le(), 0],
            prefix.into_iter().map(u32::to_le).collect(),
            vec![0],
        ];
        let mut observed = None;
        let result = ResidentParameterScalarReadback::decode_observing_rejection(
            &words,
            &ParameterSubmission::sgd(1, 2),
            ScalarSnapshotLayout::GraphCrossEntropy(stages + 4),
            |summary| observed = Some(summary),
        );
        assert!(matches!(result, Err(TrainingError::Rejected { stage: 0, flags }) if flags == bad));
        let summary = observed.unwrap();
        assert_eq!(summary.cross_entropy.unwrap().prediction, bad);
        assert_eq!(
            summary.graph,
            Some(ForwardGuardSummary {
                stages,
                first_stage: 1,
                later_stages: expected,
                tail: [8, 16, 32, 64],
                prediction: 0,
            })
        );
        assert_eq!(summary.to_string().lines().count(), 1);
    }
}

#[test]
fn scalar_receipt_decoding_preserves_rejection_priority_and_finite_guards() {
    let valid = vec![
        vec![
            (PREPARED | COMMITTED).to_le(),
            1u32.to_le(),
            PREPARED.to_le(),
        ],
        vec![(-2.0f32).to_bits().to_le()],
        vec![0],
        vec![0],
    ];
    assert_eq!(
        ResidentParameterScalarReadback::decode(&valid, &ParameterSubmission::sgd(1, 7), 1)
            .unwrap(),
        (7, -2.0)
    );
    let mut wide = valid.clone();
    wide[1][0] = (-0.0f32).to_bits().to_le();
    wide[2] = vec![0; 3];
    let (revision, scalar) =
        ResidentParameterScalarReadback::decode(&wide, &ParameterSubmission::sgd(1, 7), 3).unwrap();
    assert_eq!(revision, 7);
    assert_eq!(scalar.to_bits(), (-0.0f32).to_bits());
    for expected in [0, 1, 2, 4, usize::MAX] {
        assert!(matches!(
            ResidentParameterScalarReadback::decode(
                &wide,
                &ParameterSubmission::sgd(1, 7),
                expected
            ),
            Err(TrainingError::InvalidReadback)
        ));
    }
    for i in 0..3 {
        for bit in [1, INVALID_TENSOR_FLAG] {
            wide[2][i] = bit.to_le();
            assert!(matches!(
                ResidentParameterScalarReadback::decode(&wide, &ParameterSubmission::sgd(1, 7), 3),
                Err(TrainingError::Tensor(TensorError::NonFinite))
            ));
        }
        wide[2][i] = 0;
    }
    wide[2].clear();
    assert!(matches!(
        ResidentParameterScalarReadback::decode(&wide, &ParameterSubmission::sgd(1, 7), 0),
        Err(TrainingError::InvalidReadback)
    ));
    for scalar in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut words = valid.clone();
        words[1][0] = scalar.to_bits().to_le();
        assert!(matches!(
            ResidentParameterScalarReadback::decode(&words, &ParameterSubmission::sgd(1, 7), 1),
            Err(TrainingError::Tensor(TensorError::NonFinite))
        ));
    }
    let mut rejected = valid.clone();
    let flag = st_kernel_contracts::sgd::SGD_INVALID_GRADIENT;
    rejected[0][0] |= flag.to_le();
    rejected[0][2] |= flag.to_le();
    rejected[1][0] = f32::NAN.to_bits().to_le();
    rejected[2][0] = INVALID_TENSOR_FLAG.to_le();
    assert!(matches!(
        ResidentParameterScalarReadback::decode(&rejected, &ParameterSubmission::sgd(1, 7), 1),
        Err(TrainingError::Rejected { stage: 0, flags }) if flags == flag
    ));
    rejected[0][2] = PREPARED.to_le();
    assert!(matches!(
        ResidentParameterScalarReadback::decode(&rejected, &ParameterSubmission::sgd(1, 7), 1),
        Err(TrainingError::InvalidReadback)
    ));
    let mut guarded = valid.clone();
    guarded[2][0] = 16u32.to_le();
    assert!(matches!(
        ResidentParameterScalarReadback::decode(&guarded, &ParameterSubmission::sgd(1, 7), 1),
        Err(TrainingError::Tensor(TensorError::NonFinite))
    ));
    guarded[2][0] = INVALID_TENSOR_FLAG.to_le();
    assert!(matches!(
        ResidentParameterScalarReadback::decode(&guarded, &ParameterSubmission::sgd(1, 7), 1),
        Err(TrainingError::Tensor(TensorError::NonFinite))
    ));
    for words in [
        vec![],
        vec![vec![0; 3]],
        vec![vec![0; 3], vec![0], vec![0]],
        vec![vec![0; 4], vec![0], vec![0], vec![0]],
    ] {
        assert!(matches!(
            ResidentParameterScalarReadback::decode(&words, &ParameterSubmission::sgd(1, 7), 1),
            Err(TrainingError::InvalidReadback)
        ));
    }
    assert!(matches!(
        ResidentParameterScalarReadback::decode(
            &valid,
            &ParameterSubmission::sgd(usize::MAX, 7),
            1
        ),
        Err(TrainingError::InvalidReadback)
    ));
}

#[test]
fn restored_parameter_revision_has_a_fresh_owner_identity() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("parameters.restore").unwrap();
    let device = TensorDevice::new(runtime).unwrap();
    let original = ResidentParameters::new(vec![device.upload(&[1], &[2.0]).unwrap()]).unwrap();
    let snapshot = original.snapshot();
    let old = snapshot
        .bind_gradients(vec![device.upload(&[1], &[1.0]).unwrap()])
        .unwrap();
    let mut restored =
        ResidentParameters::from_restored_values(snapshot.values().to_vec(), 0).unwrap();
    assert!(!restored.is_current(&snapshot));
    assert!(matches!(
        restored.sgd(&old, 0.1),
        Err(TrainingError::ParameterVersion)
    ));
    let mut restored =
        ResidentParameters::from_restored_values(snapshot.values().to_vec(), 41).unwrap();
    let gradient = restored
        .snapshot()
        .bind_gradients(vec![device.upload(&[1], &[1.0]).unwrap()])
        .unwrap();
    assert_eq!(
        restored
            .sgd(&gradient, 0.5)
            .unwrap()
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        42
    );
    assert_eq!(
        restored.snapshot().values()[0]
            .snapshot()
            .unwrap()
            .read()
            .unwrap(),
        vec![1.5]
    );
    assert_eq!(
        snapshot.values()[0].snapshot().unwrap().read().unwrap(),
        vec![2.0]
    );
}

// Exercise the exact same sequence through native Metal and browser WebGPU.
mod checks {
    use crate as st_backend_wgpu;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/support/resident_parameters_checks.rs"
    ));
}

#[test]
fn parameter_update_shader_validates() {
    for shader in [source(), truncated_sgd()] {
        validate_sgd(&shader);
    }
}

fn validate_sgd(shader: &str) {
    let module = naga::front::wgsl::parse_str(shader).unwrap();
    assert_eq!(module.entry_points.len(), 3);
    for entry in &module.entry_points {
        let size = match entry.name.as_str() {
            "prepare" | "commit" => GROUP_SIZE as u32,
            "decide" => 1,
            other => panic!("unknown SGD entry {other}"),
        };
        assert_eq!(entry.workgroup_size, [size, 1, 1]);
    }
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}

// Shorten all reads of the first uniform, including those made by the
// group witnesses. The actual buffer lengths and dispatch grid stay intact.
fn truncated_sgd() -> String {
    source().replace("p.len", "(p.len - select(0u, 1u, p.index == 0u))")
}

#[test]
fn shortened_update_must_not_certify_an_unwritten_tail() {
    let Some(runtime) = runtime::resident_test_runtime("parameters.length") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let gpu = device.runtime().context().device();
    let seed = device.upload(&[1], &[1.]).unwrap();
    let table = device.upload(&[257, 1], &[1.; 257]).unwrap();
    let mut owner = ResidentParameters::new(vec![table.clone(), seed.clone()]).unwrap();
    let gradients = owner
        .snapshot()
        .bind_gradients(vec![table, seed.clone()])
        .unwrap();
    owner.kernels.prepare =
        stores::replace_pipeline(gpu, &owner.kernels.layout, truncated_sgd(), "prepare");
    owner.kernels.commit =
        stores::replace_pipeline(gpu, &owner.kernels.layout, truncated_sgd(), "commit");
    let update = owner.sgd(&gradients, 0.).unwrap();
    stores::check_fault(&update, &owner, &seed);
}

#[test]
fn coverage_spill_preserves_one_decision_for_sgd_and_adamw() {
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};
    let Some(runtime) = runtime::resident_test_runtime("parameters.spill") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let wide = device.upload(&[2305], &vec![1.; 2305]).unwrap();
    let scalar = device.upload(&[1], &[1.]).unwrap();
    let values = [wide.clone(), wide, scalar.clone()];
    // Restrict only the planner; all tensor buffers use the actual device limits.
    for max_words in [5, 6] {
        for adam in [false, true] {
            let mut owner = ResidentParameters::new(values.to_vec()).unwrap();
            owner.coverage = coverage::Layout::plan(
                [2305, 2305, 1].into_iter(),
                &wgpu::Limits {
                    max_storage_buffer_binding_size: 4 * max_words,
                    ..Default::default()
                },
            )
            .unwrap();
            if adam {
                owner.enable_adamw(AdamWConfig::default()).unwrap();
            }
            let step = |owner: &mut ResidentParameters, gradients: Vec<ResidentTensor>| {
                let grads = owner.snapshot().bind_gradients(gradients).unwrap();
                if adam {
                    owner.adamw(&grads, AdamWStep::new(0.125, 0.).unwrap())
                } else {
                    owner.sgd(&grads, 0.125)
                }
                .unwrap()
            };
            let ok = step(&mut owner, values.to_vec());
            assert_eq!(ok.snapshot().unwrap().read().unwrap(), 1);
            assert_eq!(
                ok.snapshot_with_scalar(&scalar).unwrap().read().unwrap(),
                (1, 1.)
            );
            let read = |owner: &ResidentParameters| {
                owner
                    .snapshot()
                    .values()
                    .iter()
                    .map(|v| v.snapshot().unwrap().read().unwrap())
                    .collect::<Vec<_>>()
            };
            let before = read(&owner);
            assert!(before.iter().flatten().all(|v| *v < 1.));
            let mut grads = values.to_vec();
            let huge = device.upload(&[2305], &vec![f32::MAX; 2305]).unwrap();
            grads[1] = huge.add(&huge).unwrap();
            let rejected = step(&mut owner, grads);
            assert!(matches!(
                rejected.snapshot().unwrap().read(),
                Err(TrainingError::Rejected { stage: 1, .. })
            ));
            assert_eq!(read(&owner), before);
        }
    }
}

#[test]
fn optimizer_group_tails_are_required_in_both_receipt_paths() {
    use st_kernel_contracts::adamw::{AdamWConfig, AdamWStep};
    let Some(runtime) = runtime::resident_test_runtime("parameters.groups") else {
        return;
    };
    let device = TensorDevice::new(runtime).unwrap();
    let scalar = device.upload(&[1], &[0.25]).unwrap();
    let values = vec![
        device.upload(&[257], &[1.; 257]).unwrap(),
        device.upload(&[513], &[2.; 513]).unwrap(),
        device.upload(&[7937], &vec![1.; 7937]).unwrap(),
        device.upload(&[8193], &vec![1.; 8193]).unwrap(),
        scalar.clone(),
    ];
    let rates = [0.1, 0., 0.1, 0.1, 0.1];
    let steps = rates.map(|r| AdamWStep::new(r, 0.).unwrap());
    let grid = [2, 3, 32, 33, 1, 1, 2, 3, 32, 33, 1];
    for adamw in [false, true] {
        // Cover incomplete phases with and without a redundant group.
        // None is the padded control.
        for (omit, redundant) in (0..grid.len())
            .map(|i| (Some(i), false))
            .chain([0, 2, 3, 6, 8, 9].map(|i| (Some(i), true)))
            .chain([(None, false)])
        {
            let mut owner = ResidentParameters::new(values.clone()).unwrap();
            assert_eq!(owner.coverage.words, 11);
            if adamw {
                owner.enable_adamw(AdamWConfig::default()).unwrap();
            }
            let gradients = owner.snapshot().bind_gradients(values.clone()).unwrap();
            let mut call = 0usize;
            let dispatch = |pass: &mut wgpu::ComputePass<'_>, [x, y, z]: [u32; 3]| {
                assert_eq!([x, y, z], [grid[call], 1, 1]);
                if omit == Some(call) {
                    if x > 1 {
                        pass.dispatch_workgroups(x - 1, y, z);
                        if redundant {
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                } else {
                    // Over-dispatch the last wide tensor: padded groups owe nothing.
                    pass.dispatch_workgroups(x, if x == 33 { 2 } else { y }, z);
                }
                call += 1;
            };
            let update = if adamw {
                owner.adamw_with_dispatch(&gradients, &steps, dispatch)
            } else {
                owner.sgd_validated(&gradients, |i| rates[i], dispatch)
            }
            .unwrap();
            assert_eq!(call, grid.len());
            // Deliberately enqueue a consumer before checking any receipts.
            // All new gradients are valid; only the parameter guard can stop it.
            let saved = owner.snapshot();
            let fresh = saved.bind_gradients(values.clone()).unwrap();
            let queued = if adamw {
                owner.adamw_with_steps(&fresh, &steps)
            } else {
                owner.sgd_with_rates(&fresh, &rates)
            }
            .unwrap();
            let single = update.snapshot().unwrap().read();
            let paired = update.snapshot_with_scalar(&scalar).unwrap().read();
            let next = queued.snapshot().unwrap().read();
            if omit.is_some() {
                assert!(
                    matches!(single, Err(TrainingError::InvalidReadback)),
                    "adamw={adamw}, omit={omit:?}, single={single:?}"
                );
                assert!(
                    matches!(paired, Err(TrainingError::InvalidReadback)),
                    "adamw={adamw}, omit={omit:?}, paired={paired:?}"
                );
                assert!(matches!(next, Err(TrainingError::Rejected { flags, .. })
                    if flags & INVALID_TENSOR_FLAG != 0));
                for version in [saved, owner.snapshot()] {
                    for value in version.values() {
                        assert!(matches!(
                            value.snapshot().unwrap().read(),
                            Err(TensorError::NonFinite)
                        ));
                    }
                }
            } else {
                assert_eq!(single.unwrap(), 1);
                assert_eq!(paired.unwrap(), (1, 0.25));
                assert_eq!(next.unwrap(), 2);
                let active = saved.values()[0].snapshot().unwrap().read().unwrap();
                assert!(active[0] < 1. && active[0] > 0.);
                assert_eq!(active[0].to_bits(), active[256].to_bits());
                for value in &saved.values()[2..4] {
                    let row = value.snapshot().unwrap().read().unwrap();
                    assert_eq!(active[0].to_bits(), row.last().unwrap().to_bits());
                }
                assert_eq!(
                    saved.values()[1].snapshot().unwrap().read().unwrap(),
                    [2.; 513]
                );
            }
        }
    }
}

#[test]
fn resident_parameter_transactions_and_conv2d_learning() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("parameters.contract").unwrap();
    assert_ne!(runtime.adapter_info().device_type, wgpu::DeviceType::Cpu);
    let device = TensorDevice::new(runtime).unwrap();
    let result = pollster::block_on(checks::run(&device)).unwrap();
    assert_eq!(result["status"], "passed");
    assert!(matches!(
        ResidentParameters::new(vec![]),
        Err(TrainingError::ParameterLayout)
    ));
    assert!(matches!(
        ResidentParameters::new(vec![device.upload(&[0], &[]).unwrap()]),
        Err(TrainingError::ParameterLayout)
    ));
}

#[test]
fn resident_parameters_reject_foreign_devices_and_preserve_invalid_guards() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) = runtime::ensure_default_runtime_blocking("parameters.devices").unwrap();
    let device = TensorDevice::new(runtime).unwrap();
    let other = TensorDevice::new(
        pollster::block_on(WgpuRuntime::request_headless("parameters.other")).unwrap(),
    )
    .unwrap();
    let local = device.upload(&[1], &[1.0]).unwrap();
    let foreign = other.upload(&[1], &[1.0]).unwrap();
    assert!(matches!(
        ResidentParameters::new(vec![local.clone(), foreign.clone()]),
        Err(TrainingError::Tensor(TensorError::DeviceMismatch))
    ));
    let mut owner = ResidentParameters::new(vec![local]).unwrap();
    assert!(matches!(
        owner.snapshot().bind_gradients(vec![foreign.clone()]),
        Err(TrainingError::Tensor(TensorError::DeviceMismatch))
    ));
    let gradient = owner
        .snapshot()
        .bind_gradients(vec![device.upload(&[1], &[0.0]).unwrap()])
        .unwrap();
    let update = owner.sgd(&gradient, 0.0).unwrap();
    assert!(matches!(
        update.snapshot_with_scalar(&foreign),
        Err(TrainingError::Tensor(TensorError::DeviceMismatch))
    ));

    let invalid = device
        .upload(&[1], &[f32::MAX])
        .unwrap()
        .mul(&device.upload(&[1], &[2.0]).unwrap())
        .unwrap();
    let mut owner = ResidentParameters::new(vec![invalid]).unwrap();
    let gradient = owner
        .snapshot()
        .bind_gradients(vec![device.upload(&[1], &[0.0]).unwrap()])
        .unwrap();
    let update = owner.sgd(&gradient, 0.0).unwrap();
    assert!(matches!(
        update.snapshot().unwrap().read(),
        Err(TrainingError::Rejected { .. })
    ));
    assert!(matches!(
        owner.snapshot().values()[0].snapshot().unwrap().read(),
        Err(TensorError::NonFinite)
    ));
}
