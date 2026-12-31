use super::*;

fn accumulator() -> NativeCausalLmAccumulator {
    NativeCausalLmAccumulator {
        base_id: "base".into(),
        readout_accumulator: CausalLmReadoutAccumulator::F32,
        geometry_id: "geometry".into(),
        objective: CausalLmObjective::default(),
        loss: 0.,
        target_tokens: 0,
        microbatches: 0,
        repetition_means: None,
        repetition_loss: 0.,
        repetition_positions: 0,
        repetition_denominator: 0,
        means: BTreeMap::from([(
            "site".into(),
            BTreeMap::from([("gate".into(), vec![0.; 2])]),
        )]),
    }
}

fn batch(shape: [usize; 2], values: [f32; 2], loss: f32) -> NativeCausalLmGradients {
    NativeCausalLmGradients {
        base_id: "base".into(),
        readout_accumulator: CausalLmReadoutAccumulator::F32,
        geometry_id: "geometry".into(),
        shape,
        target_tokens: shape[0].saturating_mul(shape[1].saturating_sub(1)),
        objective: CausalLmObjective::default(),
        loss,
        causal_loss: loss,
        causal_parameters: None,
        repetition: None,
        repetition_denominator: 0,
        parameters: BTreeMap::from([(
            "site".into(),
            BTreeMap::from([("gate".into(), values.to_vec())]),
        )]),
    }
}

#[test]
fn repetition_failure_preserves_both_means_counts_and_losses() {
    use st_core::runtime::zspace_repetition_unlikelihood::{
        ZSpaceRepetitionUnlikelihoodCandidateSource as Source,
        ZSpaceRepetitionUnlikelihoodConfig as Config,
    };
    let mut state = accumulator();
    state.objective.repetition = Some(CausalLmRepetition::NativeV1 {
        config: Config {
            strength: 1.,
            candidate_source: Source::PriorContinuation { ngram_order: 2 },
            context_window: 8,
            max_candidates_per_position: 2,
        },
    });
    state.repetition_means = Some(state.means.clone());
    let valid = || {
        let mut value = batch([1, 4], [1., 2.], 3.);
        value.objective = state.objective;
        value.causal_parameters = Some(value.parameters.clone());
        value.repetition_denominator = 1;
        value.repetition = Some(RepetitionGradients {
            loss: 0.5,
            active_positions: 1,
            parameters: value.parameters.clone(),
        });
        value
    };
    let good = valid();
    let mut bad = valid();
    bad.repetition
        .as_mut()
        .unwrap()
        .parameters
        .get_mut("site")
        .unwrap()
        .get_mut("gate")
        .unwrap()[1] = f32::NAN;
    state.add(&good).unwrap();
    let before = format!("{state:?}");
    assert!(state.add(&bad).is_err());
    assert_eq!(format!("{state:?}"), before);
    state.repetition_positions = MAX_TARGET_TOKENS;
    let before = format!("{state:?}");
    assert!(state.add(&good).is_err());
    assert_eq!(format!("{state:?}"), before);
    state.repetition_positions = 1;
    state.repetition_denominator = MAX_TARGET_TOKENS;
    let before = format!("{state:?}");
    assert!(state.add(&good).is_err());
    assert_eq!(format!("{state:?}"), before);
}

#[test]
fn unequal_windows_use_target_weight_not_microbatch_mean() {
    let mut state = accumulator();
    assert_eq!(state.loss(), None);
    assert!(state.parameter_gradients().is_err());
    state.add(&batch([1, 3], [1., -2.], 3.)).unwrap(); // 2 targets.
    state.add(&batch([2, 4], [5., 6.], 7.)).unwrap(); // 6 targets.
    assert_eq!(state.target_tokens(), 8);
    assert_eq!(state.microbatches(), 2);
    assert_eq!(state.loss(), Some(6.));
    assert_eq!(
        state.parameter_gradients().unwrap()["site"]["gate"],
        [4., 4.]
    );
    let mut detached = state.parameter_gradients().unwrap();
    detached.get_mut("site").unwrap().get_mut("gate").unwrap()[0] = 99.;
    assert_eq!(
        state.parameter_gradients().unwrap()["site"]["gate"],
        [4., 4.]
    );
}

#[test]
fn invalid_late_values_keys_identity_and_shapes_never_partially_commit() {
    let mut state = accumulator();
    state.add(&batch([1, 3], [1., -2.], 3.)).unwrap();
    let before = format!("{state:?}");
    let mut invalid = vec![
        batch([1, 3], [5., f32::NAN], 7.),
        batch([1, 3], [5., 6.], f32::INFINITY),
        batch([0, 3], [5., 6.], 7.),
        batch([1, 1], [5., 6.], 7.),
        batch([usize::MAX, 3], [5., 6.], 7.),
    ];
    let mut foreign = batch([1, 3], [5., 6.], 7.);
    foreign.geometry_id = "other".into();
    invalid.push(foreign);
    let mut foreign = batch([1, 3], [5., 6.], 7.);
    foreign.base_id = "other".into();
    invalid.push(foreign);
    let mut short = batch([1, 3], [5., 6.], 7.);
    short
        .parameters
        .get_mut("site")
        .unwrap()
        .get_mut("gate")
        .unwrap()
        .pop();
    invalid.push(short);
    let mut extra = batch([1, 3], [5., 6.], 7.);
    extra
        .parameters
        .get_mut("site")
        .unwrap()
        .insert("extra".into(), vec![0.]);
    invalid.push(extra);
    let mut missing = batch([1, 3], [5., 6.], 7.);
    missing.parameters.clear();
    invalid.push(missing);
    for value in invalid {
        assert!(state.add(&value).is_err());
        assert_eq!(format!("{state:?}"), before);
    }
}

#[test]
fn finite_extremes_do_not_overflow_f32_sums_and_counters_fail_closed() {
    let mut state = accumulator();
    state
        .add(&batch([1, 2], [f32::MAX, f32::from_bits(1)], f32::MAX))
        .unwrap();
    state
        .add(&batch([1, 2], [f32::MAX, f32::from_bits(1)], f32::MAX))
        .unwrap();
    assert_eq!(
        state.parameter_gradients().unwrap()["site"]["gate"],
        [f32::MAX, f32::from_bits(1)]
    );
    assert_eq!(state.loss(), Some(f64::from(f32::MAX)));
    let mut opposite = accumulator();
    opposite
        .add(&batch([1, 2], [f32::MAX, -f32::MAX], 1.))
        .unwrap();
    opposite
        .add(&batch([1, 2], [-f32::MAX, f32::MAX], 1.))
        .unwrap();
    assert_eq!(
        opposite.parameter_gradients().unwrap()["site"]["gate"],
        [0.; 2]
    );
    state.target_tokens = MAX_TARGET_TOKENS;
    let before = format!("{state:?}");
    assert!(state.add(&batch([1, 2], [1.; 2], 1.)).is_err());
    assert_eq!(format!("{state:?}"), before);
    state.target_tokens = 1;
    state.microbatches = u64::MAX;
    let before = format!("{state:?}");
    assert!(state.add(&batch([1, 2], [1.; 2], 1.)).is_err());
    assert_eq!(format!("{state:?}"), before);
}

#[test]
fn masked_count_budget_and_objective_mismatch_are_atomic() {
    let mut state = accumulator();
    state.target_tokens = MAX_TARGET_TOKENS - 1;
    let mut selected = batch([1, 4], [1., 2.], 3.);
    selected.target_tokens = 1;
    state.add(&selected).unwrap();
    assert_eq!(state.target_tokens(), MAX_TARGET_TOKENS);
    let before = format!("{state:?}");
    assert!(state.add(&selected).is_err());
    assert_eq!(format!("{state:?}"), before);
    let mut state = accumulator();
    let before = format!("{state:?}");
    for count in [0, 4] {
        selected.target_tokens = count;
        assert!(state.add(&selected).is_err());
    }
    selected.target_tokens = 1;
    selected.objective.label_smoothing = 0.2;
    assert!(state.add(&selected).is_err());
    assert_eq!(format!("{state:?}"), before);
}
