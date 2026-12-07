use super::*;

// For query zero there is exactly one visible key, with or without geometry.
// In tests::plan each of four equal positive channels starts at token + position.
// The two 4-wide 0.01 projections, two ReLU residuals and 0.02 head reduce to:
fn reference_logit() -> f32 {
    let projected_fraction = (4.0 * 0.01_f64).powi(2);
    ((0.1 + 0.2) * (2.0 * (1.0 + projected_fraction)).powi(2) * (4.0 * 0.02)) as f32
}

fn first_error(old: &[f32], new: &[f32], shape: [usize; 2]) -> Option<(usize, &'static str)> {
    let [batches, steps] = shape;
    assert!(batches > 0 && steps > 0);
    let count = batches * steps * BYTE_LM_VOCAB;
    assert_eq!(old.len(), count, "original prediction size");
    assert_eq!(new.len(), count, "recovered prediction size");
    let reference = reference_logit();
    let tolerance = 8.0 * f32::EPSILON * reference.abs();
    for (i, (&a, &b)) in old.iter().zip(new).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Some((i, "nonfinite prediction"));
        }
        if a != b {
            return Some((i, "predictions differ"));
        }
        // Keep exact old/new equality everywhere; this *additional* check also
        // rejects two identically wrong forwards at the first query of each batch.
        if (i / BYTE_LM_VOCAB).is_multiple_of(steps) && (a - reference).abs() > tolerance {
            return Some((i, "both predictions miss the single-key reference"));
        }
    }
    None
}

fn report_row(label: &str, forward: &ResidentByteDecoderForward, row: usize) {
    for (i, block) in forward.blocks.iter().enumerate() {
        for (stage, tensor) in block.retained_test_predictions() {
            let width = tensor.layout().shape().last().copied().unwrap_or(0);
            match read(tensor) {
                Ok(data) => eprintln!(
                    "{label} block={i} {stage} row={row}: {:?}",
                    data.get(row * width..(row + 1) * width)
                ),
                Err(error) => eprintln!("{label} block={i} {stage} read failed: {error}"),
            }
        }
    }
}

pub(super) fn check(
    forward: &ResidentByteDecoderForward,
    recovered: &ResidentByteDecoderForward,
    shape: [usize; 2],
    geometry: bool,
    fault: usize,
) {
    let read_logits = |label, pass: &ResidentByteDecoderForward| {
        read(pass.prediction()).unwrap_or_else(|error| {
            if matches!(error, GpuTensorError::NonFinite) {
                // This guard has no failing coordinate. Sample only the first row.
                report_row(label, pass, 0);
            }
            panic!("{label} prediction read failed: geometry={geometry} rejected_slot={fault}: {error}");
        })
    };
    let old = read_logits("original", forward);
    let new = read_logits("recovered", recovered);
    if let Some((i, reason)) = first_error(&old, &new, shape) {
        let row = i / BYTE_LM_VOCAB;
        report_row("original", forward, row);
        report_row("recovered", recovered, row);
        let reference = row.is_multiple_of(shape[1]).then(reference_logit);
        panic!(
            "{reason}: geometry={geometry} rejected_slot={fault} logit[{i}] original={} recovered={} single_key_reference={reference:?}",
            old[i], new[i]
        );
    }
}

#[test]
fn exact_replay_and_independent_reference_are_separate_checks() {
    let shape = [2, 3];
    // The two constants are the observed recovered and original scalar logits.
    // Neither participates in computing the reference.
    let good: Vec<f32> = vec![0.09630745; 6 * BYTE_LM_VOCAB];
    assert_eq!(first_error(&good, &good, shape), None);

    let mut wrong = good.clone();
    let second_query = BYTE_LM_VOCAB;
    wrong[second_query] = f32::from_bits(good[second_query].to_bits() + 1);
    assert_eq!(
        first_error(&good, &wrong, shape),
        Some((second_query, "predictions differ"))
    );

    let mut shared = good;
    shared[second_query] = 0.0;
    assert_eq!(first_error(&shared, &shared, shape), None);
    let second_batch = 3 * BYTE_LM_VOCAB + 7;
    shared[second_batch] = 0.096153595;
    assert_eq!(
        first_error(&shared, &shared, shape),
        Some((
            second_batch,
            "both predictions miss the single-key reference"
        ))
    );
    shared[second_query] = f32::INFINITY;
    assert_eq!(
        first_error(&shared, &shared, shape),
        Some((second_query, "nonfinite prediction"))
    );
}
