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

fn bit_delta(before: &[f32], after: &[f32]) -> String {
    if before.len() != after.len() {
        return format!("lengths={}/{}", before.len(), after.len());
    }
    let mut changed = before
        .iter()
        .zip(after)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits());
    let Some((i, (a, b))) = changed.next() else {
        return "equal".into();
    };
    format!(
        "changed={}/{} first={i} words={:08x}/{:08x} nonzero={}/{}",
        1 + changed.count(),
        before.len(),
        a.to_bits(),
        b.to_bits(),
        before.iter().filter(|&&x| x != 0.).count(),
        after.iter().filter(|&&x| x != 0.).count()
    )
}

// At causal offset zero, the first query has exactly one visible key. The
// merged row should be V, regardless of the score bias. Report raw words,
// including signed-zero differences, without making this an acceptance gate.
fn first_value_delta(qkv: &[f32], merged: &[f32], shape: &[usize]) -> Option<String> {
    let &[batches, time, width] = shape else {
        return None;
    };
    let stride = time.checked_mul(width)?;
    let len = batches.checked_mul(stride)?;
    if len == 0 || merged.len() != len || qkv.len() != len.checked_mul(3)? {
        return None;
    }
    let mut values = Vec::new();
    let mut outputs = Vec::new();
    for (packed, heads) in qkv
        .chunks_exact(3 * stride)
        .zip(merged.chunks_exact(stride))
    {
        values.extend_from_slice(&packed[2 * width..3 * width]);
        outputs.extend_from_slice(&heads[..width]);
    }
    Some(bit_delta(&values, &outputs))
}

// Only after a failed logit check. The first tape is stale for backward:
// read retained outputs, never graph scratch, and do not replay the model.
fn compare_retained_predictions(
    before: &ResidentByteDecoderForward,
    after: &ResidentByteDecoderForward,
    row: usize,
) -> Result<bool, GpuTensorError> {
    if before.blocks.len() != after.blocks.len() {
        return Ok(false);
    }
    let mut pairs = vec![
        (
            "token".to_owned(),
            before.token.prediction(),
            after.token.prediction(),
        ),
        (
            "position".to_owned(),
            before.position.prediction(),
            after.position.prediction(),
        ),
    ];
    let mut anchors = Vec::new();
    for (index, (a, b)) in before.blocks.iter().zip(&after.blocks).enumerate() {
        let ((q1, m1), (q2, m2)) = (a.retained_heads(), b.retained_heads());
        let qkv = pairs.len();
        pairs.push((format!("block.{index}.qkv"), q1, q2));
        if let (Some(left), Some(right)) = (m1, m2) {
            anchors.push((index, qkv, pairs.len(), left.layout().shape()));
            pairs.push((format!("block.{index}.merged_heads"), left, right));
        } else {
            eprintln!("retained block.{index}.merged_heads: unavailable");
        }
        for ((site, left), (_, right)) in a
            .retained_test_predictions()
            .into_iter()
            .zip(b.retained_test_predictions())
        {
            pairs.push((format!("block.{index}.{site}"), left, right));
        }
    }
    let tensors: Vec<_> = pairs.iter().flat_map(|(_, a, b)| [*a, *b]).collect();
    let values = before
        .prediction()
        .device()
        .snapshot_many(&tensors)?
        .read()?;
    if values.len() != tensors.len() {
        eprintln!("retained comparison: incomplete readback");
        return Ok(false);
    }
    for ((name, left, right), pair) in pairs.iter().zip(values.chunks_exact(2)) {
        eprintln!("retained {name}: {}", bit_delta(&pair[0], &pair[1]));
        for ((label, tensor), data) in [("original", left), ("recovered", right)]
            .into_iter()
            .zip(pair)
        {
            let width = tensor.layout().shape().last().copied().unwrap_or(0);
            eprintln!(
                "{label} {name} row={row}: {:?}",
                data.get(row * width..(row + 1) * width)
            );
        }
    }
    for (index, qkv, merged, shape) in anchors {
        for (offset, arm) in ["original", "recovered"].into_iter().enumerate() {
            let delta = first_value_delta(
                &values[2 * qkv + offset],
                &values[2 * merged + offset],
                shape,
            )
            .unwrap_or_else(|| "invalid layout".into());
            eprintln!("retained block.{index} {arm} first V -> merged: {delta}");
        }
    }
    Ok(true)
}

#[test]
fn first_causal_value_uses_the_last_third_of_each_batch_start() {
    // Non-square sequence/width, unrelated Q, K and later positions.
    let mut packed = [9.; 36];
    packed[4..6].copy_from_slice(&[1., 2.]);
    packed[22..24].copy_from_slice(&[3., 4.]);
    let mut merged = [0.; 12];
    merged[..2].copy_from_slice(&[1., 2.]);
    merged[6..8].copy_from_slice(&[3., 4.]);
    let check = |data: &[f32]| first_value_delta(&packed, data, &[2, 3, 2]);
    assert_eq!(check(&merged).as_deref(), Some("equal"));
    merged[6] = 0.;
    assert_eq!(
        check(&merged).as_deref(),
        Some("changed=1/4 first=2 words=40400000/00000000 nonzero=4/3")
    );
    assert_eq!(check(&merged[..11]), None);
    assert_eq!(first_value_delta(&[], &[], &[1, 0, 2]), None);
    assert_eq!(first_value_delta(&[], &[], &[1, usize::MAX, 2]), None);
}

#[test]
fn retained_value_summary_distinguishes_signed_zero_and_missing_branches() {
    assert_eq!(bit_delta(&[1.], &[1.]), "equal");
    assert_eq!(bit_delta(&[1.], &[]), "lengths=1/0");
    assert_eq!(
        bit_delta(&[0., 0., 0.], &[-0., 1., 1.]),
        "changed=3/3 first=0 words=00000000/80000000 nonzero=0/2"
    );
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
        let compared =
            compare_retained_predictions(forward, recovered, row).unwrap_or_else(|error| {
                eprintln!("retained comparison failed: {error}");
                false
            });
        if !compared {
            report_row("original", forward, row);
            report_row("recovered", recovered, row);
        }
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
