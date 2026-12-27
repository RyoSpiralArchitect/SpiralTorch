//! Diagnostics only for the self-attention projection fixture, which uploads
//! one guard word per input. Inspect the first snapshot, not a later submission.
use super::*;
use std::io::Write;

fn word_count(rows: usize, z: bool, pair: bool) -> usize {
    1 + 3 * rows.div_ceil(32) + 4 + usize::from(z) + usize::from(pair)
}

fn describe(words: &[u32], rows: usize, z: bool, pair: bool) -> Option<String> {
    if words.len() != word_count(rows, z, pair) {
        return None;
    }
    let (&sticky, tail) = words.split_first()?;
    let width = rows.div_ceil(32);
    let (stats, tail) = tail.split_at(width);
    let (query, tail) = tail.split_at(width);
    let (key_value, inputs) = tail.split_at(width);
    let biases = &inputs[3..inputs.len() - 1];
    let inherited_z = z.then(|| biases[0]);
    let inherited_pair = pair.then(|| biases[usize::from(z)]);
    Some(format!(
        "sticky={sticky:#x} invalid_bit={} duplicate_bit={} pending_stats={stats:x?} \
         pending_query={query:x?} pending_key_value={key_value:x?} \
         inherited_qkv={:x?} z={inherited_z:x?} pair={inherited_pair:x?} upstream={:#x}",
        sticky & INVALID_TENSOR_FLAG != 0,
        sticky & 1 != 0,
        &inputs[..3],
        inputs[inputs.len() - 1],
    ))
}

fn decode(spans: &[Vec<u32>], rows: usize, z: bool, pair: bool) -> Option<String> {
    let [sources, guard] = spans else {
        return None;
    };
    let &[published] = guard.as_slice() else {
        return None;
    };
    let words = sources
        .iter()
        .copied()
        .map(u32::from_le)
        .collect::<Vec<_>>();
    let detail = describe(&words, rows, z, pair)?;
    Some(format!("published={:#x} {detail}", u32::from_le(published)))
}

fn read(
    output: &ResidentTensor,
    flags: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<Vec<u32>>, &'static str> {
    let device = output.device();
    let context = device.runtime().context();
    if flags.size() != count as u64 * 4 || output.flags().size() != 4 {
        return Err("malformed");
    }
    // A blank map must not be interpreted as a set of clear guard words.
    let mut encoder = context.device().create_command_encoder(&Default::default());
    let batch = runtime::ReadbackBatch::<u32>::encode_snapshot(
        context,
        &[(flags, 0, count), (output.flags(), 0, 1)],
        "attention.vjp.failed_projection_guard",
        &mut encoder,
        || device.readback_stamp(),
    )
    .map_err(|_| "unavailable")?;
    context.queue().submit(Some(encoder.finish()));
    batch.read().map_err(|_| "unavailable")
}

fn snapshot_detail(raw: &[u8], rows: usize, z: bool, pair: bool) -> Option<String> {
    let (words, tail) = raw.as_chunks::<4>();
    let (published, sources) = words.split_first()?;
    if !tail.is_empty() || sources.len() != word_count(rows, z, pair) {
        return None;
    }
    let guard = u32::from_le_bytes(*published);
    let status = match guard {
        0 => "clear",
        INVALID_TENSOR_FLAG => "rejected",
        probe::UNPUBLISHED => "unpublished",
        _ => "unknown",
    };
    let sources = sources
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect::<Vec<_>>();
    let detail = describe(&sources, rows, z, pair)?;
    let evidence_only = guard == 0 && sources.iter().any(|&v| v != 0);
    Some(format!(
        "published={guard:#x} status={status} {detail} evidence_only_guard={evidence_only}"
    ))
}

fn capture(
    output: &ResidentTensor,
    flags: &wgpu::Buffer,
    rows: usize,
    z: bool,
    pair: bool,
    inspect: impl FnOnce(&[u8]),
) -> Result<Vec<f32>, TensorError> {
    if flags.size() != word_count(rows, z, pair) as u64 * 4 || output.flags().size() != 4 {
        return Err(TensorError::Readback);
    }
    output
        .snapshot_inner(Some(flags))?
        .read_inspecting_guards(inspect)
}

pub(super) fn observe(
    output: &ResidentTensor,
    flags: &wgpu::Buffer,
    rows: usize,
    z: bool,
    pair: bool,
) -> Result<Vec<f32>, TensorError> {
    capture(output, flags, rows, z, pair, |raw| {
        if raw.iter().any(|&v| v != 0) {
            let detail = snapshot_detail(raw, rows, z, pair).unwrap_or_else(|| "malformed".into());
            let _ = writeln!(std::io::stderr().lock(), "direct.qkv first guard: {detail}");
        }
    })
}

#[test]
fn partial_query_progress_rejects_without_a_numeric_flag() {
    let mut words = [0u32; 18];
    words[0] = INVALID_TENSOR_FLAG;
    words[6..10].copy_from_slice(&[0x72727070, 0xe1c7c050, 0x1ffe1fdf, u32::MAX]);
    words[10..14].fill(u32::MAX);
    assert_eq!(
        words[6..10].iter().map(|x| x.count_zeros()).sum::<u32>(),
        45
    );
    let raw = words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let detail = snapshot_detail(&raw, 128, false, false).unwrap();
    assert!(detail.contains("status=rejected sticky=0x0 invalid_bit=false duplicate_bit=false"));
    assert!(detail.contains(
        "pending_stats=[0, 0, 0, 0] pending_query=[72727070, e1c7c050, 1ffe1fdf, ffffffff]"
    ));
    assert!(detail.contains("pending_key_value=[ffffffff, ffffffff, ffffffff, ffffffff]"));
    assert!(matches!(
        TensorReadback::decode(&raw, 0, 18),
        Err(TensorError::NonFinite)
    ));
}

#[test]
fn first_snapshot_distinguishes_unpublished_rejected_and_unknown() {
    let mut raw = vec![0; 4 * (1 + word_count(128, false, false))];
    for (guard, status) in [
        (0u32, "clear"),
        (INVALID_TENSOR_FLAG, "rejected"),
        (probe::UNPUBLISHED, "unpublished"),
        (4, "unknown"),
    ] {
        raw[..4].copy_from_slice(&guard.to_le_bytes());
        let detail = snapshot_detail(&raw, 128, false, false).unwrap();
        assert!(detail.contains(&format!("status={status} ")));
        assert_eq!(TensorReadback::decode(&raw, 0, 18).is_ok(), guard == 0);
        assert!(snapshot_detail(&raw[..raw.len() - 1], 128, false, false).is_none());
    }
    raw[..4].fill(0);
    raw[4] = 1;
    assert!(matches!(
        TensorReadback::decode(&raw, 0, 18),
        Err(TensorError::NonFinite)
    ));
    let detail = snapshot_detail(&raw, 128, false, false).unwrap();
    assert!(detail.contains("status=clear sticky=0x1"));
    assert!(detail.contains("evidence_only_guard=true"));
}

fn omission_matches(raw: &[u8], omitted: usize) -> bool {
    let mut expected = [0u32; 11];
    expected[0] = INVALID_TENSOR_FLAG;
    expected[2 + omitted] = 0x3f;
    raw.iter()
        .copied()
        .eq(expected.into_iter().flat_map(u32::to_le_bytes))
}

#[test]
fn omission_needs_both_rejection_and_the_exact_pending_stage() {
    for stage in 0..3 {
        let mut raw = vec![0; (1 + word_count(6, true, true)) * 4];
        raw[..4].copy_from_slice(&INVALID_TENSOR_FLAG.to_le_bytes());
        // A dropped probe copy still fails the public guard but proves
        // nothing about the intended negative control.
        assert!(matches!(
            TensorReadback::decode(&raw, 0, 11),
            Err(TensorError::NonFinite)
        ));
        assert!(!omission_matches(&raw, stage));
        raw[4 * (2 + stage)] = 0x3f;
        assert!(omission_matches(&raw, stage));
        for offset in 0..raw.len() {
            raw[offset] ^= 1;
            assert!(!omission_matches(&raw, stage), "{stage} {offset}");
            raw[offset] ^= 1;
        }
    }
}

// A single interior fault must survive all later stripes. Check both the
// published rejection and its exact cause, including unaffected stages.
pub(super) fn check_striped_rejection(
    output: &ResidentTensor,
    flags: &wgpu::Buffer,
    sticky: u32,
    pending_queries: u32,
) {
    let mut observed = false;
    let result = capture(output, flags, 6, true, true, |raw| {
        let mut expected = [0u32; 11];
        expected[0] = INVALID_TENSOR_FLAG;
        expected[1] = sticky;
        expected[3] = pending_queries;
        assert!(
            raw.iter()
                .copied()
                .eq(expected.into_iter().flat_map(u32::to_le_bytes)),
            "{:?}",
            snapshot_detail(raw, 6, true, true)
        );
        observed = true;
    });
    assert!(matches!(result, Err(TensorError::NonFinite)));
    assert!(observed);
}

// The existing negative control omits one whole stage over six logical rows.
// Check the device-to-host path even on runs where the bitwise comparison passes.
pub(super) fn check_omission(output: &ResidentTensor, flags: &wgpu::Buffer, omitted: usize) {
    let mut observed = false;
    let result = capture(output, flags, 6, true, true, |raw| {
        assert!(
            omission_matches(raw, omitted),
            "{:?}",
            snapshot_detail(raw, 6, true, true)
        );
        observed = true;
    });
    assert!(matches!(result, Err(TensorError::NonFinite)));
    assert!(observed);

    // Keep the independent batch check; never substitute it for the first read.
    let spans = read(output, flags, word_count(6, true, true)).unwrap();
    let detail = decode(&spans, 6, true, true).unwrap();
    let mut pending = [0; 3];
    pending[omitted] = 0x3f_u32.to_le();
    assert_eq!(&spans[0][1..4], &pending, "{detail}");
    assert_eq!(spans[0][0], 0, "{detail}");
    assert!(spans[0][4..].iter().all(|&word| word == 0), "{detail}");
    assert_eq!(u32::from_le(spans[1][0]), INVALID_TENSOR_FLAG, "{detail}");
}

#[test]
fn distinguishes_both_projection_layouts_and_all_status_fields() {
    for z in [false, true] {
        let mut words = vec![0; if z { 19 } else { 18 }];
        words[0] = 0x8000_0001;
        words[1] = 0x8000_0000;
        words[6] = 0x2;
        words[12] = 0x4;
        words[13..16].copy_from_slice(&[0x5, 0x6, 0x7]);
        words[16] = 0x8;
        words[16 + usize::from(z)] = 0x9;
        *words.last_mut().unwrap() = 0xa;
        let expected_z = if z { "Some(8)" } else { "None" };
        assert_eq!(
            describe(&words, 128, z, true).unwrap(),
            format!(
                "sticky=0x80000001 invalid_bit=true duplicate_bit=true \
                     pending_stats=[80000000, 0, 0, 0] pending_query=[0, 2, 0, 0] \
                     pending_key_value=[0, 0, 0, 4] inherited_qkv=[5, 6, 7] \
                     z={expected_z} pair=Some(9) upstream=0xa"
            )
        );
        assert!(describe(&words, 128, !z, true).is_none());
    }
}

#[test]
fn keeps_zero_unknown_and_malformed_distinct() {
    let mut words = [0; 8];
    let clear = describe(&words, 30, false, false).unwrap();
    assert!(clear.contains("sticky=0x0 invalid_bit=false duplicate_bit=false"));
    words[0] = 0x20;
    let unknown = describe(&words, 30, false, false).unwrap();
    assert!(unknown.contains("sticky=0x20 invalid_bit=false duplicate_bit=false"));
    assert!(describe(&words[..7], 30, false, false).is_none());
    assert!(describe(&words, 33, false, false).is_none());
}

#[test]
fn separates_sticky_bits_and_checks_published_guard_shape() {
    for (bit, state) in [
        (0x8000_0000u32, "invalid_bit=true duplicate_bit=false"),
        (1, "invalid_bit=false duplicate_bit=true"),
    ] {
        let mut raw = vec![0u32; 9];
        raw[0] = bit.to_le();
        raw[7] = 0xb_u32.to_le();
        let mut spans = [raw, vec![0x8000_0000u32.to_le()]];
        let detail = decode(&spans, 6, true, false).unwrap();
        assert!(detail.starts_with("published=0x80000000 "));
        assert!(detail.contains(state));
        assert!(detail.contains("z=Some(b) pair=None upstream=0x0"));
        assert!(decode(&spans[..1], 6, true, false).is_none());
        spans[1].push(0);
        assert!(decode(&spans, 6, true, false).is_none());
        spans[1].clear();
        assert!(decode(&spans, 6, true, false).is_none());
    }
}

#[test]
fn published_and_source_observations_can_disagree_in_both_directions() {
    let mut spans = [vec![0; 8], vec![0x8000_0000u32.to_le()]];
    let observed = decode(&spans, 6, false, false).unwrap();
    assert!(observed.starts_with("published=0x80000000 sticky=0x0 "));
    spans[1][0] = 0;
    spans[0][0] = 1u32.to_le();
    let observed = decode(&spans, 6, false, false).unwrap();
    assert!(observed.starts_with("published=0x0 sticky=0x1 "));
}
