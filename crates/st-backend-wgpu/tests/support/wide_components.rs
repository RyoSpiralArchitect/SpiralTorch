//! Optional same-adapter comparison. Native and browser callers use the same
//! input bits and readback checks. This is not a cross-vendor numeric oracle.
use super::support::dispatch;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use st_backend_wgpu::runtime::WgpuRuntime;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const INPUT: usize = 6;
const OUTPUT: usize = 16;
const DATA: usize = 14;
// 1, 2^-25, 2^-50, 0 + 2^-75: each two_sum must pass the addend on.
const CARRY_CASE: [u32; INPUT] = [0x3f80_0000, 0x3300_0000, 0x2680_0000, 0, 0x1a00_0000, 0];
const ADD_CASE: [u32; INPUT] = {
    let mut case = CARRY_CASE;
    case[3] = case[4];
    case
};
// Different fills make even a shared missing store visible. Neither pattern
// can encode a finite component or a valid exponent in these cases.
const UNWRITTEN: [u32; 2] = [0x7fc0_0001, 0xffc0_0002];
const GENERAL: &str = include!("../../src/resident_tensor/shaders/wide/general.rs");
const COMPACT: &str = include!("../../src/resident_tensor/shaders/wide/layer_norm.rs");

fn cases() -> Vec<u32> {
    let one = 1.0f32.to_bits();
    let sign = 1 << 31;
    let half_ulp = 0x3380_0000; // 2^-24
    let tiny = 0x2780_0000; // 2^-48
    let mut bits = vec![one, one, 0, 0, 0, 0];
    for s in [0, sign] {
        for [a, b, c, d, x] in [
            [0, sign, 0, sign, one],
            [0, 0, 0, 0, 1],
            [1, sign | 1, 0, 0, 0],
            [0x0080_0000, 0x807f_ffff, 1, 0, sign | 1],
            [one, sign | one, 0, 0, one],
            [one, sign | one, tiny, 0, sign | tiny],
            [one, half_ulp, 0, 0, tiny],
            [one + 1, half_ulp, tiny, sign | 1, half_ulp],
            [one + 1, sign | half_ulp, sign | tiny, 1, sign | one],
            [half_ulp, one, tiny, sign | tiny, tiny],
            [one, 0, tiny, 0x1b80_0000, sign | one],
        ] {
            for exponent in [-149i32, 0, 127] {
                bits.extend([a ^ s, b ^ s, c ^ s, d ^ s, x ^ s, exponent as u32]);
            }
        }
    }
    bits.extend(CARRY_CASE);
    bits.extend(ADD_CASE);
    bits
}

fn shader(arithmetic: &str) -> String {
    [
        include_str!("../../src/shaders/rounded_add.wgsl"),
        arithmetic,
        include_str!("wide_components.wgsl"),
    ]
    .join("\n")
}

fn host_sum(x: u32, y: u32) -> [u32; 2] {
    // The early returns preserve the other input's zero sign. Compute the
    // residual in f64 after subtracting the larger operand, not by subtracting
    // the rounded sum from x+y (which can itself lose the smaller operand).
    let a = f32::from_bits(x);
    let b = f32::from_bits(y);
    if a == 0.0 {
        return [y, 0];
    }
    if b == 0.0 {
        return [x, 0];
    }
    let (big, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let sum = a + b;
    let rest = (f64::from(big) - f64::from(sum)) + f64::from(small);
    [sum.to_bits(), (rest as f32).to_bits()]
}

fn compare(input: &[u32], a: &[u32], b: &[u32]) -> Result<String> {
    let n = input.len() / INPUT;
    if n == 0 || input.len() != n * INPUT || a.len() != n * OUTPUT || a.len() != b.len() {
        return Err("wide component length mismatch".into());
    }
    let mut digest = Sha256::new();
    let left_rows = a.as_chunks::<OUTPUT>().0;
    let right_rows = b.as_chunks::<OUTPUT>().0;
    for (i, (left, right)) in left_rows.iter().zip(right_rows).enumerate() {
        let marker = [(i + 1) as u32, input[i * INPUT + 4] ^ 0x5a5a_5a5a];
        if left[DATA..] != marker || right[DATA..] != marker {
            return Err(format!("missing or misplaced component row {i}").into());
        }
        if left[..2] != host_sum(input[i * INPUT], input[i * INPUT + 1]) {
            return Err(format!("host sum differs in row {i}").into());
        }
        for j in 0..DATA {
            let word = left[j];
            if UNWRITTEN.contains(&word) || UNWRITTEN.contains(&right[j]) {
                return Err(format!("missing store in row {i}, component {j}").into());
            }
            if word != right[j] {
                return Err(
                    format!("case {i}, component {j}: {:08x} != {:08x}", word, right[j]).into(),
                );
            }
            if j != 4 && j != 12 && !f32::from_bits(word).is_finite() {
                return Err(format!("non-finite case {i}, component {j}").into());
            }
            digest.update(word.to_le_bytes());
        }
    }
    if a[0] != 2.0f32.to_bits()
        || a[2] != 0.5f32.to_bits()
        || a[4] != 2
        || a[6] != 1.0f32.to_bits()
        || a[10] != 0.5f32.to_bits()
        || a[12] != 2
    {
        return Err("failed component anchor for 1+1".into());
    }
    // Detect a lost carry even if both shaders drop it in exactly the same way.
    if n < 2
        || !input[..(n - 1) * INPUT].ends_with(&CARRY_CASE)
        || a[(n - 2) * OUTPUT + 9] != CARRY_CASE[4]
    {
        return Err("failed fourth-component carry anchor".into());
    }
    if !input.ends_with(&ADD_CASE) || a[(n - 1) * OUTPUT + 9] != 0x1a80_0000 {
        return Err("failed fourth-component sum: expected 2^-74".into());
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub async fn run(runtime: WgpuRuntime) -> Result<Value> {
    let input = cases();
    let n = input.len() / INPUT;
    let a = dispatch(
        &runtime,
        shader(GENERAL),
        &input,
        n,
        n * OUTPUT,
        Some(UNWRITTEN[0]),
    )
    .await?;
    let b = dispatch(
        &runtime,
        shader(COMPACT),
        &input,
        n,
        n * OUTPUT,
        Some(UNWRITTEN[1]),
    )
    .await?;
    let digest = compare(&input, &a, &b)?;
    Ok(json!({
        "schema":"spiraltorch.layer_norm.wide_components.v1",
        "backend":format!("{:?}",runtime.adapter_info().backend),
        "device_type":format!("{:?}",runtime.adapter_info().device_type),
        "browser_hardware_execution":if cfg!(target_arch="wasm32"){"unverified"}else{"not_applicable"},
        "cases":n,"compared_words":n*DATA,"u32le_sha256":digest,"passed":true
    }))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn validate_pair_and_detect_truncated_stale_and_mutated_words() {
    let input = cases();
    assert_eq!(input.len(), 69 * INPUT);
    let mut carry = CARRY_CASE[4];
    for &component in &CARRY_CASE[..3] {
        let [head, rest] = host_sum(component, carry);
        assert_eq!(head, component);
        carry = rest;
    }
    assert_eq!(f32::from_bits(carry), 2.0f32.powi(-75));
    assert_eq!(host_sum(0, 0x8000_0000), [0x8000_0000, 0]);
    assert_eq!(host_sum(0x3f80_0000, 1), [0x3f80_0000, 1]);
    assert_eq!(
        host_sum(0x3f80_0001, 0x3380_0000),
        [0x3f80_0002, 0xb380_0000]
    );
    assert_eq!(host_sum(0x0080_0000, 0x807f_ffff), [1, 0]);
    assert_ne!(GENERAL, COMPACT);
    for code in [GENERAL, COMPACT] {
        let module = naga::front::wgsl::parse_str(&shader(code)).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
    let mut mock = vec![0u32; 69 * OUTPUT];
    for (i, word) in mock.as_chunks_mut::<OUTPUT>().0.iter_mut().enumerate() {
        word[14] = (i + 1) as u32;
        word[15] = input[i * INPUT + 4] ^ 0x5a5a_5a5a;
    }
    assert!(compare(&input, &mock, &mock).is_err());
    mock[0] = 2.0f32.to_bits();
    mock[2] = 0.5f32.to_bits();
    mock[4] = 2;
    mock[6] = 1.0f32.to_bits();
    mock[10] = 0.5f32.to_bits();
    mock[12] = 2;
    assert!(
        compare(&input, &mock, &mock).is_err(),
        "markers and six anchor words are not full output"
    );
    for (row, case) in mock
        .as_chunks_mut::<OUTPUT>()
        .0
        .iter_mut()
        .zip(input.as_chunks::<INPUT>().0)
    {
        row[..2].copy_from_slice(&host_sum(case[0], case[1]));
    }
    assert_eq!(
        compare(&input, &mock, &mock).unwrap_err().to_string(),
        "failed fourth-component carry anchor"
    );
    mock[67 * OUTPUT + 9] = carry;
    mock[68 * OUTPUT + 9] = carry;
    assert_eq!(
        compare(&input, &mock, &mock).unwrap_err().to_string(),
        "failed fourth-component sum: expected 2^-74"
    );
    mock[68 * OUTPUT + 9] = host_sum(ADD_CASE[3], carry)[0];
    assert!(compare(&input, &mock, &mock).is_ok());
    assert!(compare(&input, &mock, &mock[..mock.len() - 1]).is_err());
    let mut left = mock.clone();
    let mut right = mock.clone();
    for index in 0..mock.len() {
        left[index] = UNWRITTEN[0];
        right[index] = UNWRITTEN[1];
        assert!(compare(&input, &left, &right).is_err());
        assert!(compare(&input, &left, &left).is_err());
        left[index] = mock[index];
        right[index] = mock[index];
    }
    for i in 0..OUTPUT {
        let mut bad = mock.clone();
        bad[68 * OUTPUT + i] ^= 1 << 31;
        assert!(compare(&input, &mock, &bad).is_err());
    }
    mock[OUTPUT + 14] = 1;
    assert!(compare(&input, &mock, &mock).is_err());
}
