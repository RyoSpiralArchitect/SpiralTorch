// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two independent changes to the serialized projection: direction (Q) and
//! where the output bank is read (V). Neither changes the token embeddings.
use super::*;

pub(super) const RADIUS: f32 = 0.25;
pub(super) const SYMBOLS: usize = 4;
pub(super) const ANSWERS: usize = 2 * SYMBOLS;
const CUE: usize = ANSWERS + 2 * PRESSURE_LEVELS * 2 * ANSWERS;
pub(super) const READ: usize = CUE + 2;
pub(super) const VOCAB: usize = READ + 2 * PRESSURE_Q.len();
pub(super) const SWITCH_VOCAB: usize = READ + 4 * (VOCAB - READ);

fn item(label: usize, far: bool, level: usize, strong: bool) -> usize {
    let band = 2 * (level - 1) + usize::from(strong);
    ANSWERS + (2 * band + usize::from(far)) * ANSWERS + label
}

fn read(bank: usize, index: usize) -> usize {
    READ + bank * PRESSURE_Q.len() + index
}

pub(super) fn samples(distance: usize, reads: std::ops::Range<usize>) -> Vec<Row> {
    let mut rows = vec![];
    for index in reads {
        for level in 1..=PRESSURE_LEVELS {
            for bank in 0..2 {
                for a in 0..SYMBOLS {
                    for b in 0..SYMBOLS {
                        let d = a.abs_diff(b);
                        if d.min(SYMBOLS - d) != distance {
                            continue;
                        }
                        let (near, far) = (bank * SYMBOLS + a, bank * SYMBOLS + b);
                        for swap in [false, true] {
                            for strong in [false, true] {
                                let x = item(near, false, level, strong);
                                let y = item(far, true, level, !strong);
                                let (i, j) = if swap { (y, x) } else { (x, y) };
                                let z = read(bank, index);
                                rows.push([CUE, i, j, z, near]);
                                rows.push([CUE + 1, i, j, z, far]);
                            }
                        }
                    }
                }
            }
        }
    }
    rows
}

fn sign(bank: usize) -> f32 {
    if bank == 0 {
        1.
    } else {
        -1.
    }
}

fn put(row: &mut [f32], pair: usize, value: f32) {
    row[2 * pair..2 * pair + 2].copy_from_slice(&[value, -value]);
}

// Keep all prompt embeddings zero-mean with squared norm 4, so LN scales by 2.
fn embeddings() -> Vec<f32> {
    let mut weights = vec![0.; VOCAB * WIDTH];
    for (id, row) in weights.chunks_exact_mut(WIDTH).enumerate().skip(ANSWERS) {
        if id < CUE {
            let code = (id - ANSWERS) / ANSWERS;
            let label = id % ANSWERS;
            let level = code / 4 + 1;
            put(row, code % 2, 1.);
            put(row, 3, -sign(code / 2 % 2) * level as f32 / 128.);
            put(row, 5 + label % SYMBOLS, 0.5);
            put(row, 9, sign(label / SYMBOLS) * 0.25);
        } else if id < READ {
            put(row, 2, sign(id - CUE));
        } else {
            put(row, 3, 0.25);
            put(row, 4, PRESSURE_Q[(id - READ) % PRESSURE_Q.len()]);
            put(row, 10, sign((id - READ) / PRESSURE_Q.len()) * 0.25);
        }
        let norm: f32 = row.iter().map(|x| x * x).sum();
        put(row, 11, (2. - norm / 2.).sqrt());
    }
    weights
}

pub(super) fn archive(oblique: bool, current: bool) -> CausalLmResult<Vec<u8>> {
    let (qkv, head) = projections(VOCAB, oblique, &[if current { 10 } else { 9 }]);
    fixture::pack_decoder(VOCAB, embeddings(), qkv, head)
}

fn projections(vocab: usize, oblique: bool, banks: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let mut qkv = vec![0.; WIDTH * 3 * WIDTH];
    let row = |pair: usize| 2 * pair * 3 * WIDTH;
    let (parallel, transverse) = if oblique { (0.8, 0.6) } else { (1., 0.) };
    for role in 0..2 {
        qkv[row(role)] = sign(role) * parallel * RADIUS / 2.;
        qkv[row(role) + 2] = transverse * RADIUS / 2.;
        qkv[row(role) + WIDTH] = 16.;
    }
    qkv[row(2) + 1] = 2.;
    qkv[row(4)] = 0.5;
    // Candidates have K=32 +/- level, the read has K=32 and the cue K=0.
    qkv[row(3) + WIDTH] = 64.;
    let mut head = vec![0.; vocab * WIDTH];
    for symbol in 0..SYMBOLS {
        let v = row(5 + symbol) + 2 * WIDTH;
        put(&mut qkv[v..v + WIDTH], 5 + symbol, 1.);
        for bank in 0..2 {
            let h = (bank * SYMBOLS + symbol) * WIDTH;
            put(&mut head[h..h + WIDTH], 5 + symbol, 2.);
            put(&mut head[h..h + WIDTH], 0, 2. * sign(bank));
        }
    }
    for &pair in banks {
        let v = row(pair) + 2 * WIDTH;
        put(&mut qkv[v..v + WIDTH], 0, 2.);
    }
    (qkv, head)
}

// Symmetric pair components carry two signs. Symbol values and the
// vocabulary head read only antisymmetric components on these coordinates.
pub(super) fn switch_archive() -> CausalLmResult<Vec<u8>> {
    switch_frame(SwitchFrame::Axis)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum SwitchFrame {
    Axis,
    Rotated,
    FixedProjection,
}

fn read_components(frame: SwitchFrame, index: usize) -> [f32; 2] {
    let q = PRESSURE_Q[index];
    if frame != SwitchFrame::FixedProjection || index < 2 || q == 1. {
        return [0.5, 0.5];
    }
    // Hold |x| at its q=1 value while preserving the pair's total
    // squared length. The compensating component is orthogonal to x.
    let signal2 = (1.5 + q * q) / 10.;
    [signal2.sqrt(), (0.5 - signal2).sqrt()]
}

pub(super) fn switch_frame(frame: SwitchFrame) -> CausalLmResult<Vec<u8>> {
    let (mut qkv, head) = projections(SWITCH_VOCAB, true, &[9, 10]);
    for pair in 5..9 {
        let v = 2 * pair * 3 * WIDTH + 2 * WIDTH;
        put(&mut qkv[v..v + WIDTH], pair, 0.5);
        put(&mut qkv[v + 3 * WIDTH..v + 4 * WIDTH], pair, -0.5);
    }
    let mut w = embeddings();
    let reads = w.split_off(READ * WIDTH);
    for (j, axis) in [3, 4].into_iter().enumerate() {
        for (k, polarity) in [1., 1., -1., -1.].into_iter().enumerate() {
            qkv[(10 + 4 * j + k) * 3 * WIDTH + axis] = 0.5 * polarity;
        }
    }
    if frame != SwitchFrame::Axis {
        // Rotate Q only. A coordinate by itself now aliases two sign pairs.
        for row in qkv.chunks_exact_mut(3 * WIDTH) {
            let (a, b) = (row[3], row[4]);
            row[3] = (a - b) * std::f32::consts::FRAC_1_SQRT_2;
            row[4] = (a + b) * std::f32::consts::FRAC_1_SQRT_2;
        }
    }
    for current in [false, true] {
        for nuisance in [false, true] {
            for (i, base) in reads.chunks_exact(WIDTH).enumerate() {
                let mut row = base.to_vec();
                let components = read_components(frame, i % PRESSURE_Q.len());
                for (j, positive) in [current, nuisance].into_iter().enumerate() {
                    let x = components[j] * if positive { 0.25 } else { -0.25 };
                    row[10 + 4 * j..14 + 4 * j].copy_from_slice(&[x, x, -x, -x]);
                }
                let norm: f32 = row[..22].iter().map(|x| x * x).sum();
                put(&mut row, 11, (2. - norm / 2.).sqrt());
                w.extend(row);
            }
        }
    }
    fixture::pack_decoder(SWITCH_VOCAB, w, qkv, head)
}

#[test]
fn clamp_only_probe_projection_not_query_norm() {
    for (i, &q) in PRESSURE_Q.iter().enumerate() {
        let [s, n] = read_components(SwitchFrame::FixedProjection, i);
        assert!((s * s + n * n - 0.5).abs() < 1e-6);
        if i < 2 || q == 1. {
            assert_eq!([s, n], [0.5; 2]);
        }
        if i >= 2 {
            assert!((s * s / (1.5 + q * q) - 0.1).abs() < 1e-6);
        }
    }
}
