// SPDX-License-Identifier: AGPL-3.0-or-later
//! A deliberately constructed switching task, not a pretrained checkpoint.
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{serialize, Dtype, TensorView};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use st_nn::{
    causal_lm::{CausalLmResult, NativeCausalLm},
    weights::SafeTensorArchive,
};
use std::collections::BTreeMap;

pub const WIDTH: usize = 24;
pub const VOCAB: usize = 21;
pub const ANGLE_VOCAB: usize = VOCAB + 2;
pub const BALANCE_VOCAB: usize = ANGLE_VOCAB + 4;
pub const STRATA_VOCAB: usize = BALANCE_VOCAB + 6;
pub const TILT_VOCAB: usize = STRATA_VOCAB + 4;
pub const METRIC_VOCAB: usize = TILT_VOCAB + 4;
pub const PIVOT_VOCAB: usize = METRIC_VOCAB + 4;
pub const DIRECTION_VOCAB: usize = PIVOT_VOCAB + 6;
pub const DIRECTION_CUES: [usize; 4] = [18, 19, 49, 50];
pub const OBLIQUE_VOCAB: usize = DIRECTION_VOCAB + 6;
pub const OBLIQUE_AXES: [[f32; 2]; 3] = [[1., 0.], [0.8, 0.6], [0.8, -0.6]];
pub const INNER: usize = 18;
const OUTER: usize = 19;
pub const READ: usize = 20;
pub type Row = [usize; 5];

#[derive(Serialize)]
pub struct Order {
    pub seed: u64,
    pub indices: Vec<usize>,
}

#[derive(Serialize)]
pub struct Fixture {
    pub config: serde_json::Value,
    pub archive_sha256: String,
    pub train: Vec<Row>,
    pub test: Vec<Row>,
    pub orders: Vec<Order>,
}

pub fn build() -> CausalLmResult<(NativeCausalLm, Fixture)> {
    build_with_seeds([17, 41, 97])
}

pub fn build_with_seeds(seeds: [u64; 3]) -> CausalLmResult<(NativeCausalLm, Fixture)> {
    let (model, config, archive_sha256) = decoder(false)?;
    let (train, test) = rows();
    let orders = seeds
        .into_iter()
        .map(|seed| {
            let mut indices: Vec<_> = (0..train.len()).collect();
            indices.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
            Order { seed, indices }
        })
        .collect();
    Ok((
        model,
        Fixture {
            config,
            archive_sha256,
            train,
            test,
            orders,
        },
    ))
}

pub fn decoder(rotated: bool) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Distance { rotated })
}

pub fn angle_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Angle { transfer })
}

pub fn balance_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Balance { transfer })
}

pub fn strata_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Strata { transfer })
}

pub fn tilt_decoder(transfer: bool) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Tilt { transfer })
}

pub fn metric_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Metric { transfer })
}

pub fn pivot_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Pivot { transfer })
}

pub fn direction_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Directions { transfer })
}

pub fn oblique_decoder(
    transfer: bool,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    configured_decoder(Projection::Oblique { transfer })
}

#[derive(Clone, Copy)]
enum Projection {
    Distance { rotated: bool },
    Angle { transfer: bool },
    Balance { transfer: bool },
    Strata { transfer: bool },
    Tilt { transfer: bool },
    Metric { transfer: bool },
    Pivot { transfer: bool },
    Directions { transfer: bool },
    Oblique { transfer: bool },
}

impl Projection {
    fn tilted(self) -> bool {
        matches!(
            self,
            Self::Tilt { .. } | Self::Metric { .. } | Self::Pivot { .. }
        )
    }

    fn vocab(self) -> usize {
        match self {
            Self::Distance { .. } => VOCAB,
            Self::Angle { .. } => ANGLE_VOCAB,
            Self::Balance { .. } => BALANCE_VOCAB,
            Self::Strata { .. } => STRATA_VOCAB,
            Self::Tilt { .. } => TILT_VOCAB,
            Self::Metric { .. } => METRIC_VOCAB,
            Self::Pivot { .. } => PIVOT_VOCAB,
            Self::Directions { .. } => DIRECTION_VOCAB,
            Self::Oblique { .. } => OBLIQUE_VOCAB,
        }
    }
}

fn configured_decoder(
    projection: Projection,
) -> CausalLmResult<(NativeCausalLm, serde_json::Value, String)> {
    let config = json!({
        "model_type":"gpt2", "vocab_size":projection.vocab(), "n_positions":8,
        "n_embd":WIDTH, "n_head":1, "n_layer":1, "n_inner":WIDTH,
        "tie_word_embeddings":false, "layer_norm_epsilon":1.0/12.0
    });
    let bytes = archive(projection)?;
    let archive_sha256 = format!("{:x}", Sha256::digest(&bytes));
    let weights = SafeTensorArchive::from_owned_bytes(bytes, Default::default())?;
    let model = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config)?,
        &weights,
        Default::default(),
    )?;

    Ok((model, config, archive_sha256))
}

pub fn rows() -> (Vec<Row>, Vec<Row>) {
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for i in 0usize..6 {
        for j in 0usize..6 {
            if i == j {
                continue;
            }
            let split = if i.abs_diff(j) == 3 {
                &mut test
            } else {
                &mut train
            };
            let (a, b) = (6 + i, 12 + j);
            for (first, second) in [(a, b), (b, a)] {
                split.push([INNER, first, second, READ, i]);
                split.push([OUTER, first, second, READ, j]);
            }
        }
    }
    (train, test)
}

fn archive(projection: Projection) -> CausalLmResult<Vec<u8>> {
    let vocab = projection.vocab();
    let mut tensors = BTreeMap::new();
    let mut add = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
        let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        tensors.insert(name.to_owned(), (shape, bytes));
    };
    // Two active +/- pairs per input: role and symbol (or neutral pair 11).
    // Variance 4/24 plus epsilon 1/12 gives LN scale 2.
    let mut embeddings = vec![0.; vocab * WIDTH];
    let mut head = vec![0.; vocab * WIDTH];
    for token in 6..VOCAB {
        let (role, symbol) = match token {
            6..=11 => (0, token - 6 + 5),
            12..=17 => (1, token - 12 + 5),
            _ => (token - INNER + 2, 11),
        };
        for pair in [role, symbol] {
            let k = token * WIDTH + 2 * pair;
            embeddings[k..k + 2].copy_from_slice(&[1., -1.]);
        }
    }

    // Conv1D layout [input, Q | K | V]. Cues carry no value. Only
    // the tilted read has a component along the cue axis.
    let mut qkv = vec![0.; WIDTH * 3 * WIDTH];
    let row = |pair: usize| 2 * pair * 3 * WIDTH;
    if let Projection::Angle { transfer }
    | Projection::Balance { transfer }
    | Projection::Strata { transfer }
    | Projection::Tilt { transfer }
    | Projection::Metric { transfer }
    | Projection::Pivot { transfer }
    | Projection::Directions { transfer }
    | Projection::Oblique { transfer } = projection
    {
        if !matches!(projection, Projection::Angle { .. }) {
            // Keep the read embedding norm fixed while varying the angle.
            let (start, cosines): (usize, &[f32]) = match projection {
                Projection::Tilt { .. } => (STRATA_VOCAB, &[0.30, 0.38]),
                Projection::Metric { .. } => (TILT_VOCAB, &[0.28, 0.40]),
                Projection::Pivot { .. } => (METRIC_VOCAB, &[0.27, 0.39]),
                Projection::Directions { .. } | Projection::Oblique { .. } => {
                    (PIVOT_VOCAB, &[0.32, 0.48])
                }
                Projection::Strata { .. } => (BALANCE_VOCAB, &[0.35, 0.55, 0.75]),
                _ => (ANGLE_VOCAB, &[0.5, 0.7]),
            };
            for (i, &c) in cosines.iter().enumerate() {
                for (j, sign) in [1., -1.].into_iter().enumerate() {
                    let k = (start + 2 * i + j) * WIDTH;
                    let a = sign * c * std::f32::consts::SQRT_2;
                    let b = (2. * (1. - c * c)).sqrt();
                    embeddings[k + 8..k + 10].copy_from_slice(&[a, -a]);
                    embeddings[k + 22..k + 24].copy_from_slice(&[b, -b]);
                }
            }
            qkv[row(4)] = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
            qkv[row(11) + 3] = qkv[row(4)];
            if projection.tilted() {
                qkv[row(4) + 1] = 0.2 * qkv[row(4)];
                qkv[row(4)] *= 0.96f32.sqrt();
            }
        } else {
            // Reference tokens: +/-0.8 e0 + 0.6 e3.
            for (token, sign) in [(VOCAB, 1.), (VOCAB + 1, -1.)] {
                let k = token * WIDTH;
                embeddings[k + 8..k + 10].copy_from_slice(&[sign, -sign]);
                embeddings[k + 22..k + 24].copy_from_slice(&[1., -1.]);
            }
            qkv[row(4)] = 0.4;
            qkv[row(11) + 3] = 0.3;
        }
        if matches!(
            projection,
            Projection::Directions { .. } | Projection::Oblique { .. }
        ) {
            // Encode a signed axis in Q only. One pair with norm two
            // replaces both original embedding pairs without changing LN.
            for (i, token) in DIRECTION_CUES.into_iter().enumerate() {
                let pair = 2 + i / 2;
                let sign = if i % 2 == 0 { 1. } else { -1. };
                let e = &mut embeddings[token * WIDTH..(token + 1) * WIDTH];
                e.fill(0.);
                e[2 * pair] = sign * std::f32::consts::SQRT_2;
                e[2 * pair + 1] = -e[2 * pair];
                qkv[row(pair) + [1, 4][i / 2]] = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
            }
            if matches!(projection, Projection::Oblique { .. }) {
                for (i, token) in (DIRECTION_VOCAB..OBLIQUE_VOCAB).enumerate() {
                    let sign = if i % 2 == 0 { 1. } else { -1. };
                    for (j, value) in OBLIQUE_AXES[i / 2].iter().enumerate() {
                        let k = token * WIDTH + 2 * (2 + j);
                        embeddings[k] = sign * value * std::f32::consts::SQRT_2;
                        embeddings[k + 1] = -embeddings[k];
                    }
                }
            }
        } else {
            // Pair 11 also occurs in cues, so cancel its common coordinate there.
            for (pair, sign) in [(2, 1.), (3, -1.)] {
                qkv[row(pair) + 1] = sign * 0.5;
                qkv[row(pair) + 3] = -qkv[row(11) + 3];
            }
        }
        for (pair, sign) in [(0, 1.), (1, -1.)] {
            qkv[row(pair)] = sign * if transfer { 0.3 } else { 0.5 };
            qkv[row(pair) + 2] = if transfer { 0.4 } else { 0. };
            qkv[row(pair) + WIDTH + 3] = 24.;
        }
    } else {
        for (pair, q) in [(0, 0.25), (1, 2.5), (4, 0.9)] {
            qkv[row(pair)] = q / 2.;
        }
        qkv[row(2) + 1] = 2.;
        qkv[row(3) + 1] = -2.;
        for pair in [0, 1] {
            qkv[row(pair) + WIDTH] = 16.;
        }
        if matches!(projection, Projection::Distance { rotated: true }) {
            // Givens rotations in planes (0,2) and (1,3). Change Q and K
            // in the frozen projection, never V or the learned parameters.
            for row in qkv.chunks_exact_mut(3 * WIDTH) {
                for base in [0, WIDTH] {
                    for i in base..base + 2 {
                        let (x, y) = (row[i], row[i + 2]);
                        row[i] = -0.6 * x - 0.8 * y;
                        row[i + 2] = 0.8 * x - 0.6 * y;
                    }
                }
            }
        }
    }
    for symbol in 0..6 {
        let k = 2 * (5 + symbol);
        let v = row(5 + symbol) + 2 * WIDTH + k;
        qkv[v..v + 2].copy_from_slice(&[0.5, -0.5]);
        let h = symbol * WIDTH + k;
        head[h..h + 2].copy_from_slice(&[2., -2.]);
    }
    add("wte.weight", vec![vocab, WIDTH], embeddings);
    add("wpe.weight", vec![8, WIDTH], vec![0.; 8 * WIDTH]);
    add("lm_head.weight", vec![vocab, WIDTH], head);
    for name in ["h.0.ln_1", "h.0.ln_2", "ln_f"] {
        add(&format!("{name}.weight"), vec![WIDTH], vec![1.; WIDTH]);
        add(&format!("{name}.bias"), vec![WIDTH], vec![0.; WIDTH]);
    }
    let mut identity = vec![0.; WIDTH * WIDTH];
    for i in 0..WIDTH {
        identity[i * WIDTH + i] = 1.;
    }
    for (name, weight) in [
        ("attn.c_attn", qkv),
        ("attn.c_proj", identity),
        ("mlp.c_fc", vec![0.; WIDTH * WIDTH]),
        ("mlp.c_proj", vec![0.; WIDTH * WIDTH]),
    ] {
        let out = weight.len() / WIDTH;
        add(&format!("h.0.{name}.weight"), vec![WIDTH, out], weight);
        add(&format!("h.0.{name}.bias"), vec![out], vec![0.; out]);
    }
    let views = tensors
        .iter()
        .map(|(name, (shape, bytes))| {
            TensorView::new(Dtype::F32, shape.clone(), bytes).map(|view| (name.as_str(), view))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(serialize(views, None)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn angle_archive_has_unit_queries_and_tied_candidate_keys() -> CausalLmResult<()> {
        for transfer in [false, true] {
            check_projection(
                Projection::Angle { transfer },
                transfer,
                &[(21, 0.8), (22, -0.8)],
            )?;
            check_projection(
                Projection::Balance { transfer },
                transfer,
                &[(23, 0.5), (24, -0.5), (25, 0.7), (26, -0.7)],
            )?;
            check_projection(
                Projection::Strata { transfer },
                transfer,
                &[
                    (27, 0.35),
                    (28, -0.35),
                    (29, 0.55),
                    (30, -0.55),
                    (31, 0.75),
                    (32, -0.75),
                ],
            )?;
            check_projection(
                Projection::Metric { transfer },
                transfer,
                &[(37, 0.28), (38, -0.28), (39, 0.40), (40, -0.40)],
            )?;
            check_projection(
                Projection::Pivot { transfer },
                transfer,
                &[(41, 0.27), (42, -0.27), (43, 0.39), (44, -0.39)],
            )?;
            check_projection(
                Projection::Directions { transfer },
                transfer,
                &[(45, 0.32), (46, -0.32), (47, 0.48), (48, -0.48)],
            )?;
            check_projection(
                Projection::Oblique { transfer },
                transfer,
                &[(45, 0.32), (46, -0.32), (47, 0.48), (48, -0.48)],
            )?;
            check_projection(
                Projection::Tilt { transfer },
                transfer,
                &[(33, 0.30), (34, -0.30), (35, 0.38), (36, -0.38)],
            )?;
        }
        Ok(())
    }

    fn check_projection(
        projection: Projection,
        transfer: bool,
        reads: &[(usize, f32)],
    ) -> CausalLmResult<()> {
        let bytes = archive(projection)?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let values = |name: &str| -> CausalLmResult<Vec<f32>> {
            Ok(tensors
                .tensor(name)?
                .data()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect())
        };
        let wte = values("wte.weight")?;
        let weights = values("h.0.attn.c_attn.weight")?;
        let bias = values("h.0.attn.c_attn.bias")?;
        assert!(values("wpe.weight")?.iter().all(|&x| x == 0.));
        assert!(values("h.0.ln_1.weight")?.iter().all(|&x| x == 1.));
        assert!(values("h.0.ln_1.bias")?.iter().all(|&x| x == 0.));
        // Inspect the serialized projection, without reading any answer.
        let project = |token: usize| {
            let x = &wte[token * WIDTH..(token + 1) * WIDTH];
            assert_eq!(x.iter().sum::<f32>(), 0.);
            let norm2 = x.iter().map(|v| v * v).sum::<f32>();
            assert!((norm2 - 4.).abs() < 1e-6);
            let scale = 1. / (norm2 / WIDTH as f32 + 1. / 12.).sqrt();
            let mut out = bias.clone();
            for (value, row) in x.iter().zip(weights.chunks_exact(3 * WIDTH)) {
                for (y, w) in out.iter_mut().zip(row) {
                    *y += scale * value * w;
                }
            }
            out
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        if matches!(projection, Projection::Directions { .. }) {
            for (i, token) in DIRECTION_CUES.into_iter().enumerate() {
                let z = project(token);
                let axis = [1, 4][i / 2];
                let sign = if i % 2 == 0 { 1. } else { -1. };
                assert!((z[axis] - sign).abs() < 1e-6);
                assert!(z.iter().enumerate().all(|(j, &v)| j == axis || v == 0.));
                assert!(reads
                    .iter()
                    .all(|&(r, _)| dot(&z[..WIDTH], &project(r)[..WIDTH]) == 0.));
            }
        }
        if matches!(projection, Projection::Oblique { .. }) {
            for (i, token) in (51..57).enumerate() {
                let qkv = project(token);
                let sign = if i % 2 == 0 { 1. } else { -1. };
                let [x, y] = [[1., 0.], [0.8, 0.6], [0.8, -0.6]][i / 2];
                assert!((qkv[1] - sign * x).abs() < 1e-6 && (qkv[4] - sign * y).abs() < 1e-6);
                assert!(qkv
                    .iter()
                    .enumerate()
                    .all(|(j, &v)| j == 1 || j == 4 || v == 0.));
            }
        }
        for token in (6..20).chain(reads.iter().map(|r| r.0)) {
            let z = project(token);
            let (q, kv) = z.split_at(WIDTH);
            assert!((dot(q, q) - 1.).abs() < 1e-6);
            for &(read, c) in reads {
                let r = project(read);
                let k = &kv[..WIDTH];
                let expected = if token < 18 {
                    48. * (1. - c * c).sqrt()
                } else {
                    0.
                };
                assert!((dot(&r[..WIDTH], k) - expected).abs() < 1e-5);
                if token < 18 {
                    let signed = if token < 12 { c } else { -c };
                    let scale = if projection.tilted() {
                        assert!((r[1] - 0.2 * c).abs() < 1e-6);
                        0.96f32.sqrt()
                    } else {
                        1.
                    };
                    let cos = scale * signed * if transfer { 0.6 } else { 1. };
                    assert!((dot(&r[..WIDTH], q) - cos).abs() < 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn both_cues_and_all_orientations_stay_in_one_split() -> CausalLmResult<()> {
        let (_, f) = build()?;
        assert_eq!((f.train.len(), f.test.len()), (96, 24));
        let mut seen = BTreeSet::new();
        for (rows, held) in [(&f.train, false), (&f.test, true)] {
            for pair in rows.chunks_exact(2) {
                let [cue, a, b, r, i] = pair[0];
                let j = pair[1][4];
                assert_eq!((cue, r), (INNER, READ));
                assert_eq!(pair[1], [OUTER, a, b, READ, j]);
                assert!(i < 6 && j < 6 && i != j);
                assert!((a, b) == (6 + i, 12 + j) || (b, a) == (6 + i, 12 + j));
                assert_eq!(i.abs_diff(j) == 3, held);
                assert!(seen.insert((a, b)));
            }
        }
        for order in &f.orders {
            let mut indices = order.indices.clone();
            indices.sort_unstable();
            assert_eq!(indices, (0..96).collect::<Vec<_>>());
        }
        Ok(())
    }
}
