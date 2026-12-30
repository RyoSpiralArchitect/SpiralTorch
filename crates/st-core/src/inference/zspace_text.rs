// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compare text in one explicit coordinate frame. Do not truncate strings,
//! pad the input with characters, or silently change the width on a new batch.

use serde::{Deserialize, Serialize};
use st_tensor::{LanguageWaveEncoder, Tensor, TensorError};
use std::collections::BTreeMap;
use thiserror::Error;
use unicode_normalization::{UnicodeNormalization, UNICODE_VERSION};

pub const TEXT_MAX_BYTES: u64 = 256 * 1024;
/// A control character may take six JSON bytes per UTF-8 byte; also allow
/// room for the object fields, delimiters and at most 512 pairs of quotes.
pub const TEXT_MAX_WIRE_BYTES: u64 = 6 * TEXT_MAX_BYTES + 8192;
pub const TEXT_MAX_NODES: u64 = 530;
pub const TEXT_MAX_DEPTH: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum TextNormalization {
    #[default]
    None,
    Nfc,
    Nfkc,
}

impl TryFrom<String> for TextNormalization {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "none" => Ok(Self::None),
            "nfc" => Ok(Self::Nfc),
            "nfkc" => Ok(Self::Nfkc),
            _ => Err("expected normalization none, nfc or nfkc"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase", try_from = "String")]
pub enum TextEncoding {
    #[default]
    Bucket,
    Lifted,
}

impl TryFrom<String> for TextEncoding {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "bucket" => Ok(Self::Bucket),
            "lifted" => Ok(Self::Lifted),
            _ => Err("expected bucket or lifted encoding"),
        }
    }
}

super::choice_orbit::wire::named_request! {
#[derive(Debug)]
pub struct ZSpaceTextSpec {
    pub texts: Vec<String>,
    /// Coordinates, not bytes, graphemes or tokens. Each scalar needs two.
    pub width: usize,
    #[serde(default)]
    pub normalization: TextNormalization,
    #[serde(default)]
    pub encoding: TextEncoding,
    #[serde(default = "curvature")]
    pub curvature: f32,
    #[serde(default = "temperature")]
    pub temperature: f32,
}
}

fn curvature() -> f32 {
    -1.
}
fn temperature() -> f32 {
    0.5
}

#[derive(Debug, Error)]
pub enum ZSpaceTextError {
    #[error("use 1..=512 texts and an even width in 2..=2048 (at most 262144 output cells)")]
    Shape,
    #[error("text batch exceeds the byte or transform budget; split it into smaller batches")]
    Budget,
    #[error("text {0} must not be empty")]
    Empty(usize),
    #[error("text {index} needs {needed} coordinates after normalization, width is {width}; inspect before encoding")]
    Overflow {
        index: usize,
        needed: usize,
        width: usize,
    },
    #[error("expected finite negative curvature and finite positive temperature")]
    Parameters,
    #[error("non-finite encoded coordinates at text {0}")]
    NonFinite(usize),
    #[error("wave encoder returned an unexpected width at text {0}")]
    EncoderShape(usize),
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

#[derive(Debug, Serialize)]
pub struct TextOverflow {
    pub index: usize,
    /// The suffix a scalar-value window would have discarded. Not applied.
    pub suffix: String,
}

#[derive(Debug, Serialize)]
pub struct ZSpaceTextReport {
    pub contract_version: &'static str,
    pub semantic_owner: &'static str,
    pub unicode_version: (u8, u8, u8),
    pub width: usize,
    pub normalization: TextNormalization,
    pub encoding: TextEncoding,
    pub curvature: f32,
    pub temperature: f32,
    pub normalized: Vec<String>,
    pub original_widths: Vec<usize>,
    pub widths: Vec<usize>,
    pub overflow: Vec<TextOverflow>,
    /// Equal normalized character prefixes at the encoding's input limit,
    /// before bucketing. Distinct prefixes can still map to equal coordinates.
    pub prefix_collisions: Vec<Vec<usize>>,
    pub normalized_collisions: Vec<Vec<usize>>,
    /// Equal complete symbol sequences before scaling and projection.
    pub symbol_collisions: Vec<Vec<usize>>,
    /// None for inspection; Some(empty) means checked with no equal rows.
    pub coordinate_collisions: Option<Vec<Vec<usize>>>,
}

pub struct ZSpaceTextBatch {
    pub tensor: Tensor,
    pub report: ZSpaceTextReport,
}

fn repeated<T: Ord>(keys: impl Iterator<Item = T>) -> Vec<Vec<usize>> {
    let mut groups = BTreeMap::<T, Vec<usize>>::new();
    for (i, key) in keys.enumerate() {
        groups.entry(key).or_default().push(i);
    }
    let mut duplicates: Vec<_> = groups.into_values().filter(|v| v.len() > 1).collect();
    duplicates.sort_unstable_by_key(|v| v[0]);
    duplicates
}

impl ZSpaceTextSpec {
    /// Defaults match the batch wire format. Set options before inspecting.
    pub fn new(texts: Vec<String>, width: usize) -> Self {
        Self {
            texts,
            width,
            normalization: TextNormalization::default(),
            encoding: TextEncoding::default(),
            curvature: curvature(),
            temperature: temperature(),
        }
    }

    /// Inspect input windows without invoking the quadratic Fourier transform.
    pub fn inspect(&self) -> Result<ZSpaceTextReport, ZSpaceTextError> {
        if !(1..=512).contains(&self.texts.len())
            || !(2..=2048).contains(&self.width)
            || !self.width.is_multiple_of(2)
            || self.texts.len() * self.width > 262144
        {
            return Err(ZSpaceTextError::Shape);
        }
        if !self.curvature.is_finite()
            || self.curvature >= 0.
            || !self.temperature.is_finite()
            || self.temperature <= 0.
        {
            return Err(ZSpaceTextError::Parameters);
        }
        let mut bytes = 0u64;
        let mut normalized = Vec::new();
        let mut original_widths = Vec::new();
        let mut widths = Vec::new();
        let mut overflow = Vec::new();
        let limit = self.width / 2;
        for (index, text) in self.texts.iter().enumerate() {
            bytes = bytes.saturating_add(text.len() as u64);
            if bytes > TEXT_MAX_BYTES {
                return Err(ZSpaceTextError::Budget);
            }
            if text.is_empty() {
                return Err(ZSpaceTextError::Empty(index));
            }
            let value: String = match self.normalization {
                TextNormalization::None => text.clone(),
                TextNormalization::Nfc => text.nfc().collect(),
                TextNormalization::Nfkc => text.nfkc().collect(),
            };
            original_widths.push(2 * text.chars().count());
            let n = value.chars().count();
            widths.push(2 * n);
            if n > limit {
                overflow.push(TextOverflow {
                    index,
                    suffix: value.chars().skip(limit).collect(),
                });
            }
            normalized.push(value);
        }
        let prefix_collisions = repeated(
            normalized
                .iter()
                .map(|s| s.chars().take(limit).collect::<String>()),
        );
        let normalized_collisions = repeated(normalized.iter());
        let symbol_collisions = match self.encoding {
            TextEncoding::Bucket => repeated(normalized.iter().map(|s| {
                s.chars()
                    .map(|c| (u32::from(c) % 1024) as u16)
                    .collect::<Vec<_>>()
            })),
            TextEncoding::Lifted => normalized_collisions.clone(),
        };
        Ok(ZSpaceTextReport {
            contract_version: "spiraltorch.zspace_text_batch.v1",
            semantic_owner: "st-core::inference::zspace_text",
            unicode_version: UNICODE_VERSION,
            width: self.width,
            normalization: self.normalization,
            encoding: self.encoding,
            curvature: self.curvature,
            temperature: self.temperature,
            normalized,
            original_widths,
            widths,
            overflow,
            prefix_collisions,
            normalized_collisions,
            symbol_collisions,
            coordinate_collisions: None,
        })
    }

    /// Encode each complete normalized input, then append positive zeroes.
    pub fn encode(&self) -> Result<ZSpaceTextBatch, ZSpaceTextError> {
        let mut report = self.inspect()?;
        if let Some(first) = report.overflow.first() {
            return Err(ZSpaceTextError::Overflow {
                index: first.index,
                needed: report.widths[first.index],
                width: self.width,
            });
        }
        // Direct DFT cost, bounded independently of the size of the padded matrix.
        if report.widths.iter().map(|n| (n / 2).pow(2)).sum::<usize>() > 8_388_608 {
            return Err(ZSpaceTextError::Budget);
        }
        let encoder = LanguageWaveEncoder::new(self.curvature, self.temperature)?;
        let mut data = Vec::with_capacity(self.texts.len() * self.width);
        for (i, s) in report.normalized.iter().enumerate() {
            let row = match self.encoding {
                TextEncoding::Bucket => encoder.encode_z_space(s)?,
                TextEncoding::Lifted => encoder.encode_lifted_z_space(s)?,
            };
            if row.shape() != (1, report.widths[i]) {
                return Err(ZSpaceTextError::EncoderShape(i));
            }
            if !row.data().iter().all(|v| v.is_finite()) {
                return Err(ZSpaceTextError::NonFinite(i));
            }
            data.extend_from_slice(row.data());
            data.resize((i + 1) * self.width, 0.);
        }
        report.coordinate_collisions = Some(repeated(data.chunks_exact(self.width).map(|r| {
            r.iter()
                .map(|&v| if v == 0. { 0 } else { v.to_bits() })
                .collect::<Vec<_>>()
        })));
        let tensor = Tensor::from_vec(self.texts.len(), self.width, data)?;
        Ok(ZSpaceTextBatch { tensor, report })
    }
}

#[cfg(test)]
mod tests;
