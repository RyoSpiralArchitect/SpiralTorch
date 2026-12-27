// SPDX-License-Identifier: AGPL-3.0-or-later

use super::{
    validate_amega_checkpoint_shape, AmegaHypergradCheckpoint, AmegaRealgradCheckpoint,
    OpenCartesianToposCheckpoint, ToposOptimizerStateCheckpoint,
};
use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

/// Verified storage order of optimizer buffers. This is a wire convention,
/// not a guess about the live parameter or the layout of its most recent update.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Coordinates {
    RowMajor,
    ColumnMajor,
    Chimera { stripes: u32, tile: u32 },
}

// Borrow the potentially large buffers on save. Only the wire representation
// needs the legacy storage marker; Rust callers keep canonical coordinates.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire<Buffer, State> {
    learning_rate: f32,
    rows: usize,
    cols: usize,
    gradient: Buffer,
    optimizer_state: State,
    optimizer_momentum: Buffer,
    #[serde(skip_serializing_if = "Option::is_none")]
    coordinates: Option<Coordinates>,
}

impl Coordinates {
    // In bincode 1 usize occupies a u64. No nonempty f32 buffer can
    // address 2^63 rows. Keep the positional field count unchanged:
    // appending Option<Layout> would consume the next nested value.
    const ROW_MAJOR: u64 = 1 << 63;

    #[doc(hidden)]
    pub fn binary_rows(rows: usize, needs_order: bool) -> Result<u64, &'static str> {
        let rows = rows as u64;
        if rows >= Self::ROW_MAJOR {
            return Err("unrepresentable row count");
        }
        Ok(if needs_order {
            rows | Self::ROW_MAJOR
        } else {
            rows
        })
    }

    #[doc(hidden)]
    pub fn from_binary_rows(n: u64) -> Result<(usize, Option<Self>), &'static str> {
        let rows = usize::try_from(n & !Self::ROW_MAJOR).map_err(|_| "row count overflow")?;
        Ok((rows, (n & Self::ROW_MAJOR != 0).then_some(Self::RowMajor)))
    }

    /// Two nontrivial factors of the width can give a nonidentity
    /// interleaving even in a single row. Do not factor huge input sizes.
    pub fn may_interleave(cols: usize) -> bool {
        if cols > u32::MAX as usize {
            return true;
        }
        (2..)
            .take_while(|&n| n <= cols / n)
            .any(|n| cols.is_multiple_of(n))
    }

    /// Mixed legacy accumulations can look symmetric. Do not infer their
    /// original order from that symmetry or from the last update's layout.
    pub fn required(values: &[f32], rows: usize, cols: usize) -> bool {
        !values.is_empty() && cols > 1 && (rows > 1 || Self::may_interleave(cols))
    }

    /// Reorder one verified, complete buffer. Never use a single tag to
    /// "repair" mixed-origin updates; such accumulations must be recomputed.
    pub fn canonical(
        values: Vec<f32>,
        rows: usize,
        cols: usize,
        source: Option<Self>,
    ) -> Result<Vec<f32>, &'static str> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err("invalid optimizer buffer shape");
        }
        match source {
            Some(Self::RowMajor) => Ok(values),
            Some(Self::ColumnMajor) =>
                Ok((0..values.len()).map(|i| values[(i % cols)*rows+i/cols]).collect()),
            Some(Self::Chimera{stripes,tile})=>{
                let (s,t)=(stripes as usize,tile as usize);
                if s.checked_mul(t)!=Some(cols) {
                    return Err("invalid legacy Chimera dimensions");
                }
                let mut out=Vec::with_capacity(values.len());
                for row in values.chunks_exact(cols) {
                    out.extend((0..cols).map(|i| row[(i%t)*s+i/t]));
                }
                Ok(out)
            }
            None if !Self::required(&values,rows,cols) => Ok(values),
            None => Err("ambiguous legacy optimizer matrix: verify original coordinates (row_major, column_major or chimera); recompute mixed updates"),
        }
    }
}

fn orient<E: Error>(
    values: Vec<f32>,
    rows: usize,
    cols: usize,
    source: Option<Coordinates>,
) -> Result<Vec<f32>, E> {
    if values.is_empty() {
        return Ok(values);
    }
    Coordinates::canonical(values, rows, cols, source).map_err(E::custom)
}

impl Serialize for AmegaRealgradCheckpoint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // A runtime bundle validates the re-serialized optimizer bytes. Keep
        // legacy JSON byte-identical wherever no orientation decision is needed.
        let mark = Coordinates::required(&self.gradient, self.rows, self.cols)
            || Coordinates::required(&self.optimizer_momentum, self.rows, self.cols);
        if !serializer.is_human_readable() {
            let rows =
                Coordinates::binary_rows(self.rows, mark).map_err(serde::ser::Error::custom)?;
            return (
                self.learning_rate,
                rows,
                self.cols,
                &self.gradient,
                &self.optimizer_state,
                &self.optimizer_momentum,
            )
                .serialize(serializer);
        }
        Wire {
            learning_rate: self.learning_rate,
            rows: self.rows,
            cols: self.cols,
            gradient: &self.gradient,
            optimizer_state: &self.optimizer_state,
            optimizer_momentum: &self.optimizer_momentum,
            coordinates: mark.then_some(Coordinates::RowMajor),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for AmegaRealgradCheckpoint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let w: Wire<Vec<f32>, ToposOptimizerStateCheckpoint> = if deserializer.is_human_readable() {
            Wire::deserialize(deserializer)?
        } else {
            let (learning_rate, count, cols, gradient, optimizer_state, optimizer_momentum) =
                Deserialize::deserialize(deserializer)?;
            let (rows, coordinates) =
                Coordinates::from_binary_rows(count).map_err(D::Error::custom)?;
            Wire {
                learning_rate,
                rows,
                cols,
                gradient,
                optimizer_state,
                optimizer_momentum,
                coordinates,
            }
        };
        let (rows, cols) = (w.rows, w.cols);
        validate_amega_checkpoint_shape(
            "realgrad_checkpoint",
            rows,
            cols,
            &w.gradient,
            &w.optimizer_momentum,
        )
        .map_err(D::Error::custom)?;
        Ok(Self {
            learning_rate: w.learning_rate,
            rows,
            cols,
            gradient: orient(w.gradient, rows, cols, w.coordinates)?,
            optimizer_state: w.optimizer_state,
            optimizer_momentum: orient(w.optimizer_momentum, rows, cols, w.coordinates)?,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HyperWire<Buffer, State, Topos> {
    curvature: f32,
    learning_rate: f32,
    rows: usize,
    cols: usize,
    gradient: Buffer,
    topos: Topos,
    optimizer_state: State,
    optimizer_momentum: Buffer,
    #[serde(skip_serializing_if = "Option::is_none")]
    coordinates: Option<Coordinates>,
}

impl Serialize for AmegaHypergradCheckpoint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mark = Coordinates::required(&self.gradient, self.rows, self.cols)
            || Coordinates::required(&self.optimizer_momentum, self.rows, self.cols);
        if !serializer.is_human_readable() {
            let rows =
                Coordinates::binary_rows(self.rows, mark).map_err(serde::ser::Error::custom)?;
            return (
                self.curvature,
                self.learning_rate,
                rows,
                self.cols,
                &self.gradient,
                &self.topos,
                &self.optimizer_state,
                &self.optimizer_momentum,
            )
                .serialize(serializer);
        }
        HyperWire {
            curvature: self.curvature,
            learning_rate: self.learning_rate,
            rows: self.rows,
            cols: self.cols,
            gradient: &self.gradient,
            topos: &self.topos,
            optimizer_state: &self.optimizer_state,
            optimizer_momentum: &self.optimizer_momentum,
            coordinates: mark.then_some(Coordinates::RowMajor),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for AmegaHypergradCheckpoint {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w: HyperWire<Vec<f32>, ToposOptimizerStateCheckpoint, OpenCartesianToposCheckpoint> =
            if d.is_human_readable() {
                HyperWire::deserialize(d)?
            } else {
                let (
                    curvature,
                    learning_rate,
                    count,
                    cols,
                    gradient,
                    topos,
                    optimizer_state,
                    optimizer_momentum,
                ) = Deserialize::deserialize(d)?;
                let (rows, coordinates) =
                    Coordinates::from_binary_rows(count).map_err(D::Error::custom)?;
                HyperWire {
                    curvature,
                    learning_rate,
                    rows,
                    cols,
                    gradient,
                    topos,
                    optimizer_state,
                    optimizer_momentum,
                    coordinates,
                }
            };
        let (rows, cols) = (w.rows, w.cols);
        validate_amega_checkpoint_shape(
            "hypergrad_checkpoint",
            rows,
            cols,
            &w.gradient,
            &w.optimizer_momentum,
        )
        .map_err(D::Error::custom)?;
        Ok(Self {
            curvature: w.curvature,
            learning_rate: w.learning_rate,
            rows,
            cols,
            topos: w.topos,
            gradient: orient(w.gradient, rows, cols, w.coordinates)?,
            optimizer_state: w.optimizer_state,
            optimizer_momentum: orient(w.optimizer_momentum, rows, cols, w.coordinates)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AmegaRealgrad;

    #[test]
    fn layout_gate_zero_cannot_prove_legacy_gradient_layout() {
        let state = AmegaRealgrad::new(1., 2, 2).unwrap().checkpoint();
        let mut raw = serde_json::to_value(state).unwrap();
        raw.as_object_mut().unwrap().remove("coordinates");
        // Legacy E01 (row) + -E10 (column) cancels physically, not logically.
        assert!(serde_json::from_value::<AmegaRealgradCheckpoint>(raw).is_err());
    }

    #[test]
    fn regression_unambiguous_legacy_payload_keeps_bundle_bytes() {
        let mut tape = AmegaRealgrad::new(0.5, 1, 2).unwrap();
        tape.gradient_mut()[1] = 2.;
        let encoded = serde_json::to_string(&tape.checkpoint()).unwrap();
        let legacy = encoded.replace(r#","coordinates":"row_major""#, "");
        let state: AmegaRealgradCheckpoint = serde_json::from_str(&legacy).unwrap();
        assert_eq!(serde_json::to_string(&state).unwrap(), legacy);
    }

    #[test]
    fn regression_explicit_legacy_layout_migrates_both_rectangular_buffers() {
        let state = AmegaRealgrad::new(1., 2, 3).unwrap().checkpoint();
        let mut wire = serde_json::to_value(&state).unwrap();
        assert_eq!(wire["coordinates"], "row_major");
        let read =
            |w: &serde_json::Value| serde_json::from_value::<AmegaRealgradCheckpoint>(w.clone());
        assert_eq!(read(&wire).unwrap(), state);
        wire.as_object_mut().unwrap().remove("coordinates");
        assert!(read(&wire).is_err());
        wire["optimizer_momentum"] = serde_json::json!([1., 2., 3., 4., 5., 6.]);
        assert!(read(&wire).is_err());
        wire["gradient"] = serde_json::json!([0., 0., 1., 0., 0., 0.]);
        wire["coordinates"] = "column_major".into();
        let restored = read(&wire).unwrap();
        assert_eq!(restored.gradient, [0., 1., 0., 0., 0., 0.]);
        assert_eq!(restored.optimizer_momentum, [1., 3., 5., 2., 4., 6.]);
        assert_eq!(
            serde_json::to_value(&restored).unwrap()["coordinates"],
            "row_major"
        );
        assert_eq!(
            read(&serde_json::to_value(&restored).unwrap()).unwrap(),
            restored
        );
        wire["coordinates"] = "unverified".into();
        assert!(read(&wire).is_err());
    }
}
