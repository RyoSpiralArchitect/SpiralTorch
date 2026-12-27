// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

use crate::module::Module;
use crate::{PureResult, Tensor, TensorError};
use serde::{Deserialize, Serialize};
use st_tensor::{CheckpointCoordinates, Layout};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
struct StoredTensor {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
    coordinates: Option<CheckpointCoordinates>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedTensor<B> {
    rows: usize,
    cols: usize,
    data: B,
    coordinates: Option<CheckpointCoordinates>,
}

impl Serialize for StoredTensor {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // Only canonical values produced by snapshot_from_state are emitted.
        if !matches!(self.coordinates, Some(CheckpointCoordinates::RowMajor)) {
            return Err(serde::ser::Error::custom("uncanonicalized weight matrix"));
        }
        if s.is_human_readable() {
            NamedTensor {
                rows: self.rows,
                cols: self.cols,
                data: &self.data,
                coordinates: self.coordinates,
            }
            .serialize(s)
        } else {
            // With zero columns all row bits were legal in legacy bincode.
            let rows = if self.cols == 0 {
                self.rows as u64
            } else {
                CheckpointCoordinates::binary_rows(self.rows, true)
                    .map_err(serde::ser::Error::custom)?
            };
            (rows, self.cols, &self.data).serialize(s)
        }
    }
}

impl<'de> Deserialize<'de> for StoredTensor {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if d.is_human_readable() {
            let NamedTensor {
                rows,
                cols,
                data,
                coordinates,
            } = NamedTensor::deserialize(d)?;
            Ok(Self {
                rows,
                cols,
                data,
                coordinates,
            })
        } else {
            let (count, cols, data) = Deserialize::deserialize(d)?;
            let (rows, coordinates) = if cols == 0 {
                (
                    usize::try_from(count).map_err(serde::de::Error::custom)?,
                    None,
                )
            } else {
                CheckpointCoordinates::from_binary_rows(count).map_err(serde::de::Error::custom)?
            };
            Ok(Self {
                rows,
                cols,
                data,
                coordinates,
            })
        }
    }
}

// A legacy weight was one complete buffer. It is safe without metadata
// only if every possible physical permutation leaves its bits unchanged.
pub(crate) fn layout_invariant(data: &[f32], rows: usize, cols: usize) -> bool {
    if data.is_empty() || cols <= 1 {
        return true;
    }
    if rows > 1
        && data
            .iter()
            .enumerate()
            .any(|(i, x)| x.to_bits() != data[(i % cols) * rows + i / cols].to_bits())
    {
        return false;
    }
    // Swapping the two factors gives the inverse permutation, so each
    // pair need only be checked once.
    for stripes in (2..).take_while(|&n| n <= cols / n) {
        let tile = cols / stripes;
        if !cols.is_multiple_of(stripes) || tile > u32::MAX as usize {
            continue;
        }
        if data.chunks_exact(cols).any(|row| {
            row.iter()
                .enumerate()
                .any(|(j, x)| x.to_bits() != row[(j % tile) * stripes + j / tile].to_bits())
        }) {
            return false;
        }
    }
    true
}

impl StoredTensor {
    fn from_tensor(tensor: &Tensor) -> PureResult<StoredTensor> {
        let value = tensor.to_layout(Layout::RowMajor)?;
        Ok(StoredTensor {
            rows: tensor.shape().0,
            cols: tensor.shape().1,
            data: value.data().to_vec(),
            coordinates: Some(CheckpointCoordinates::RowMajor),
        })
    }

    fn into_tensor(self, name: &str, legacy: Option<CheckpointCoordinates>) -> PureResult<Tensor> {
        let Self {
            rows,
            cols,
            data,
            coordinates,
        } = self;
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(serde_error("invalid weight matrix dimensions"));
        }
        let source = match (coordinates, legacy) {
            (Some(_), Some(_)) => {
                return Err(serde_error(format!(
                    "cannot override saved coordinates: {name}"
                )))
            }
            (Some(source), None) | (None, Some(source)) => source,
            (None, None) => {
                if !layout_invariant(&data, rows, cols) {
                    return Err(serde_error(format!("legacy matrix {name} requires a verified layout; use load_state_dict_*_with_layouts")));
                }
                CheckpointCoordinates::RowMajor
            }
        };
        if data.is_empty() {
            if let CheckpointCoordinates::Chimera { stripes, tile } = source {
                if stripes == 0
                    || tile == 0
                    || (stripes as usize).checked_mul(tile as usize) != Some(cols)
                {
                    return Err(serde_error("invalid legacy Chimera dimensions"));
                }
            }
            return Tensor::from_vec(rows, cols, data);
        }
        let data = if !matches!(source, CheckpointCoordinates::RowMajor) {
            CheckpointCoordinates::canonical(data, rows, cols, Some(source)).map_err(serde_error)?
        } else {
            data
        };
        Tensor::from_vec(rows, cols, data)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModuleSnapshot {
    parameters: HashMap<String, StoredTensor>,
}

fn to_snapshot<M: Module + ?Sized>(module: &M) -> PureResult<ModuleSnapshot> {
    let state = module.state_dict()?;
    let mut parameters = HashMap::new();
    for (name, tensor) in state {
        parameters.insert(name, StoredTensor::from_tensor(&tensor)?);
    }
    Ok(ModuleSnapshot { parameters })
}

fn snapshot_from_state(state: &HashMap<String, Tensor>) -> PureResult<ModuleSnapshot> {
    let mut parameters = HashMap::new();
    for (name, tensor) in state {
        parameters.insert(name.clone(), StoredTensor::from_tensor(tensor)?);
    }
    Ok(ModuleSnapshot { parameters })
}

fn from_snapshot(
    snapshot: ModuleSnapshot,
    legacy: &HashMap<String, CheckpointCoordinates>,
) -> PureResult<HashMap<String, Tensor>> {
    if legacy
        .keys()
        .any(|name| !snapshot.parameters.contains_key(name))
    {
        return Err(serde_error("legacy layout supplied for missing parameter"));
    }
    let mut state = HashMap::new();
    for (name, tensor) in snapshot.parameters.into_iter() {
        let value = tensor.into_tensor(&name, legacy.get(&name).copied())?;
        state.insert(name, value);
    }
    Ok(state)
}

fn io_error(err: std::io::Error) -> TensorError {
    TensorError::IoError {
        message: err.to_string(),
    }
}

fn serde_error(err: impl ToString) -> TensorError {
    TensorError::SerializationError {
        message: err.to_string(),
    }
}

pub fn save_json<M: Module + ?Sized, P: AsRef<Path>>(module: &M, path: P) -> PureResult<()> {
    let snapshot = to_snapshot(module)?;
    let file = File::create(path.as_ref()).map_err(io_error)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &snapshot).map_err(serde_error)?;
    writer.flush().map_err(io_error)
}

pub fn load_json<M: Module + ?Sized, P: AsRef<Path>>(module: &mut M, path: P) -> PureResult<()> {
    let state = load_state_dict_json(path)?;
    module.load_state_dict(&state)
}

pub fn save_state_dict_json<P: AsRef<Path>>(
    state: &HashMap<String, Tensor>,
    path: P,
) -> PureResult<()> {
    let snapshot = snapshot_from_state(state)?;
    let file = File::create(path.as_ref()).map_err(io_error)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &snapshot).map_err(serde_error)?;
    writer.flush().map_err(io_error)
}

pub fn load_state_dict_json<P: AsRef<Path>>(path: P) -> PureResult<HashMap<String, Tensor>> {
    load_state_dict_json_with_layouts(path, &HashMap::new())
}

/// Import untagged weights with independently verified, per-parameter storage orders.
pub fn load_state_dict_json_with_layouts<P: AsRef<Path>>(
    path: P,
    legacy: &HashMap<String, CheckpointCoordinates>,
) -> PureResult<HashMap<String, Tensor>> {
    let file = File::open(path.as_ref()).map_err(io_error)?;
    let reader = BufReader::new(file);
    let snapshot: ModuleSnapshot = serde_json::from_reader(reader).map_err(serde_error)?;
    from_snapshot(snapshot, legacy)
}

pub fn save_bincode<M: Module + ?Sized, P: AsRef<Path>>(module: &M, path: P) -> PureResult<()> {
    let snapshot = to_snapshot(module)?;
    let file = File::create(path.as_ref()).map_err(io_error)?;
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, &snapshot).map_err(serde_error)?;
    writer.flush().map_err(io_error)
}

pub fn load_bincode<M: Module + ?Sized, P: AsRef<Path>>(module: &mut M, path: P) -> PureResult<()> {
    let state = load_state_dict_bincode(path)?;
    module.load_state_dict(&state)
}

pub fn save_state_dict_bincode<P: AsRef<Path>>(
    state: &HashMap<String, Tensor>,
    path: P,
) -> PureResult<()> {
    let snapshot = snapshot_from_state(state)?;
    let file = File::create(path.as_ref()).map_err(io_error)?;
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, &snapshot).map_err(serde_error)?;
    writer.flush().map_err(io_error)
}

pub fn load_state_dict_bincode<P: AsRef<Path>>(path: P) -> PureResult<HashMap<String, Tensor>> {
    load_state_dict_bincode_with_layouts(path, &HashMap::new())
}

/// See [`load_state_dict_json_with_layouts`] for the legacy migration rule.
pub fn load_state_dict_bincode_with_layouts<P: AsRef<Path>>(
    path: P,
    legacy: &HashMap<String, CheckpointCoordinates>,
) -> PureResult<HashMap<String, Tensor>> {
    let file = File::open(path.as_ref()).map_err(io_error)?;
    let reader = BufReader::new(file);
    let snapshot: ModuleSnapshot = bincode::deserialize_from(reader).map_err(serde_error)?;
    from_snapshot(snapshot, legacy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::linear::Linear;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn layout_gate_legacy_stripes_can_be_invariant_without_being_uniform() {
        let values = vec![0., 1., 1., 2., 1., 2., 2., 3.];
        let w = StoredTensor {
            rows: 1,
            cols: 8,
            coordinates: None,
            data: values.clone(),
        };
        assert_eq!(w.into_tensor("x", None).unwrap().data(), values);
    }

    #[test]
    fn layout_gate_empty_column_layout_needs_no_permutation() {
        let w = StoredTensor {
            rows: 2,
            cols: 0,
            data: Vec::new(),
            coordinates: None,
        };
        assert_eq!(
            w.into_tensor("x", Some(CheckpointCoordinates::ColumnMajor))
                .unwrap()
                .shape(),
            (2, 0)
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn layout_gate_empty_weights_retain_all_row_bits() {
        let rows = (1usize << 63) + 1;
        let legacy = bincode::serialize(&(rows, 0usize, Vec::<f32>::new())).unwrap();
        let w: StoredTensor = bincode::deserialize(&legacy).unwrap();
        assert_eq!(w.rows, rows);
        assert!(w.coordinates.is_none());
        let canonical = StoredTensor {
            coordinates: Some(CheckpointCoordinates::RowMajor),
            ..w
        };
        assert_eq!(bincode::serialize(&canonical).unwrap(), legacy);
    }

    #[test]
    fn layout_gate_chimera_hidden_in_an_old_vector() {
        old_striped(1, vec![1., 2., 3., 4.]);
    }
    #[test]
    fn layout_gate_chimera_hidden_in_an_old_symmetric_matrix() {
        old_striped(
            4,
            (0..16).map(|i| if i % 5 == 0 { 1. } else { 0. }).collect(),
        );
    }
    fn old_striped(rows: usize, logical: Vec<f32>) {
        let striped = Tensor::from_vec(rows, 4, logical.clone())
            .unwrap()
            .to_layout(Layout::Chimera {
                stripes: 2,
                tile: 2,
            })
            .unwrap();
        assert_ne!(striped.data(), logical);
        let dir = tempdir().unwrap();
        let path = dir.path().join("old.json");
        fs::write(
            &path,
            serde_json::json!({"parameters":{"x":{"rows":rows,"cols":4,"data":striped.data()}}})
                .to_string(),
        )
        .unwrap();
        assert!(load_state_dict_json(&path).is_err());
        let coords = CheckpointCoordinates::Chimera {
            stripes: 2,
            tile: 2,
        };
        let layouts = HashMap::from([("x".into(), coords)]);
        assert_eq!(
            load_state_dict_json_with_layouts(&path, &layouts).unwrap()["x"].data(),
            logical
        );
        let bad = HashMap::from([(
            "x".into(),
            CheckpointCoordinates::Chimera {
                stripes: 0,
                tile: 4,
            },
        )]);
        assert!(load_state_dict_json_with_layouts(&path, &bad).is_err());
    }

    #[test]
    fn layout_gate_legacy_binary_matrix_needs_orientation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("before.bin");
        let old = HashMap::from([("x", (2usize, 2usize, vec![1f32, 3., 2., 4.]))]);
        fs::write(&path, bincode::serialize(&old).unwrap()).unwrap();
        assert!(load_state_dict_bincode(&path).is_err());
        let layouts = HashMap::from([("x".into(), CheckpointCoordinates::ColumnMajor)]);
        let state = load_state_dict_bincode_with_layouts(&path, &layouts).unwrap();
        assert_eq!(state["x"].data(), &[1., 2., 3., 4.]);
        let migrated = dir.path().join("migrated.bin");
        save_state_dict_bincode(&state, &migrated).unwrap();
        assert!(load_state_dict_bincode_with_layouts(&migrated, &layouts).is_err());
        assert_eq!(load_state_dict_bincode(migrated).unwrap(), state);
    }

    #[test]
    fn layout_gate_legacy_unknown_matrix_needs_orientation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("before.json");
        fs::write(
            &path,
            r#"{"parameters":{"x":{"rows":2,"cols":2,"data":[1,3,2,4]}}}"#,
        )
        .unwrap();
        assert!(load_state_dict_json(&path).is_err());
        let layouts = HashMap::from([("x".into(), CheckpointCoordinates::ColumnMajor)]);
        assert_eq!(
            load_state_dict_json_with_layouts(&path, &layouts).unwrap()["x"].data(),
            &[1., 2., 3., 4.]
        );
        let layouts = HashMap::from([("x".into(), CheckpointCoordinates::RowMajor)]);
        assert_eq!(
            load_state_dict_json_with_layouts(&path, &layouts).unwrap()["x"].data(),
            &[1., 3., 2., 4.]
        );
    }

    #[test]
    fn save_and_load_roundtrip_json() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("linear.json");
        let mut layer = Linear::new("io", 2, 2).unwrap();
        save_json(&layer, &path).unwrap();
        let before = layer.state_dict().unwrap();
        layer.apply_step(0.01).unwrap();
        load_json(&mut layer, &path).unwrap();
        let after = layer.state_dict().unwrap();
        assert_eq!(before, after);
    }

    #[test]
    fn save_and_load_roundtrip_bincode() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("linear.bin");
        let mut layer = Linear::new("io", 2, 2).unwrap();
        save_bincode(&layer, &path).unwrap();
        layer.apply_step(0.01).unwrap();
        load_bincode(&mut layer, &path).unwrap();
        let state = layer.state_dict().unwrap();
        assert!(fs::metadata(&path).unwrap().len() > 0);
        assert_eq!(state.len(), 2);
    }
}
