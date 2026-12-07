//! Strict admission ahead of the official parser: reject duplicate names and
//! fields, excessive metadata, and offsets outside the supplied payload.

use super::{WeightLoadError, WeightLoadLimits};
use safetensors::Dtype;
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use std::collections::HashSet;
use std::fmt;

struct Shape(usize);

impl<'de> DeserializeSeed<'de> for Shape {
    type Value = usize;
    fn deserialize<D: de::Deserializer<'de>>(self, de: D) -> Result<usize, D::Error> {
        de.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for Shape {
    type Value = usize;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bounded tensor dimensions")
    }
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<usize, S::Error> {
        let mut elements = 1usize;
        for _ in 0..self.0 {
            let Some(dim) = seq.next_element::<usize>()? else {
                return Ok(elements);
            };
            elements = elements
                .checked_mul(dim)
                .ok_or_else(|| de::Error::custom("tensor shape overflow"))?;
        }
        if seq.next_element::<usize>()?.is_some() {
            return Err(de::Error::custom("tensor rank exceeds budget"));
        }
        Ok(elements)
    }
}

struct TensorHeader(usize);

impl<'de> DeserializeSeed<'de> for TensorHeader {
    type Value = (Dtype, usize, (usize, usize));
    fn deserialize<D: de::Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        de.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for TensorHeader {
    type Value = (Dtype, usize, (usize, usize));
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a tensor's dtype, shape and byte offsets")
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            Dtype,
            Shape,
            DataOffsets,
        }

        let (mut dtype, mut elements, mut offsets) = (None, None, None);
        while let Some(field) = map.next_key::<Field>()? {
            match field {
                Field::Dtype if dtype.is_none() => dtype = Some(map.next_value()?),
                Field::Shape if elements.is_none() => {
                    elements = Some(map.next_value_seed(Shape(self.0))?)
                }
                Field::DataOffsets if offsets.is_none() => offsets = Some(map.next_value()?),
                _ => return Err(de::Error::custom("duplicate tensor header field")),
            }
        }
        Ok((
            dtype.ok_or_else(|| de::Error::missing_field("dtype"))?,
            elements.ok_or_else(|| de::Error::missing_field("shape"))?,
            offsets.ok_or_else(|| de::Error::missing_field("data_offsets"))?,
        ))
    }
}

#[derive(Debug)]
struct StringMetadata;

impl<'de> Deserialize<'de> for StringMetadata {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Strings;
        impl<'de> Visitor<'de> for Strings {
            type Value = StringMetadata;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("unique string metadata")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key) {
                        return Err(de::Error::custom("duplicate metadata key"));
                    }
                    let _: String = map.next_value()?;
                }
                Ok(StringMetadata)
            }
        }
        deserializer.deserialize_map(Strings)
    }
}

struct Header {
    payload_len: usize,
    limits: WeightLoadLimits,
}

impl<'de> DeserializeSeed<'de> for Header {
    type Value = ();
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for Header {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a safetensors header with unique tensor names")
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
        let mut seen = HashSet::new();
        let mut tensors = 0usize;
        while let Some(name) = map.next_key::<String>()? {
            if !seen.insert(name.clone()) {
                return Err(de::Error::custom("duplicate archive key"));
            }
            if name == "__metadata__" {
                let _: StringMetadata = map.next_value()?;
                continue;
            }
            tensors += 1;
            if tensors > self.limits.max_tensors {
                return Err(de::Error::custom("tensor count exceeds budget"));
            }
            let (dtype, elements, offsets) =
                map.next_value_seed(TensorHeader(self.limits.max_rank))?;
            elements
                .checked_mul(dtype.bitsize())
                .ok_or_else(|| de::Error::custom("tensor bit length overflow"))?;
            if offsets.0 > offsets.1 || offsets.1 > self.payload_len {
                return Err(de::Error::custom("tensor offsets outside payload"));
            }
        }
        Ok(())
    }
}

pub(super) fn check(
    bytes: &[u8],
    payload_len: usize,
    limits: WeightLoadLimits,
) -> Result<(), WeightLoadError> {
    if bytes.first() != Some(&b'{') {
        return Err(WeightLoadError::Format(
            "header must start with an object".into(),
        ));
    }
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    Header {
        payload_len,
        limits,
    }
    .deserialize(&mut deserializer)
    .map_err(|error| WeightLoadError::Format(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| WeightLoadError::Format(error.to_string()))
}
