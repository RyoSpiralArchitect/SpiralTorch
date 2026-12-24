use super::*;
use crate::resident::byte_decoder::residual_contract::SITES;
use st_backend_wgpu::{resident_training::graph::ForwardValueSource, runtime::ReadbackBatch};

#[derive(Clone, Copy, serde::Serialize)]
struct SharedValueSpans {
    first_add_to_feed: bool,
    second_add_to_successor: bool,
}

#[derive(Clone, Copy)]
struct EdgeMetadata {
    submission: u64,
    revision: u64,
    accepted_ce_bits: Option<u32>,
    shared_value_spans: SharedValueSpans,
}

/// One submitted, deferred read. No CPU map or wait occurs during capture.
pub struct ByteDecoderResidualReadback {
    raw: ReadbackBatch<u32>,
    block: usize,
    successor: &'static str,
    shape: Vec<usize>,
    metadata: EdgeMetadata,
    bytes: usize,
}

impl ByteDecoderResidualReadback {
    fn encode(
        block: usize,
        successor: &str,
        shape: &[usize],
        metadata: EdgeMetadata,
        bytes: usize,
        words: Vec<Vec<u32>>,
    ) -> Result<String, InferenceError> {
        #[derive(serde::Serialize)]
        struct Site<'a> {
            name: &'a str,
            value_bits: Vec<u32>,
            guard_bits: u32,
        }
        #[derive(serde::Serialize)]
        struct Evidence<'a> {
            schema: &'a str,
            diagnostic_only: bool,
            release_ready: bool,
            value_encoding: &'a str,
            block: usize,
            successor: &'a str,
            shape: &'a [usize],
            submitted_forward: String,
            parameter_revision: String,
            #[serde(skip_serializing_if = "Option::is_none")]
            accepted_ce_f32_bits: Option<u32>,
            shared_value_spans: SharedValueSpans,
            captured_bytes: usize,
            sites: Vec<Site<'a>>,
        }
        if residual_edge_bytes(shape, bytes).ok() != Some(bytes) || words.len() != 2 * SITES.len() {
            return Err(TrainingError::InvalidReadback.into());
        }
        let count: usize = shape.iter().product();
        let mut words = words.into_iter();
        let mut sites = Vec::with_capacity(SITES.len());
        for name in SITES {
            let (values, guard) = (words.next().unwrap(), words.next().unwrap());
            if values.len() != count || guard.len() != 1 {
                return Err(TrainingError::InvalidReadback.into());
            }
            sites.push(Site {
                name,
                value_bits: values,
                guard_bits: guard[0],
            });
        }
        // At most 1 MiB of u32 words: even 10 decimal digits + comma per
        // word is < 3 MiB, plus fixed metadata. No float conversion or filtering.
        serde_json::to_string(&Evidence {
            schema: if metadata.accepted_ce_bits.is_some() {
                "spiraltorch.byte_accepted_residual_edges.v1"
            } else {
                "spiraltorch.byte_residual_edges.v1"
            },
            diagnostic_only: true,
            release_ready: false,
            value_encoding: "f32_raw_u32_bits",
            block,
            successor,
            shape,
            submitted_forward: metadata.submission.to_string(),
            parameter_revision: metadata.revision.to_string(),
            accepted_ce_f32_bits: metadata.accepted_ce_bits,
            shared_value_spans: metadata.shared_value_spans,
            captured_bytes: bytes,
            sites,
        })
        .map_err(|_| InferenceError::ByteDecoder("residual diagnostic JSON encoding"))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_json(self) -> Result<String, InferenceError> {
        let words = self.raw.read().map_err(TrainingError::from)?;
        Self::encode(
            self.block,
            self.successor,
            &self.shape,
            self.metadata,
            self.bytes,
            words,
        )
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_json_async(self) -> Result<String, InferenceError> {
        let words = self.raw.read_async().await.map_err(TrainingError::from)?;
        Self::encode(
            self.block,
            self.successor,
            &self.shape,
            self.metadata,
            self.bytes,
            words,
        )
    }
}

impl ResidentByteDecoder {
    /// Observe the last residual *after* a rejected training receipt and
    /// before any rebind. No values are captured or projected again.
    pub(in crate::resident) async fn rejected_residual_guards(
        &self,
        forward: &ResidentByteDecoderForward,
        attempted_revision: u64,
    ) -> Result<([u32; SITES.len()], Option<[u32; 2]>), InferenceError> {
        if self.latest.is_some()
            || self.forwards != forward.submission
            || self.bound_revision != Some(forward.parameter_revision())
            || forward.parameter_revision().checked_add(1) != Some(attempted_revision)
            || self.parameter_snapshot().revision() != attempted_revision
        {
            return Err(TrainingError::StaleForward.into());
        }
        let block = self.blocks.last().ok_or(TrainingError::ParameterLayout)?;
        let tape = forward
            .blocks
            .last()
            .ok_or(TrainingError::ParameterLayout)?;
        let [x, a, r, feed_input, f, y] = block.residual_value_sources(tape)?;
        let head_input = ForwardValueSource::BoundInput(&self.head, &forward.head);
        Ok(ForwardValueSource::read_single_guards_with_visits(
            &[x, a, r, feed_input, f, y, head_input],
            self.input_layout().shape(),
            Some(5), // The final residual output, not the head's saved input.
        )
        .await?)
    }

    pub(crate) fn residual_edge_snapshot(
        &self,
        forward: &ResidentByteDecoderForward,
        block: usize,
        max_bytes: usize,
    ) -> Result<ByteDecoderResidualReadback, InferenceError> {
        if self.latest != Some(forward.submission)
            || !self.parameters.is_current(&forward.parameters)
        {
            return Err(TrainingError::StaleForward.into());
        }
        self.copy_residual_edges(forward, block, max_bytes, None)
    }

    /// Read-only, after the existing update receipt and before any evaluation.
    /// The optimizer invalidated the model tape for backward; the compiled
    /// graphs still own this forward's inputs until the next bind.
    pub(crate) fn accepted_residual_edge_snapshot(
        &self,
        forward: &ResidentByteDecoderForward,
        block: usize,
        max_bytes: usize,
        revision: u32,
        ce: f32,
    ) -> Result<ByteDecoderResidualReadback, InferenceError> {
        if self.latest.is_some()
            || forward.parameter_revision().checked_add(1) != Some(u64::from(revision))
            || self.parameter_snapshot().revision() != u64::from(revision)
            || !valid_ce(ce)
        {
            return Err(TrainingError::StaleForward.into());
        }
        self.copy_residual_edges(forward, block, max_bytes, Some(ce.to_bits()))
    }

    fn copy_residual_edges(
        &self,
        forward: &ResidentByteDecoderForward,
        i: usize,
        max_bytes: usize,
        accepted_ce_bits: Option<u32>,
    ) -> Result<ByteDecoderResidualReadback, InferenceError> {
        if self.forwards != forward.submission
            || self.bound_revision != Some(forward.parameter_revision())
        {
            return Err(TrainingError::StaleForward.into());
        }
        let shape = self.input_layout().shape();
        let bytes = residual_edge_bytes(shape, max_bytes).map_err(InferenceError::ByteDecoder)?;
        let block = self.blocks.get(i).ok_or(TrainingError::ParameterLayout)?;
        let tape = forward
            .blocks
            .get(i)
            .ok_or(TrainingError::ParameterLayout)?;
        let [x, a, r, feed_input, f, y] = block.residual_value_sources(tape)?;
        let (successor, next) = if let Some(block) = self.blocks.get(i + 1) {
            (
                "next_block_pre",
                block.pre_input_source(
                    forward
                        .blocks
                        .get(i + 1)
                        .ok_or(TrainingError::ParameterLayout)?,
                ),
            )
        } else {
            (
                "head",
                ForwardValueSource::BoundInput(&self.head, &forward.head),
            )
        };
        let shared_value_spans = SharedValueSpans {
            first_add_to_feed: feed_input.reads_directly_from(&r)?,
            second_add_to_successor: next.reads_directly_from(&y)?,
        };
        let raw = ForwardValueSource::snapshot(&[x, a, r, feed_input, f, y, next], shape, bytes)?;
        Ok(ByteDecoderResidualReadback {
            raw,
            block: i,
            successor,
            shape: shape.to_vec(),
            metadata: EdgeMetadata {
                submission: forward.submission,
                revision: forward.parameter_revision(),
                accepted_ce_bits,
                shared_value_spans,
            },
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(submission: u64, revision: u64) -> EdgeMetadata {
        EdgeMetadata {
            submission,
            revision,
            accepted_ce_bits: None,
            shared_value_spans: SharedValueSpans {
                first_add_to_feed: true,
                second_add_to_successor: false,
            },
        }
    }

    fn frames() -> Vec<Vec<u32>> {
        // Deliberately inconsistent buffers: preserve signed zero, a NaN
        // payload, and a bound input that differs from its producer.
        [0x80000000, 0x7fc01234, 0, 13, 14, 15, 16]
            .into_iter()
            .enumerate()
            .flat_map(|(i, value)| [vec![value], vec![0x80000000 | i as u32]])
            .collect()
    }

    #[test]
    fn raw_edge_decode_preserves_site_order_flags_and_payloads() {
        let raw = frames();
        let s = ByteDecoderResidualReadback::encode(
            1,
            "head",
            &[1, 1, 1],
            metadata(u64::MAX, 5),
            56,
            raw.clone(),
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["captured_bytes"], 56);
        assert_eq!(v["submitted_forward"], u64::MAX.to_string());
        assert_eq!(v["schema"], "spiraltorch.byte_residual_edges.v1");
        assert_eq!(v["shared_value_spans"]["first_add_to_feed"], true);
        assert_eq!(v["shared_value_spans"]["second_add_to_successor"], false);
        assert!(v.get("accepted_ce_f32_bits").is_none());
        assert_eq!(v["release_ready"], false);
        for (i, name) in SITES.iter().enumerate() {
            assert_eq!(v["sites"][i]["name"], *name);
            assert_eq!(v["sites"][i]["value_bits"], serde_json::json!(raw[2 * i]));
            assert_eq!(v["sites"][i]["guard_bits"], raw[2 * i + 1][0]);
        }
    }

    #[test]
    fn post_acceptance_edges_preserve_original_parameter_revision_and_exact_loss() {
        let metadata = EdgeMetadata {
            accepted_ce_bits: Some((-0.0f32).to_bits()),
            ..metadata(8, 1)
        };
        let text =
            ByteDecoderResidualReadback::encode(0, "head", &[1, 1, 1], metadata, 56, frames())
                .unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["schema"], "spiraltorch.byte_accepted_residual_edges.v1");
        assert_eq!(v["shared_value_spans"]["first_add_to_feed"], true);
        assert_eq!(v["shared_value_spans"]["second_add_to_successor"], false);
        assert_eq!(v["accepted_ce_f32_bits"], 0x8000_0000u32);
        assert_eq!(v["parameter_revision"], "1");
    }

    #[test]
    fn raw_edge_decode_accepts_exact_cancellation_without_flagging_it() {
        let r = 1.0_f32 + (-1.0);
        let f = -0.5;
        let raw = [1.0, -1.0, r, r, f, r + f, r + f]
            .into_iter()
            .flat_map(|x| [vec![x.to_bits()], vec![0]])
            .collect();
        let text = ByteDecoderResidualReadback::encode(
            0,
            "next_block_pre",
            &[1, 1, 1],
            metadata(2, 1),
            56,
            raw,
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["sites"][2]["value_bits"][0], 0);
        assert_eq!(v["sites"][3]["value_bits"][0], 0);
        assert!(v["sites"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["guard_bits"] == 0));
    }

    #[test]
    fn raw_edge_decode_rejects_missing_extra_or_missized_spans() {
        for n in [0, 13, 15] {
            let mut raw = frames();
            raw.resize(n, vec![0]);
            assert!(ByteDecoderResidualReadback::encode(
                0,
                "head",
                &[1, 1, 1],
                metadata(1, 0),
                56,
                raw
            )
            .is_err());
        }
        for i in [0, 1, 12, 13] {
            let mut raw = frames();
            raw[i].push(0);
            assert!(ByteDecoderResidualReadback::encode(
                0,
                "head",
                &[1, 1, 1],
                metadata(1, 0),
                56,
                raw
            )
            .is_err());
        }
        for b in [55, 57] {
            assert!(ByteDecoderResidualReadback::encode(
                0,
                "head",
                &[1, 1, 1],
                metadata(1, 0),
                b,
                frames()
            )
            .is_err());
        }
    }
}
