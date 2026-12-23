//! One request-bound, raw, pre-optimizer feed-forward VJP. Never a replay.
use super::*;
#[cfg(feature = "wgpu")]
use st_backend_wgpu::resident_training::graph::NormalizedLinearTraceReadback;
use st_kernel_contracts::graph::normalized_linear_trace::TraceLayout;

#[cfg(feature = "wgpu")]
pub struct ByteCorpusFeedVjpReadback {
    origin: Value,
    trace: NormalizedLinearTraceReadback,
}

#[cfg(feature = "wgpu")]
impl ByteCorpusFeedVjpReadback {
    fn encode(
        mut origin: Value,
        graph: Value,
    ) -> std::result::Result<String, crate::resident::InferenceError> {
        origin["graph"] = graph;
        serde_json::to_string(&origin).map_err(|_| {
            crate::resident::InferenceError::ByteDecoder("feed VJP diagnostic JSON encoding")
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_json(self) -> std::result::Result<String, crate::resident::InferenceError> {
        Self::encode(self.origin, self.trace.read())
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_json_async(
        self,
    ) -> std::result::Result<String, crate::resident::InferenceError> {
        Self::encode(self.origin, self.trace.read_async().await)
    }
}

impl ByteCorpusStudy {
    /// Check the complete two-phase payload, original case order and resume cursor on the host.
    pub fn validate_feed_vjp_diagnostic(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        case_name: &str,
        update: usize,
        block: usize,
        max_bytes: usize,
    ) -> Result<()> {
        let c = &self.request.config;
        let topos = c
            .blocks
            .get(block)
            .ok_or("feed VJP diagnostic block does not belong to this model")?;
        TraceLayout::new(
            [c.batch, c.steps, c.width],
            c.hidden,
            3 + usize::from(*topos),
            max_bytes,
        )
        .ok_or("feed VJP diagnostic budget or shape (both phases, maximum 1 MiB)")?;
        self.validate_forward_diagnostic(resume, case_name, update, max_bytes)
    }

    /// Run the original cases, with two ordered captures around one real feed graph backward.
    /// Both the study outcome and a successfully copied first phase survive a failed VJP.
    #[cfg(feature = "wgpu")]
    pub async fn run_with_feed_vjp_diagnostic(
        &self,
        runtime: WgpuRuntime,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        case_name: &str,
        update: usize,
        block: usize,
        max_bytes: usize,
    ) -> Result<ByteCorpusForwardDiagnosticObservation<ByteCorpusFeedVjpReadback>> {
        self.validate_feed_vjp_diagnostic(resume, case_name, update, block, max_bytes)?;
        let start = resume.map_or(0, ByteCorpusStudyCheckpoint::completed_updates);
        let resume_sha = resume_digest(resume)?;
        let mut capture = ForwardCapture::NotReached;
        let result = self
            .execute_with_training_vjp(
                runtime,
                self.prepare_advance(resume, self.total_updates())?,
                false,
                None::<UpdateObserverFn>,
                |name, step, model, tape, seed| {
                    if (name, step) != (case_name, update) {
                        return Ok(model.backward(tape, seed)?);
                    }
                    if !matches!(capture, ForwardCapture::NotReached) {
                        return Err("feed VJP diagnostic boundary invoked more than once".into());
                    }
                    let mut selected = None;
                    let result = model.backward_with_feed_vjp(
                        tape,
                        seed,
                        crate::resident::ByteDecoderQueryPullback::Full,
                        false,
                        |i, graph, forward, cotangent| {
                            if i != block {
                                return graph.backward(forward, cotangent);
                            }
                            let (gradients, trace) = graph.backward_with_normalized_linear_trace(
                                forward, cotangent, max_bytes,
                            );
                            selected = Some(trace);
                            gradients
                        },
                    );
                    if let Some(trace) = selected {
                        capture.observe(name, step, (case_name, update), || {
                            let origin = json!({
                                "schema": "spiraltorch.byte_feed_vjp.v1", "diagnostic_only": true,
                                "release_ready": false, "value_encoding": "f32_raw_u32_bits",
                                "request_sha256": self.request_sha256(), "case": name,
                                "update": step, "block": block, "start_after_update": start,
                                "resume_checkpoint_json_sha256": resume_sha.as_deref(),
                                "parameter_revision": tape.parameter_revision().to_string(),
                            });
                            Ok(ByteCorpusFeedVjpReadback {
                                origin,
                                trace: trace?,
                            })
                        })?;
                    }
                    Ok(result?)
                },
                |_, _, _| Ok(()),
            )
            .await
            .map(|(report, _)| report);
        let mut outcome = self.forward_diagnostic_outcome(
            case_name,
            (start, resume_sha.as_deref()),
            update,
            max_bytes,
            result,
            &capture,
        );
        outcome["schema"] = json!("spiraltorch.byte_feed_vjp_observation.v1");
        outcome["boundary"] =
            json!("before_and_after_selected_feed_graph_backward_before_optimizer");
        outcome["selected_block"] = json!(block);
        outcome["after_capture_status"] = json!(match &capture {
            ForwardCapture::Captured(snapshot) => snapshot.trace.after_status(),
            _ => "not_reached",
        });
        outcome["scope"] = json!("Selected feed graph buffer copies, not shader-lane observations, full-model acceptance, a replay, or release verification.");
        Ok(ByteCorpusForwardDiagnosticObservation {
            run_outcome: outcome,
            diagnostic: capture.into_snapshot(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::byte_study::tests::{fixture, saved};

    #[test]
    fn two_phase_preflight_requires_matching_block_and_resume() {
        let s = ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap();
        let c = &s.request.config;
        let bytes = TraceLayout::new(
            [c.batch, c.steps, c.width],
            c.hidden,
            3 + usize::from(c.blocks[0]),
            crate::resident::BYTE_CORPUS_FEED_VJP_MAX_BYTES,
        )
        .unwrap()
        .bytes;
        let cp = saved(&s, 1);
        assert!(s
            .validate_feed_vjp_diagnostic(Some(&cp), "plain", 2, 0, bytes)
            .is_ok());
        for (case, step, b, limit) in [
            ("plain", 1, 0, bytes),
            ("plain", 2, c.blocks.len(), bytes),
            ("plain", 2, 0, bytes - 1),
            ("other", 2, 0, bytes),
        ] {
            assert!(s
                .validate_feed_vjp_diagnostic(Some(&cp), case, step, b, limit)
                .is_err());
        }
    }
}
