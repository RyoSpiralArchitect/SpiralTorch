//! Copy the actual operands on the two sides of one selected feed projection.
use super::*;
use serde_json::{json, Value};
use st_kernel_contracts::graph::normalized_linear_trace::{TraceLayout, AFTER, BEFORE};

type Batch = runtime::ReadbackBatch<u32>;
type Words = Result<Vec<Vec<u32>>, String>;

struct Identity {
    layout: TraceLayout,
    generation: u64,
    forward: u64,
    revision: u64,
    preceding_vjps: u64,
    submitted_vjp: Option<u64>,
}

pub struct NormalizedLinearTraceReadback {
    identity: Identity,
    before: Batch,
    after: Option<Result<Batch, String>>,
}

fn phase(words: Words, names: &[&str], sizes: &[usize]) -> Value {
    match words {
        Ok(parts)
            if parts.len() == names.len()
                && parts.iter().map(Vec::len).eq(sizes.iter().copied()) =>
        {
            let fields = names
                .iter()
                .zip(parts)
                .map(|(name, bits)| {
                    (
                        (*name).to_string(),
                        Value::from(bits.into_iter().map(u32::from_le).collect::<Vec<_>>()),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            json!({"status":"read","words":fields})
        }
        Ok(_) => json!({"status":"error","error":"invalid trace span layout"}),
        Err(e) => json!({"status":"error","error":e}),
    }
}

impl Identity {
    fn encode(self, before: Words, after: Option<Words>, after_submission: &str) -> Value {
        let l = self.layout;
        let submitted_bytes = if after_submission == "copies_submitted" {
            l.bytes
        } else {
            l.before.iter().sum::<usize>() * 4
        };
        json!({
            "schema": "spiraltorch.graph.normalized_linear_vjp.v1",
            "diagnostic_only": true, "release_ready": false, "value_encoding": "f32_raw_u32_bits",
            "input_shape": l.input, "hidden": l.hidden, "stages": l.stages,
            "submitted_bytes": submitted_bytes, "after_submission": after_submission,
            "planned_bytes": l.bytes, "graph_input_generation": self.generation.to_string(),
            "graph_forward": self.forward.to_string(), "graph_revision": self.revision.to_string(),
            "graph_backwards_before": self.preceding_vjps.to_string(),
            "graph_backward": self.submitted_vjp.map(|s|s.to_string()),
            "before": phase(before, &BEFORE, &l.before),
            "after": after.map(|v| phase(v, &AFTER, &l.after)).unwrap_or_else(||json!({"status":"not_reached"})),
        })
    }
}

impl NormalizedLinearTraceReadback {
    pub fn after_status(&self) -> &'static str {
        match &self.after {
            None => "not_reached",
            Some(Err(_)) => "error",
            Some(Ok(_)) => "copies_submitted",
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read(self) -> Value {
        let after_submission = self.after_status();
        let before = self.before.read().map_err(|e| e.to_string());
        let after = self
            .after
            .map(|a| a.and_then(|b| b.read().map_err(|e| e.to_string())));
        self.identity.encode(before, after, after_submission)
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_async(self) -> Value {
        let after_submission = self.after_status();
        let before = self.before.read_async().await.map_err(|e| e.to_string());
        let after = match self.after {
            Some(Ok(batch)) => Some(batch.read_async().await.map_err(|e| e.to_string())),
            Some(Err(e)) => Some(Err(e)),
            None => None,
        };
        self.identity.encode(before, after, after_submission)
    }
}

impl ResidentGraphAutograd {
    fn normalized_linear_before(
        &self,
        f: &GraphForward,
        limit: usize,
    ) -> Result<(NormalizedLinearTraceReadback, usize, usize), TrainingError> {
        if !self
            .current
            .as_ref()
            .is_some_and(|id| Shared::ptr_eq(id, &f.identity))
        {
            return Err(TrainingError::StaleForward);
        }
        let g = &self.graph;
        let [GraphStage::LayerNorm {
            gain, bias: beta, ..
        }, GraphStage::Linear {
            weight,
            bias,
            gelu: true,
        }, _, ..] = g.definition.stages()
        else {
            return Err(TrainingError::ParameterLayout);
        };
        let Node::Linear {
            tape: Some(tape), ..
        } = &g.nodes[1]
        else {
            return Err(TrainingError::ParameterLayout);
        };
        let input = g
            .input_layout()
            .shape()
            .try_into()
            .map_err(|_| TrainingError::ParameterLayout)?;
        let hidden = g.definition.parameters()[*bias].values.len();
        let layout = TraceLayout::new(input, hidden, g.nodes.len(), limit).ok_or(
            TensorError::Limit("normalized linear diagnostic budget or shape"),
        )?;
        let buffers = [
            self.bound_input(),
            &g.activations[1],
            &g.parameters[*gain],
            &g.parameters[*beta],
            &g.parameters[*weight],
            &g.parameters[*bias],
            &tape.preactivation,
            &self.forward_validation,
        ];
        let spans = buffers.into_iter().zip(layout.before).collect::<Vec<_>>();
        let before = Batch::copy(
            g.device.runtime().context(),
            &spans,
            "graph.normalized_linear.before",
        )?;
        let identity = Identity {
            layout,
            generation: f.identity.generation,
            forward: f.identity.submission,
            revision: f.identity.parameters.revision,
            preceding_vjps: self.backwards,
            submitted_vjp: None,
        };
        Ok((
            NormalizedLinearTraceReadback {
                identity,
                before,
                after: None,
            },
            *weight,
            *bias,
        ))
    }

    /// Execute the original VJP exactly once. Capture failures are returned separately.
    /// After a forward copy, even a failed backward leaves the first phase readable.
    pub fn backward_with_normalized_linear_trace(
        &mut self,
        forward: &GraphForward,
        seed: &ResidentTensor,
        max_bytes: usize,
    ) -> (
        Result<GraphGradients, TrainingError>,
        Result<NormalizedLinearTraceReadback, TrainingError>,
    ) {
        let pending = self.normalized_linear_before(forward, max_bytes);
        let gradients = self.backward(forward, seed);
        let trace = pending.map(|(mut t, w, b)| {
            if let Ok(vjp) = &gradients {
                t.identity.submitted_vjp = Some(vjp.submission);
                t.after = Some(
                    (|| -> Result<Batch, TrainingError> {
                        if !Shared::ptr_eq(&vjp.forward, &forward.identity)
                            || t.identity.preceding_vjps.checked_add(1) != Some(vjp.submission)
                            || self.backwards != vjp.submission
                        {
                            return Err(TrainingError::StaleForward);
                        }
                        let g = &self.graph;
                        let Node::Linear {
                            tape: Some(tape), ..
                        } = &g.nodes[1]
                        else {
                            return Err(TrainingError::ParameterLayout);
                        };
                        // These are the two distinct buffers bound to the actual GELU delta kernel
                        // and the owning outputs used by the parameter VJPs, not raw-gradient scratch.
                        let buffers = [
                            &g.gradients[2],
                            &tape.delta,
                            vjp.parameters[w].values(),
                            vjp.parameters[b].values(),
                            &g.validation,
                            vjp.input.flags(),
                        ];
                        let spans = buffers
                            .into_iter()
                            .zip(t.identity.layout.after)
                            .collect::<Vec<_>>();
                        Ok(Batch::copy(
                            g.device.runtime().context(),
                            &spans,
                            "graph.normalized_linear.after",
                        )?)
                    })()
                    .map_err(|e| e.to_string()),
                );
            }
            t
        });
        (gradients, trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_preserve_raw_words_errors_and_missing_data() {
        let words = phase(
            Ok(vec![vec![0x8000_0000u32.to_le(), 0x7fc0_1234u32.to_le()]]),
            &["x"],
            &[2],
        );
        assert_eq!(words["words"]["x"], json!([0x8000_0000u32, 0x7fc0_1234u32]));
        assert_eq!(phase(Ok(vec![vec![]]), &["x"], &[1])["status"], "error");
        let id = || Identity {
            layout: TraceLayout::new([1, 1, 1], 1, 3, 1024).unwrap(),
            generation: 4,
            forward: 8,
            revision: u64::MAX,
            preceding_vjps: 3,
            submitted_vjp: None,
        };
        let evidence = id().encode(Err("lost map".into()), None, "not_reached");
        assert_eq!(evidence["before"]["error"], "lost map");
        assert_eq!(evidence["after"]["status"], "not_reached");
        assert_eq!(evidence["graph_revision"], u64::MAX.to_string());
        assert_eq!(
            evidence["submitted_bytes"],
            id().layout.before.iter().sum::<usize>() * 4
        );
        let sizes = id().layout.before;
        let evidence = id().encode(
            Ok(sizes.into_iter().map(|n| vec![0; n]).collect()),
            Some(Err("post error".into())),
            "copies_submitted",
        );
        assert_eq!(evidence["before"]["status"], "read");
        assert_eq!(evidence["after"]["error"], "post error");
        assert_eq!(evidence["submitted_bytes"], id().layout.bytes);
    }
}
