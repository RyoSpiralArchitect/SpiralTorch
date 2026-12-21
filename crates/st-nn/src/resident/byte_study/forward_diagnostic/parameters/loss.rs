//! Independent, host-only loss reference for a verified pre-backward capture.
use super::*;
use crate::resident::BYTE_LM_VOCAB;
use st_tensor::CrossEntropyConfig;

impl ByteCorpusStudy {
    /// Compare the selected report's mean CE against the captured head output
    /// and the request's shifted labels. No checkpoint or device is required.
    /// A numerical difference is not an exact-resume verdict: the device can
    /// use different reductions, and its actual labels were not captured.
    pub fn compare_forward_loss(
        &self,
        observation_json: &[u8],
        expected_sha256: &str,
        outcome_json: &[u8],
        capture_json: &[u8],
    ) -> Result<String> {
        let observation = self.forward_observation(
            observation_json,
            expected_sha256,
            outcome_json,
            capture_json,
            None,
        )?;
        let request = &self.request;
        observation.validate_graphs(&plan(&request.config, observation.case)?)?;
        let selection = &observation.selected;
        let capture = &observation.capture;
        let guarded = capture.guarded_graphs();
        let nonfinite = capture.graphs.iter().any(|graph| {
            let d = &graph.diagnostic;
            d.activation_bits
                .iter()
                .chain(&d.parameter_bits)
                .flatten()
                .any(|&bits| !f32::from_bits(bits).is_finite())
        });
        let mut result = json!({
            "schema":"spiraltorch.byte_forward_loss_comparison.v1",
            "observation_sha256":expected_sha256, "request_sha256":self.request_sha256(),
            "case":selection.case, "before_update":selection.requested_before_update,
            "execution_counts":observation.counts, "run_status":selection.status,
            "guarded_graphs":guarded, "nonfinite_graph_words":nonfinite,
            "reported_ce_f32_bits":observation.reported_ce.map(f32::to_bits),
            "comparison":null, "release_ready":false,
            "scope":"CPU mean CE from captured head logits and request targets, not observed device labels or a resume verdict."
        });
        if let Some(reported) = observation
            .reported_ce
            .filter(|_| guarded.is_empty() && !nonfinite)
        {
            let documents: Vec<_> = request.train_documents.iter().map(Vec::as_slice).collect();
            let batch = ByteLmBatch::from_documents(
                &documents,
                &request.train_batches[selection.requested_before_update - 1],
                request.config.steps,
            )?;
            // The lowered layout and binding schedule above establish graph,
            // stage, batch and time order before flattening to ordinary CE rows.
            let logits = capture
                .graphs
                .last()
                .filter(|g| g.name == "head")
                .and_then(|g| g.diagnostic.activation_bits.last())
                .ok_or("missing captured head output")?;
            let labels: Vec<_> = batch.target_bytes().iter().map(|&t| i64::from(t)).collect();
            let scores = Tensor::from_vec(
                labels.len(),
                BYTE_LM_VOCAB,
                logits.iter().map(|&bits| f32::from_bits(bits)).collect(),
            )?;
            let cpu = scores
                .cross_entropy_with_logits(&labels, CrossEntropyConfig::default())?
                .data()[0];
            result["comparison"] = json!({
                "rows":labels.len(), "cpu_ce_f32_bits":cpu.to_bits(),
                "cpu_ce":f64::from(cpu), "reported_ce":f64::from(reported),
                "reported_minus_cpu":f64::from(reported) - f64::from(cpu),
                "same_f32_bits":reported.to_bits() == cpu.to_bits(),
            });
        }
        Ok(result.to_string())
    }
}
