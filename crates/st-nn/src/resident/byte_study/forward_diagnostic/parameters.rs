//! Compare *bound graph copies* with a separately saved owner checkpoint.
//! No GPU read, replay, or reconstruction of directly consumed parameter values.
use super::*;
use crate::resident::{ByteDecoderParameterLayout, BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS};
use serde_json::value::RawValue;

mod loss;

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    files: Files,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    #[serde(rename = "run-outcome.json")]
    outcome: String,
    #[serde(rename = "capture.json")]
    capture: String,
    #[serde(rename = "report.json", default, deserialize_with = "present")]
    report: Option<String>,
}

// Omission is meaningful; an explicit null must not impersonate an absent file.
fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection<'a> {
    schema: String,
    boundary: String,
    #[serde(default, rename = "diagnostic_read_policy")]
    _read_policy: Option<String>,
    #[serde(default, rename = "scope")]
    _scope: Option<String>,
    request_sha256: String,
    case: String,
    requested_before_update: usize,
    start_after_update: usize,
    resume_checkpoint_json_sha256: Value,
    resume_checkpoint_hash_encoding: String,
    capture_status: String,
    max_capture_bytes: usize,
    status: String,
    all_cases_completed: bool,
    release_ready: bool,
    #[serde(borrow, default, deserialize_with = "present")]
    report: Option<&'a RawValue>,
    #[serde(default, deserialize_with = "present")]
    error: Option<String>,
}

#[derive(Deserialize)]
struct Report {
    schema: String,
    engine: String,
    request_sha256: String,
    #[serde(deserialize_with = "report_objects::<_, _, 75>")]
    cases: Vec<ReportedCase>,
}

// Derived Serde structs also accept positional sequences. Require the named
// JSON record form here without rewriting decimal tokens through Value.
fn report_objects<'de, D, T, const LIMIT: usize>(d: D) -> std::result::Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    use serde::de::{Error, SeqAccess, Visitor};
    use std::marker::PhantomData;

    struct Records<T, const N: usize>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Records<T, N> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "at most {N} named report records")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Vec<T>, A::Error> {
            let mut rows = Vec::new();
            while let Some(record) = seq.next_element::<&RawValue>()? {
                if rows.len() == N {
                    return Err(A::Error::custom("too many report records"));
                }
                if !record.get().starts_with('{') {
                    return Err(A::Error::custom("expected a named report record"));
                }
                rows.push(serde_json::from_str(record.get()).map_err(A::Error::custom)?);
            }
            Ok(rows)
        }
    }

    d.deserialize_seq(Records::<T, LIMIT>(PhantomData))
}

#[derive(Deserialize)]
struct ReportedCase {
    name: String,
    #[serde(deserialize_with = "report_objects::<_, _, 1024>")]
    training: Vec<TrainingPoint>,
    #[serde(deserialize_with = "report_objects::<_, _, 1025>")]
    validation: Vec<ReportedEvaluation>,
}

// Reports additionally contain aggregate metrics. Compare the original
// per-batch readbacks, not the rounded summaries.
#[derive(Deserialize)]
struct ReportedEvaluation {
    revision: u32,
    #[serde(deserialize_with = "loss_words")]
    batch_losses: Vec<f32>,
}

impl Selection<'_> {
    fn check_report(
        &self,
        study: &ByteCorpusStudy,
        pin: Option<&str>,
        reference: Option<&ByteCorpusStudyCheckpoint>,
    ) -> Result<Option<f32>> {
        // A successful copy may precede a later study error. Never require or
        // invent a final report on that path.
        if self.status == "error"
            && !self.all_cases_completed
            && self.error.is_some()
            && self.report.is_none()
            && pin.is_none()
        {
            return Ok(None);
        }
        let raw = self.report.ok_or("missing embedded forward report")?.get();
        if self.status != "completed"
            || !raw.starts_with('{')
            || !self.all_cases_completed
            || self.error.is_some()
            || !pin.is_some_and(|hash| hash == digest(raw.as_bytes()))
        {
            return Err("forward report status or exact digest differs".into());
        }
        // Read only the case identities and accepted history. Keep the original
        // bytes for hashing, including float spelling and signed zeros.
        let report: Report = serde_json::from_str(raw)?;
        if report.schema != study.request.report_schema(true)
            || report.engine != "spiraltorch"
            || report.request_sha256 != study.request_sha256()
            || report.cases.len() != study.request.cases.len()
            || report
                .cases
                .iter()
                .zip(&study.request.cases)
                .any(|(row, case)| {
                    row.name != case.name
                        || !study.history_matches(
                            study.total_updates(),
                            &row.training,
                            row.validation
                                .iter()
                                .map(|p| (p.revision, p.batch_losses.as_slice())),
                        )
                })
        {
            return Err("forward report request, case order or history differs".into());
        }
        // Only a direct resume must extend the supplied reference. Its digest
        // is independently checked before returning the comparison.
        if let Some(saved) = reference.filter(|c| {
            self.resume_checkpoint_json_sha256.is_string()
                && self.start_after_update == c.completed_updates()
        }) {
            if saved.cases.len() != report.cases.len()
                || saved.cases.iter().zip(&report.cases).any(|(old, row)| {
                    old.name != row.name
                        || !selection::extends_history(
                            old,
                            &row.training,
                            row.validation
                                .iter()
                                .map(|p| (p.revision, p.batch_losses.as_slice())),
                        )
                })
            {
                return Err("forward report differs from resumed checkpoint history".into());
            }
        }
        let index = self
            .requested_before_update
            .checked_sub(1)
            .ok_or("missing training revision")?;
        let point = report
            .cases
            .iter()
            .find(|row| row.name == self.case)
            .and_then(|row| row.training.get(index))
            .ok_or("missing selected training loss")?;
        Ok(Some(point.ce))
    }
}

#[derive(Serialize)]
struct ExecutionCounts {
    submitted_forward: String,
    submitted_backwards_at_capture: String,
    graph_parameter_revision: String,
}

impl ExecutionCounts {
    // Each case starts with a new resident model, even on resume. A fresh
    // run evaluates revision zero; a restored zero cursor reuses that score.
    fn before_backward(study: &ByteCorpusStudy, start: usize, cursor: usize, fresh: bool) -> Self {
        let backwards = cursor - start;
        let evaluations = usize::from(fresh)
            + (start + 1..=cursor)
                .filter(|&r| study.evaluation_boundary(r))
                .count();
        let training = backwards + 1;
        Self {
            submitted_forward: (training + evaluations * study.request.validation_batches.len())
                .to_string(),
            submitted_backwards_at_capture: backwards.to_string(),
            // Validation reuses the last binding until the next model update.
            graph_parameter_revision: training.to_string(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    schema: String,
    value_encoding: String,
    counter_encoding: String,
    diagnostic_only: bool,
    release_ready: bool,
    parameter_revision: String,
    submitted_forward: String,
    captured_bytes: usize,
    model_parameter_shapes: Vec<Vec<usize>>,
    direct_model_slots: Vec<usize>,
    graphs: Vec<Graph>,
}

struct ForwardObservation<'a> {
    selected: Selection<'a>,
    case: &'a Case,
    reported_ce: Option<f32>,
    capture: Capture,
    counts: ExecutionCounts,
}

#[derive(Deserialize)]
struct Graph {
    name: String,
    model_slots: Vec<usize>,
    diagnostic: Binding,
}

#[derive(Deserialize)]
struct Binding {
    input_generation: String,
    submitted_forward: String,
    parameter_revision: String,
    submitted_backwards_at_capture: String,
    parameter_shapes: Vec<Vec<usize>>,
    parameter_bits: Vec<Vec<u32>>,
    activation_shapes: Vec<Vec<usize>>,
    activation_bits: Vec<Vec<u32>>,
    forward_flags: Vec<u32>,
    prediction_flags: u32,
}

impl Binding {
    // Never infer batch, sequence or stage identity from a flat word count.
    // A nonfinite word is still diagnostic evidence, not a structural error.
    fn matches_activations(&self, layouts: &[NdLayout]) -> bool {
        self.forward_flags.len() == layouts.len() + 3
            && self
                .activation_shapes
                .iter()
                .map(Vec::as_slice)
                .eq(layouts.iter().map(NdLayout::shape))
            && self
                .activation_bits
                .iter()
                .map(Vec::len)
                .eq(layouts.iter().map(NdLayout::len))
    }
}

struct ExpectedGraph {
    name: String,
    slots: std::ops::Range<usize>,
    router: Option<usize>,
}

fn roster(layout: &ByteDecoderParameterLayout) -> (Vec<usize>, Vec<ExpectedGraph>) {
    let mut direct = vec![layout.token_embedding(), layout.position_embedding()];
    let mut graphs = Vec::new();
    let mut add = |name, slots, router| {
        graphs.push(ExpectedGraph {
            name,
            slots,
            router,
        })
    };
    if let Some(g) = layout.geometry() {
        add("geometry.projection".into(), g.projection(), None);
        direct.extend([g.raw_decay(), g.raw_phase()]);
        direct.extend(g.raw_gains());
        if let Some(routers) = g.mixture_logits() {
            if g.query_projections().is_empty() {
                direct.extend(routers);
            } else {
                for (i, (projection, router)) in
                    g.query_projections().iter().zip(routers).enumerate()
                {
                    add(
                        format!("geometry.query.{i}"),
                        projection.clone(),
                        Some(router),
                    );
                }
            }
        }
    }
    // Study plans always have a two-parameter pre-norm, fused QKV and output.
    // The remaining feed range includes the optional Topos gate.
    for (i, block) in layout.blocks().iter().enumerate() {
        let p = block.start;
        add(format!("block.{i}.pre"), p..p + 2, None);
        add(format!("block.{i}.attention.qkv"), p + 2..p + 4, None);
        add(format!("block.{i}.attention.output"), p + 4..p + 6, None);
        add(format!("block.{i}.feed_forward"), p + 6..block.end, None);
    }
    add("head".into(), layout.head(), None);
    (direct, graphs)
}

// Compact v1 uses at most ten decimal digits and a separator per u32. A
// validated study has <= 22 graphs (4 per block, 4 routers, projection, head).
// Reserve 4 KiB each for fixed names, counters, slots, <= 7 parameter and <= 5
// activation shapes of rank <= 3, plus 40 KiB for the header and model shapes.
// No caller-provided text (including the case name) appears in this wire.
const CAPTURE_METADATA_BYTES: usize = 128 * 1024;
const JSON_BYTES_PER_WORD: usize = 11;

fn portable_capture_bytes(words: usize) -> Result<usize> {
    let payload = ByteCorpusStudy::FORWARD_COMPARISON_MAX_JSON_BYTES - CAPTURE_METADATA_BYTES;
    if words == 0 || words > payload / JSON_BYTES_PER_WORD {
        return Err("cannot guarantee a forward comparison capture within 16 MiB".into());
    }
    Ok(words * size_of::<u32>())
}

impl ByteCorpusStudy {
    /// Admission limit on the actual capture file, independent of GPU staging.
    pub const FORWARD_COMPARISON_MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

    /// Return the raw staging budget for one case without acquiring a device.
    /// Reject if the worst-case compact v1 capture cannot be guaranteed to fit
    /// the comparison reader. This does not bound the outcome or checkpoint,
    /// validate the update cursor, or impose a new limit on existing captures.
    pub fn forward_comparison_capture_bytes(&self, case_name: &str) -> Result<usize> {
        let case = self
            .request
            .cases
            .iter()
            .find(|case| case.name == case_name)
            .ok_or("unknown forward comparison case")?;
        let model = plan(&self.request.config, case)?;
        portable_capture_bytes(model.diagnostic_graph_layout()?.words)
    }

    /// CPU-only, raw binary32 comparison of graph bindings before update N
    /// against an all-case reference checkpoint at N-1. Pass original files
    /// from save_observation and an independently retained observation SHA-256.
    /// Also partition bound words by equality with the request's initial values.
    /// Matching initialization does not prove a stale binding.
    /// Checks the embedded report's digest and history, not final weights or activations.
    /// A same-cursor reference need not have been used by the observed run.
    pub fn compare_forward_parameters(
        &self,
        checkpoint: &ByteCorpusStudyCheckpoint,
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
            Some(checkpoint),
        )?;
        let selected = &observation.selected;
        let cursor = checkpoint.completed_updates();
        if cursor.checked_add(1) != Some(selected.requested_before_update) {
            return Err("forward observation is not at the next study update".into());
        }
        let reference = digest(checkpoint.to_json()?.as_bytes());
        let relation = match &selected.resume_checkpoint_json_sha256 {
            Value::Null => "same_cursor_reference",
            Value::String(hash) if hash != &reference && selected.start_after_update < cursor => {
                "same_cursor_reference"
            }
            Value::String(hash) if hash == &reference && selected.start_after_update == cursor => {
                "immediate_resume_input"
            }
            _ => return Err("forward observation resume identity differs".into()),
        };
        let model = self.case_checkpoint(checkpoint, &selected.case)?;
        observation.validate_graphs(model.plan())?;
        let values = model.parameter_values_in_order()?;
        let comparison = observation.capture.compare(observation.case, &values)?;
        Ok(json!({
            "schema": "spiraltorch.byte_forward_parameter_comparison.v1",
            "observation_sha256": expected_sha256, "request_sha256": self.request_sha256(),
            "reference_checkpoint_json_sha256": reference, "reference_relation": relation,
            "case": selected.case, "before_update": selected.requested_before_update,
            "execution_counts": observation.counts,
            "run_status": selected.status, "direct_model_slots_not_compared":observation.capture.direct_model_slots,
            "guarded_graphs": observation.capture.guarded_graphs(), "words_compared": comparison.words,
            "word_differences": comparison.differences, "mismatches": comparison.mismatches,
            "initial_word_counts": comparison.initial_word_counts,
            "scope":"Raw bound parameter words only. Not owner, optimizer, activation or run equivalence.",
            "release_ready":false
        }).to_string())
    }

    fn forward_observation<'a>(
        &'a self,
        observation_json: &[u8],
        expected_sha256: &str,
        outcome_json: &'a [u8],
        capture_json: &[u8],
        reference: Option<&ByteCorpusStudyCheckpoint>,
    ) -> Result<ForwardObservation<'a>> {
        if observation_json.len() > 1024
            || outcome_json.len() > BYTE_CORPUS_STUDY_MAX_BYTES
            || capture_json.len() > Self::FORWARD_COMPARISON_MAX_JSON_BYTES
            || digest(observation_json) != expected_sha256
        {
            return Err("forward observation pin or size differs".into());
        }
        let receipt: Receipt = serde_json::from_slice(observation_json)?;
        if receipt.schema != "spiraltorch.byte_forward_files.v1"
            || receipt.files.outcome != digest(outcome_json)
            || receipt.files.capture != digest(capture_json)
        {
            return Err("forward observation files differ".into());
        }
        let selected: Selection<'_> = serde_json::from_slice(outcome_json)?;
        if selected.schema != "spiraltorch.byte_forward_graph_diagnostic.v1"
            || selected.boundary != "after_forward_and_loss_submission_before_backward"
            || selected.request_sha256 != self.request_sha256()
            || selected.capture_status != "copies_submitted"
            || selected.release_ready
            || selected.resume_checkpoint_hash_encoding != "ByteCorpusStudyCheckpoint::to_json"
            || selected.start_after_update >= selected.requested_before_update
            || selected.requested_before_update > self.total_updates()
        {
            return Err("forward observation is not at the next study update".into());
        }
        let cursor = selected.requested_before_update - 1;
        let reported_ce =
            selected.check_report(self, receipt.files.report.as_deref(), reference)?;
        match &selected.resume_checkpoint_json_sha256 {
            Value::Null if selected.start_after_update == 0 => (),
            Value::String(hash) if is_digest(hash) => (),
            _ => return Err("forward observation resume identity differs".into()),
        }
        let case = self
            .request
            .cases
            .iter()
            .find(|c| c.name == selected.case)
            .ok_or("unknown forward observation case")?;
        let capture: Capture = serde_json::from_slice(capture_json)?;
        let counts = ExecutionCounts::before_backward(
            self,
            selected.start_after_update,
            cursor,
            selected.resume_checkpoint_json_sha256.is_null(),
        );
        if capture.submitted_forward != counts.submitted_forward {
            return Err("forward submission differs from study schedule".into());
        }
        Ok(ForwardObservation {
            selected,
            case,
            reported_ce,
            capture,
            counts,
        })
    }
}

impl ForwardObservation<'_> {
    fn validate_graphs(&self, model: &ByteDecoderPlan) -> Result<()> {
        let capture = &self.capture;
        let selected = &self.selected;
        let case = self.case;
        let cursor = selected.requested_before_update - 1;
        let (direct, graphs) = roster(model.parameter_layout());
        if capture.schema != "spiraltorch.byte_decoder_graph_diagnostic.v1"
            || capture.value_encoding != "f32_raw_u32_bits"
            || capture.counter_encoding != "u64_decimal_strings"
            || !capture.diagnostic_only
            || capture.release_ready
            || capture.parameter_revision != cursor.to_string()
            || capture.captured_bytes == 0
            || capture.captured_bytes > selected.max_capture_bytes
            || selected.max_capture_bytes > BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES
            || capture.graphs.len() > BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS
            || capture.graphs.len() != graphs.len()
            || capture.direct_model_slots != direct
            || !capture
                .model_parameter_shapes
                .iter()
                .eq(case.parameters.iter().map(|p| &p.shape))
        {
            return Err("forward capture layout, revision or encoding differs".into());
        }

        let layout = model.diagnostic_graph_layout()?;
        if layout.words.checked_mul(size_of::<u32>()) != Some(capture.captured_bytes)
            || layout.activations.len() != capture.graphs.len()
        {
            return Err("forward capture byte count or graph count differs".into());
        }
        for (graph, expected) in capture.graphs.iter().zip(&layout.activations) {
            if !graph.diagnostic.matches_activations(expected) {
                return Err("forward activation layout or guards differ".into());
            }
        }
        capture.validate_bindings(case, graphs, &self.counts)
    }
}

#[derive(Default)]
struct Comparison {
    mismatches: Vec<Value>,
    initial_word_counts: Vec<InitialWordCounts>,
    words: usize,
    differences: usize,
}

// Equality classes, not an attribution of which copy (if any) is wrong.
#[derive(Default, Serialize)]
struct InitialWordCounts {
    model_slot: usize,
    all_equal: usize,
    only_initial_differs: usize,
    only_reference_differs: usize,
    only_bound_differs: usize,
    all_distinct: usize,
}

impl InitialWordCounts {
    fn observe(&mut self, initial: u32, reference: u32, bound: u32) {
        if reference == bound {
            if initial == bound {
                self.all_equal += 1;
            } else {
                self.only_initial_differs += 1;
            }
        } else if initial == bound {
            self.only_reference_differs += 1;
        } else if initial == reference {
            self.only_bound_differs += 1;
        } else {
            self.all_distinct += 1;
        }
    }
}

impl Capture {
    fn validate_bindings(
        &self,
        case: &Case,
        graphs: Vec<ExpectedGraph>,
        counts: &ExecutionCounts,
    ) -> Result<()> {
        for (graph, expected) in self.graphs.iter().zip(graphs) {
            let d = &graph.diagnostic;
            if d.input_generation != counts.submitted_forward
                || d.submitted_forward != counts.submitted_forward
                || d.submitted_backwards_at_capture != counts.submitted_backwards_at_capture
                || d.parameter_revision != counts.graph_parameter_revision
            {
                return Err(format!("forward graph counters differ at {}", expected.name).into());
            }
            if graph.name != expected.name
                || !expected
                    .slots
                    .chain(expected.router)
                    .eq(graph.model_slots.iter().copied())
                || d.parameter_shapes.len() != graph.model_slots.len()
                || d.parameter_bits.len() != graph.model_slots.len()
            {
                return Err("forward graph binding differs".into());
            }
            for (i, &slot) in graph.model_slots.iter().enumerate() {
                let parameter = case.parameters.get(slot).ok_or("missing owner slot")?;
                let len = parameter.values.len();
                let actual = &d.parameter_bits[i];
                // Only the appended query router changes rank on binding.
                let shape_ok = if expected.router == Some(slot) {
                    parameter.shape.len() == 2 && d.parameter_shapes[i] == [len]
                } else {
                    d.parameter_shapes[i] == parameter.shape
                };
                if !shape_ok || actual.len() != len {
                    return Err("forward graph parameter shape or length differs".into());
                }
            }
        }
        Ok(())
    }

    fn guarded_graphs(&self) -> Vec<&str> {
        self.graphs
            .iter()
            .filter_map(|graph| {
                let d = &graph.diagnostic;
                (d.prediction_flags != 0 || d.forward_flags.iter().any(|&x| x != 0))
                    .then_some(graph.name.as_str())
            })
            .collect()
    }

    fn compare(&self, case: &Case, values: &[Vec<f32>]) -> Result<Comparison> {
        if values.len() != case.parameters.len() {
            return Err("checkpoint owner layout differs".into());
        }
        let mut result = Comparison::default();
        for graph in &self.graphs {
            for (&slot, actual) in graph
                .model_slots
                .iter()
                .zip(&graph.diagnostic.parameter_bits)
            {
                let saved = values.get(slot).ok_or("missing owner slot")?;
                let parameter = &case.parameters[slot];
                if actual.len() != saved.len() || parameter.values.len() != saved.len() {
                    return Err("forward graph parameter shape or length differs".into());
                }
                result.words += saved.len();
                let mut counts = InitialWordCounts {
                    model_slot: slot,
                    ..Default::default()
                };
                let mut first = None;
                let mut count = 0;
                let mut signs = 0;
                for (index, (&x, &y)) in saved.iter().zip(actual).enumerate() {
                    let bits = x.to_bits();
                    counts.observe(parameter.values[index].to_bits(), bits, y);
                    if bits != y {
                        count += 1;
                        if (bits | y) == 0x8000_0000 {
                            signs += 1;
                        }
                        first.get_or_insert(index);
                    }
                }
                result.initial_word_counts.push(counts);
                if count != 0 {
                    result.differences += count;
                    result
                        .mismatches
                        .push(json!({"graph":graph.name,"model_slot":slot,
                        "parameter":parameter.name,"word_differences":count,
                        "first_flat_index":first,"signed_zero_only":signs}));
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
