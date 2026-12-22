//! Explicit diagnostics, separate from normal learning and release acceptance.
#[cfg(any(feature = "wgpu", test))]
use super::forward_diagnostic::ForwardCapture;
use super::*;
#[cfg(feature = "wgpu")]
use crate::resident::ByteDecoderCheckpointHandles;

/// The original study outcome and a separately readable diagnostic boundary.
/// Save the outcome before consuming the handles: copying/mapping can fail.
/// Neither handle retention nor this record establishes update acceptance.
#[cfg(feature = "wgpu")]
pub struct ByteCorpusBoundaryObservation {
    pub run_outcome: Value,
    pub boundary: Option<ByteDecoderCheckpointHandles>,
}

/// The all-case terminal checkpoint and one independently readable, earlier
/// model owner. A diagnostic error must not discard a successful advance.
#[cfg(feature = "wgpu")]
pub struct ByteCorpusBoundarySegmentObservation {
    pub observation: ByteCorpusBoundaryObservation,
    pub checkpoint: Option<ByteCorpusStudyCheckpoint>,
}

impl ByteCorpusStudy {
    /// Preflight a fresh, full advance without running a split reference first.
    /// Select the forward *following* at least one accepted training update.
    pub fn validate_retained_advance(&self, case_name: &str, before_update: usize) -> Result<()> {
        if !(2..=self.total_updates()).contains(&before_update) {
            return Err(
                "retained advance requires an update after the first within the study".into(),
            );
        }
        if !self.request.cases.iter().any(|case| case.name == case_name) {
            return Err("unknown retained advance case".into());
        }
        self.validate_segment(None, self.total_updates())
    }

    /// As in `advance(runtime, None, total_updates)`, run all cases to the end.
    /// Retain the selected owner's weights and optimizer at N-1 only after
    /// submitting N's forward and loss, before backward. Do not submit any
    /// diagnostic GPU copies or waits. Host work and lifetimes still change.
    /// Save the outcome and terminal checkpoint before reading the handles.
    #[cfg(feature = "wgpu")]
    pub async fn advance_with_retained_boundary(
        &self,
        runtime: WgpuRuntime,
        case_name: &str,
        before_update: usize,
    ) -> Result<ByteCorpusBoundarySegmentObservation> {
        self.validate_retained_advance(case_name, before_update)?;
        let mut capture = ForwardCapture::NotReached;
        let result = self
            .execute(
                runtime,
                None,
                self.total_updates(),
                StudyOutput::Checkpoint,
                None::<UpdateObserverFn>,
                Some(
                    |name: &str,
                     update,
                     model: &ResidentByteDecoder,
                     tape: &ResidentByteDecoderForward| {
                        capture.observe(name, update, (case_name, before_update), || {
                            if tape.parameter_revision() != (before_update - 1) as u64 {
                                return Err("unexpected retained forward owner revision".into());
                            }
                            Ok(model.retain_checkpoint()?)
                        })
                    },
                ),
            )
            .await;
        let (report, checkpoint) = match result {
            Ok((report, checkpoint)) => (Ok(report), checkpoint),
            Err(error) => (Err(error), None),
        };
        let run_outcome = self.retained_advance_outcome(
            case_name,
            before_update,
            report,
            checkpoint.as_ref(),
            &capture,
        )?;
        Ok(ByteCorpusBoundarySegmentObservation {
            observation: ByteCorpusBoundaryObservation {
                run_outcome,
                boundary: capture.into_snapshot(),
            },
            checkpoint,
        })
    }

    #[cfg(any(feature = "wgpu", test))]
    fn retained_advance_outcome<T>(
        &self,
        case_name: &str,
        before_update: usize,
        report: Result<Value>,
        checkpoint: Option<&ByteCorpusStudyCheckpoint>,
        capture: &ForwardCapture<T>,
    ) -> Result<Value> {
        let mut outcome = self.retained_boundary_outcome(
            case_name,
            before_update - 1,
            report,
            matches!(capture, ForwardCapture::Captured(_)),
        );
        outcome["schema"] = json!("spiraltorch.byte_retained_advance.v1");
        outcome["boundary"] = json!("after_forward_and_loss_submission_before_backward");
        outcome["requested_before_update"] = json!(before_update);
        outcome["start_after_update"] = json!(0);
        outcome["capture_status"] = match capture {
            ForwardCapture::NotReached => json!("not_reached"),
            ForwardCapture::Captured(_) => json!("retained"),
            ForwardCapture::Failed(error) => {
                outcome["diagnostic_error"] = json!(error);
                json!("error")
            }
        };
        self.bind_diagnostic_segment(&mut outcome, self.total_updates(), checkpoint)?;
        Ok(outcome)
    }

    /// CPU-only preflight for a single update-1 diagnostic. The reference is
    /// validated against this entire request, not used to initialize the run.
    pub fn validate_retained_boundary_reference(
        &self,
        first: &ByteCorpusStudyCheckpoint,
        case_name: &str,
    ) -> Result<()> {
        if self.total_updates() < 2 || first.completed_updates() != 1 {
            return Err("requires at least two updates and an update-1 reference".into());
        }
        self.validate_segment(None, self.total_updates())?;
        self.case_checkpoint(first, case_name)?;
        Ok(())
    }

    /// Run all cases in order, retaining one first-update boundary in this
    /// process. No diagnostic GPU copy/map is submitted by this method.
    ///
    /// Validation errors return Err before execution. Once execution starts,
    /// ordinary study errors are retained in `run_outcome`, independently of
    /// boundary availability. Save that outcome before `boundary.snapshot()`.
    /// Resource lifetimes and host work change; this is not an unperturbed run.
    #[cfg(feature = "wgpu")]
    pub async fn run_with_retained_boundary(
        &self,
        runtime: WgpuRuntime,
        first: &ByteCorpusStudyCheckpoint,
        case_name: &str,
    ) -> Result<ByteCorpusBoundaryObservation> {
        self.validate_retained_boundary_reference(first, case_name)?;
        let mut boundary = None;
        let result = self
            .run_with_update_observer(runtime, |name, step, model| {
                if name == case_name && step == 1 {
                    if boundary.is_some() {
                        return Err("diagnostic boundary was already retained".into());
                    }
                    boundary = Some(model.retain_checkpoint()?);
                }
                Ok(())
            })
            .await;
        let run_outcome = self.retained_boundary_outcome(case_name, 1, result, boundary.is_some());
        Ok(ByteCorpusBoundaryObservation {
            run_outcome,
            boundary,
        })
    }

    #[cfg(any(feature = "wgpu", test))]
    fn retained_boundary_outcome(
        &self,
        case_name: &str,
        after_update: usize,
        result: Result<Value>,
        captured: bool,
    ) -> Value {
        let mut outcome = json!({
            "schema": "spiraltorch.byte_retained_boundary.v1",
            "request_sha256": self.request_sha256(),
            "case": case_name,
            "requested_capture_after_update": after_update,
            "capture_mode": "retained",
            "boundary_captured": captured,
            "boundary_read_policy": "explicit_after_run_returns",
            "release_ready": false,
            "scope": "Instrumented observation: handle retention changes host work and \
                resource lifetimes. No repair, determinism or release claim."
        });
        match result {
            Ok(report) => {
                outcome["status"] = json!("completed");
                outcome["all_cases_completed"] = json!(true);
                outcome["report"] = report;
            }
            Err(error) => {
                outcome["status"] = json!("error");
                outcome["all_cases_completed"] = json!(false);
                outcome["error"] = json!(error.to_string());
            }
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::byte_study::tests::{fixture, saved};

    fn study() -> ByteCorpusStudy {
        ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap()
    }

    #[test]
    fn retained_advance_needs_no_prior_study_and_keeps_failures_separate() {
        let st = study();
        st.validate_retained_advance("plain", 2).unwrap();
        for update in [0, 1, 3, usize::MAX] {
            assert!(st.validate_retained_advance("plain", update).is_err());
        }
        assert!(st.validate_retained_advance("unknown", 2).is_err());
        let mut capture = ForwardCapture::NotReached;
        for (name, step) in [("plain", 1), ("other", 2)] {
            capture
                .observe(name, step, ("plain", 2), || panic!("unselected"))
                .unwrap();
        }
        let failed = || Err("study failed".into());
        let early = st
            .retained_advance_outcome("plain", 2, failed(), None, &capture)
            .unwrap();
        assert_eq!(early["capture_status"], "not_reached");
        capture
            .observe("plain", 2, ("plain", 2), || Ok(42))
            .unwrap();
        let late = st
            .retained_advance_outcome("plain", 2, failed(), None, &capture)
            .unwrap();
        assert_eq!(late["schema"], "spiraltorch.byte_retained_advance.v1");
        assert_eq!(late["request_sha256"], st.request_sha256());
        assert_eq!(late["requested_before_update"], 2);
        assert_eq!(late["requested_capture_after_update"], 1);
        assert_eq!(late["status"], "error");
        assert_eq!(late["capture_status"], "retained");
        assert_eq!(late["boundary_captured"], true);
        assert_eq!(late["output_checkpoint_json_sha256"], Value::Null);
        assert_eq!(late["release_ready"], false);
        assert_eq!(capture.into_snapshot(), Some(42));

        let mut failed_capture = ForwardCapture::<()>::NotReached;
        failed_capture
            .observe("plain", 2, ("plain", 2), || Err("retention failed".into()))
            .unwrap();
        let complete = saved(&st, st.total_updates());
        let success = st
            .retained_advance_outcome(
                "plain",
                2,
                Ok(json!({"test":true})),
                Some(&complete),
                &failed_capture,
            )
            .unwrap();
        assert_eq!(success["status"], "completed");
        assert_eq!(success["report"]["test"], true);
        assert_eq!(success["boundary_captured"], false);
        assert_eq!(success["capture_status"], "error");
        assert_eq!(success["diagnostic_error"], "retention failed");
        assert_eq!(
            success["output_checkpoint_json_sha256"],
            format!(
                "{:x}",
                Sha256::digest(complete.to_json().unwrap().as_bytes())
            )
        );
        assert!(st
            .retained_advance_outcome(
                "plain",
                2,
                Ok(json!({})),
                Some(&saved(&st, 1)),
                &failed_capture,
            )
            .is_err());
        assert!(failed_capture.into_snapshot().is_none());
    }

    #[test]
    fn retained_boundary_preflight_is_request_case_and_cursor_bound() {
        let study = study();
        let first = saved(&study, 1);
        study
            .validate_retained_boundary_reference(&first, "plain")
            .unwrap();
        assert!(study
            .validate_retained_boundary_reference(&first, "missing")
            .is_err());
        for cursor in [0, 2] {
            assert!(study
                .validate_retained_boundary_reference(&saved(&study, cursor), "plain")
                .is_err());
        }
        let mut foreign = first.clone();
        foreign.request_sha256.push('0');
        assert!(study
            .validate_retained_boundary_reference(&foreign, "plain")
            .is_err());
        let mut corrupt_other_case = first;
        corrupt_other_case.cases[1].model_json = "{}".into();
        assert!(study
            .validate_retained_boundary_reference(&corrupt_other_case, "plain")
            .is_err());
        let mut one_update = fixture();
        one_update["train_batches"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        let short = ByteCorpusStudy::from_json(one_update.to_string().as_bytes()).unwrap();
        assert!(short
            .validate_retained_boundary_reference(&saved(&short, 1), "plain")
            .is_err());
    }

    #[test]
    fn study_outcome_is_independent_of_boundary_availability() {
        let study = study();
        for captured in [false, true] {
            let failed =
                study.retained_boundary_outcome("plain", 1, Err("study failed".into()), captured);
            assert_eq!(failed["status"], "error");
            assert_eq!(failed["error"], "study failed");
            assert_eq!(failed["all_cases_completed"], false);
            assert_eq!(failed["boundary_captured"], captured);
            assert_eq!(failed["release_ready"], false);
            assert!(failed.get("report").is_none());
            let report = json!({"synthetic": "outcome serialization test, not runtime evidence"});
            let completed =
                study.retained_boundary_outcome("plain", 1, Ok(report.clone()), captured);
            assert_eq!(completed["report"], report);
            assert_eq!(completed["status"], "completed");
            assert_eq!(completed["all_cases_completed"], true);
            assert_eq!(completed["boundary_captured"], captured);
            assert_eq!(completed["release_ready"], false);
            assert!(completed.get("error").is_none());
        }
    }
}
