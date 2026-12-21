//! CPU-only comparison of validated study boundaries, not execution evidence.
use super::*;

#[derive(Default, Serialize)]
struct Words {
    compared: usize,
    differing: usize,
    first: Option<Value>,
}

impl Words {
    // Keep the field names of the original split-resume failure summary.
    fn history(self) -> Value {
        json!({"compared":self.compared, "different":self.differing, "first":self.first})
    }

    fn observe(&mut self, a: f32, b: f32, location: impl FnOnce() -> Value) {
        self.compared += 1;
        if a.to_bits() != b.to_bits() {
            self.differing += 1;
            self.first.get_or_insert_with(location);
        }
    }

    fn tensor(&mut self, case: usize, parameter: usize, a: &[f32], b: &[f32]) -> Result<()> {
        if a.len() != b.len() {
            return Err("checkpoint tensor lengths differ".into());
        }
        for (word, (&left, &right)) in a.iter().zip(b).enumerate() {
            self.observe(
                left,
                right,
                || json!({"case_index":case, "parameter_index":parameter, "word_index":word}),
            );
        }
        Ok(())
    }
}

impl ByteCorpusStudy {
    /// Compare all cases at the same cursor in request order, without a device.
    /// Returns JSON with binary32 difference counts and the first location in
    /// each group. Indices are zero-based; revisions are the recorded revisions.
    /// Invalid clocks, topology, frozen values or histories are errors, not
    /// differences. Equal state does not imply identical serialized input bytes
    /// or identical execution. Keep any existing byte-for-byte gate separately.
    pub fn compare_checkpoints(
        &self,
        left: &ByteCorpusStudyCheckpoint,
        right: &ByteCorpusStudyCheckpoint,
    ) -> Result<String> {
        Ok(self.checkpoint_comparison(left, right)?.to_string())
    }

    /// Compare the actual restart input with both complete histories, then the
    /// two suffixes and terminal states. All three handles are request-bound.
    /// The resumed prefix is copied history, not a second execution. Matching
    /// losses do not attest to matching intermediate weights or raw JSON bytes.
    /// Only a terminal saved cursor has a directly comparable resumed model;
    /// `saved_vs_resumed_terminal` is null for all other cursors.
    pub fn compare_resume_checkpoints(
        &self,
        saved: &ByteCorpusStudyCheckpoint,
        full: &ByteCorpusStudyCheckpoint,
        resumed: &ByteCorpusStudyCheckpoint,
    ) -> Result<String> {
        let total = self.total_updates();
        if full.completed_updates() != total || resumed.completed_updates() != total {
            return Err("resume comparison requires two terminal checkpoints".into());
        }
        let cursor = saved.completed_updates();
        let saved_vs_resumed_terminal = if cursor == total {
            Some(self.checkpoint_comparison(saved, resumed)?)
        } else {
            drop(self.checked_models(saved)?);
            None
        };
        let terminal = self.checkpoint_comparison(full, resumed)?;
        let mut saved_vs_full = Words::default();
        let mut saved_vs_resumed = Words::default();
        let mut after_cursor = Words::default();
        let mut evaluation = 0;
        // Order by logical revision, not case or dispatch order. At each
        // revision training loss precedes post-update validation for all cases.
        for revision in 0..=total {
            let mut compare = |case: usize, batch: Option<usize>| {
                let loss = |checkpoint: &ByteCorpusStudyCheckpoint| {
                    let c = &checkpoint.cases[case];
                    match batch {
                        None => c.training[revision - 1].ce,
                        Some(i) => c.validation[evaluation].batch_losses[i],
                    }
                };
                let position = || match batch {
                    None => json!({"revision":revision, "case":case, "metric":"training_ce"}),
                    Some(i) => {
                        json!({"revision":revision, "case":case, "metric":"validation_ce", "batch":i})
                    }
                };
                if revision <= cursor {
                    let original = loss(saved);
                    saved_vs_full.observe(original, loss(full), position);
                    saved_vs_resumed.observe(original, loss(resumed), position);
                } else {
                    after_cursor.observe(loss(full), loss(resumed), position);
                }
            };
            if revision > 0 {
                for case in 0..full.cases.len() {
                    compare(case, None);
                }
            }
            if self.evaluation_boundary(revision) {
                for case in 0..full.cases.len() {
                    for batch in 0..self.request.validation_batches.len() {
                        compare(case, Some(batch));
                    }
                }
                evaluation += 1;
            }
        }
        Ok(json!({
            "schema":"spiraltorch.byte_corpus.resume_comparison.v1",
            "checkpoint_loss_history":{
                "status":"compared", "cursor":cursor,
                "saved_vs_full":saved_vs_full.history(),
                "saved_vs_resumed":saved_vs_resumed.history(),
                "after_cursor":after_cursor.history(),
                "terminal_model_json_differences":terminal["model_json_differences"],
            },
            "terminal":terminal,
            "saved_vs_resumed_terminal":saved_vs_resumed_terminal,
        })
        .to_string())
    }

    fn checkpoint_comparison(
        &self,
        left: &ByteCorpusStudyCheckpoint,
        right: &ByteCorpusStudyCheckpoint,
    ) -> Result<Value> {
        if left.completed_updates != right.completed_updates {
            return Err("checkpoint comparison requires the same cursor".into());
        }
        // Both passes bind the full roster, history shapes, parameter order,
        // optimizer configuration and every slot clock before reporting a diff.
        let left_models = self.checked_models(left)?;
        let right_models = self.checked_models(right)?;
        let mut training = Words::default();
        let mut validation = Words::default();
        let mut backbone = Words::default();
        let mut geometry = Words::default();
        let mut adamw_first = Words::default();
        let mut adamw_second = Words::default();
        let mut model_json_differences = 0;
        for (i, (a, b)) in left_models.into_iter().zip(right_models).enumerate() {
            let (l, r) = (&left.cases[i], &right.cases[i]);
            if l.model_json != r.model_json {
                model_json_differences += 1;
            }
            for (x, y) in l.training.iter().zip(&r.training) {
                training.observe(x.ce, y.ce, || json!({"case_index":i,"revision":x.revision}));
            }
            for (x, y) in l.validation.iter().zip(&r.validation) {
                for (batch, (&u, &v)) in x.batch_losses.iter().zip(&y.batch_losses).enumerate() {
                    validation.observe(
                        u,
                        v,
                        || json!({"case_index":i,"revision":x.revision,"batch_index":batch}),
                    );
                }
            }
            let params = &self.request.cases[i].parameters;
            let x = a.parameter_values_in_order()?;
            let y = b.parameter_values_in_order()?;
            if x.len() != params.len() || y.len() != params.len() {
                return Err("checkpoint parameter count differs from study".into());
            }
            for (p, param) in params.iter().enumerate() {
                let group = if param.name.starts_with("geometry.") {
                    &mut geometry
                } else {
                    &mut backbone
                };
                group.tensor(i, p, &x[p], &y[p])?;
            }
            if let (Some(x), Some(y)) = (a.adamw_state(), b.adamw_state()) {
                for (p, (u, v)) in x.slots.iter().zip(&y.slots).enumerate() {
                    adamw_first.tensor(i, p, &u.first, &v.first)?;
                    adamw_second.tensor(i, p, &u.second, &v.second)?;
                }
            }
        }
        let equal = [
            &training,
            &validation,
            &backbone,
            &geometry,
            &adamw_first,
            &adamw_second,
        ]
        .iter()
        .all(|group| group.differing == 0);
        Ok(json!({
            "schema":"spiraltorch.byte_corpus.checkpoint_comparison.v1",
            "completed_updates":left.completed_updates, "cases":left.cases.len(),
            "state_bits_equal":equal, "model_json_differences":model_json_differences,
            "training":training, "validation":validation,
            "backbone":backbone, "geometry":geometry,
            "adamw_first":adamw_first, "adamw_second":adamw_second,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::byte_study::tests::{fixture, saved};

    #[test]
    fn resume_history_separates_prefix_copy_from_later_drift_in_revision_order() {
        let mut request = fixture();
        request["train_batches"] = json!([[[0, 0]], [[0, 2]], [[0, 0]]]);
        request["validation_batches"] = json!([[[0, 0]], [[0, 0]]]);
        let study = ByteCorpusStudy::from_json(request.to_string().as_bytes()).unwrap();
        let mut first = saved(&study, 1);
        let mut full = saved(&study, 3);
        let mut resumed = full.clone();
        first.cases[1].validation[0].batch_losses[1] = 0.;
        full.cases[1].validation[0].batch_losses[1] = 0.;
        resumed.cases[1].validation[0].batch_losses[1] = -0.;
        full.cases[0].training[0].ce = 1.;
        resumed.cases[0].training[2].ce = 2.;
        resumed.cases[0].validation[1].batch_losses[0] = 3.;
        resumed.cases[1].training[1].ce = 4.;
        let diff: Value = serde_json::from_str(
            &study
                .compare_resume_checkpoints(&first, &full, &resumed)
                .unwrap(),
        )
        .unwrap();
        let history = &diff["checkpoint_loss_history"];
        assert_eq!(
            history["saved_vs_full"],
            json!({"compared":6,"different":1,
            "first":{"case":0,"revision":1,"metric":"training_ce"}})
        );
        assert_eq!(
            history["saved_vs_resumed"],
            json!({"compared":6,"different":1,
            "first":{"case":1,"revision":0,"metric":"validation_ce","batch":1}})
        );
        assert_eq!(
            history["after_cursor"],
            json!({"compared":12,"different":3,
            "first":{"case":1,"revision":2,"metric":"training_ce"}})
        );
        assert_eq!(diff["terminal"]["training"]["differing"], 3);
        assert_eq!(diff["terminal"]["validation"]["differing"], 2);
    }

    #[test]
    fn resume_history_binds_all_three_owners_even_at_zero_and_final_cursors() {
        let study = ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap();
        let full = saved(&study, 2);
        for cursor in 0..=2 {
            let mut partial = saved(&study, cursor);
            let diff: Value = serde_json::from_str(
                &study
                    .compare_resume_checkpoints(&partial, &full, &full)
                    .unwrap(),
            )
            .unwrap();
            let history = &diff["checkpoint_loss_history"];
            let prefix = [2, 4, 8][cursor];
            assert_eq!(history["saved_vs_full"]["compared"], prefix);
            assert_eq!(history["saved_vs_resumed"]["compared"], prefix);
            assert_eq!(history["after_cursor"]["compared"], 8 - prefix);
            assert!(history["after_cursor"]["first"].is_null());
            assert_eq!(diff["terminal"]["state_bits_equal"], true);
            if cursor == 2 {
                assert_eq!(diff["saved_vs_resumed_terminal"]["state_bits_equal"], true);
                let mut model: Value = serde_json::from_str(&partial.cases[0].model_json).unwrap();
                let word = &mut model["model"]["token"]["values"][0];
                *word = json!(word.as_f64().unwrap() + 1.);
                partial.cases[0].model_json = model.to_string();
                let changed: Value = serde_json::from_str(
                    &study
                        .compare_resume_checkpoints(&partial, &full, &full)
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(changed["terminal"]["state_bits_equal"], true);
                assert_eq!(
                    changed["saved_vs_resumed_terminal"]["state_bits_equal"],
                    false
                );
                assert_eq!(
                    changed["saved_vs_resumed_terminal"]["backbone"]["differing"],
                    1
                );
            } else {
                assert!(diff["saved_vs_resumed_terminal"].is_null());
            }
            partial.cases[1].model_json.clear();
            assert!(study
                .compare_resume_checkpoints(&partial, &full, &full)
                .is_err());
        }
        let first = saved(&study, 1);
        assert!(study
            .compare_resume_checkpoints(&first, &first, &full)
            .is_err());
        assert!(study
            .compare_resume_checkpoints(&first, &full, &first)
            .is_err());
        let mut foreign = full.clone();
        foreign.request_sha256.clear();
        assert!(study
            .compare_resume_checkpoints(&foreign, &full, &full)
            .is_err());
        assert!(study
            .compare_resume_checkpoints(&first, &foreign, &full)
            .is_err());
        assert!(study
            .compare_resume_checkpoints(&first, &full, &foreign)
            .is_err());
    }

    #[test]
    fn checkpoint_losses_keep_signed_zero_and_reject_erased_decimals() {
        let study = ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap();
        let mut original = saved(&study, 1);
        original.cases[1].training[0].ce = 0.;
        original.cases[1].validation[0].batch_losses[0] = 0.;
        let mut template = serde_json::to_value(&original).unwrap();
        for training in [true, false] {
            let case = &mut template["cases"][1];
            if training {
                case["training"][0]["ce"] = json!("replace");
            } else {
                case["validation"][0]["batch_losses"][0] = json!("replace");
            }
            let text = template.to_string();
            let read = |literal: &str| {
                study.checkpoint_from_json(text.replace("\"replace\"", literal).as_bytes())
            };
            for bad in [
                "1e-50", "-1e-50", "1e-400", "-1E-500", "1e39", "-0.1", "null", "\"0\"",
            ] {
                assert!(read(bad).is_err(), "training={training}, accepted {bad}");
            }
            for (literal, bits) in [
                ("0e-500", 0),
                ("-0", (-0.0_f32).to_bits()),
                ("-0.00E-500", (-0.0_f32).to_bits()),
                ("1.401298464324817e-45", 1),
                ("1.000000059604644775390626", 1_f32.to_bits() + 1),
            ] {
                let cp = read(literal).unwrap();
                let restored = study
                    .checkpoint_from_json(cp.to_json().unwrap().as_bytes())
                    .unwrap();
                let case = &restored.cases[1];
                let value = if training {
                    case.training[0].ce
                } else {
                    case.validation[0].batch_losses[0]
                };
                assert_eq!(value.to_bits(), bits, "{literal}");
                let diff: Value =
                    serde_json::from_str(&study.compare_checkpoints(&original, &restored).unwrap())
                        .unwrap();
                assert_eq!(diff["state_bits_equal"], bits == 0);
            }
            template = serde_json::to_value(&original).unwrap();
        }
    }

    #[test]
    fn compare_only_at_one_request_boundary_and_distinguish_encoding() {
        let raw = fixture().to_string();
        let study = ByteCorpusStudy::from_json(raw.as_bytes()).unwrap();
        let left = saved(&study, 1);
        let mut right = left.clone();
        right.cases[0].model_json.push(' ');
        let report: Value =
            serde_json::from_str(&study.compare_checkpoints(&left, &right).unwrap()).unwrap();
        assert_eq!(report["state_bits_equal"], true);
        assert_eq!(report["model_json_differences"], 1);
        assert_eq!(report["adamw_first"]["compared"], 0);
        assert_eq!(report["adamw_second"]["compared"], 0);
        assert!(report["geometry"]["first"].is_null());
        assert!(study.compare_checkpoints(&left, &saved(&study, 2)).is_err());
        let other = ByteCorpusStudy::from_json(format!("{raw} ").as_bytes()).unwrap();
        let foreign = saved(&other, 1);
        assert!(study.compare_checkpoints(&foreign, &right).is_err());
        assert!(study.compare_checkpoints(&left, &foreign).is_err());
    }
}
