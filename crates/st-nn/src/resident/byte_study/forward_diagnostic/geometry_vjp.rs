//! One accepted training VJP, before any evaluation reuses the selected model.
use super::*;
#[cfg(any(feature = "wgpu", test))]
use crate::resident::InferenceError;

/// Logical staging budget. The receipt's `captured_bytes` charges a validity
/// word per tensor, even when a shared guard is copied only once. It is not
/// a measurement of transferred bytes or JSON size.
pub const BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy)]
struct Layout {
    batch: usize,
    time: usize,
    width: usize,
    drive: usize,
}

impl Layout {
    fn new(c: &Config) -> Self {
        Self {
            batch: c.batch,
            time: c.steps,
            width: c.width,
            drive: c.geometry_cols,
        }
    }

    fn shapes(self) -> [Vec<usize>; 7] {
        let Self {
            batch: b,
            time: t,
            width: w,
            drive: d,
        } = self;
        [
            vec![b, t, w],
            vec![b, t, w],
            vec![b, t, d],
            vec![b, t, w],
            vec![w, d],
            vec![crate::resident::BYTE_LM_VOCAB, w],
            vec![t, w],
        ]
    }

    fn bytes(self, limit: usize) -> Result<usize> {
        let bytes = self.shapes().iter().try_fold(0usize, |total, shape| {
            let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
            total.checked_add(len.checked_add(1)?.checked_mul(4)?)
        });
        match bytes {
            Some(n) if n <= limit && limit <= BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES => Ok(n),
            _ => Err("geometry VJP diagnostic budget or shape (maximum 1 MiB)".into()),
        }
    }
}

impl ByteCorpusStudy {
    /// Host-only preflight. Return the complete staging cost for this selection.
    /// The update is absolute and one-based, including when resuming a study.
    pub fn validate_geometry_vjp_diagnostic(
        &self,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        case_name: &str,
        update: usize,
        max_bytes: usize,
    ) -> Result<usize> {
        let bytes = Layout::new(&self.request.config).bytes(max_bytes)?;
        if !self
            .request
            .cases
            .iter()
            .any(|c| c.name == case_name && c.geometry)
        {
            return Err("geometry VJP requires a geometry case in this study".into());
        }
        self.validate_forward_diagnostic(resume, case_name, update, max_bytes)?;
        Ok(bytes)
    }

    /// Use the actual training backward, not a replay. Only the selected step
    /// retains the split. Copy after its accepted update, before evaluation.
    /// Save the outcome before consuming the independently fallible readback.
    #[cfg(feature = "wgpu")]
    pub async fn run_with_geometry_vjp_diagnostic(
        &self,
        runtime: WgpuRuntime,
        resume: Option<&ByteCorpusStudyCheckpoint>,
        case_name: &str,
        update: usize,
        max_bytes: usize,
    ) -> Result<ByteCorpusForwardDiagnosticObservation<ByteCorpusGeometryVjpReadback>> {
        let bytes = self.validate_geometry_vjp_diagnostic(resume, case_name, update, max_bytes)?;
        let start = resume.map_or(0, ByteCorpusStudyCheckpoint::completed_updates);
        let digest = resume_digest(resume)?;
        let target = (case_name, update);
        let mut capture = ForwardCapture::NotReached;
        let mut accepted_ce = None;
        let result = self.execute_with_training_vjp(
            runtime,
            self.prepare_advance(resume, self.total_updates())?,
            false,
            None::<UpdateObserverFn>,
            |name, step, model, tape, seed| {
                if (name, step) == target {
                    Ok(model.backward_with_geometry_split(
                        tape, seed, crate::resident::ByteDecoderQueryPullback::Full,
                    )?)
                } else {
                    Ok(model.backward(tape, seed)?)
                }
            },
            |name, point, step| {
                capture.observe(name, point.revision as usize, target, || {
                    accepted_ce = Some(point.ce.to_bits());
                    let origin = json!({
                        "schema": "spiraltorch.byte_geometry_vjp.v1",
                        "diagnostic_only": true, "release_ready": false,
                        "request_sha256": self.request_sha256(), "case": name,
                        "start_after_update": start, "resume_checkpoint_json_sha256": digest.as_deref(),
                        "update": update, "parameter_revision": step.tape.parameter_revision().to_string(),
                        "accepted_ce_f32_bits": accepted_ce, "captured_bytes": bytes,
                        "value_encoding": "f32_raw_u32_bits", "query_pullback": "full",
                        "gradient_stage": "before_clipping_and_optimizer",
                    });
                    self.capture_geometry_vjp(step, update, origin)
                })
            },
        ).await.map(|(report, _)| report);
        let mut outcome = self.forward_diagnostic_outcome(
            case_name,
            (start, digest.as_deref()),
            update,
            max_bytes,
            result,
            &capture,
        );
        outcome
            .as_object_mut()
            .ok_or("invalid diagnostic outcome")?
            .remove("requested_before_update");
        outcome["schema"] = json!("spiraltorch.byte_geometry_vjp_observation.v1");
        outcome["boundary"] = json!("after_accepted_update_before_evaluation");
        outcome["selected_update"] = json!(update);
        outcome["accepted_ce_f32_bits"] = json!(accepted_ce);
        outcome["scope"] = json!("Instrumented, pre-clip gradients and the forward owner's projection. Retention and copies change scheduling. Not applied steps, a geometry-free baseline, or qualification.");
        Ok(ByteCorpusForwardDiagnosticObservation {
            run_outcome: outcome,
            diagnostic: capture.into_snapshot(),
        })
    }

    #[cfg(feature = "wgpu")]
    fn capture_geometry_vjp(
        &self,
        step: SubmittedStep<'_>,
        update: usize,
        origin: Value,
    ) -> Result<ByteCorpusGeometryVjpReadback> {
        let SubmittedStep {
            model,
            tape,
            gradients,
        } = step;
        let revision = u64::try_from(update)?;
        if tape.parameter_revision().checked_add(1) != Some(revision)
            || model.parameter_snapshot().revision() != revision
            || gradients.query_pullback() != crate::resident::ByteDecoderQueryPullback::Full
        {
            return Err("geometry VJP is not from the selected update".into());
        }
        let slots = model.parameter_layout();
        let projection = slots
            .geometry()
            .ok_or("missing geometry")?
            .projection()
            .start;
        let params = gradients.parameter_gradients();
        let tensors = [
            gradients
                .block_stack_input_gradient()
                .ok_or("missing block path")?,
            gradients
                .geometry_input_gradient()
                .ok_or("missing geometry path")?,
            gradients
                .geometry_drive_gradient()
                .ok_or("missing wave drive")?,
            gradients.embedding_output_gradient(),
            // The model now owns the *next* weights. Use the forward snapshot.
            tape.parameter_snapshot()
                .values()
                .get(projection)
                .ok_or("missing projection weight")?,
            params
                .get(slots.token_embedding())
                .ok_or("missing token gradient")?,
            params
                .get(slots.position_embedding())
                .ok_or("missing position gradient")?,
        ];
        let layout = Layout::new(&self.request.config);
        for (tensor, shape) in tensors.iter().zip(layout.shapes()) {
            if tensor.layout().shape() != shape || !tensor.layout().is_contiguous() {
                return Err("geometry VJP layout differs".into());
            }
        }
        // Expected scatter destinations only, not a read of the GPU's index buffer.
        let docs: Vec<_> = self
            .request
            .train_documents
            .iter()
            .map(Vec::as_slice)
            .collect();
        let batch = ByteLmBatch::from_documents(
            &docs,
            &self.request.train_batches[update - 1],
            layout.time,
        )?;
        let raw = model.tensor_device().snapshot_many(&tensors)?;
        Ok(ByteCorpusGeometryVjpReadback {
            origin,
            layout,
            batch,
            raw,
        })
    }
}

/// Deferred read of one accepted VJP. Invalid guards or nonfinite values
/// fail the read instead of being interpreted as zero contributions.
#[cfg(feature = "wgpu")]
pub struct ByteCorpusGeometryVjpReadback {
    origin: Value,
    layout: Layout,
    batch: ByteLmBatch,
    raw: st_backend_wgpu::resident_tensor::TensorReadbackBatch,
}

#[cfg(feature = "wgpu")]
impl ByteCorpusGeometryVjpReadback {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_json(self) -> std::result::Result<String, InferenceError> {
        self.layout
            .encode(self.origin, self.batch.input_bytes(), self.raw.read()?)
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn read_json_async(self) -> std::result::Result<String, InferenceError> {
        self.layout.encode(
            self.origin,
            self.batch.input_bytes(),
            self.raw.read_async().await?,
        )
    }
}

// Each product of finite binary32 operands is exact in binary64. Keep a
// non-overlapping expansion: even the residuals can cancel at several scales.
#[cfg(any(feature = "wgpu", test))]
fn geometry_dot(a: &[f32], b: &[f32], partials: &mut Vec<f64>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    partials.clear();
    for (&x, &y) in a.iter().zip(b) {
        let mut high = f64::from(x) * f64::from(y);
        if high == 0. {
            continue;
        }
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut term = partials[i];
            if high.abs() < term.abs() {
                std::mem::swap(&mut high, &mut term);
            }
            // FastTwoSum: high has the larger magnitude.
            let sum = high + term;
            let low = term - (sum - high);
            if low != 0. {
                partials[kept] = low;
                kept += 1;
            }
            high = sum;
        }
        partials.truncate(kept);
        if high != 0. {
            partials.push(high);
        }
    }
    // Collapse from the largest term down. At a halfway rounding the sign
    // of the remaining tail can break the tie, even if it is too small to
    // survive an addition to the half-ulp term itself.
    let mut total = partials.pop().unwrap_or(0.);
    while let Some(term) = partials.pop() {
        let next = total + term;
        let remainder = term - (next - total);
        total = next;
        if remainder != 0. {
            if partials
                .last()
                .is_some_and(|tail| tail.signum() == remainder.signum())
            {
                let step = 2. * remainder;
                let neighbor = total + step;
                if neighbor - total == step {
                    total = neighbor;
                }
            }
            break;
        }
    }
    total
}

#[cfg(any(feature = "wgpu", test))]
impl Layout {
    fn encode(
        self,
        mut origin: Value,
        ids: &[u8],
        values: Vec<Vec<f32>>,
    ) -> std::result::Result<String, InferenceError> {
        let shapes = self.shapes();
        let invalid = InferenceError::ByteDecoder("invalid geometry VJP readback");
        if ids.len() != self.batch * self.time
            || values.len() != shapes.len()
            || values.iter().zip(&shapes).any(|(v, s)| {
                v.len() != s.iter().product::<usize>() || !v.iter().all(|x| x.is_finite())
            })
        {
            return Err(invalid);
        }
        let [blocks, geometry, drive, total, weight, tokens, positions] = values.as_slice() else {
            return Err(invalid);
        };
        let mut partials = Vec::new();
        let mut dot = |a: &[f32], b: &[f32]| geometry_dot(a, b, &mut partials);
        let block_norm = dot(blocks, blocks).sqrt();
        let geometry_norm = dot(geometry, geometry).sqrt();
        let cosine = (block_norm > 0. && geometry_norm > 0.)
            .then(|| (dot(blocks, geometry) / (block_norm * geometry_norm)).clamp(-1., 1.));
        // Independent local checks, not an optimizer replay. A bit difference
        // against host f32 addition is reported, never treated as rejection.
        let mut by_token = vec![0f32; tokens.len()];
        let mut by_position = vec![0f32; positions.len()];
        let mut projection_error = 0f64;
        for (row, &id) in ids.iter().enumerate() {
            let d = &drive[row * self.drive..(row + 1) * self.drive];
            for (col, w) in weight.chunks_exact(self.drive).enumerate() {
                let i = row * self.width + col;
                projection_error = projection_error.max((dot(d, w) - f64::from(geometry[i])).abs());
                by_token[usize::from(id) * self.width + col] += total[i];
                by_position[(row % self.time) * self.width + col] += total[i];
            }
        }
        let different = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        let sum_differences = blocks
            .iter()
            .zip(geometry)
            .zip(total)
            .filter(|&((&n, &h), &g)| (n + h).to_bits() != g.to_bits())
            .count();
        origin["alignment"] = json!({
            "block_stack_l2": block_norm, "geometry_l2": geometry_norm,
            "cosine": cosine, "embedding_l2": dot(total, total).sqrt(),
        });
        origin["host_comparison"] = json!({
            "sum_f32_different_words": sum_differences,
            "projection_f64_max_abs_error": projection_error,
            "requested_token_scatter_f32_different_words": different(&by_token, tokens),
            "position_scatter_f32_different_words": different(&by_position, positions),
        });
        let names = [
            "block_stack_input",
            "geometry_input",
            "geometry_drive",
            "embedding_output",
            "forward_projection_weight",
            "token_gradient",
            "position_gradient",
        ];
        for ((name, shape), data) in names.into_iter().zip(shapes).zip(values) {
            let bits: Vec<_> = data.into_iter().map(f32::to_bits).collect();
            origin["sites"][name] = json!({"shape":shape, "value_bits":bits});
        }
        serde_json::to_string(&origin)
            .map_err(|_| InferenceError::ByteDecoder("geometry VJP encoding"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::byte_study::tests::{fixture, saved};

    #[test]
    fn geometry_selection_checks_budget_case_and_absolute_resume_cursor() {
        let study = ByteCorpusStudy::from_json(fixture().to_string().as_bytes()).unwrap();
        let cp = saved(&study, 1);
        let bytes = (3 * 4 + 4 + 4 + 256 * 2 + 4 + 7) * 4;
        assert_eq!(
            study
                .validate_geometry_vjp_diagnostic(Some(&cp), "geometry", 2, bytes)
                .unwrap(),
            bytes
        );
        for (case, step, limit) in [
            ("geometry", 1, bytes),
            ("geometry", 3, bytes),
            ("plain", 2, bytes),
            ("missing", 2, bytes),
            ("geometry", 2, bytes - 1),
            ("geometry", 2, BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES + 1),
        ] {
            assert!(study
                .validate_geometry_vjp_diagnostic(Some(&cp), case, step, limit)
                .is_err());
        }
        let max = Layout {
            batch: 8,
            time: 128,
            width: 128,
            drive: 32,
        };
        assert!(max.bytes(BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES).is_err());
        assert!(Layout {
            batch: usize::MAX,
            ..max
        }
        .bytes(usize::MAX)
        .is_err());
    }

    #[test]
    fn geometry_dot_rounds_once_when_a_small_tail_breaks_a_tie() {
        let half = 2_f32.powi(-53);
        let tiny = 2_f32.powi(-109);
        let mut partials = Vec::new();
        for sign in [1_f32, -1.] {
            for (end, expected) in [(7., 1. + f64::EPSILON), (10., 1.), (13., 1.)] {
                let mut terms = [1., half, 10. * tiny, -end * tiny];
                for _ in 0..terms.len() {
                    assert_eq!(
                        geometry_dot(&terms, &[sign; 4], &mut partials),
                        f64::from(sign) * expected
                    );
                    terms.rotate_left(1);
                }
            }
        }
    }

    #[test]
    fn geometry_dot_retains_nested_cancellations_and_the_smallest_product() {
        let mut partials = Vec::new();
        let big = 2_f32.powi(60);
        let mut left = [big, big, 1., big, 1., big, 0.5, 0.];
        let mut right = [big, 1., 1., -1., -1., -big, 1., 1.];
        for _ in 0..left.len() {
            assert_eq!(geometry_dot(&left, &right, &mut partials), 0.5);
            left.rotate_left(1);
            right.rotate_left(1);
        }
        let tiny = f32::from_bits(1);
        assert_eq!(
            geometry_dot(
                &[f32::MAX, tiny, -f32::MAX],
                &[f32::MAX, -tiny, f32::MAX],
                &mut partials
            ),
            -2_f64.powi(-298)
        );
    }

    #[test]
    fn geometry_alignment_preserves_the_sign_after_large_terms_cancel() {
        let layout = Layout {
            batch: 1,
            time: 2,
            width: 2,
            drive: 2,
        };
        let (a, b) = (2_f32.powi(-27), 2_f32.powi(-28));
        for sign in [1_f32, -1.] {
            let values = vec![
                vec![1., a, 1., b],
                vec![sign, sign * a, -sign, -sign * b],
                vec![0.; 4],
                vec![0.; 4],
                vec![0.; 4],
                vec![0.; 512],
                vec![0.; 4],
            ];
            let raw = layout.encode(json!({}), &[0, 1], values).unwrap();
            let result: Value = serde_json::from_str(&raw).unwrap();
            let cosine = result["alignment"]["cosine"].as_f64().unwrap();
            let expected = f64::from(sign) * 3. * 2_f64.powi(-57);
            assert!((cosine - expected).abs() <= 4. * f64::EPSILON * expected.abs());
        }
    }

    #[test]
    fn geometry_evidence_distinguishes_cancellation_projection_and_both_scatters() {
        let layout = Layout {
            batch: 2,
            time: 2,
            width: 2,
            drive: 4,
        };
        let ids = [255, 1, 1, 255];
        let data = vec![
            vec![-1., -2., -2., -4., -4., -8., -8., -16.],
            vec![1., 2., 2., 4., 4., 8., 8., 16.],
            vec![
                1., 2., 3., -0., 2., 4., 3., 0., 4., 8., 3., 0., 8., 16., 3., 0.,
            ],
            vec![0.; 8],
            vec![1., 0., 0., 0., 0., 1., 0., 0.],
            vec![0.; 512],
            vec![0.; 4],
        ];
        let inspect = |rows| -> Value {
            serde_json::from_str(&layout.encode(json!({}), &ids, rows).unwrap()).unwrap()
        };
        let cancelled = inspect(data.clone());
        assert!((cancelled["alignment"]["cosine"].as_f64().unwrap() + 1.).abs() < 1e-12);
        assert_eq!(cancelled["alignment"]["embedding_l2"], 0.);
        assert_eq!(
            cancelled["sites"]["geometry_drive"]["value_bits"][3],
            (-0f32).to_bits()
        );
        let mut nonzero = data;
        nonzero[0].fill(0.);
        nonzero[3] = nonzero[1].clone();
        // Distinct rows: token 1 collects rows 1+2, token 255 collects 0+3,
        // positions collect 0+2 and 1+3. Neither reduction can stand in for the other.
        nonzero[5][2..4].copy_from_slice(&[6., 12.]);
        nonzero[5][510..512].copy_from_slice(&[9., 18.]);
        nonzero[6] = vec![5., 10., 10., 20.];
        let valid = inspect(nonzero.clone());
        assert!(valid["alignment"]["cosine"].is_null());
        assert_eq!(
            valid["host_comparison"],
            json!({
                "sum_f32_different_words":0, "projection_f64_max_abs_error":0.0,
                "requested_token_scatter_f32_different_words":0,
                "position_scatter_f32_different_words":0
            })
        );
        nonzero[0][0] = 1.;
        nonzero[4][0] = 2.;
        nonzero[5][0] = 1.;
        nonzero[6].fill(0.);
        let changed = inspect(nonzero.clone());
        assert_eq!(
            changed["host_comparison"],
            json!({
                "sum_f32_different_words":1, "projection_f64_max_abs_error":8.0,
                "requested_token_scatter_f32_different_words":1,
                "position_scatter_f32_different_words":4
            })
        );
        assert!(layout
            .encode(json!({}), &ids[..3], nonzero.clone())
            .is_err());
        let mut short = nonzero.clone();
        short[5].pop();
        assert!(layout.encode(json!({}), &ids, short).is_err());
        assert!(layout
            .encode(json!({}), &ids, nonzero[..6].to_vec())
            .is_err());
        nonzero[2][0] = f32::NAN;
        assert!(layout.encode(json!({}), &ids, nonzero).is_err());
    }
}
