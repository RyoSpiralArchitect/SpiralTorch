//! Normalized, exponentially damped transport along a causal prefix.
use super::*;
use crate::geometry_artifact::{retention_chart, PrefixRotation};

#[derive(Clone, Debug)]
pub(crate) struct DampedTransportState {
    steps: usize,
    sum: Vec<f64>,
    mass: f64,
}

struct RetentionTangent {
    sum: Vec<f64>,
    mass: f64,
}

impl DampedTransportState {
    fn new(width: usize) -> Self {
        Self {
            steps: 0,
            sum: vec![0.; width],
            mass: 0.,
        }
    }

    pub(crate) fn cache_words(width: usize) -> Option<usize> {
        width.checked_add(1)?.checked_mul(2)
    }

    pub(crate) fn cache_values(&self) -> usize {
        Self::cache_words(self.sum.len()).unwrap()
    }

    fn advance(
        &mut self,
        row: &[f32],
        turn: PrefixRotation,
        (retention, derivative): (f64, f64),
        tangent: Option<&mut RetentionTangent>,
        mut emit: impl FnMut(usize, f32, f64),
    ) {
        turn.apply(&mut self.sum);
        let previous_mass = self.mass;
        self.mass = retention * previous_mass + 1.;
        self.steps += 1;
        if let Some(tangent) = tangent {
            turn.apply(&mut tangent.sum);
            tangent.mass = retention * tangent.mass + derivative * previous_mass;
            for (i, ((sum, ds), &x)) in self
                .sum
                .iter_mut()
                .zip(&mut tangent.sum)
                .zip(row)
                .enumerate()
            {
                *ds = retention * *ds + derivative * *sum;
                *sum = retention * *sum + f64::from(x);
                let mean = *sum / self.mass;
                // Differentiate both the transported sum and its normalizing mass.
                let dm = (*ds - mean * tangent.mass) / self.mass;
                emit(i, mean as f32, dm);
            }
        } else {
            for (i, (sum, &x)) in self.sum.iter_mut().zip(row).enumerate() {
                *sum = retention * *sum + f64::from(x);
                emit(i, (*sum / self.mass) as f32, 0.);
            }
        }
    }

    fn branch(
        &mut self,
        input: &[f32],
        turn: PrefixRotation,
        chart: (f64, f64),
        gate: &[f32],
        bias: &[f32],
        values: &mut Vec<f32>,
    ) {
        for row in input.chunks_exact(self.sum.len()) {
            self.advance(row, turn, chart, None, |i, mean, _| {
                values.push(gate[i] * mean + bias[i]);
            });
        }
    }
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err("non-finite damped prefix transport result".into())
    }
}

#[derive(Debug)]
pub(super) struct DampedTransportBatch {
    pub(super) output: Tensor,
    source: Tensor,
    gate: Vec<f32>,
    steps: usize,
    turn: PrefixRotation,
    chart: (f64, f64),
}

impl DampedTransportBatch {
    pub(super) fn forward(
        placement: &GeometryAdapterPlacement,
        turn: PrefixRotation,
        input: &Tensor,
        steps: usize,
    ) -> Result<Self> {
        let (rows, width) = input.shape();
        let chart = retention_chart(tensor(placement, "retention_logit")[0]);
        let gate = tensor(placement, "gate");
        let bias = tensor(placement, "bias");
        let mut values = Vec::with_capacity(input.data().len());
        for document in input.data().chunks_exact(steps * width) {
            DampedTransportState::new(width).branch(document, turn, chart, gate, bias, &mut values);
        }
        finite(&values)?;
        Ok(Self {
            output: Tensor::from_vec(rows, width, values)?,
            source: input.clone(),
            gate: gate.to_vec(),
            steps,
            turn,
            chart,
        })
    }

    pub(super) fn input_vjp(&self, dy: &Tensor) -> Result<Tensor> {
        let (rows, width) = dy.shape();
        let retention = self.chart.0;
        let masses: Vec<_> = (0..self.steps)
            .scan(0., |mass, _| {
                *mass = retention * *mass + 1.;
                Some(*mass)
            })
            .collect();
        let mut dx = vec![0.; rows * width];
        let mut adjoint = vec![0.; width];
        for (source, dest) in dy
            .data()
            .chunks_exact(self.steps * width)
            .zip(dx.chunks_exact_mut(self.steps * width))
        {
            adjoint.fill(0.);
            // A state contributes to its own mean and to the next rotated state.
            for ((d, out), mass) in source
                .chunks_exact(width)
                .zip(dest.chunks_exact_mut(width))
                .zip(&masses)
                .rev()
            {
                self.turn.transpose().apply(&mut adjoint);
                for (i, a) in adjoint.iter_mut().enumerate() {
                    *a = retention * *a + f64::from(d[i]) * f64::from(self.gate[i]) / mass;
                    out[i] = *a as f32;
                }
            }
        }
        finite(&dx)?;
        Ok(Tensor::from_vec(rows, width, dx)?)
    }

    pub(super) fn vjp(&self, dy: &Tensor, need_input: bool) -> Result<NativeGeometryPullback> {
        let width = self.gate.len();
        let mut gate = vec![0.; width];
        let mut bias = vec![0.; width];
        let mut logit = 0.;
        let document = self.steps * width;
        let mut tangent = RetentionTangent {
            sum: vec![0.; width],
            mass: 0.,
        };
        // Replay once for the scalar tangent rather than retaining its value at every row.
        for (source, gradients) in self
            .source
            .data()
            .chunks_exact(document)
            .zip(dy.data().chunks_exact(document))
        {
            let mut state = DampedTransportState::new(width);
            tangent.sum.fill(0.);
            tangent.mass = 0.;
            for (row, grad) in source
                .chunks_exact(width)
                .zip(gradients.chunks_exact(width))
            {
                state.advance(
                    row,
                    self.turn,
                    self.chart,
                    Some(&mut tangent),
                    |i, mean, dm| {
                        let d = f64::from(grad[i]);
                        gate[i] += d * f64::from(mean);
                        bias[i] += d;
                        logit += d * f64::from(self.gate[i]) * dm;
                    },
                );
            }
        }
        let mut parameters = BTreeMap::new();
        for (name, gradient) in [
            ("gate", gate),
            ("bias", bias),
            ("retention_logit", vec![logit]),
        ] {
            let values: Vec<_> = gradient.into_iter().map(|v| v as f32).collect();
            finite(&values)?;
            parameters.insert(name.to_owned(), values);
        }
        Ok(NativeGeometryPullback {
            input: need_input.then(|| self.input_vjp(dy)).transpose()?,
            parameters,
        })
    }
}

impl NativeGeometryRuntime {
    pub(crate) fn extend_damped_transport(
        &self,
        path: &str,
        input: Tensor,
        previous: Option<&DampedTransportState>,
        steps: usize,
    ) -> Result<(Tensor, DampedTransportState)> {
        let (width, _) = self.sequence_dimensions(path, [1, steps])?;
        let (rows, w) = input.shape();
        let start = steps
            .checked_sub(rows)
            .ok_or("invalid damped transport suffix")?;
        if w != width
            || rows == 0
            || previous.map_or(0, |s| s.steps) != start
            || previous.is_some_and(|s| s.sum.len() != w)
        {
            return Err("damped transport state/shape mismatch".into());
        }
        finite(input.data())?;
        let placement = self.placement(path)?;
        let GeometryAdapterRecipe::DampedPrefixTransport {
            rotation, strength, ..
        } = placement.recipe
        else {
            return Err("expected damped prefix transport geometry".into());
        };
        let chart = retention_chart(tensor(placement, "retention_logit")[0]);
        let mut state = previous
            .cloned()
            .unwrap_or_else(|| DampedTransportState::new(w));
        let strength = strength as f32;
        if strength == 0. {
            for row in input.data().chunks_exact(w) {
                state.advance(row, rotation, chart, None, |_, _, _| {});
            }
            return Ok((input, state));
        }
        let mut branch = Vec::with_capacity(input.data().len());
        state.branch(
            input.data(),
            rotation,
            chart,
            tensor(placement, "gate"),
            tensor(placement, "bias"),
            &mut branch,
        );
        finite(&branch)?;
        let branch = Tensor::from_vec(rows, w, branch)?;
        let output = input.add_with_backend(
            &branch.scale_with_backend(strength, TensorUtilBackend::Cpu)?,
            TensorUtilBackend::Cpu,
        )?;
        finite(output.data())?;
        Ok((output, state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GATE: [f32; 3] = [0.25, -0.5, 0.75];
    const BIAS: [f32; 3] = [-0.125, 0.25, 0.75];

    fn runtime(turn: PrefixRotation, logit: f32, strength: f64) -> Result<NativeGeometryRuntime> {
        let artifact = GeometryAdapterArtifact::create_json(&serde_json::to_vec(&json!({
            "schema": "spiraltorch.geometry_adapter_artifact.v1",
            "base_model_identity": format!("sha256:{}", "a".repeat(64)),
            "training": true, "policy": "full_prefix_f32_no_cache.v1",
            "placements": [{"path": "site", "training": true,
                "recipe": {"schema": "spiraltorch.damped_prefix_transport.v1",
                           "features": 3, "strength": strength, "max_values": 24, "rotation": turn},
                "tensors": [
                    {"name": "gate", "shape": [3], "values": GATE, "requires_grad": true, "role": "parameter"},
                    {"name": "bias", "shape": [3], "values": BIAS, "requires_grad": true, "role": "parameter"},
                    {"name": "retention_logit", "shape": [], "values": [logit], "requires_grad": true, "role": "parameter"}
                ]
            }]
        }))?)?;
        Ok(NativeGeometryRuntime::new(artifact))
    }

    // Independent oracle: rotate and weight each source directly by its lag.
    fn direct(v: &[f64], turn: PrefixRotation) -> Vec<f64> {
        let gate = &v[24..27];
        let bias = &v[27..30];
        let retention = 1. / (1. + (-v[30]).exp());
        let order = match turn {
            PrefixRotation::Identity => 0,
            PrefixRotation::QuarterTurn => 1,
            PrefixRotation::InverseQuarterTurn => 3,
        };
        let mut out = Vec::new();
        for doc in v[..24].chunks_exact(12) {
            for t in 0..4 {
                let mut sum = [0.; 3];
                let mut mass = 0.;
                for (i, x) in doc.chunks_exact(3).take(t + 1).enumerate() {
                    let lag = t - i;
                    let weight = retention.powi(lag as i32);
                    let (a, b) = match lag * order % 4 {
                        0 => (x[0], x[1]),
                        1 => (-x[1], x[0]),
                        2 => (-x[0], -x[1]),
                        _ => (x[1], -x[0]),
                    };
                    sum[0] += weight * a;
                    sum[1] += weight * b;
                    sum[2] += weight * x[2];
                    mass += weight;
                }
                for j in 0..3 {
                    out.push(doc[3 * t + j] + 0.5 * (gate[j] * sum[j] / mass + bias[j]));
                }
            }
        }
        out
    }

    #[test]
    fn damped_transport_matches_lag_oracle_and_every_adjoint() {
        let x: Vec<f32> = (0..24).map(|i| ((i * 13 % 31) as f32 - 11.) / 8.).collect();
        let dy: Vec<f32> = (0..24).map(|i| ((i * 7 % 13) as f32 - 6.) / 8.).collect();
        for turn in [
            PrefixRotation::Identity,
            PrefixRotation::QuarterTurn,
            PrefixRotation::InverseQuarterTurn,
        ] {
            let m = runtime(turn, 0.625, 0.5).unwrap();
            let saved = m.forward_sequence("site", &x, [2, 4]).unwrap();
            let vars: Vec<_> = x
                .iter()
                .chain(&GATE)
                .chain(&BIAS)
                .chain(&[0.625])
                .copied()
                .map(f64::from)
                .collect();
            for (&actual, expected) in saved.output().data().iter().zip(direct(&vars, turn)) {
                assert!((f64::from(actual) - expected).abs() < 3e-7);
            }
            let vjp = saved.vjp(&dy).unwrap();
            assert_eq!(saved.vjp_input(&dy).unwrap(), vjp.input);
            assert_eq!(saved.vjp_parameters(&dy).unwrap(), vjp.parameters);
            let logit = &vjp.parameters["retention_logit"];
            assert_eq!(logit.len(), 1);
            assert!(logit[0].abs() > 1e-3);
            let loss = |p: &[f64]| {
                direct(p, turn)
                    .iter()
                    .zip(&dy)
                    .map(|(a, b)| a * f64::from(*b))
                    .sum::<f64>()
            };
            for (j, &v) in vjp
                .input
                .data()
                .iter()
                .chain(&vjp.parameters["gate"])
                .chain(&vjp.parameters["bias"])
                .chain(logit)
                .enumerate()
            {
                let mut plus = vars.clone();
                let mut minus = vars.clone();
                plus[j] += 0.001;
                minus[j] -= 0.001;
                let fd = (loss(&plus) - loss(&minus)) / 0.002;
                assert!(
                    (f64::from(v) - fd).abs() < 2e-7,
                    "{turn:?}, coordinate {j}: {v} vs {fd}"
                );
            }
        }
    }

    #[test]
    fn damped_transport_suffix_is_exact_and_state_is_bounded() {
        let x = [0.5, -0.25, 2., 0.125, 1., 0.25, -0.5, 0.5, 1.];
        for strength in [0., 0.5] {
            let m = runtime(PrefixRotation::QuarterTurn, -0.5, strength).unwrap();
            let full = m.forward_sequence("site", &x, [1, 3]).unwrap();
            let (start, state) = m
                .extend_damped_transport(
                    "site",
                    Tensor::from_vec(1, 3, x[..3].to_vec()).unwrap(),
                    None,
                    1,
                )
                .unwrap();
            let next = Tensor::from_vec(2, 3, x[3..].to_vec()).unwrap();
            assert!(m
                .extend_damped_transport("site", next.clone(), Some(&state), 4)
                .is_err());
            let (tail, next_state) = m
                .extend_damped_transport("site", next, Some(&state), 3)
                .unwrap();
            assert_eq!(state.cache_values(), 8);
            assert_eq!(next_state.cache_values(), state.cache_values());
            assert_eq!([start.data(), tail.data()].concat(), full.output().data());
            assert_eq!(state.steps, 1);
            if strength == 0. {
                assert_eq!(full.output().data(), x);
                let vjp = full.vjp(&x).unwrap();
                assert_eq!(vjp.input.data(), x);
                assert!(vjp.parameters.values().flatten().all(|&g| g == 0.));
            }
        }
        assert!(runtime(PrefixRotation::Identity, 16.1, 0.5).is_err());
        assert!(runtime(PrefixRotation::Identity, -16.1, 0.5).is_err());
        for logit in [-16., 16.] {
            let m = runtime(PrefixRotation::Identity, logit, 0.5).unwrap();
            let b = m.forward_sequence("site", &[1.; 6], [1, 2]).unwrap();
            assert_eq!(b.output().data()[..3], b.output().data()[3..]);
            assert_eq!(b.vjp_parameters(&[1.; 6]).unwrap()["retention_logit"], [0.]);
        }
    }
}
