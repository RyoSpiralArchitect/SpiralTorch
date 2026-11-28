//! Query-conditioned damped rotation. A linear-in-length read of an exact positive kernel.
use super::*;
use crate::geometry_artifact::{retention_chart, PrefixRotation};
mod plane;
#[cfg(test)]
mod tests;
use plane::{Adjoint, Cue, Frame, Plane};

#[derive(Clone, Debug)]
pub(crate) struct KeyedTransportState {
    steps: usize,
    width: usize,
    mass: f64,
    planes: Vec<Plane>,
}

fn plane_turn(turn: PrefixRotation, width: usize) -> PrefixRotation {
    if width == 2 {
        turn
    } else {
        PrefixRotation::Identity
    }
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err("non-finite keyed prefix transport".into())
    }
}

impl KeyedTransportState {
    fn new(width: usize) -> Self {
        Self {
            steps: 0,
            width,
            mass: 0.,
            planes: vec![Plane::default(); width.div_ceil(2)],
        }
    }

    pub(crate) fn cache_words(width: usize) -> Option<usize> {
        // Per plane: two first moments and two cross-moment columns (8 f64), plus one shared mass.
        width
            .div_ceil(2)
            .checked_mul(8)?
            .checked_add(1)?
            .checked_mul(2)
    }

    pub(crate) fn cache_values(&self) -> usize {
        Self::cache_words(self.width).unwrap()
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    fn admit_prefix_cue(&self, cue: &[f32]) -> Result<()> {
        if self.steps == 0 {
            return Err("empty keyed prefix".into());
        }
        if cue.len() != self.width {
            return Err("keyed prefix cue must have exactly the placement width".into());
        }
        Ok(())
    }

    pub(crate) fn read_prefix(&self, cue: &[f32]) -> Result<Vec<f32>> {
        self.admit_prefix_cue(cue)?;
        let mut out = vec![0.; self.width];
        plane::read_prefix(&self.planes, cue, &mut out)?;
        Ok(out)
    }

    pub(crate) fn read_prefix_cue_vjp(&self, cue: &[f32], upstream: &[f32]) -> Result<Vec<f32>> {
        self.scaled_cue_vjp(cue, upstream, 1.)
    }

    /// Add gain*(read(q)-read(0)) using the centered moment directly; do not
    /// subtract rounded f32 reads or lose a small offset next to a large mean.
    pub(crate) fn cued_residual(&self, base: &[f32], cue: &[f32], gain: f32) -> Result<Vec<f32>> {
        self.admit_prefix_cue(cue)?;
        if base.len() != self.width || !gain.is_finite() {
            return Err("invalid keyed readout width or gain".into());
        }
        finite(cue)?;
        finite(base)?;
        let mut result = base.to_vec();
        if gain == 0. || cue.iter().all(|&v| v == 0.) {
            return Ok(result);
        }
        for ((p, q), dest) in self
            .planes
            .iter()
            .zip(cue.chunks(2))
            .zip(result.chunks_mut(2))
        {
            let offset = p.read(Cue::from_row(q).key).offset;
            for (x, d) in dest.iter_mut().zip(offset) {
                if d != 0. {
                    *x = f64::from(gain).mul_add(d, f64::from(*x)) as f32;
                }
            }
        }
        finite(&result)?;
        Ok(result)
    }

    pub(crate) fn scaled_cue_vjp(
        &self,
        cue: &[f32],
        upstream: &[f32],
        gain: f64,
    ) -> Result<Vec<f32>> {
        let mut result = Vec::with_capacity(self.width);
        self.visit_scaled_cue_vjp(cue, upstream, gain, |v| result.push(v as f32))?;
        finite(&result)?;
        Ok(result)
    }

    /// Preserve both lanes' contributions until their shared parameter gradient is summed.
    pub(crate) fn visit_scaled_cue_vjp(
        &self,
        cue: &[f32],
        upstream: &[f32],
        gain: f64,
        mut emit: impl FnMut(f64),
    ) -> Result<()> {
        self.admit_prefix_cue(cue)?;
        if !gain.is_finite() {
            return Err("non-finite keyed readout gain".into());
        }
        if upstream.len() != self.width {
            return Err("keyed prefix upstream must have exactly the placement width".into());
        }
        finite(cue)?;
        finite(upstream)?;
        for ((p, row), g) in self
            .planes
            .iter()
            .zip(cue.chunks(2))
            .zip(upstream.chunks(2))
        {
            let dy = [f64::from(g[0]), f64::from(*g.get(1).unwrap_or(&0.))];
            let dx = p.frozen_cue_vjp(&Cue::from_row(row), dy);
            for &v in &dx[..row.len()] {
                emit(gain * v);
            }
        }
        Ok(())
    }

    fn scan(
        &mut self,
        input: &[f32],
        turn: PrefixRotation,
        r: f64,
        mut emit: impl FnMut(usize, usize, f32),
        read: bool,
    ) {
        for (t, row) in input.chunks_exact(self.width).enumerate() {
            let (mass, weights) = plane::fractions(self.mass, r);
            self.mass = mass;
            self.steps += 1;
            for (j, (p, x)) in self.planes.iter_mut().zip(row.chunks(2)).enumerate() {
                let cue = Cue::from_row(x);
                p.advance(&cue, plane_turn(turn, x.len()), weights);
                if read {
                    let y = p.read(cue.key).value;
                    for (i, &v) in y[..x.len()].iter().enumerate() {
                        emit(t, 2 * j + i, v as f32);
                    }
                }
            }
        }
    }

    fn branch(
        &mut self,
        input: &[f32],
        turn: PrefixRotation,
        r: f64,
        gate: &[f32],
        bias: &[f32],
        out: &mut Vec<f32>,
    ) {
        self.scan(
            input,
            turn,
            r,
            |_, i, y| out.push(gate[i] * y + bias[i]),
            true,
        );
    }
}

#[derive(Debug)]
pub(super) struct KeyedTransportBatch {
    pub(super) output: Tensor,
    source: Tensor,
    gate: Vec<f32>,
    steps: usize,
    turn: PrefixRotation,
    chart: (f64, f64),
}

impl KeyedTransportBatch {
    pub(super) fn forward(
        p: &GeometryAdapterPlacement,
        turn: PrefixRotation,
        input: &Tensor,
        steps: usize,
    ) -> Result<Self> {
        let (rows, w) = input.shape();
        let chart = retention_chart(tensor(p, "retention_logit")[0]);
        let gate = tensor(p, "gate");
        let mut out = Vec::with_capacity(rows * w);
        for doc in input.data().chunks_exact(steps * w) {
            KeyedTransportState::new(w).branch(
                doc,
                turn,
                chart.0,
                gate,
                tensor(p, "bias"),
                &mut out,
            );
        }
        finite(&out)?;
        Ok(Self {
            output: Tensor::from_vec(rows, w, out)?,
            source: input.clone(),
            gate: gate.to_vec(),
            steps,
            turn,
            chart,
        })
    }

    pub(super) fn input_vjp(&self, dy: &Tensor) -> Result<Tensor> {
        Ok(self
            .reverse(dy, true, false)?
            .input
            .expect("requested input"))
    }

    pub(super) fn vjp(&self, dy: &Tensor, input: bool) -> Result<NativeGeometryPullback> {
        self.reverse(dy, input, true)
    }

    fn reverse(&self, dy: &Tensor, input: bool, params: bool) -> Result<NativeGeometryPullback> {
        let (rows, w) = self.source.shape();
        let mut dx = input.then(|| vec![0f32; rows * w]);
        let (mut dg, mut db) = if params {
            (vec![0.; w], vec![0.; w])
        } else {
            (Vec::new(), Vec::new())
        };
        let (r, drdl) = self.chart;
        let mut dl = 0.;
        // Checkpoint one plane at a time. Replay each segment once, never storing a quadratic attention matrix.
        let stride = self.steps.isqrt().max(1);
        let mut checkpoints = Vec::with_capacity(self.steps.div_ceil(stride));
        let mut frames = Vec::with_capacity(stride + 1);
        for doc in (0..rows).step_by(self.steps) {
            for start in (0..w).step_by(2) {
                let n = (w - start).min(2);
                let turn = plane_turn(self.turn, n);
                let at = |t| (doc + t) * w + start;
                let cue_at = |t| Cue::from_row(&self.source.data()[at(t)..at(t) + n]);
                let mut state = Frame::default();
                checkpoints.clear();
                for t in 0..self.steps {
                    if t % stride == 0 {
                        checkpoints.push(state);
                    }
                    state.advance(&cue_at(t), turn, r);
                }
                let mut adj = Adjoint::default();
                for (k, &base) in checkpoints.iter().enumerate().rev() {
                    let begin = k * stride;
                    let end = (begin + stride).min(self.steps);
                    frames.clear();
                    frames.push(base);
                    let mut state = base;
                    for t in begin..end {
                        state.advance(&cue_at(t), turn, r);
                        frames.push(state);
                    }
                    for t in (begin..end).rev() {
                        let pair = &frames[t - begin..t - begin + 2];
                        let cue = cue_at(t);
                        let read = pair[1].plane.read(cue.key);
                        let mut d = [0.; 2];
                        for i in 0..n {
                            let g = f64::from(dy.data()[at(t) + i]);
                            if params {
                                dg[start + i] += g * f64::from(read.value[i] as f32);
                                db[start + i] += g;
                            }
                            d[i] = g * f64::from(self.gate[start + i]);
                        }
                        let (up, dr) = adj.back(pair, &cue, read, d, turn, r, input);
                        if params {
                            dl += dr * drdl;
                        }
                        if let Some(v) = &mut dx {
                            for i in 0..n {
                                v[at(t) + i] = up[i] as f32;
                            }
                        }
                    }
                }
            }
        }
        let mut parameters = BTreeMap::new();
        if params {
            for (name, grad) in [("gate", dg), ("bias", db), ("retention_logit", vec![dl])] {
                let v: Vec<_> = grad.into_iter().map(|x| x as f32).collect();
                finite(&v)?;
                parameters.insert(name.into(), v);
            }
        }
        let input = if let Some(dx) = dx {
            finite(&dx)?;
            Some(Tensor::from_vec(rows, w, dx)?)
        } else {
            None
        };
        Ok(NativeGeometryPullback { input, parameters })
    }
}

impl NativeGeometryRuntime {
    pub(crate) fn extend_keyed_transport(
        &self,
        path: &str,
        input: Tensor,
        previous: Option<&KeyedTransportState>,
        steps: usize,
    ) -> Result<(Tensor, KeyedTransportState)> {
        let (width, _) = self.sequence_dimensions(path, [1, steps])?;
        let (rows, w) = input.shape();
        if rows == 0
            || w != width
            || steps.checked_sub(rows) != Some(previous.map_or(0, |s| s.steps))
            || previous.is_some_and(|s| s.width != width)
        {
            return Err("keyed transport state/shape mismatch".into());
        }
        finite(input.data())?;
        let p = self.placement(path)?;
        let GeometryAdapterRecipe::KeyedDampedPrefixTransport {
            rotation, strength, ..
        } = p.recipe
        else {
            return Err("expected keyed damped transport".into());
        };
        let r = retention_chart(tensor(p, "retention_logit")[0]).0;
        let mut state = previous
            .cloned()
            .unwrap_or_else(|| KeyedTransportState::new(width));
        let strength = strength as f32;
        if strength == 0. {
            state.scan(input.data(), rotation, r, |_, _, _| {}, false);
            return Ok((input, state));
        }
        let mut out = Vec::with_capacity(rows * w);
        state.branch(
            input.data(),
            rotation,
            r,
            tensor(p, "gate"),
            tensor(p, "bias"),
            &mut out,
        );
        finite(&out)?;
        let branch =
            Tensor::from_vec(rows, w, out)?.scale_with_backend(strength, TensorUtilBackend::Cpu)?;
        let output = input.add_with_backend(&branch, TensorUtilBackend::Cpu)?;
        finite(output.data())?;
        Ok((output, state))
    }
}
