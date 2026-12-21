// SPDX-License-Identifier: AGPL-3.0-or-later
//! Correct excessive abstention without moving any two answer logits relative
//! to each other. Only one caller-declared non-item token can move.
use super::*;
mod direction;
pub(super) use direction::Direction;
pub use direction::{QueryFieldRule, QuerySourceRule};
mod signed;

const MAGIC: &[u8; 8] = b"STQBRO15";
const SIGNED_MAGIC: &[u8; 8] = b"STQBRO16";
const MAX_GAIN: f32 = 8.;

enum Signal<'a> {
    Boundary(QueryRecordBoundary),
    Direction(&'a Direction, Boundary),
}

/// The original arms lower the rejection logit. Signed arms learn a cue
/// midpoint and optimize full-vocabulary NLL in both directions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum QueryRecordBoundary {
    Uniform = 1,
    Radial = 2,
    Reverse = 3,
    SignedLinear = 4,
    SignedMobius = 5,
    /// Same Mobius response, with the two class means centered on a log scale.
    SignedGeometricMobius = 6,
}

impl QueryRecordBoundary {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "uniform" => Ok(Self::Uniform),
            "radial" => Ok(Self::Radial),
            "reverse" => Ok(Self::Reverse),
            "signed_linear" => Ok(Self::SignedLinear),
            "signed_mobius" => Ok(Self::SignedMobius),
            "signed_geometric_mobius" => Ok(Self::SignedGeometricMobius),
            _ => Err("unknown record boundary rule".into()),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Radial => "radial",
            Self::Reverse => "reverse",
            Self::SignedLinear => "signed_linear",
            Self::SignedMobius => "signed_mobius",
            Self::SignedGeometricMobius => "signed_geometric_mobius",
        }
    }

    fn signed(self) -> bool {
        matches!(
            self,
            Self::SignedLinear | Self::SignedMobius | Self::SignedGeometricMobius
        )
    }

    fn factor(self, items: [[usize; 2]; 2], energy: impl Fn(usize) -> f64) -> f64 {
        if !matches!(self, Self::Radial | Self::Reverse) {
            return 1.;
        }
        let differences = items.map(|[seen, alternate]| {
            let (a, b) = (energy(seen), energy(alternate));
            if a + b == 0. {
                return 0.;
            }
            let delta = if self == Self::Radial { b - a } else { a - b };
            (delta / (a + b)).max(0.)
        });
        0.5 * (differences[0] + differences[1])
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Boundary {
    pub(super) reject: usize,
    rule: QueryRecordBoundary,
    gain: f32,
    pivot: Option<f32>,
}

impl Boundary {
    pub(super) const BYTES: usize = MAGIC.len() + 13;

    pub(super) fn encode(self, bytes: &mut Vec<u8>) -> CausalLmResult<()> {
        bytes.extend_from_slice(if self.rule.signed() {
            SIGNED_MAGIC
        } else {
            MAGIC
        });
        bytes.push(self.rule as u8);
        bytes.extend_from_slice(&u32::try_from(self.reject)?.to_le_bytes());
        bytes.extend_from_slice(&self.gain.to_le_bytes());
        if let Some(pivot) = self.pivot {
            bytes.extend_from_slice(&pivot.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn decode(bytes: &[u8]) -> CausalLmResult<(Option<Self>, &[u8])> {
        let signed = bytes.starts_with(SIGNED_MAGIC);
        let Some(rest) = bytes.strip_prefix(if signed { SIGNED_MAGIC } else { MAGIC }) else {
            return Ok((None, bytes));
        };
        let (header, body) = rest
            .split_at_checked(9)
            .ok_or("truncated record boundary")?;
        let rule = match header[0] {
            1 => QueryRecordBoundary::Uniform,
            2 => QueryRecordBoundary::Radial,
            3 => QueryRecordBoundary::Reverse,
            4 => QueryRecordBoundary::SignedLinear,
            5 => QueryRecordBoundary::SignedMobius,
            6 => QueryRecordBoundary::SignedGeometricMobius,
            _ => return Err("invalid record boundary rule".into()),
        };
        if rule.signed() != signed {
            return Err("record boundary version and rule disagree".into());
        }
        let reject = u32::from_le_bytes(header[1..5].try_into()?) as usize;
        let gain = f32::from_le_bytes(header[5..].try_into()?);
        if !(gain > 0. && gain <= MAX_GAIN) {
            return Err("invalid record boundary gain".into());
        }
        let (pivot, body) = if signed {
            let (raw, tail) = body
                .split_at_checked(4)
                .ok_or("truncated record boundary pivot")?;
            let pivot = f32::from_le_bytes(raw.try_into()?);
            if !(pivot > 0. && pivot < 1.) {
                return Err("invalid record boundary pivot".into());
            }
            (Some(pivot), tail)
        } else {
            (None, body)
        };
        Ok((
            Some(Self {
                reject,
                rule,
                gain,
                pivot,
            }),
            body,
        ))
    }
}

impl QueryBindingReadout {
    pub fn record_boundary_rule(&self) -> Option<QueryRecordBoundary> {
        self.boundary.map(|p| p.rule)
    }

    pub fn record_boundary_gain(&self) -> f32 {
        self.boundary.map_or(0., |p| p.gain)
    }

    pub fn record_boundary_reject(&self) -> Option<usize> {
        self.boundary.map(|p| p.reject)
    }

    /// Center of the two effective cue class means: geometric for
    /// SignedGeometricMobius, arithmetic for the other signed rules.
    pub fn record_boundary_pivot(&self) -> Option<f32> {
        self.boundary.and_then(|p| p.pivot)
    }

    pub(super) fn check_boundary(&self, reject: usize) -> CausalLmResult<()> {
        if self.boundary.is_some() || self.record_alias.is_none() || !self.uses_cue_match() {
            return Err("expected cue-conditioned alias reader without a fitted boundary".into());
        }
        if reject >= self.blend.pair_mass_logit_count(1)? || self.pairs.contains(&reject) {
            return Err("expected a rejection token outside the declared pairs".into());
        }
        Ok(())
    }

    fn signal(&self, items: [[usize; 2]; 2], score: f32, rule: QueryRecordBoundary) -> f64 {
        let model = &self.blend.experts[0].model;
        let width = model.config.width;
        let factor = rule.factor(items, |id| {
            model.token.data()[id * width..(id + 1) * width]
                .iter()
                .map(|&v| {
                    let v = f64::from(v);
                    v * v
                })
                .sum()
        });
        f64::from(self.effective_cue_weight(score)) * factor
    }

    fn boundary_logit(
        &self,
        base: f32,
        items: [[usize; 2]; 2],
        score: f32,
        policy: Boundary,
    ) -> CausalLmResult<f32> {
        let c = self.signal(items, score, policy.rule);
        let weight = policy
            .pivot
            .map_or(c, |pivot| signed::signal(policy.rule, c, pivot));
        adjust(base, policy.gain, weight)
    }

    pub(super) fn apply_boundary(
        &self,
        logits: &mut Tensor,
        ids: &[usize],
        cue: usize,
        matches: &CueProjections,
        policy: Boundary,
    ) -> CausalLmResult<()> {
        let (rows, cols) = logits.shape();
        if matches.scores.len() != rows || matches.lags.len() != rows {
            return Err("missing boundary scores".into());
        }
        for ((row, x), (&score, &lag)) in logits
            .data_mut()
            .chunks_exact_mut(cols)
            .zip(ids.chunks_exact(ids.len() / rows))
            .zip(matches.scores.iter().zip(&matches.lags))
        {
            if let Some(items) = self.named_spellings(x)? {
                let base = row[policy.reject];
                let parent = self.boundary_logit(base, items, score, policy)?;
                row[policy.reject] = if let Some(direction) = &self.direction {
                    let (direction, evidence) =
                        self.direction_signal(x, cue, lag, score, direction)?;
                    adjust(
                        parent,
                        direction.gain,
                        direction.mode.weight(base, parent, evidence),
                    )?
                } else {
                    parent
                };
            }
        }
        Ok(())
    }

    /// Fit on fresh mixed prompts. Supply the actual token for a named
    /// answer, or the same explicit abstention token on every negative.
    pub fn calibrate_record_boundary(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        reject: usize,
        rule: QueryRecordBoundary,
    ) -> CausalLmResult<Self> {
        self.check_boundary(reject)?;
        let (rows, rest) =
            self.boundary_examples(ids, shape, targets, cue, reject, Signal::Boundary(rule))?;
        let mut fitted = self.clone();
        if rule.signed() {
            fitted.boundary = signed::fit(rows, &rest, reject, rule)?;
            return Ok(fitted);
        }
        let gain = fit(&rows)?;
        if gain > 0. {
            fitted.boundary = Some(Boundary {
                reject,
                rule,
                gain,
                pivot: None,
            });
        }
        Ok(fitted)
    }

    fn boundary_examples(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        reject: usize,
        signal: Signal<'_>,
    ) -> CausalLmResult<(Vec<Example>, Vec<f64>)> {
        if ids.len() != self.input_count(shape)? || targets.len() != shape[0] {
            return Err("expected one boundary target per row".into());
        }
        // Retain the pre-boundary value for fusion. Inverting the rounded
        // parent logit would train a different correction than we serve.
        let raw = self.start_read(ids, shape, cue)?;
        let (mut read, matches) = self.finish_records(ids, shape, cue, raw)?;
        let matches = matches
            .filter(|m| m.scores.len() == shape[0] && m.lags.len() == shape[0])
            .ok_or("missing boundary scores")?;
        let mut rows = Vec::with_capacity(shape[0]);
        let mut rest = Vec::new();
        let cols = read.logits.shape().1;
        for (((row, x), (score, lag)), &target) in read
            .logits
            .data_mut()
            .chunks_exact_mut(cols)
            .zip(ids.chunks_exact(shape[1]))
            .zip(matches.scores.into_iter().zip(matches.lags))
            .zip(targets)
        {
            let items = self
                .named_spellings(x)?
                .ok_or("expected two distinct known record items")?;
            if target != reject && !items.iter().any(|pair| pair.contains(&target)) {
                return Err("expected a named answer or the declared rejection token".into());
            }
            let weight = match signal {
                Signal::Boundary(rule) => self.signal(items, score, rule),
                Signal::Direction(direction, policy) => {
                    let base = row[reject];
                    row[reject] = self.boundary_logit(base, items, score, policy)?;
                    let (direction, evidence) =
                        self.direction_signal(x, cue, lag, score, direction)?;
                    direction.mode.weight(base, row[reject], evidence)
                }
            };
            let example = Example::new(row, target, reject, weight);
            if !matches!(signal, Signal::Boundary(rule) if !rule.signed()) {
                rest.push(signed::log_tail(row, reject, example.other));
            }
            rows.push(example);
        }
        Ok((rows, rest))
    }
}

fn adjust(value: f32, gain: f32, weight: f64) -> CausalLmResult<f32> {
    let delta = f64::from(gain) * weight;
    let next = (f64::from(value) - delta) as f32;
    if !next.is_finite() || (f64::from(next) - f64::from(value) + delta).abs() > 1e-5 {
        return Err("cannot preserve record boundary shift in f32".into());
    }
    Ok(next)
}

struct Example {
    reject: f32,
    other: f32,
    positive: bool,
    recoverable: bool,
    weight: f64,
}

impl Example {
    fn new(row: &[f32], target: usize, reject: usize, weight: f64) -> Self {
        let mut other = f32::NEG_INFINITY;
        let mut winner = None;
        for (i, &z) in row.iter().enumerate() {
            if i == reject {
                continue;
            }
            if z > other {
                other = z;
                winner = Some(i);
            } else if z == other {
                winner = None;
            }
        }
        Self {
            reject: row[reject],
            other,
            positive: target != reject,
            recoverable: winner == Some(target),
            weight,
        }
    }

    fn margin(&self, reject: f32) -> f64 {
        let diff = f64::from(self.other) - f64::from(reject);
        if self.positive {
            diff
        } else {
            -diff
        }
    }
}

// Optimize the binary decision against the strongest alternative, not a
// softmax over the whole vocabulary. A positive whose answer cannot win
// by moving only rejection supplies a safety constraint, not a reward.
fn fit(rows: &[Example]) -> CausalLmResult<f32> {
    if !rows.iter().any(|r| r.positive) || !rows.iter().any(|r| !r.positive) {
        return Err("record boundary requires answers and rejections".into());
    }
    let mut support = [0usize; 2];
    let mut cap = f64::from(MAX_GAIN);
    for r in rows {
        if r.weight == 0. {
            continue;
        }
        if !r.positive || r.recoverable {
            support[r.positive as usize] += 1;
        }
        // Keep at least a quarter of every correct rejection margin.
        // Never allow a wrong alternative to overtake a rejection either.
        if !r.recoverable && r.reject >= r.other {
            cap = cap.min(0.75 * (f64::from(r.reject) - f64::from(r.other)) / r.weight);
        }
    }
    if cap == 0. || support.contains(&0) {
        return Ok(0.);
    }
    let scale = |r: &Example| 0.5 / support[r.positive as usize] as f64;
    let active = || {
        rows.iter()
            .filter(|r| r.weight > 0. && (!r.positive || r.recoverable))
    };
    let derivative = |gain: f64| {
        let mut grad = sum::Sum::default();
        for r in active() {
            let slope = if r.positive { r.weight } else { -r.weight };
            let margin = r.margin(r.reject) + gain * slope;
            let e = (-margin.abs()).exp();
            let residual = if margin >= 0. {
                e / (1. + e)
            } else {
                1. / (1. + e)
            };
            grad.add(-scale(r) * slope * residual);
        }
        grad.value()
    };
    if derivative(0.) >= 0. {
        return Ok(0.);
    }
    let mut lo = 0.;
    let mut hi = cap;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if derivative(mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gain = hi as f32;
    let loss = |margin: f64| (-margin).max(0.) + (-margin.abs()).exp().ln_1p();
    let mut improvement = sum::Sum::default();
    let mut recovered = false;
    for r in rows {
        let next = adjust(r.reject, gain, r.weight)?;
        if !r.recoverable && r.reject >= r.other && next != r.reject && next <= r.other {
            return Ok(0.);
        }
        recovered |= r.recoverable && r.reject >= r.other && next < r.other;
        if r.weight > 0. && (!r.positive || r.recoverable) {
            improvement.add(scale(r) * (loss(r.margin(r.reject)) - loss(r.margin(next))));
        }
    }
    Ok(if recovered && improvement.value() > 1e-6 {
        gain
    } else {
        0.
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn energy_ratio_is_order_and_scale_invariant() {
        let items = [[0, 1], [2, 3]];
        let energy = |t: usize| [1., 4., 0., 0.][t];
        for rule in [
            QueryRecordBoundary::Uniform,
            QueryRecordBoundary::Radial,
            QueryRecordBoundary::Reverse,
        ] {
            assert_eq!(QueryRecordBoundary::from_name(rule.name()).unwrap(), rule);
            assert_eq!(
                rule.factor(items, energy),
                rule.factor([items[1], items[0]], |i| energy(i) * 16.)
            );
        }
        assert_eq!(QueryRecordBoundary::Radial.factor(items, energy), 0.3);
        assert_eq!(QueryRecordBoundary::Reverse.factor(items, energy), 0.);
        assert_eq!(
            QueryRecordBoundary::Reverse.factor([[1, 0], [3, 2]], energy),
            0.3
        );
    }

    #[test]
    fn guarded_fit_needs_recoverable_answers_and_effective_negatives() -> CausalLmResult<()> {
        let answer = || Example::new(&[1., 0., 1.25], 0, 2, 1.);
        let absent = || Example::new(&[1., 0., 1.75], 2, 2, 1.);
        let wrong = || Example::new(&[1., 0., 1.125], 1, 2, 1.);
        assert!(fit(&[answer()]).is_err());
        assert!(fit(&[absent()]).is_err());
        assert_eq!(fit(&[answer(), absent()])?, 0.5);
        assert_eq!(fit(&[answer(), absent(), answer()])?, 0.5);
        assert_eq!(fit(&[answer(), absent(), wrong()])?, 0.);
        for n in [
            Example::new(&[1., 0., 1.], 2, 2, 1.),
            Example::new(&[1., 0., 1.5], 2, 2, 0.),
            Example::new(&[1., 0., 1.25], 2, 2, 1.),
        ] {
            assert_eq!(fit(&[answer(), n])?, 0.);
        }
        assert_eq!(
            fit(&[Example::new(&[1., 1., 1.125], 0, 2, 1.), absent()])?,
            0.
        );
        assert_eq!(fit(&[Example::new(&[1., 0., 2.], 0, 2, 1.), absent()])?, 0.);
        assert_eq!(
            fit(&[Example::new(&[1., 0., 1.5], 0, 2, 1.), absent()])?,
            0.5625
        );
        assert_eq!(adjust(1., 8., 0.)?, 1.);
        assert!(adjust(f32::MAX, 8., 1.).is_err());
        Ok(())
    }
}
