//! A normalized direction in the complement of the original command examples.
//! Recipes retain quantized training coefficients, never per-query branches or dense foreign floats.
use super::*;
use std::collections::BTreeMap;

pub(crate) const MAX_TICKS: u16 = 16 * 1024;
const MAX_TERMS: usize = 32;
const EPS: f64 = 1e-10;
const Q: f64 = i16::MAX as f64;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AxisRecipe {
    pub(super) head: String,
    pub(super) policy: CausalLmSpanQueryPolicy,
    pub(super) ticks: u16,
    pub(super) terms: Vec<(usize, i16)>,
}

pub(crate) struct LearnedAxis {
    pub(super) terms: Vec<(usize, i16)>,
    pub(super) vector: Vec<f64>,
}

impl LearnedAxis {
    pub(crate) fn support_count(&self) -> usize {
        self.terms.len()
    }
    pub(crate) fn slope(&self, model: &NativeCausalLm, id: usize) -> CausalLmResult<f64> {
        value::project(model, &self.vector, id)
    }
}

pub(crate) fn adjusted(parent: f64, slope: f64, ticks: u16) -> f64 {
    parent + (f64::from(ticks) / TICK_SCALE) * slope
}

fn norm(v: &[f64]) -> f64 {
    libm::sqrt(dot(v, v))
}
fn remove_span(row: &mut [f64], basis: &[Vec<f64>]) {
    // A second modified Gram-Schmidt pass avoids magnifying anchor leakage at normalization.
    for _ in 0..2 {
        for b in basis {
            let s = dot(row, b);
            for (x, &y) in row.iter_mut().zip(b) {
                *x -= s * y;
            }
        }
    }
}

struct Frame {
    anchors: Vec<(Vec<f64>, bool)>,
    basis: Vec<Vec<f64>>,
}

impl Frame {
    fn new(
        g: &NativeCausalLmSpanCommandGate,
        m: &NativeCausalLm,
        commands: usize,
    ) -> CausalLmResult<Self> {
        let n = g.recipe.copy.len() + g.recipe.delegate.len();
        if g.is_calibrated()
            || g.base_id() != m.base_model_identity()
            || commands > 128
            || 2 * m.config.width * n * (n + commands + 2) > 1 << 26
        {
            return Err("command axis base or projection work budget mismatch".into());
        }
        let mut f = Self {
            anchors: vec![],
            basis: vec![],
        };
        for (&id, positive) in g
            .recipe
            .copy
            .iter()
            .map(|i| (i, true))
            .chain(g.recipe.delegate.iter().map(|i| (i, false)))
        {
            let x = unit(m, id)?.ok_or("missing command axis anchor")?;
            let mut b = x.clone();
            remove_span(&mut b, &f.basis);
            let len = norm(&b);
            if len > EPS {
                for u in &mut b {
                    *u /= len;
                }
                f.basis.push(b);
            }
            f.anchors.push((x, positive));
        }
        Ok(f)
    }

    fn residual(&self, m: &NativeCausalLm, id: usize) -> CausalLmResult<Option<Vec<f64>>> {
        let Some(mut x) = unit(m, id)? else {
            return Ok(None);
        };
        remove_span(&mut x, &self.basis);
        // Keep the residual's length: projecting a gradient is not unit-normalizing each example.
        Ok((norm(&x) > EPS).then_some(x))
    }

    fn combine(
        &self,
        g: &NativeCausalLmSpanCommandGate,
        rows: Vec<(usize, i16, Vec<f64>)>,
    ) -> CausalLmResult<Option<LearnedAxis>> {
        let mut vector = vec![0.; g.direction.len()];
        let mut terms = Vec::with_capacity(rows.len());
        let mut total = 0.;
        for (id, q, x) in rows {
            let weight = f64::from(q) / Q;
            total += weight.abs();
            for (v, x) in vector.iter_mut().zip(x) {
                *v += weight * x;
            }
            terms.push((id, q));
        }
        remove_span(&mut vector, &self.basis);
        let len = norm(&vector);
        if len <= EPS * total {
            return Ok(None);
        }
        for v in &mut vector {
            *v /= len;
        }
        for (x, positive) in &self.anchors {
            let slope = dot(x, &vector);
            let s = g.score_raw(dot(x, &g.direction));
            if !slope.is_finite()
                || slope.abs() > 1e-9
                || (adjusted(s, slope, MAX_TICKS) > 0.) != *positive
                || (adjusted(s, -slope, MAX_TICKS) > 0.) != *positive
                || (s > 0.) != *positive
            {
                return Err("command axis would disturb an original anchor".into());
            }
        }
        Ok(Some(LearnedAxis { terms, vector }))
    }
}

pub(crate) fn fit(
    g: &NativeCausalLmSpanCommandGate,
    m: &NativeCausalLm,
    credit: &BTreeMap<usize, f64>,
) -> CausalLmResult<Option<LearnedAxis>> {
    let f = Frame::new(g, m, credit.len())?;
    let mut rows = vec![];
    let mut peak = 0f64;
    for (&id, &v) in credit {
        if !v.is_finite() {
            return Err("nonfinite command-axis credit".into());
        }
        if v == 0. {
            continue;
        }
        if let Some(x) = f.residual(m, id)? {
            if rows.len() == MAX_TERMS {
                return Err("command axis exceeds 32 supported commands".into());
            }
            peak = peak.max(v.abs());
            rows.push((id, v, x));
        }
    }
    if rows.is_empty() {
        return Ok(None);
    }
    let quantized = rows
        .into_iter()
        .filter_map(|(id, v, x)| {
            let q = ((v / peak) * Q).round() as i16;
            (q != 0).then_some((id, q, x))
        })
        .collect();
    f.combine(g, quantized)
}

pub(super) fn restore(
    g: &NativeCausalLmSpanCommandGate,
    m: &NativeCausalLm,
    terms: &[(usize, i16)],
) -> CausalLmResult<LearnedAxis> {
    if terms.is_empty()
        || terms.len() > MAX_TERMS
        || terms.windows(2).any(|r| r[0].0 >= r[1].0)
        || terms
            .iter()
            .any(|&(id, q)| id >= m.config.vocabulary || q == 0 || q == i16::MIN)
        || !terms
            .iter()
            .any(|(_, q)| q.unsigned_abs() == i16::MAX as u16)
    {
        return Err("noncanonical command-axis support".into());
    }
    let f = Frame::new(g, m, terms.len())?;
    let mut rows = Vec::with_capacity(terms.len());
    for &(id, q) in terms {
        rows.push((
            id,
            q,
            f.residual(m, id)?
                .ok_or("command-axis support lies in the protected span")?,
        ));
    }
    f.combine(g, rows)?
        .ok_or_else(|| "command-axis support cancels".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reorthogonalize_against_nonorthogonal_and_dependent_anchors() {
        let anchors = [[0.8, 0.6, 0., 0.], [0.6, 0.8, 0., 0.], [0.8, 0.6, 0., 0.]];
        let mut basis = vec![];
        for row in anchors {
            let mut x = row.to_vec();
            remove_span(&mut x, &basis);
            let n = norm(&x);
            if n > EPS {
                for v in &mut x {
                    *v /= n;
                }
                basis.push(x);
            }
        }
        assert_eq!(basis.len(), 2);
        let mut x = [0.5, -3., 0.25, 0.5];
        remove_span(&mut x, &basis);
        assert!(anchors.iter().all(|v| dot(v, &x).abs() < 1e-14));
        assert_eq!(x[2..], [0.25, 0.5]);
    }
}
