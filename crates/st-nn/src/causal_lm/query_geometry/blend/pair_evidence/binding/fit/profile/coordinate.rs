// SPDX-License-Identifier: AGPL-3.0-or-later
//! Independently route the two controls without changing the opposition gate.
use super::*;

pub(in super::super) fn check_coordinates(
    rows: usize,
    coordinates: Option<&[f64]>,
) -> CausalLmResult<()> {
    if let Some(t) = coordinates {
        if t.len() != rows || !t.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err("expected one finite curve coordinate in [0, 1] per row".into());
        }
    }
    Ok(())
}

pub(super) fn coordinate(coordinates: Option<&[f64]>, i: usize, a: f64) -> f64 {
    coordinates.map_or(a, |t| t[i])
}

impl QueryGeometryBlend {
    fn source_rows(&self, rows: usize, logits: &[f32], pairs: &[usize]) -> CausalLmResult<usize> {
        if logits.len() != self.pair_mass_logit_count(rows)?
            || !logits.iter().all(|v| v.is_finite())
        {
            return Err("expected finite binding logits".into());
        }
        self.pair_contrast_count(rows, pairs)?;
        Ok(logits.len() / rows)
    }

    /// Bhattacharyya affinity between the distribution on the pair union
    /// and the same distribution after swapping the two sources in every
    /// pair. Compute from pre-binding logits, never from target tokens.
    pub fn binding_source_affinities(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
    ) -> CausalLmResult<Vec<f64>> {
        let cols = self.source_rows(rows, logits, pairs)?;
        let mut out = Vec::with_capacity(rows);
        for z in logits.chunks_exact(cols) {
            let peak = f64::from(
                pairs
                    .iter()
                    .map(|&i| z[i])
                    .fold(f32::NEG_INFINITY, f32::max),
            );
            let mut overlap = sum::Sum::default();
            let mut mass = sum::Sum::default();
            for &[left, right] in pairs.as_chunks::<2>().0 {
                let x = f64::from(z[left]) - peak;
                let y = f64::from(z[right]) - peak;
                // Take the mean in log space before exponentiation: the
                // product of the two masses can underflow even if its root does not.
                overlap.add(2. * ((x + y) * 0.5).exp());
                mass.add(x.exp() + y.exp());
            }
            out.push((overlap.value() / mass.value()).min(1.));
        }
        Ok(out)
    }

    /// Intervention, not an inverse of the row statistic. Set *each*
    /// disjoint pair's affinity to the same requested value per row.
    /// Preserve its log mass and winning source, or tie at one. Reject
    /// an ambiguous orientation rather than breaking an input tie.
    pub fn binding_source_affinity_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        affinities: &[f64],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.source_rows(rows, logits, pairs)?;
        if affinities.len() != rows || affinities.iter().any(|&t| !(0. < t && t <= 1.)) {
            return Err("expected one finite source affinity in (0, 1] per row".into());
        }
        let mut out = logits.to_vec();
        for (z, &t) in out.chunks_exact_mut(cols).zip(affinities) {
            // gap = 2 acosh(1/t), avoiding both reciprocal overflow and
            // cancellation near a tie. Work relative to the old peak.
            let gap = 2. * (((1. - t) * (1. + t)).sqrt().ln_1p() - t.ln());
            let tail = (-gap).exp().ln_1p();
            for &[i, j] in pairs.as_chunks::<2>().0 {
                let (hi, lo) = if z[i] >= z[j] { (i, j) } else { (j, i) };
                if z[hi] == z[lo] && t < 1. {
                    return Err("cannot assign a preferred source to a tied pair".into());
                }
                let peak = f64::from(z[hi]);
                let local = (f64::from(z[lo]) - peak).exp().ln_1p();
                let shift = local - tail;
                let high = (peak + shift) as f32;
                let low = (peak + (shift - gap)) as f32;
                let actual = f64::from(high) - f64::from(low);
                let drift = (f64::from(high) - peak) + ((-actual).exp().ln_1p() - local);
                if !drift.is_finite()
                    || drift.abs() > 1e-5
                    || (actual - gap).abs() > 1e-5
                    || (t < 1. && high <= low)
                {
                    return Err("cannot preserve source affinity and pair mass in f32".into());
                }
                z[hi] = high;
                z[lo] = low;
            }
        }
        Ok(out)
    }
}
