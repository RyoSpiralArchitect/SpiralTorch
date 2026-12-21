// SPDX-License-Identifier: AGPL-3.0-or-later
//! Optional per-lag overrides on a pooled presence curve.
use super::{
    support::MIN_PER_CLASS, CausalLmResult, CueCurve, CueProjections, CueRows, QueryCueStatus,
    MAX_ROWS,
};
const MAX_CURVES: usize = MAX_ROWS / (2 * MIN_PER_CLASS);
const MAGIC: &[u8; 8] = b"STQBRO07";
const ENTRY: usize = 12;
const PREFIX: usize = MAGIC.len() + 4;

#[derive(Clone, Debug, Default)]
pub(in super::super) struct LagCurves(Vec<(usize, CueCurve)>);

impl LagCurves {
    pub(in super::super) const MAX_BYTES: usize = PREFIX + MAX_CURVES * ENTRY;

    pub(super) fn fit(
        projections: &CueProjections,
        labels: &[usize],
        anchor: Option<CueCurve>,
    ) -> CausalLmResult<Self> {
        let mut curves = Vec::new();
        for (lag, rows) in CueRows::by_lag(projections, labels) {
            if rows.status == QueryCueStatus::Eligible {
                curves.push((lag, CueCurve::fit_rows(rows, anchor)?));
            }
        }
        Ok(Self(curves))
    }

    pub(super) fn get(&self, lag: usize, pooled: CueCurve) -> CueCurve {
        self.0
            .binary_search_by_key(&lag, |e| e.0)
            .map_or(pooled, |i| self.0[i].1)
    }

    pub(in super::super) fn lags(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().map(|e| e.0)
    }

    // One digest covers both the sorted lag table and the unchanged curved
    // reader body. A reader without overrides keeps its original bytes.
    pub(in super::super) fn encode(&self, bytes: &mut Vec<u8>) -> CausalLmResult<()> {
        if !self.0.is_empty() {
            bytes.extend_from_slice(MAGIC);
            bytes.extend_from_slice(&u32::try_from(self.0.len())?.to_le_bytes());
            for &(lag, curve) in &self.0 {
                bytes.extend_from_slice(&u32::try_from(lag)?.to_le_bytes());
                bytes.extend_from_slice(&curve.slope.to_le_bytes());
                bytes.extend_from_slice(&curve.intercept.to_le_bytes());
            }
        }
        Ok(())
    }

    pub(in super::super) fn decode(
        bytes: &[u8],
        positions: usize,
    ) -> CausalLmResult<(Self, &[u8])> {
        if !bytes.starts_with(MAGIC) {
            return Ok((Self::default(), bytes));
        }
        let count = bytes
            .get(MAGIC.len()..PREFIX)
            .ok_or("truncated cue lag header")?;
        let n = u32::from_le_bytes(count.try_into()?) as usize;
        if !(1..=MAX_CURVES).contains(&n) || bytes.len() < PREFIX + ENTRY * n {
            return Err("invalid cue lag count".into());
        }
        let (prefix, rest) = bytes.split_at(PREFIX + ENTRY * n);
        let mut curves = Vec::with_capacity(n);
        let mut previous = 0;
        for chunk in prefix[PREFIX..].as_chunks::<ENTRY>().0 {
            let words = chunk.as_chunks::<4>().0;
            let lag = u32::from_le_bytes(words[0]) as usize;
            if lag <= previous || lag >= positions {
                return Err("expected strictly increasing in-context cue lags".into());
            }
            previous = lag;
            let curve =
                CueCurve::checked(f32::from_le_bytes(words[1]), f32::from_le_bytes(words[2]))?;
            curves.push((lag, curve));
        }
        Ok((Self(curves), rest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_slope_shrinks_offsets_and_retains_pooled_fallback() -> CausalLmResult<()> {
        let mut data = CueProjections {
            scores: vec![],
            lags: vec![],
        };
        let mut labels = vec![];
        for (lag, pos, neg, n) in [
            (2, 0.9, 0.6, 4),
            (5, 0.4, 0.1, 4),
            (1, 0.7, 0.2, 3),
            (3, 0.6, 0.6, 4),
            (4, 0.3, 0.4, 4),
            (0, 0.8, 0.2, 4),
        ] {
            for _ in 0..n {
                data.lags.extend([lag, lag]);
                data.scores.extend([pos, neg]);
                labels.extend([1, 0]);
            }
        }
        let pool = CueCurve::fit(&data.scores, &labels)?;
        let curves = LagCurves::fit(&data, &labels, Some(pool))?;
        assert_eq!(curves.lags().collect::<Vec<_>>(), [2, 5]);
        for lag in 0..=6 {
            let local = curves.get(lag, pool);
            assert_eq!(local.slope, pool.slope);
            assert_eq!(local.score(0.), 0.);
            match lag {
                2 => assert!(local.intercept < pool.intercept),
                5 => assert!(local.intercept > pool.intercept),
                _ => assert_eq!(local.intercept, pool.intercept),
            }
        }
        // Four examples per class: total smoothed target mass is four.
        let local = curves.get(2, pool);
        let mass = 4. * (local.score(0.9) + local.score(0.6));
        assert!((mass - 4. + local.intercept - pool.intercept).abs() < 1e-6);
        assert!(mass > 4.);
        data.scores.reverse();
        data.lags.reverse();
        labels.reverse();
        let reversed = LagCurves::fit(&data, &labels, Some(pool))?;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        curves.encode(&mut a)?;
        reversed.encode(&mut b)?;
        assert_eq!(a, b);
        Ok(())
    }

    #[test]
    fn supported_lags_can_reverse_the_pooled_order_without_fitting_sparse_groups(
    ) -> CausalLmResult<()> {
        let pooled = CueCurve::checked(1., 0.)?;
        let mut data = CueProjections {
            scores: vec![],
            lags: vec![],
        };
        let mut labels = vec![];
        // The negative at lag 2 beats the positive at lag 6 before calibration.
        for (lag, positive, negative, n) in [
            (6, 0.6, 0.3, 4),
            (2, 0.95, 0.7, 4),
            (3, 0.9, 0.5, 3),
            (4, 0.2, 0.3, 4),
            (5, 0.6, 0.6, 4),
            (0, 0.8, 0.1, 4),
        ] {
            for _ in 0..n {
                data.lags.extend([lag, lag]);
                data.scores.extend([positive, negative]);
                labels.extend([1, 0]);
            }
        }
        let curves = LagCurves::fit(&data, &labels, None)?;
        assert_eq!(curves.lags().collect::<Vec<_>>(), [2, 6]);
        assert!(curves.get(6, pooled).score(0.6) > curves.get(2, pooled).score(0.7));
        for lag in [0, 1, 3, 4, 5, 7] {
            assert_eq!(curves.get(lag, pooled).score(0.6), pooled.score(0.6));
        }
        let mut bytes = Vec::new();
        curves.encode(&mut bytes)?;
        data.lags.reverse();
        data.scores.reverse();
        labels.reverse();
        let mut reversed = Vec::new();
        LagCurves::fit(&data, &labels, None)?.encode(&mut reversed)?;
        assert_eq!(bytes, reversed);
        assert_eq!(
            LagCurves::decode(&bytes, 7)?.0.lags().collect::<Vec<_>>(),
            [2, 6]
        );
        assert!(LagCurves::decode(&bytes, 6).is_err());
        bytes[24..28].copy_from_slice(&2u32.to_le_bytes());
        assert!(LagCurves::decode(&bytes, 7).is_err());
        Ok(())
    }
}
