//! Infer the polarity from physical training coordinates, not a serving-time flag.
use super::*;

#[derive(Clone, Debug, Serialize)]
pub struct TrainingCoordinateOrder {
    /// Inclusive extrema; group membership comes only from admitted training examples.
    pub copy_range: [f64; 2],
    pub delegate_range: [f64; 2],
    pub increasing: bool,
}

impl TrainingCoordinateOrder {
    pub(super) fn infer(
        samples: impl IntoIterator<Item = CausalLmResult<(bool, f64)>>,
    ) -> CausalLmResult<Self> {
        let mut ranges = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
        for sample in samples {
            let (delegate, x) = sample?;
            if !x.is_finite() || x.abs() > 1. {
                return Err("invalid physical training coordinate".into());
            }
            let range = &mut ranges[usize::from(delegate)];
            range[0] = range[0].min(x);
            range[1] = range[1].max(x);
        }
        let [copy_range, delegate_range] = ranges;
        if ranges.iter().any(|r| r[0] > r[1]) {
            return Err("missing instruction class".into());
        }
        let increasing = if copy_range[0] > delegate_range[1] {
            true
        } else if copy_range[1] < delegate_range[0] {
            false
        } else {
            return Err("copy and delegate coordinate intervals touch or overlap".into());
        };
        Ok(Self {
            copy_range,
            delegate_range,
            increasing,
        })
    }

    pub(super) fn boundary(&self) -> [f64; 2] {
        if self.increasing {
            [self.copy_range[0], self.delegate_range[1]]
        } else {
            [self.copy_range[1], self.delegate_range[0]]
        }
    }
}

/// With both supports on one side of zero, increasing the slope at a fixed bias
/// can *break* one switch. Search feasible biases at stored slopes instead.
pub(super) fn offset_witness(
    origin: [f64; 2],
    projection: [f64; 2],
    p: f64,
    q: f64,
) -> CausalLmResult<[f32; 2]> {
    let cap = StoredSuffixReadout::LIMIT;
    let at_slope = |s: f32| -> Option<[f32; 2]> {
        if !(0. ..=cap).contains(&s) {
            return None;
        }
        let t = f64::from(s);
        let (lo, hi) = (
            (2. - t * p).max(-f64::from(cap)),
            (-2. - t * q).min(f64::from(cap)),
        );
        if lo > hi {
            return None;
        }
        let near = origin[0].clamp(lo, hi) as f32;
        [near, near.next_down(), near.next_up()]
            .into_iter()
            .filter(|&a| {
                a.abs() <= cap && f64::from(a) + t * p >= 2. && f64::from(a) + t * q <= -2.
            })
            .min_by(|a, b| {
                (f64::from(*a) - origin[0])
                    .abs()
                    .total_cmp(&(f64::from(*b) - origin[0]).abs())
            })
            .map(|a| [a, s])
    };
    let s = projection[1] as f32;
    let distance =
        |v: [f32; 2]| (f64::from(v[0]) - origin[0]).powi(2) + (f64::from(v[1]) - origin[1]).powi(2);
    if let Some(best) = [s, s.next_down(), s.next_up()]
        .into_iter()
        .filter_map(at_slope)
        .min_by(|a, b| distance(*a).total_cmp(&distance(*b)))
    {
        return Ok(best);
    }
    // Width at slope t is (p-q)*t - 4. Once it spans two maximum bias ULPs,
    // a storable bias must fit. Near the cap a narrower band can have no witness.
    let gap = p - q;
    let spacing = f64::from(cap.next_up() - cap);
    let start = ((4. / gap) as f32).next_down().max(0.);
    let end = (((4. + 2. * spacing) / gap) as f32).next_up().min(cap);
    (start.to_bits()..=end.to_bits())
        .map(f32::from_bits)
        .filter_map(at_slope)
        .min_by(|a, b| distance(*a).total_cmp(&distance(*b)))
        .ok_or_else(|| "no supported stored ordered switch witness".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offset_witness_can_require_more_than_the_adjacent_slope_ulps() {
        let p = f64::from(f32::from_bits(1061665752));
        let q = f64::from(f32::from_bits(1060488830));
        let apex = [-2. * (p + q) / (p - q), 4. / (p - q)];
        let [a, b] = offset_witness([0., 0.], apex, p, q).unwrap();
        let near = apex[1] as f32;
        assert_eq!(b.to_bits(), near.to_bits() + 5);
        assert_eq!(a.to_bits(), 3257529297);
        // Even the greatest representable bias allowed by the delegate cannot copy here.
        for bits in near.to_bits() - 1..b.to_bits() {
            let t = f64::from(f32::from_bits(bits));
            let ceiling = -2. - t * q;
            let mut bias = ceiling as f32;
            if f64::from(bias) > ceiling {
                bias = bias.next_down();
            }
            assert!(f64::from(bias) + t * p < 2.);
        }
        assert!(f64::from(a) + f64::from(b) * p >= 2. && f64::from(a) + f64::from(b) * q <= -2.);
    }

    #[test]
    fn order_uses_all_rows_accepts_zero_and_rejects_ambiguous_supervision() {
        let samples = [(true, 0.125), (false, 0.875), (true, 0.), (false, 0.5)];
        for data in [samples.to_vec(), samples.into_iter().rev().collect()] {
            let order = TrainingCoordinateOrder::infer(data.into_iter().map(Ok)).unwrap();
            assert!(order.increasing);
            assert_eq!(order.boundary(), [0.5, 0.125]);
        }
        for data in [
            vec![],
            vec![(false, 1.)],
            vec![(true, 0.), (false, 0.)],
            vec![(true, -1.), (false, 0.), (true, 1.)],
            vec![(true, 0.), (false, f64::NAN)],
        ] {
            assert!(TrainingCoordinateOrder::infer(data.into_iter().map(Ok)).is_err());
        }
    }
}
