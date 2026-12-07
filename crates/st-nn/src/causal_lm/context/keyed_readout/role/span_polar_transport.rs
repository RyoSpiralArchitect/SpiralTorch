//! Orient a governor-independent modifier feature in the frozen lexical coordinate of its field.
use super::*;

type Indices = [[usize; 2]; 3];
type Lanes = [[f64; 2]; 3];

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frame {
    governors: [usize; 2],
    center_bits: [[u32; 2]; 2],
    radius_bits: [[u32; 2]; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    block_trace_bits: Option<[[u32; 2]; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanPolarFrameReport {
    pub governors: [usize; 2],
    pub center: [f64; 2],
    pub radius: [f64; 2],
    /// Unscaled positive training gap energy [shared polarized carrier, governor-conditioned].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_traces: Option<[f64; 2]>,
}

fn pack(x: f64) -> [u32; 2] {
    [x.to_bits() as u32, (x.to_bits() >> 32) as u32]
}
fn unpack([lo, hi]: [u32; 2]) -> f64 {
    f64::from_bits(u64::from(lo) | (u64::from(hi) << 32))
}

impl CausalLmSpanPolarFrameReport {
    pub(super) fn valid(&self) -> bool {
        self.block_traces.is_none_or(|t| blocks::factors(t).is_ok())
            && (0..2).all(|l| {
                (1..=384).contains(&self.governors[l])
                    && self.center[l].abs() <= 131072.
                    && (0. ..=131072.).contains(&self.radius[l])
                    && !self.radius[l].is_sign_negative()
                    && (self.governors[l] != 1 || self.radius[l] == 0.)
            })
    }
    fn orientation(&self, side: usize, lane: f64) -> f64 {
        let r = self.radius[side];
        if r == 0. {
            return 0.;
        }
        let d = lane - self.center[side];
        d / libm::hypot(d, r)
    }
}

impl Frame {
    pub(super) fn same_orientation(&self, other: &Self) -> bool {
        self.governors == other.governors
            && self.center_bits == other.center_bits
            && self.radius_bits == other.radius_bits
    }
    /// Each distinct observed governor has one vote per field. No labels or held cohort statistics.
    pub(super) fn fit(rows: &[(Indices, Lanes)]) -> CausalLmResult<Self> {
        if rows.is_empty() || rows.len() > 128 {
            return Err("invalid lexical frame row count".into());
        }
        let (mut governors, mut center, mut radius) = ([0; 2], [0.; 2], [0.; 2]);
        for l in 0..2 {
            let mut distinct = BTreeMap::new();
            for (keys, lanes) in rows {
                for (k, s) in keys.iter().zip(lanes) {
                    if k[l] == 0 {
                        continue;
                    } // Missing marker, never a zero-valued vote.
                    if !s[l].is_finite() || distinct.insert(k[l], s[l]).is_some_and(|v| v != s[l]) {
                        return Err("inconsistent frozen lexical coordinate".into());
                    }
                }
            }
            let mut v: Vec<_> = distinct.into_values().collect();
            if v.is_empty() {
                return Err("lexical frame has an unobserved field".into());
            }
            v.sort_by(f64::total_cmp); // Independent of case order and of marker table slot numbers.
            governors[l] = v.len();
            if v[0] == v[v.len() - 1] {
                center[l] = v[0];
            } else {
                let n = v.len() as f64;
                center[l] = v.iter().sum::<f64>() / n;
                radius[l] = libm::sqrt(
                    v.iter()
                        .map(|&x| (x - center[l]) * (x - center[l]))
                        .sum::<f64>()
                        / n,
                );
            }
        }
        let frame = Self {
            governors,
            center_bits: center.map(pack),
            radius_bits: radius.map(pack),
            block_trace_bits: None,
        };
        if !frame.report().valid() {
            return Err("invalid fitted lexical frame".into());
        }
        Ok(frame)
    }

    pub(super) fn report(&self) -> CausalLmSpanPolarFrameReport {
        CausalLmSpanPolarFrameReport {
            governors: self.governors,
            center: self.center_bits.map(unpack),
            radius: self.radius_bits.map(unpack),
            block_traces: self.block_trace_bits.map(|t| t.map(unpack)),
        }
    }

    pub(super) fn calibrate_blocks(
        &mut self,
        table: &mut Table,
        cases: &[fit::Example],
    ) -> CausalLmResult<()> {
        let traces = blocks::traces(table, cases);
        blocks::scale(table, traces)?;
        self.block_trace_bits = Some(traces.map(pack));
        Ok(())
    }

    /// Intern the same f32 feature for fit and serve. Replace lexical lanes with the multipliers
    /// actually used for that marker; cached decoder states are never mutated.
    pub(super) fn orient(
        &self,
        table: &mut Table,
        markers: &mut [Indices],
        lanes: &mut [Lanes],
    ) -> CausalLmResult<()> {
        if markers.len() != lanes.len() || !(1..=128).contains(&markers.len()) {
            return Err("invalid polar carrier batch".into());
        }
        let report = self.report();
        let width = table.rows[0].len();
        let joint = table.source == Feature::LocalPolarizedGoverned;
        if !report.valid()
            || !(1..=table.source.parameter_width(MAX_WIDTH)).contains(&width)
            || (joint && width % 2 != 0)
        {
            return Err("invalid polar carrier coordinates".into());
        }
        let mut output = vec![vec![0.; width]];
        let mut cache = BTreeMap::new();
        for (m, z) in markers.iter_mut().zip(lanes) {
            for (ids, by_side) in m.iter_mut().zip(z) {
                for (side, slot) in ids.iter_mut().enumerate() {
                    if *slot == 0 {
                        by_side[side] = 0.;
                        continue;
                    }
                    if !by_side[side].is_finite() {
                        return Err("nonfinite lexical lane".into());
                    }
                    let g = report.orientation(side, by_side[side]);
                    by_side[side] = g;
                    if g == 0. && !joint {
                        *slot = 0;
                        continue;
                    }
                    let source = *slot;
                    *slot = *cache.entry((source, g.to_bits())).or_insert_with(|| {
                        let i = output.len();
                        output.push(
                            table.rows[source]
                                .iter()
                                .enumerate()
                                .map(|(j, &v)| {
                                    if !joint || j < width / 2 {
                                        (f64::from(v) * g) as f32
                                    } else {
                                        v
                                    }
                                })
                                .collect(),
                        );
                        i
                    });
                }
            }
        }
        table.rows = output;
        Ok(())
    }

    pub(super) fn scale_for_serving(&self, table: &mut Table) -> CausalLmResult<()> {
        if let Some(traces) = self.report().block_traces {
            blocks::scale(table, traces)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> (Indices, Lanes) {
        ([[1, 2], [2, 1], [0, 1]], [[-4., 12.], [2., 8.], [31., 8.]])
    }
    #[test]
    fn fit_counts_governors_not_frequency_and_centers_fields_separately() {
        let (i, z) = data();
        let r = Frame::fit(&[(i, z); 3]).unwrap().report();
        assert_eq!(r.governors, [2, 2]);
        assert_eq!(r.center, [-1., 10.]);
        assert_eq!(r.radius, [3., 2.]);
        let shuffled = ([i[2], i[0], i[1]], [z[2], z[0], z[1]]);
        assert_eq!(Frame::fit(&[shuffled, (i, z)]).unwrap().report(), r);
        let mut wrong = z;
        wrong[0][0] += 1.;
        assert!(Frame::fit(&[(i, z), (i, wrong)]).is_err());
        assert!(Frame::fit(&[([[0, 1]; 3], z)]).is_err());
    }

    #[test]
    fn polar_transport_is_odd_bounded_and_invariant_to_a_positive_change_of_units() {
        let (ids, z) = data();
        let r = Frame::fit(&[(ids, z)]).unwrap().report();
        let t = Frame::fit(&[(ids, z.map(|v| v.map(|x| 5. * x + 17.)))])
            .unwrap()
            .report();
        for (l, c) in r.center.into_iter().enumerate() {
            for k in [0., 0.25, 7., 31.] {
                let s = r.orientation(l, c + k);
                assert_eq!(s, -r.orientation(l, c - k));
                assert!(s.abs() <= 1. && (s - t.orientation(l, (c + k) * 5. + 17.)).abs() < 1e-14);
            }
        }
        let flat = Frame::fit(&[(ids, [[37., -2.]; 3])]).unwrap().report();
        assert_eq!(flat.radius, [0.; 2]);
        assert_eq!(flat.orientation(0, 1234.), 0.);
        let mut bogus = r;
        bogus.radius[1] = f64::NAN;
        assert!(!bogus.valid());
    }

    #[test]
    fn zero_polarity_does_not_delete_the_observed_governor_block() {
        let (ids, _) = data();
        let f = Frame::fit(&[(ids, [[1., 1.]; 3])]).unwrap();
        let mut t = Table::new(1, Feature::LocalPolarizedGoverned);
        t.rows.push(vec![1., -0.75]);
        let mut m = [[[1, 0]; 3]];
        let mut lanes = [[[3., 2.]; 3]];
        f.orient(&mut t, &mut m, &mut lanes).unwrap();
        assert_eq!(t.rows[m[0][0][0]], [0., -0.75]);
        assert_eq!(m[0][0][1], 0);
        assert_eq!(t.rows[0], [0., 0.]);
    }
    #[test]
    fn shared_carrier_gets_opposite_features_and_bare_lane_stays_zero() {
        let (ids, z) = data();
        let f = Frame::fit(&[(ids, z)]).unwrap();
        let mut table = Table::new(2, Feature::LocalPolarizedCarrier);
        table.rows.push(vec![0.6, -0.8]);
        let mut ix = [[[1, 1], [1, 1], [0, 1]]; 2];
        let mut acts = [z, z];
        f.orient(&mut table, &mut ix, &mut acts).unwrap();
        assert_eq!(acts[0][2][0], 0.);
        assert_eq!(acts[0][0][0], -acts[0][1][0]);
        assert_eq!(ix[0], ix[1]);
        assert_eq!(ix[0][2][0], 0);
        let a = &table.rows[ix[0][0][0]];
        let b = &table.rows[ix[0][1][0]];
        assert_ne!(a, &[0., 0.]);
        assert_eq!([a[0], a[1]], [-b[0], -b[1]]);
        assert_eq!(table.rows[ix[0][0][0]], table.rows[ix[0][1][1]]);
        let c = ix.map(|m| fit::Example {
            lexical: [-0.1, 0.3, 0.7],
            m,
            y: 1,
        });
        let w = [0.2, 0.4, -0.5, 0.1];
        let pass = |v: &[f64]| {
            fit::gradients(
                &table,
                &c,
                Mode::Both,
                v,
                0.,
                &[],
                residual::Objective::None,
            )
        };
        let (_, grad, _, _) = pass(&w);
        assert!(grad.iter().all(|x| x.abs() > 1e-6));
        for j in 0..4 {
            let measure = |d: f64| {
                let mut v = w;
                v[j] += d;
                pass(&v).0
            };
            assert!(((measure(1e-5) - measure(-1e-5)) / 2e-5 - grad[j]).abs() < 1e-9);
        }
    }
}
