//! A training-only proposal for the finite-support, two-weight simplex gate.
use super::*;
#[path = "span_training_order.rs"]
mod order;
pub use order::TrainingCoordinateOrder;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelegationDirection {
    LossGradient,
    TrainingBipolar,
    TrainingOriented,
}

impl DelegationDirection {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "loss_gradient" => Ok(Self::LossGradient),
            "training_bipolar" => Ok(Self::TrainingBipolar),
            "training_oriented" => Ok(Self::TrainingOriented),
            _ => {
                Err("direction must be loss_gradient, training_bipolar or training_oriented".into())
            }
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BipolarDirectionReport {
    /// Facing endpoints of the observed copy and delegate ranges, in physical coordinates.
    pub support: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_order: Option<TrainingCoordinateOrder>,
    /// Nearest point in the continuous switch region, before f32 storage.
    pub projection: [f64; 2],
    /// Feasible stored witness, not necessarily the closest point on the f32 lattice.
    pub target_weights: [f32; 2],
    pub target_distance: f64,
    pub search_radius: f64,
    pub already_at_target: bool,
}

impl BipolarDirectionReport {
    pub(super) fn from_rows(
        slot: StoredSuffixReadout,
        rows: &[Row<'_>],
        origin: &[f32],
        requested: f64,
        infer_order: bool,
    ) -> CausalLmResult<Self> {
        let trust = slot.successor_trust.ok_or("missing source trust")?;
        if !matches!(trust.policy(), ("tag_contrast", "simplex_projection", _, _)) {
            return Err("switch training requires a tag_contrast simplex_projection gate".into());
        }
        let order = TrainingCoordinateOrder::infer(rows.iter().map(|&(row, reference)| {
            let x = trust
                .signal(slot, row.point(1)?.0, 0)?
                .coordinate
                .ok_or("missing physical instruction coordinate")?;
            Ok((reference.is_some(), x))
        }))?;
        let w = origin
            .try_into()
            .map_err(|_| "expected two trust weights")?;
        if infer_order {
            Self::oriented(w, order, requested)
        } else {
            if !order.increasing {
                return Err(
                    "training_bipolar requires positive copy and negative delegate coordinates"
                        .into(),
                );
            }
            Self::project(w, order.boundary(), requested)
        }
    }

    fn oriented(
        origin: [f32; 2],
        order: TrainingCoordinateOrder,
        requested: f64,
    ) -> CausalLmResult<Self> {
        let physical = order.boundary();
        let sign = if order.increasing { 1. } else { -1. };
        let mut r = Self::project_separated(
            [origin[0], origin[1] * sign as f32],
            physical.map(|x| x * sign),
            requested,
        )?;
        r.support = physical;
        r.projection[1] *= sign;
        r.target_weights[1] *= sign as f32;
        r.inferred_order = Some(order);
        Ok(r)
    }

    fn project(origin: [f32; 2], support: [f64; 2], requested: f64) -> CausalLmResult<Self> {
        if !(support[0] > 0. && support[1] < 0.) {
            return Err(
                "training_bipolar requires positive copy and negative delegate coordinates".into(),
            );
        }
        Self::project_separated(origin, support, requested)
    }

    fn project_separated(
        origin: [f32; 2],
        support: [f64; 2],
        requested: f64,
    ) -> CausalLmResult<Self> {
        let [p, neg] = support;
        let n = -neg;
        let limit = f64::from(StoredSuffixReadout::LIMIT);
        if !support.iter().all(|x| x.abs() <= 1.) || p <= neg {
            return Err("expected strictly separated physical coordinate support".into());
        }
        let o = origin.map(f64::from);
        let switched = |a: f64, b: f64| a + b * p >= 2. && a - b * n <= -2.;
        let (projection, target) = if switched(o[0], o[1]) {
            (o, origin)
        } else {
            // Intersect a + b*p >= 2 and a - b*n <= -2 with the coefficient box.
            // Since the parent lies in the box and p,n <= 1, the nearest feasible
            // point outside the region is on one of its two lower edges.
            let left = [2. - limit * p, limit];
            let right = [limit * n - 2., limit];
            if left[0] > right[0] {
                return Err("bipolar switch exceeds the stored weight limit".into());
            }
            let apex = [2. * (n - p) / (p + n), 4. / (p + n)];
            let edge = |end: [f64; 2]| {
                let v = [end[0] - apex[0], end[1] - apex[1]];
                let vv = v[0] * v[0] + v[1] * v[1];
                if vv == 0. {
                    return apex;
                }
                let t = (((o[0] - apex[0]) * v[0] + (o[1] - apex[1]) * v[1]) / vv).clamp(0., 1.);
                [apex[0] + t * v[0], apex[1] + t * v[1]]
            };
            let dist2 = |v: [f64; 2]| (v[0] - o[0]).powi(2) + (v[1] - o[1]).powi(2);
            let (a, b) = (edge(left), edge(right));
            let q = if dist2(a) <= dist2(b) { a } else { b };
            if p <= 0. || n <= 0. {
                (q, order::offset_witness(o, q, p, neg)?)
            } else {
                let mut bias = q[0] as f32;
                if f64::from(bias) < left[0] {
                    bias = bias.next_up();
                }
                if f64::from(bias) > right[0] {
                    bias = bias.next_down();
                }
                let a = f64::from(bias);
                if !switched(a, limit) {
                    return Err("no supported stored bipolar switch witness".into());
                }
                // Smallest nonnegative f32 slope giving both switches at this bias.
                // Compare the same f64 preactivations as the deployed gate (no epsilon).
                let (mut lo, mut hi) = (0u32, StoredSuffixReadout::LIMIT.to_bits());
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if switched(a, f64::from(f32::from_bits(mid))) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                (q, [bias, f32::from_bits(lo)])
            }
        };
        let distance = role_step_distance(&origin, &target);
        let search_radius = segment_search_radius(&origin, &target, distance, requested);
        Ok(Self {
            support,
            inferred_order: None,
            projection,
            target_weights: target,
            target_distance: distance,
            search_radius,
            already_at_target: origin == target,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn symmetric_and_asymmetric_switches_are_projected_in_weight_space() {
        for (o, x, want) in [
            ([0., 0.], [0.25, -0.25], [0., 8.]),
            ([0., 0.], [1., -0.5], [-2. / 3., 8. / 3.]),
            ([3., 4.], [1., -1.], [2.5, 4.5]),
            ([-3., 4.], [1., -1.], [-2.5, 4.5]),
            ([64., 64.], [0.25, -0.25], [14., 64.]),
            ([0., 0.], [1. / 32., -1. / 32.], [0., 64.]),
        ] {
            let r = BipolarDirectionReport::project(o, x, 128.).unwrap();
            for (v, w) in r.projection.into_iter().zip(want) {
                assert!((v - w).abs() < 1e-12);
            }
            let [a, b] = r.target_weights.map(f64::from);
            assert!(a + b * x[0] >= 2. && a + b * x[1] <= -2.);
            assert_eq!(
                capped_segment(&o, &r.target_weights, r.search_radius),
                r.target_weights
            );
            assert!(!r.already_at_target);
            let terminal = BipolarDirectionReport::project(r.target_weights, x, 128.).unwrap();
            assert!(terminal.already_at_target);
            assert_eq!(terminal.search_radius, 0.);
        }
    }
    #[test]
    fn ordered_projection_handles_both_polarities_offset_intervals_and_a_zero_boundary() {
        for (c, d, bias, slope) in [
            (0.75, 0.25, -4., 8.),
            (-0.25, -0.75, 4., 8.),
            (0., -0.5, 2., 8.),
            (0.5, 0., -2., 8.),
        ] {
            for refl in [1., -1.] {
                let cc = refl * c;
                let dd = refl * d;
                let order =
                    TrainingCoordinateOrder::infer([(false, cc), (true, dd)].into_iter().map(Ok))
                        .unwrap();
                let r = BipolarDirectionReport::oriented([0.; 2], order, 100.).unwrap();
                assert_eq!(r.support, [cc, dd]);
                assert_eq!(r.target_weights, [bias as f32, (refl * slope) as f32]);
                assert_eq!(r.projection, [bias, refl * slope]);
                assert_eq!(r.inferred_order.as_ref().unwrap().increasing, refl > 0.);
                let at = BipolarDirectionReport::oriented(
                    r.target_weights,
                    r.inferred_order.unwrap(),
                    1.,
                )
                .unwrap();
                assert!(at.already_at_target);
                assert_eq!(at.search_radius, 0.);
            }
        }
    }
    #[test]
    fn projections_satisfy_triangle_optimality_and_stored_switches_across_the_box() {
        for ip in -15..=16 {
            let p = f64::from(ip) / 16.;
            for iq in -16..ip {
                let q = f64::from(iq) / 16.;
                let apex = [-2. * (p + q) / (p - q), 4. / (p - q)];
                let vertices = [apex, [2. - 64. * p, 64.], [-2. - 64. * q, 64.]];
                for w in [
                    [-64., -64.],
                    [-64., 64.],
                    [64., 64.],
                    [3.125, 17.25],
                    [0., 0.],
                ] {
                    let r = BipolarDirectionReport::project_separated(w, [p, q], 1.5).unwrap();
                    let [a, b] = r.target_weights.map(f64::from);
                    assert!(
                        a.abs() <= 64. && b.abs() <= 64. && a + b * p >= 2. && a + b * q <= -2.
                    );
                    let [x, y] = r.projection;
                    assert!(x + y * p >= 2. - 1e-12 && x + y * q <= -2. + 1e-12);
                    for v in vertices {
                        assert!(
                            (f64::from(w[0]) - x) * (v[0] - x) + (f64::from(w[1]) - y) * (v[1] - y)
                                < 1e-9
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn unsupported_and_unreachable_targets_are_not_silently_clipped() {
        for x in [
            [0., -1.],
            [1., 0.],
            [1., 1.],
            [f64::INFINITY, -1.],
            [1., f64::NAN],
            [1. / 64., -1. / 64.],
        ] {
            assert!(BipolarDirectionReport::project([0.; 2], x, 1.).is_err());
        }
        let point = [1., 2_f32.powi(-60)];
        let next = 1_f64.next_up();
        assert_eq!(segment_search_radius(&[0.; 2], &point, 1., 2.), next);
        assert_ne!(capped_segment(&[0.; 2], &point, 1.), point);
        assert_eq!(capped_segment(&[0.; 2], &point, next), point);
        let r = BipolarDirectionReport::project([0.; 2], [0.25, -0.25], 0.5).unwrap();
        assert_eq!(r.search_radius, 0.5);
        assert_eq!(
            capped_segment(&[0.; 2], &r.target_weights, r.search_radius),
            [0., 0.5]
        );
    }
}
