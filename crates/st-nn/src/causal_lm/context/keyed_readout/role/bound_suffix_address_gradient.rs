//! Training-only metric on the witness difference and its orthogonal complement.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixAddressFit {
    Joint,
    AddressOnly,
    ComplementOnly,
    EqualEnergy,
}
impl CausalLmSuffixAddressFit {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "joint" => Ok(Self::Joint),
            "address_only" => Ok(Self::AddressOnly),
            "complement_only" => Ok(Self::ComplementOnly),
            "equal_energy" => Ok(Self::EqualEnergy),
            _ => Err(
                "unknown suffix address fit (joint, address_only, complement_only, equal_energy)"
                    .into(),
            ),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixAddressStepReport {
    pub fit: CausalLmSuffixAddressFit,
    pub witness_slots: [usize; 2],
    /// Norms of the unmodified batch gradient: [address, complement].
    pub gradient_l2: [f64; 2],
    /// Unscaled direction actually passed to the bounded proposal.
    pub direction: Vec<f64>,
    /// Measured on the stored f32 trial, including a rejected or rounded trial.
    pub trial_l2: Option<[f64; 2]>,
}

fn components(v: &[f64], [i, j]: [usize; 2]) -> (Vec<f64>, Vec<f64>) {
    let mut address = vec![0.; v.len()];
    let mut complement = v.to_vec();
    for k in (0..v.len()).step_by(4) {
        let (a, b) = (v[k + i], v[k + j]);
        let odd = 0.5 * a - 0.5 * b;
        let even = 0.5 * a + 0.5 * b;
        address[k + i] = odd;
        address[k + j] = -odd;
        complement[k + i] = even;
        complement[k + j] = even;
    }
    (address, complement)
}
fn length(v: &[f64]) -> f64 {
    norm(v.iter().copied())
}

impl CausalLmSuffixAddressStepReport {
    pub(super) fn new(
        fit: CausalLmSuffixAddressFit,
        slots: [usize; 2],
        raw: &[f64],
    ) -> CausalLmResult<Self> {
        let (a, c) = components(raw, slots);
        let [na, nc] = [length(&a), length(&c)];
        if ![na, nc].into_iter().all(f64::is_finite) {
            return Err("nonfinite suffix gradient channel".into());
        }
        let direction = match fit {
            CausalLmSuffixAddressFit::Joint => raw.to_vec(),
            CausalLmSuffixAddressFit::AddressOnly => a,
            CausalLmSuffixAddressFit::ComplementOnly => c,
            CausalLmSuffixAddressFit::EqualEnergy => (0..raw.len())
                .map(|i| {
                    let x = if na == 0. { 0. } else { a[i] / na };
                    let y = if nc == 0. { 0. } else { c[i] / nc };
                    x + y
                })
                .collect(),
        };
        Ok(Self {
            fit,
            witness_slots: slots,
            gradient_l2: [na, nc],
            direction,
            trial_l2: None,
        })
    }
    pub(super) fn measure(&mut self, from: &[f32], to: &[f32]) {
        let delta = from
            .iter()
            .zip(to)
            .map(|(&a, &b)| f64::from(b) - f64::from(a))
            .collect::<Vec<_>>();
        let (a, c) = components(&delta, self.witness_slots);
        self.trial_l2 = Some([length(&a), length(&c)]);
    }
}

// Shorten the whole ray at the first box face; independently clipping its
// coordinates would rotate a pure or equal-energy update into another channel.
pub(super) fn box_distance(point: &[f32], direction: &[f64], slope: f64, radius: f64) -> f64 {
    point.iter().zip(direction).fold(radius, |d, (&x, &g)| {
        if g == 0. {
            return d;
        }
        let cap = f64::from(StoredSuffixReadout::LIMIT).copysign(g);
        d.min((cap - f64::from(x)) / (g / slope))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_uses_configured_slots_and_one_metric_across_blocks() {
        let v = [2., 3., -5., 4., 1., 2., 9., 5.];
        let (a, c) = components(&v, [0, 3]);
        assert_eq!(a, [-1., 0., 0., 1., -2., 0., 0., 2.]);
        assert_eq!(c, [3., 3., -5., 3., 3., 2., 9., 3.]);
        let h =
            CausalLmSuffixAddressStepReport::new(CausalLmSuffixAddressFit::EqualEnergy, [0, 3], &v)
                .unwrap();
        let (a, c) = components(&h.direction, [0, 3]);
        assert!((length(&a) - 1.).abs() < 1e-12 && (length(&c) - 1.).abs() < 1e-12);
    }
    #[test]
    fn zero_channel_is_not_filled_and_a_box_face_limits_the_whole_ray() {
        use CausalLmSuffixAddressFit::*;
        for fit in [Joint, AddressOnly, ComplementOnly, EqualEnergy] {
            let h = CausalLmSuffixAddressStepReport::new(fit, [0, 3], &[0.; 4]).unwrap();
            assert_eq!(h.direction, [0.; 4]);
            assert_eq!(h.gradient_l2, [0.; 2]);
        }
        let h =
            CausalLmSuffixAddressStepReport::new(EqualEnergy, [0, 3], &[1., 0., 0., 1.]).unwrap();
        assert_eq!(h.gradient_l2[0], 0.);
        assert!((length(&h.direction) - 1.).abs() < 1e-12);
        assert_eq!(box_distance(&[64., 0.], &[1., 1.], 2_f64.sqrt(), 1.), 0.);
        assert_eq!(
            box_distance(&[63.5, 0.], &[1., -1.], 2_f64.sqrt(), 1.),
            0.5 * 2_f64.sqrt()
        );
    }
}
