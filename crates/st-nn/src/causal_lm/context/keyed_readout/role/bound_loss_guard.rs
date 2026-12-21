//! Compare represented row losses without rounding either side to a mean first.
use super::CausalLmPairedRoleCommonStatus;
use crate::causal_lm::context::keyed_readout::expansion::Partials;

fn row_gain<const N: usize>(before: [f64; N], trial: [f64; N]) -> Partials {
    let mut sum = Partials::default();
    for (a, b) in before.into_iter().zip(trial) {
        sum.add(a);
        sum.add(-b);
    }
    sum
}

pub(super) fn protects_successor(before: [f64; 2], trial: [f64; 2]) -> bool {
    trial[1] < before[1] && row_gain(before, trial).leading() >= 0.
}

#[derive(Default)]
pub(super) struct Gain {
    lower: Partials,
    upper: Partials,
}

// Exponent of the least significant set bit of a nonzero, finite binary64.
// Normal numbers have an implicit bit at 52; subnormals share exponent -1074.
fn low_bit(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);
    biased.max(1) - 1075 + fraction.trailing_zeros().min(52) as i32
}

impl Gain {
    pub(super) fn add(&mut self, x: f64) {
        self.lower.add(x);
        self.upper.add(x);
    }

    pub(super) fn product(&mut self, weight: f64, x: f64) {
        if weight == 0. || x == 0. {
            return;
        }
        let product = weight * x;
        let residual = weight.mul_add(x, -product);
        self.add(product);
        // Even a zero or subnormal FMA remainder is exact if the entire
        // product is on the binary64 grid. Otherwise enclose the lost tail.
        if residual.is_normal() || low_bit(weight) + low_bit(x) >= -1074 {
            self.add(residual);
        } else {
            self.lower.add(residual.next_down());
            self.upper.add(residual.next_up());
        }
    }

    pub(super) fn status(&self) -> CausalLmPairedRoleCommonStatus {
        use CausalLmPairedRoleCommonStatus::*;
        if self.lower.leading() > 0. {
            Accepted
        } else if self.upper.leading() < 0. {
            WouldRegress
        } else {
            NoMeasuredGain
        }
    }
}

/// Require a visible drop first. Use the same binary64 coefficients as the
/// forward and gradient passes, but compare the stored losses before averaging.
pub(super) fn confirm_crossed_gain(
    before: [f64; 4],
    trial: [f64; 4],
    full_weight: f64,
    crossed: (f64, [f64; 4], [f64; 4]),
    outside: Option<(f64, [f64; 4], [f64; 4])>,
) -> CausalLmPairedRoleCommonStatus {
    if row_gain(before, trial).leading() < 0. {
        return CausalLmPairedRoleCommonStatus::WouldRegress;
    }
    let mut gain = Gain::default();
    for (weight, old, new) in [(full_weight, before, trial), crossed]
        .into_iter()
        .chain(outside)
    {
        for (x, y) in old.into_iter().zip(new) {
            if x != y {
                gain.product(weight, x);
                gain.product(weight, -y);
            }
        }
    }
    gain.status()
}

#[cfg(test)]
mod tests {
    use super::*;
    use CausalLmPairedRoleCommonStatus::*;

    #[test]
    fn rounded_quartet_drops_while_the_stored_terms_get_worse() {
        let mix = 0.8_f64;
        let displayed = |full, crossed| (1. - mix) * full + mix * crossed;
        assert!(displayed(226., 91.) < displayed(230., 90.));
        let check =
            |w| confirm_crossed_gain([230.; 4], [226.; 4], 1. - w, (w, [90.; 4], [91.; 4]), None);
        assert_eq!(check(mix), WouldRegress);
        assert_eq!(check(mix.next_down()), Accepted);
        assert_eq!(
            confirm_crossed_gain(
                [230.; 4],
                [226.; 4],
                1. - mix,
                (0.5, [90.; 4], [91.; 4]),
                Some((mix - 0.5, [90.; 4], [91.; 4]))
            ),
            WouldRegress
        );
    }

    #[test]
    fn zero_ce_weight_does_not_invent_an_adverse_contribution() {
        let (mix, weight) = (0.2, 0.8);
        let full = super::super::crossed_first::full_weight(mix, weight);
        assert_eq!(full, 0.);
        assert_eq!(
            confirm_crossed_gain(
                [2_f64.powi(56); 4],
                [2_f64.powi(55); 4],
                full,
                (mix, [0.; 4], [0.; 4]),
                Some((weight, [64.; 4], [63.; 4]))
            ),
            Accepted
        );
    }

    #[test]
    fn exact_subnormal_gain_survives_cancellation_but_half_a_word_is_uncertain() {
        let t = f64::from_bits(1);
        let big = 2_f64.powi(55);
        let check = |tail| {
            confirm_crossed_gain(
                [big, 102., tail, 0.],
                [big, 98., 0., 0.],
                0.5,
                (0.5, [92.; 4], [93.; 4]),
                None,
            )
        };
        assert_eq!(check(8. * t), Accepted);
        assert_eq!(check(t), NoMeasuredGain);
        assert_eq!(check(0.), NoMeasuredGain);
        assert_eq!(low_bit(-t), -1074);
        assert_eq!(low_bit(f64::MIN_POSITIVE), -1022);
        assert_eq!(low_bit(0.5), -1);
        assert_eq!(low_bit(1.0_f64.next_up()), -52);
    }

    #[test]
    fn equal_displayed_means_cannot_hide_a_lost_row() {
        let big = 2_f64.powi(53);
        let before = [big, 1.3];
        let trial = [big + 2., 0.7];
        assert_eq!(before[0] + before[1], trial[0] + trial[1]);
        assert!(!protects_successor(before, trial));
        assert!(protects_successor([big, 2.], [big + 2., 0.]));
        assert_eq!(
            confirm_crossed_gain(
                [big, 1.3, 0., 0.],
                [big + 2., 0.7, 0., 0.],
                0.,
                (1., [2.; 4], [1.; 4]),
                None
            ),
            WouldRegress
        );
    }
}
