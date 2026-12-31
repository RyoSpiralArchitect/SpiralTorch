// Products of two finite f32s are exact in f64. Carry the rounding remainders
// of their sums so that a small midpoint offset is not lost between large terms.
#[derive(Clone, Default)]
pub(in crate::causal_lm) struct Partials(Vec<f64>);

// LCM(1..=MAX_ANSWER) makes all token weights exact integers in f64.
// The product with any accepted answer count (<=128) is also exact.
const DENOMINATOR: u64 = 144_403_552_893_600;
const _: () = assert!(crate::causal_lm::NativeCausalLmSpanCommandFit::MAX_ANSWER == 32);

impl Partials {
    fn add_product(&mut self, x: f64, scale: f64) {
        let hi = x * scale;
        self.add(hi);
        self.add(x.mul_add(scale, -hi));
    }

    pub(in crate::causal_lm) fn add_token<const N: usize>(&mut self, n: usize, terms: [f64; N]) {
        debug_assert!((1..=32).contains(&n));
        let scale = (DENOMINATOR / n as u64) as f64;
        for x in terms {
            self.add_product(x, scale);
        }
    }

    pub(in crate::causal_lm) fn add_mean_penalty(&mut self, count: usize, penalty: f64) {
        self.add_product(penalty, (DENOMINATOR * count as u64) as f64);
    }

    pub(in crate::causal_lm) fn answer_mean(&self, count: usize) -> f64 {
        let den = (DENOMINATOR * count as u64) as f64;
        let mut q = self.total() / den;
        // Avoid double rounding at an f64 midpoint. Compare twice the exact
        // remainder to a full step, including when that step is subnormal.
        loop {
            let mut residual = self.clone();
            residual.add_product(-q, den);
            let sign = residual.leading();
            if sign == 0. {
                return q;
            }
            let next = if sign > 0. {
                q.next_up()
            } else {
                q.next_down()
            };
            for x in &mut residual.0 {
                *x *= 2.;
            }
            residual.add_product(q - next, den);
            let edge = residual.leading();
            if edge == 0. {
                return if q.to_bits() & 1 == 0 { q } else { next };
            }
            if (edge > 0.) != (sign > 0.) {
                return q;
            }
            q = next;
        }
    }

    pub(in crate::causal_lm) fn add(&mut self, mut x: f64) {
        let mut used = 0;
        for i in 0..self.0.len() {
            let mut y = self.0[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0. {
                self.0[used] = lo;
                used += 1;
            }
            x = hi;
        }
        self.0.truncate(used);
        if x != 0. {
            self.0.push(x);
        }
    }

    pub(in crate::causal_lm) fn total(&self) -> f64 {
        let Some((&largest, mut tail)) = self.0.split_last() else {
            return 0.;
        };
        let mut hi = largest;
        while let Some((&y, rest)) = tail.split_last() {
            let next = hi + y;
            let lo = y - (next - hi);
            hi = next;
            if lo != 0. {
                // A same-sign remainder distinguishes a strict crossing from a half-even tie.
                if rest
                    .last()
                    .is_some_and(|x| x.is_sign_positive() == lo.is_sign_positive())
                {
                    let step = 2. * lo;
                    let next = hi + step;
                    if next - hi == step {
                        hi = next;
                    }
                }
                break;
            }
            tail = rest;
        }
        hi
    }

    pub(super) fn leading(&self) -> f64 {
        self.0.last().copied().unwrap_or(0.)
    }

    pub(in crate::causal_lm) fn accumulate(&mut self, other: &Self) {
        for &x in &other.0 {
            self.add(x);
        }
    }

    // Canonical largest-first remainder after the public mean. Never serialize
    // the accumulation order or untrusted internal expansion state.
    pub(in crate::causal_lm) fn corrections(&self, mean: f64) -> Vec<f64> {
        let mut rest = self.clone();
        rest.add_token(1, [-mean]);
        let mut words = vec![];
        while rest.leading() != 0. {
            let x = rest.total();
            words.push(x);
            rest.add(-x);
        }
        words
    }

    pub(in crate::causal_lm) fn from_corrections(mean: f64, terms: &[f64]) -> Option<Self> {
        // Bounded f32 logits and at most 32 token terms are far below 2^200
        // even after scaling. A canonical remainder sheds >=52 bits per word.
        if !(0. ..=2_f64.powi(140)).contains(&mean)
            || terms.len() > 32
            || terms
                .iter()
                .any(|x| !(0. ..=2_f64.powi(200)).contains(&x.abs()))
        {
            return None;
        }
        let mut cost = Self::default();
        cost.add_token(1, [mean]);
        for &x in terms {
            cost.add(x);
        }
        (cost.leading() >= 0.
            && cost.answer_mean(1).to_bits() == mean.to_bits()
            && cost.corrections(mean) == terms)
            .then_some(cost)
    }

    pub(in crate::causal_lm) fn difference(&self, other: &Self) -> Self {
        let mut delta = self.clone();
        for &x in &other.0 {
            delta.add(-x);
        }
        delta
    }

    pub(in crate::causal_lm) fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.difference(other).leading().total_cmp(&0.)
    }

    pub(super) fn unit_ratio(mut self, denominator: &Partials) -> f32 {
        let sign = self.leading();
        if sign == 0. {
            return 0.;
        }
        if sign < 0. {
            for v in &mut self.0 {
                *v = -*v;
            }
        }
        // A binary64 quotient is a cheap estimate, not a rounding decision:
        // even a normal ratio can land on an f32 midpoint after the first rounding.
        let one = 1f32.to_bits();
        let guess = ((self.total() / denominator.total()).clamp(0., 1.) as f32).to_bits();
        let above = |lower: u32| {
            let midpoint =
                (f64::from(f32::from_bits(lower)) + f64::from(f32::from_bits(lower + 1))) * 0.5;
            let mut difference = Partials(self.0.clone());
            for &d in &denominator.0 {
                let hi = d * midpoint;
                difference.add(-hi);
                difference.add(-d.mul_add(midpoint, -hi));
            }
            let remainder = difference.leading();
            remainder > 0. || (remainder == 0. && lower & 1 != 0)
        };
        let (mut lo, mut hi) = if guess > 0 && !above(guess - 1) {
            (0, guess - 1)
        } else if guess < one && above(guess) {
            (guess + 1, one)
        } else {
            (guess, guess)
        };
        // Positive f32 bit patterns have numeric order, including subnormals.
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if above(mid) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        f32::from_bits(lo).copysign(sign as f32)
    }
}
