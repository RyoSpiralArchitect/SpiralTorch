// Products of two finite f32s are exact in f64. Carry the rounding remainders
// of their sums so that a small midpoint offset is not lost between large terms.
#[derive(Default)]
pub(super) struct Partials(Vec<f64>);

impl Partials {
    pub(super) fn add(&mut self, mut x: f64) {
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

    pub(super) fn total(&self) -> f64 {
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
