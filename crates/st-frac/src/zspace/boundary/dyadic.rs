// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cold tie-breaker for a binary32 polynomial, not for exp or trigonometry.
//! All inputs, including the final factor and lattice coordinates, are dyadic.
use super::{ComplexScalar, Scalar, Terms};
use num_bigint::{BigInt, Sign};

// Keep the exponent separate: a single remote tail need not allocate
// thousands of zero bits at every multiplication.
#[derive(Default)]
struct Binary {
    n: BigInt,
    exp: i64,
}

fn split(x: Scalar) -> (i32, i64) {
    debug_assert!(x.is_finite());
    let field = (x.to_bits() >> 23) & 255;
    let mut m = x.to_bits() & 0x7f_ffff;
    if field != 0 {
        m |= 1 << 23;
    }
    let zeros = m.trailing_zeros().min(23);
    let signed = (m >> zeros) as i32;
    let exp = i64::from(field.max(1)) - 150 + i64::from(zeros);
    (
        if x.is_sign_negative() {
            -signed
        } else {
            signed
        },
        exp,
    )
}

pub(super) fn units(x: Scalar) -> BigInt {
    let (m, e) = split(x);
    BigInt::from(m) << (e + 149)
}

pub(super) fn narrow(n: BigInt, exp: i64) -> Scalar {
    Binary { n, exp }.rounded()
}

#[cfg(test)]
std::thread_local! {
    static ADD_BITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Binary {
    fn add(&mut self, n: BigInt, exp: i64) {
        #[cfg(test)]
        ADD_BITS.with(|total| total.set(total.get() + self.n.bits() + n.bits()));
        if n.sign() == Sign::NoSign {
            return;
        }
        if self.n.sign() == Sign::NoSign {
            self.n = n;
            self.exp = exp;
        } else if exp >= self.exp {
            self.n += n << (exp - self.exp);
        } else {
            self.n <<= self.exp - exp;
            self.n += n;
            self.exp = exp;
        }
    }

    fn scaled(&mut self, x: &Self, factor: Scalar) {
        if factor != 0. && x.n.sign() != Sign::NoSign {
            let (m, e) = split(factor);
            self.add(&x.n * m, x.exp + e);
        }
    }

    fn term(&mut self, terms: Terms, k: usize, x: Scalar) {
        if x == 0. {
            return;
        }
        let (m, e) = split(x);
        match terms {
            Terms::Value => self.add(m.into(), e),
            Terms::Dz => self.add(BigInt::from(k) * m, e),
            Terms::Ds { start, step } => {
                let (a, ea) = split(start);
                let (b, eb) = split(step);
                self.add(BigInt::from(m) * a, e + ea);
                self.add(BigInt::from(k) * m * b, e + eb);
            }
        }
    }

    fn rounded(&self) -> Scalar {
        let sign = match self.n.sign() {
            Sign::NoSign => return 0.,
            Sign::Minus => 1 << 31,
            Sign::Plus => 0,
        };
        let n = self.n.magnitude();
        let top = self.exp + n.bits() as i64 - 1;
        if top > 127 {
            return Scalar::from_bits(sign | Scalar::INFINITY.to_bits());
        }
        if top < -150 {
            return Scalar::from_bits(sign);
        }
        // Keep 24 leading bits, or fewer in the subnormal range. Comparing
        // the round and sticky bits avoids a second rounding through f64.
        let unit = (top - 23).max(-149);
        let shift = unit - self.exp;
        let head = if shift > 0 { n >> shift } else { n << -shift };
        let mut m = head.iter_u32_digits().next().unwrap_or(0);
        if shift > 0 {
            let guard = (shift - 1) as u64;
            if n.bit(guard) && (m & 1 != 0 || n.trailing_zeros().is_some_and(|t| t < guard)) {
                m += 1;
            }
        }
        // The implicit bit supplies one exponent unit; a carry from MAX
        // naturally selects infinity, just as a carry from subnormals does
        // the smallest normal.
        Scalar::from_bits(sign | ((((unit + 149) as u32) << 23) + m))
    }
}

#[derive(Default)]
struct Pair {
    re: Binary,
    im: Binary,
}

impl Pair {
    fn times(&self, z: ComplexScalar) -> Self {
        let mut v = Self::default();
        v.re.scaled(&self.re, z.re);
        v.re.scaled(&self.im, -z.im);
        v.im.scaled(&self.re, z.im);
        v.im.scaled(&self.im, z.re);
        v
    }

    fn add_product(&mut self, a: &Self, b: &Self) {
        let term = |x: &Binary, y: &Binary| (&x.n * &y.n, x.exp + y.exp);
        let (r, e) = term(&a.re, &b.re);
        self.re.add(r, e);
        let (r, e) = term(&a.im, &b.im);
        self.re.add(-r, e);
        let (r, e) = term(&a.re, &b.im);
        self.im.add(r, e);
        let (r, e) = term(&a.im, &b.re);
        self.im.add(r, e);
    }
}

// Exact Horner grows an extra exponent gap at every step. Evaluate short
// leaves instead, then combine L + z^m H, reusing powers of two. Across
// a level the sum of operand widths is linear in the coefficient count.
fn block(
    c: &[ComplexScalar],
    offset: usize,
    z: ComplexScalar,
    terms: Terms,
    powers: &[Pair],
) -> Pair {
    if c.len() <= LEAF {
        let mut y = Pair::default();
        for (i, v) in c.iter().enumerate().rev() {
            y = y.times(z);
            y.re.term(terms, offset + i, v.re);
            y.im.term(terms, offset + i, v.im);
        }
        return y;
    }
    let depth = (c.len() - 1).ilog2() as usize;
    let m = 1 << depth;
    let mut low = block(&c[..m], offset, z, terms, powers);
    let high = block(&c[m..], offset + m, z, terms, powers);
    low.add_product(&powers[depth], &high);
    low
}

const LEAF: usize = 8;

pub(super) fn evaluate(
    coefficients: &[ComplexScalar],
    z: ComplexScalar,
    factor: ComplexScalar,
    terms: Terms,
) -> ComplexScalar {
    let skip = usize::from(matches!(terms, Terms::Dz)).min(coefficients.len());
    let c = &coefficients[skip..];
    let mut powers = Vec::new();
    if c.len() > LEAF {
        let mut base = Pair::default();
        base.re.term(Terms::Value, 0, z.re);
        base.im.term(Terms::Value, 0, z.im);
        powers.push(base);
        for i in 0..(c.len() - 1).ilog2() as usize {
            let mut square = Pair::default();
            square.add_product(&powers[i], &powers[i]);
            powers.push(square);
        }
    }
    let y = block(c, skip, z, terms, &powers).times(factor);
    ComplexScalar::new(y.re.rounded(), y.im.rounded())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_blocks_preserve_offsets_and_complex_phases() {
        let z = ComplexScalar::new(1.25, -0.5);
        let factor = ComplexScalar::new(-0.75, 0.125);
        for n in [8, 9, 16, 17, 33, 75, 136] {
            let c: Vec<_> = (0..n)
                .map(|i| ComplexScalar::new((i % 5) as f32 - 2., (i % 7) as f32 - 3.))
                .collect();
            for terms in [
                Terms::Value,
                Terms::Dz,
                Terms::Ds {
                    start: -0.375,
                    step: 0.0625,
                },
            ] {
                let mut y = Pair::default();
                for (i, x) in c
                    .iter()
                    .enumerate()
                    .skip(usize::from(matches!(terms, Terms::Dz)))
                    .rev()
                {
                    y = y.times(z);
                    y.re.term(terms, i, x.re);
                    y.im.term(terms, i, x.im);
                }
                let y = y.times(factor);
                assert_eq!(
                    evaluate(&c, z, factor, terms),
                    ComplexScalar::new(y.re.rounded(), y.im.rounded())
                );
            }
        }
    }

    #[test]
    fn replay_lattice_small_rotation_does_not_build_a_wide_integer() {
        let mut c = vec![ComplexScalar::default(); 2049];
        c[2048].re = 1.;
        let z = ComplexScalar::new(1., 2f32.powi(-48));
        ADD_BITS.with(|t| t.set(0));
        let v = crate::zspace::evaluate_weighted_series_stable(&c, z).unwrap();
        assert_eq!((v.re, v.im), (1., 2f32.powi(-37)));
        assert_eq!(ADD_BITS.with(|t| t.get()), 0);
    }

    #[test]
    fn replay_mellin_remote_tail_has_subquadratic_addition_volume() {
        let volume = |len| {
            let one = ComplexScalar::new(1., 0.);
            let mut c = vec![one; len];
            c[1].re = 2f32.powi(101);
            c[2..9].fill(ComplexScalar::default());
            ADD_BITS.with(|t| t.set(0));
            let x = evaluate(
                &c,
                ComplexScalar::new(2f32.powi(-125), 0.),
                one,
                Terms::Value,
            );
            assert_eq!(x.re.to_bits(), 1f32.to_bits() + 1);
            ADD_BITS.with(|t| t.get())
        };
        // One exact bit beyond the midpoint matters, even arbitrarily far
        // down the tail. Count operand widths instead of timing a cold path.
        let small = volume(512);
        let large = volume(2048);
        assert!(small > 0 && large < 8 * small, "{small} -> {large}");
    }

    #[test]
    fn exact_rounding_handles_sign_subnormals_and_carry() {
        for bits in [1, 2, 0x7fffff, 0x800000, 0x800001, 0x3f800000, 0x7f7fffff] {
            for sign in [0, 1 << 31] {
                let value = Scalar::from_bits(bits | sign);
                let mut n = Binary::default();
                n.term(Terms::Value, 0, value);
                assert_eq!(n.rounded().to_bits(), value.to_bits());
            }
        }
        for (mantissa, expected) in [(1_i32, 0), (3, 2), (5, 2), (7, 4), (0xffffff, 0x800000)] {
            let mut n = Binary::default();
            n.add((-mantissa).into(), -150);
            assert_eq!(n.rounded().to_bits(), expected | (1 << 31));
        }
    }

    #[test]
    fn mixed_lanes_and_slope_terms_are_scaled_before_narrowing() {
        let c = ComplexScalar::new;
        let coeff = [c(1., 2.), c(3., -4.), c(-2., 1.)];
        let z = c(0., 1.);
        let factor = c(0., 2.);
        let value = evaluate(&coeff, z, factor, Terms::Value);
        let dz = evaluate(&coeff, z, factor, Terms::Dz);
        let ds = evaluate(
            &coeff,
            z,
            factor,
            Terms::Ds {
                start: -1.,
                step: 0.5,
            },
        );
        assert_eq!(value, factor * (coeff[0] + z * (coeff[1] + z * coeff[2])));
        assert_eq!(dz, factor * (coeff[1] + z * coeff[2] * 2.));
        assert_eq!(ds, -value + dz * z * 0.5);
    }
}
