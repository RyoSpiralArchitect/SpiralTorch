// SPDX-License-Identifier: AGPL-3.0-or-later
//! Finite expansion limbs and their product tails have power-of-two
//! denominators. Align them on a binary grid instead of reducing every
//! intermediate with a general-purpose GCD. Quotients need not be dyadic.

use num_bigint::BigInt;
use num_rational::BigRational;

fn parts(x: f64) -> (i64, usize) {
    debug_assert!(x.is_finite());
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
    let signed = if x.is_sign_negative() {
        -(mantissa as i64)
    } else {
        mantissa as i64
    };
    // Units of 2^-1074, including subnormals.
    (signed, exponent.saturating_sub(1))
}

fn reduced(n: BigInt, bits: usize) -> BigRational {
    let Some(zeros) = n.trailing_zeros() else {
        return BigRational::from_integer(n);
    };
    let cancel = bits.min(zeros as usize);
    BigRational::new_raw(n >> cancel, BigInt::from(1u8) << (bits - cancel))
}

fn scale(x: &BigRational) -> Option<usize> {
    let bits = x.denom().trailing_zeros()?;
    (bits + 1 == x.denom().bits()).then_some(bits as usize)
}

pub(super) fn plus(a: &BigRational, b: &BigRational) -> BigRational {
    let (Some(i), Some(j)) = (scale(a), scale(b)) else {
        return a + b;
    };
    let k = i.max(j);
    reduced((a.numer() << (k - i)) + (b.numer() << (k - j)), k)
}

pub(super) fn product(a: &BigRational, b: &BigRational) -> BigRational {
    let (Some(i), Some(j)) = (scale(a), scale(b)) else {
        return a * b;
    };
    reduced(a.numer() * b.numer(), i + j)
}

pub(super) fn head(values: &[f64]) -> Option<BigRational> {
    let mut n = BigInt::default();
    for &x in values {
        if !x.is_finite() {
            return None;
        }
        let (m, e) = parts(x);
        n += BigInt::from(m) << e;
    }
    Some(reduced(n, 1074))
}

pub(super) fn tail(a: f64, b: f64, hi: f64, lo: f64) -> BigRational {
    let (x, i) = parts(a);
    let (y, j) = parts(b);
    let mut residue = BigInt::from(i128::from(x) * i128::from(y)) << (i + j);
    for v in [hi, lo] {
        let (m, e) = parts(v);
        residue -= BigInt::from(m) << (e + 1074);
    }
    reduced(residue, 2148)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(x: f64) -> BigRational {
        BigRational::from_float(x).unwrap()
    }

    fn same(a: BigRational, b: BigRational) {
        assert_eq!(a.numer(), b.numer());
        assert_eq!(a.denom(), b.denom());
    }

    #[test]
    fn exact_tails_match_general_rationals_across_the_subnormal_boundary() {
        let cases = [
            0.,
            -0.,
            f64::from_bits(1),
            -f64::from_bits(3),
            f64::MIN_POSITIVE,
            f64::from_bits((1 << 52) - 1),
            -f64::from_bits((1 << 52) + 1),
            2f64.powi(-537),
            -2f64.powi(-538),
            2f64.powi(-513) * 1.7,
            -2f64.powi(-486) * 1.1,
            0.1,
            0.5,
            1.,
            -1.,
            f64::MAX,
        ];
        for a in cases {
            for b in cases {
                let hi = a * b;
                if !hi.is_finite() {
                    continue;
                }
                let lo = a.mul_add(b, -hi);
                same(tail(a, b, hi, lo), q(a) * q(b) - q(hi) - q(lo));
            }
        }
        let expected = cases.iter().map(|&x| q(x)).sum::<BigRational>();
        same(head(&cases).unwrap(), expected);
        assert!(head(&[1., f64::NAN]).is_none());
        assert!(head(&[1., f64::NEG_INFINITY]).is_none());
    }

    #[test]
    fn sums_and_products_are_reduced_even_after_cancellation() {
        let tiny = q(f64::from_bits(1));
        let values = [
            q(0.),
            tiny.clone(),
            -&tiny,
            &tiny * &tiny,
            q(0.1),
            q(f64::MAX),
            q(-2.),
            BigRational::new(1.into(), 3.into()),
        ];
        for a in &values {
            for b in &values {
                same(plus(a, b), a + b);
                same(product(a, b), a * b);
            }
        }
    }
}
