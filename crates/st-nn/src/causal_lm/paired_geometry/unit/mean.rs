use super::Sum;

/// A shared scale for nearly opposed unit coordinates; symmetric in the two members.
pub(super) struct UnitMean {
    norms: [f64; 2],
    balanced: Option<([f64; 2], f64, f64)>,
}

impl UnitMean {
    pub(super) fn new(norms: [f64; 2], coords: impl Iterator<Item = (f32, f32)> + Clone) -> Self {
        let mut pivot = None;
        let mut largest = 0.;
        for (a, b) in coords.clone() {
            let (a, b) = (f64::from(a), f64::from(b));
            let weight = -a * b;
            let (x, y) = (a.abs() * norms[1], b.abs() * norms[0]);
            if weight > largest && x <= 2. * y && y <= 2. * x {
                largest = weight;
                pivot = Some([b.abs(), a.abs()]);
            }
        }
        let balanced = pivot.map(|p| {
            // x=a*|b_p| and y=b*|a_p| are exact f32 cross-products in f64.
            // For their lengths A and B, r=(B-A)/(B+A). Obtain it from
            // sum((y-x)*(y+x))/(B+A)^2, not by subtracting rounded norms.
            let (a_len, b_len) = (p[0] * norms[0], p[1] * norms[1]);
            let sum = a_len + b_len;
            let mut r = Sum::default();
            for (a, b) in coords {
                let (x, y) = (f64::from(a) * p[0], f64::from(b) * p[1]);
                r.add(((y - x) / sum) * ((y + x) / sum));
            }
            (p, r.value(), 0.25 * (1. / a_len + 1. / b_len))
        });
        Self { norms, balanced }
    }

    pub(super) fn coordinates(&self, a: f32, b: f32) -> ([f64; 2], f64) {
        let (a, b) = (f64::from(a), f64::from(b));
        let units = [a / self.norms[0], b / self.norms[1]];
        let mean = match self.balanced {
            Some((p, r, scale)) if a * b < 0. => {
                let (x, y) = (a * p[0], b * p[1]);
                // (x/A + y/B)/2, but x+y cancels exactly for proportional components.
                ((x + y) + (x - y) * r) * scale
            }
            _ => (units[0] + units[1]) * 0.5,
        };
        (units, mean)
    }
}
