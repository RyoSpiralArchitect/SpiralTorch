use super::{dot, Cue, Moments, PrefixRotation, Read, MATCH, V};

/// The mean value remains Cartesian. Only the covariance is factored in the
/// original f32 key direction and its quarter turn.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Line {
    pub axis: V,
    pub value: V,
    pub cov: V,
    pub center: f64,
    pub mean: f64,
}

fn det(a: V, b: V) -> f64 {
    let t = a[1] * b[0];
    a[0].mul_add(b[1], -t) - a[1].mul_add(b[0], -t)
}

fn from_basis(axis: V, v: V) -> V {
    [
        axis[0] * v[0] - axis[1] * v[1],
        axis[1] * v[0] + axis[0] * v[1],
    ]
}

impl Line {
    fn length(self) -> f64 {
        dot(self.axis, self.axis).sqrt()
    }

    fn coefficient(self, x: V) -> f64 {
        let i = usize::from(self.axis[1].abs() > self.axis[0].abs());
        x[i] / self.axis[i]
    }

    fn shifted_key(t: f64, center: f64) -> f64 {
        let h = (1. + t * t).sqrt();
        if center != 0. && center * t >= 0. {
            // Rationalize k(t) - sign(t), even when k(t) itself rounds to +/-1.
            -center / (h * (h + t.abs()))
        } else {
            t / h - center
        }
    }

    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, [a, b]: V) -> bool {
        if self.axis == [0.; 2] {
            if cue.x == [0.; 2] {
                return true;
            }
            self.axis = cue.x;
        } else if det(self.axis, cue.x) != 0. {
            return false;
        }
        turn.apply(&mut self.value);
        turn.apply(&mut self.cov);
        let t = self.coefficient(cue.x) * self.length();
        let new_mean = a * (self.center + self.mean) + b * Self::shifted_key(t, 0.);
        let center = if new_mean > 0.5 {
            1.
        } else if new_mean < -0.5 {
            -1.
        } else {
            0.
        };
        self.mean += self.center - center;
        self.center = center;
        let key = Self::shifted_key(t, center);
        let eta = key - self.mean;
        self.mean = if a > b {
            self.mean + b * eta
        } else {
            key - a * eta
        };
        let delta: V = std::array::from_fn(|i| cue.x[i] - self.value[i]);
        let coeffs = if turn == PrefixRotation::Identity {
            // All values live on the source line under the identity rotation.
            [self.coefficient(delta), 0.]
        } else {
            let norm_sq = dot(self.axis, self.axis);
            [
                dot(self.axis, delta) / norm_sq,
                det(self.axis, delta) / norm_sq,
            ]
        };
        for i in 0..2 {
            self.value[i] = if a > b {
                self.value[i] + b * delta[i]
            } else {
                cue.x[i] - a * delta[i]
            };
            self.cov[i] = a * self.cov[i] + a * b * eta * coeffs[i];
        }
        true
    }

    pub fn moments(self) -> Moments {
        if self.axis == [0.; 2] {
            return Moments::default();
        }
        let len = self.length();
        let u = self.axis.map(|a| a / len);
        let cov = from_basis(self.axis, self.cov);
        Moments {
            value: self.value,
            key: u.map(|v| v * (self.center + self.mean)),
            cross: u.map(|k| cov.map(|v| k * v)),
        }
    }

    pub fn key_delta(self, x: V) -> Option<V> {
        if self.axis == [0.; 2] || det(self.axis, x) != 0. {
            return None;
        }
        let len = self.length();
        let diff = Self::shifted_key(self.coefficient(x) * len, self.center) - self.mean;
        Some(self.axis.map(|v| (v / len) * diff))
    }

    fn project_cue(self, cue: &Cue, len: f64) -> (f64, f64) {
        let projection = (dot(self.axis, cue.x) / len) * cue.inv;
        (
            projection,
            1. + MATCH * (self.center + self.mean) * projection,
        )
    }

    pub fn read(self, cue: &Cue) -> Read {
        if self.axis == [0.; 2] {
            return Read {
                value: self.value,
                offset: [0.; 2],
                den: 1.,
            };
        }
        // An exactly perpendicular cue has no covariance contribution even at large scale.
        let (projection, den) = self.project_cue(cue, self.length());
        let offset = from_basis(self.axis, self.cov).map(|v| v * (MATCH * projection / den));
        Read {
            value: std::array::from_fn(|i| self.value[i] + offset[i]),
            offset,
            den,
        }
    }

    pub fn cue_vjp(self, cue: &Cue, dy: V) -> V {
        if self.axis == [0.; 2] {
            return [0.; 2];
        }
        let len = self.length();
        // Project before normalizing: an exactly perpendicular covector stays zero.
        let arrival = [dot(dy, self.axis), det(self.axis, dy)];
        let across = det(self.axis, cue.x);
        let (_, den) = self.project_cue(cue, len);
        let gain = MATCH * dot(arrival, self.cov) / (den * den);
        // Apply the chart to the original direction, not a difference of two
        // transformed gradients: a large transverse term must not erase a radial one.
        let f = (gain / len) * cue.inv.powi(3);
        [
            cue.x[1].mul_add(across, self.axis[0]) * f,
            (-cue.x[0]).mul_add(across, self.axis[1]) * f,
        ]
    }
}
