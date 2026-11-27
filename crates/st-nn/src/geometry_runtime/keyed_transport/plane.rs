use crate::geometry_artifact::PrefixRotation;

pub(super) type V = [f64; 2];
const MATCH: f64 = 0.75;

pub(super) fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub(super) struct Cue {
    pub x: V,
    pub key: V,
    inv: f64,
}

impl Cue {
    pub fn from_row(row: &[f32]) -> Self {
        let x = [f64::from(row[0]), f64::from(*row.get(1).unwrap_or(&0.))];
        let inv = 1. / (1. + dot(x, x)).sqrt();
        Self {
            x,
            key: x.map(|v| v * inv),
            inv,
        }
    }

    fn pullback(&self, g: V) -> V {
        // (I - kk^T)/sqrt(1+|x|^2), without subtracting nearly equal diagonal terms.
        let [x, y] = self.x;
        let off = -x * y;
        let f = self.inv * self.inv * self.inv;
        [
            ((1. + y * y) * g[0] + off * g[1]) * f,
            (off * g[0] + (1. + x * x) * g[1]) * f,
        ]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Plane {
    value: V,
    key: V,
    // Columns of the centered value/key covariance; only its value axis rotates.
    cross: [V; 2],
}

pub(super) struct Read {
    pub value: V,
    offset: V,
    den: f64,
}

pub(super) fn fractions(old_mass: f64, r: f64) -> (f64, [f64; 2]) {
    let old = r * old_mass;
    let mass = old + 1.;
    (mass, [old / mass, 1. / mass])
}

impl Plane {
    fn turn_values(&mut self, turn: PrefixRotation) {
        turn.apply(&mut self.value);
        for col in &mut self.cross {
            turn.apply(col);
        }
    }

    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, [a, b]: [f64; 2]) {
        self.turn_values(turn);
        let delta: V = std::array::from_fn(|i| cue.x[i] - self.value[i]);
        let eta: V = std::array::from_fn(|i| cue.key[i] - self.key[i]);
        for i in 0..2 {
            // Center on the heavier member; identical values stay identical at every retention.
            self.value[i] = if a > b {
                self.value[i] + b * delta[i]
            } else {
                cue.x[i] - a * delta[i]
            };
            self.key[i] = if a > b {
                self.key[i] + b * eta[i]
            } else {
                cue.key[i] - a * eta[i]
            };
            for j in 0..2 {
                self.cross[j][i] = a * self.cross[j][i] + a * b * delta[i] * eta[j];
            }
        }
    }

    pub fn read(&self, q: V) -> Read {
        let den = 1. + MATCH * dot(self.key, q);
        let offset: V = std::array::from_fn(|i| {
            MATCH * (self.cross[0][i] * q[0] + self.cross[1][i] * q[1]) / den
        });
        Read {
            value: std::array::from_fn(|i| self.value[i] + offset[i]),
            offset,
            den,
        }
    }
}

/// Read at the prefix's existing time coordinate. Do not advance mass, rotate
/// values or include the probe as another observation.
pub(super) fn read_prefix(
    planes: &[Plane],
    cue: &[f32],
    out: &mut [f32],
) -> Result<(), &'static str> {
    let width = out.len();
    if width == 0 || cue.len() != width || planes.len() != width.div_ceil(2) {
        return Err("keyed prefix cue must have exactly the placement width");
    }
    if !cue.iter().all(|v| v.is_finite()) {
        return Err("non-finite keyed prefix cue");
    }
    for ((p, lane), dest) in planes.iter().zip(cue.chunks(2)).zip(out.chunks_mut(2)) {
        let v = p.read(Cue::from_row(lane).key).value;
        for (x, y) in dest.iter_mut().zip(v) {
            *x = y as f32;
        }
    }
    if !out.iter().all(|v| v.is_finite()) {
        return Err("non-finite keyed prefix result");
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    pub plane: Plane,
    pub mass: f64,
}

impl Frame {
    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, r: f64) {
        let (mass, weights) = fractions(self.mass, r);
        self.plane.advance(cue, turn, weights);
        self.mass = mass;
    }
}

#[derive(Default)]
pub(super) struct Adjoint(Frame);

impl Adjoint {
    /// Sum the read, write, and future-state paths before differentiating the disk chart.
    pub fn back(
        &mut self,
        frames: &[Frame],
        cue: &Cue,
        read: Read,
        dy: V,
        turn: PrefixRotation,
        r: f64,
        need_input: bool,
    ) -> (V, f64) {
        let (prev, cur) = (&frames[0], &frames[1]);
        let dn = dy.map(|v| v / read.den);
        let dm = -dot(dn, read.offset);
        let mut dq = [0.; 2];
        let adj = &mut self.0.plane;
        for j in 0..2 {
            adj.value[j] += dy[j];
            adj.key[j] += MATCH * dm * cue.key[j];
            for i in 0..2 {
                adj.cross[j][i] += MATCH * cue.key[j] * dn[i];
            }
            if need_input {
                dq[j] = MATCH * (dot(dn, cur.plane.cross[j]) + dm * cur.plane.key[j]);
            }
        }
        let mut prev_rot = prev.plane;
        prev_rot.turn_values(turn);
        let delta: V = std::array::from_fn(|i| cue.x[i] - prev_rot.value[i]);
        let eta: V = std::array::from_fn(|i| cue.key[i] - prev_rot.key[i]);
        let [a, b] = [r * prev.mass / cur.mass, 1. / cur.mass];
        let dv: V =
            std::array::from_fn(|i| a * b * (adj.cross[0][i] * eta[0] + adj.cross[1][i] * eta[1]));
        let dk: V = std::array::from_fn(|j| a * b * dot(adj.cross[j], delta));
        // Differentiate the history fraction a, with b=1-a, using value *differences*.
        let mut da = -dot(adj.value, delta) - dot(adj.key, eta);
        for j in 0..2 {
            da +=
                dot(adj.cross[j], prev_rot.cross[j]) + (b - a) * eta[j] * dot(adj.cross[j], delta);
        }
        let dx = if need_input {
            let chart = cue.pullback(std::array::from_fn(|j| dq[j] + b * adj.key[j] + dk[j]));
            std::array::from_fn(|i| chart[i] + b * adj.value[i] + dv[i])
        } else {
            [0.; 2]
        };
        for j in 0..2 {
            adj.value[j] = a * adj.value[j] - dv[j];
            adj.key[j] = a * adj.key[j] - dk[j];
            for v in &mut adj.cross[j] {
                *v *= a;
            }
        }
        adj.turn_values(turn.transpose());
        let dt = self.0.mass + b * b * da;
        self.0.mass = r * dt;
        (dx, dt * prev.mass)
    }
}
