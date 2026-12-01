use crate::geometry_artifact::PrefixRotation;
#[path = "line.rs"]
mod line;
use line::Line;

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
        // Retain the radial g term even when 1 + x*x rounds to x*x.
        // Compensate the determinant for nearly parallel cue and adjoint.
        let [x, y] = self.x;
        let product = x * g[1];
        let cross = y.mul_add(g[0], -product) - x.mul_add(g[1], -product);
        let f = self.inv * self.inv * self.inv;
        [y.mul_add(cross, g[0]) * f, (-x).mul_add(cross, g[1]) * f]
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Moments {
    value: V,
    key: V,
    // Columns of the centered value/key covariance; only its value axis rotates.
    cross: [V; 2],
}

pub(super) struct Read {
    pub value: V,
    pub(super) offset: V,
    den: f64,
}

impl Read {
    fn normalized_adjoint(&self, dy: V) -> (V, f64) {
        let dn = dy.map(|v| v / self.den);
        (dn, -dot(dy, self.offset) / self.den)
    }
}

pub(super) fn fractions(old_mass: f64, r: f64) -> (f64, [f64; 2]) {
    let old = r * old_mass;
    let mass = old + 1.;
    (mass, [old / mass, 1. / mass])
}

impl Moments {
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

    fn cue_vjp(&self, cue: &Cue, dy: V) -> V {
        let den = 1. + MATCH * dot(self.key, cue.key);
        let b = self.cross.map(|col| dot(dy, col));
        let projected = MATCH * dot(b, cue.key) / den;
        cue.pullback(std::array::from_fn(|j| {
            MATCH * (-projected).mul_add(self.key[j], b[j]) / den
        }))
    }
}

/// Both layouts occupy the original eight f64s. An unconstrained plane has a
/// disk-key mean in [-1,1]; tags 2, 3, 4 encode a line centered at -1, 0, 1.
/// No source rows or auxiliary allocation are retained.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plane([V; 4]);

impl Default for Plane {
    fn default() -> Self {
        Self::from_line(Line::default())
    }
}

impl Plane {
    const LINE: f64 = 3.;

    fn from_line(l: Line) -> Self {
        Self([l.value, [Self::LINE + l.center, l.mean], l.cov, l.axis])
    }

    fn line(self) -> Option<Line> {
        let [value, [tag, mean], cov, axis] = self.0;
        (tag >= Self::LINE - 1.).then_some(Line {
            axis,
            value,
            cov,
            center: tag - Self::LINE,
            mean,
        })
    }

    fn moments(self) -> Moments {
        if let Some(l) = self.line() {
            return l.moments();
        }
        let [value, key, x, y] = self.0;
        Moments {
            value,
            key,
            cross: [x, y],
        }
    }

    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, weights: V) {
        if let Some(mut l) = self.line() {
            if l.advance(cue, turn, weights) {
                *self = Self::from_line(l);
                return;
            }
        }
        let mut p = self.moments();
        p.advance(cue, turn, weights);
        self.0 = [p.value, p.key, p.cross[0], p.cross[1]];
    }

    pub fn read(&self, cue: &Cue) -> Read {
        match self.line() {
            Some(l) => l.read(cue),
            None => self.moments().read(cue.key),
        }
    }

    pub fn frozen_cue_vjp(&self, cue: &Cue, dy: V) -> V {
        match self.line() {
            Some(l) => l.cue_vjp(cue, dy),
            None => self.moments().cue_vjp(cue, dy),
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
        let v = p.read(&Cue::from_row(lane)).value;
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
pub(super) struct Adjoint {
    moments: Moments,
    mass: f64,
}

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
        let (dn, dm) = read.normalized_adjoint(dy);
        let adj = &mut self.moments;
        for j in 0..2 {
            adj.value[j] += dy[j];
            adj.key[j] += MATCH * dm * cue.key[j];
            for i in 0..2 {
                adj.cross[j][i] += MATCH * cue.key[j] * dn[i];
            }
        }
        let mut prev_rot = prev.plane.moments();
        prev_rot.turn_values(turn);
        let delta: V = std::array::from_fn(|i| cue.x[i] - prev_rot.value[i]);
        let eta: V = prev
            .plane
            .line()
            .and_then(|l| l.key_delta(cue.x))
            .unwrap_or_else(|| std::array::from_fn(|i| cue.key[i] - prev_rot.key[i]));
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
            let dq = cur.plane.frozen_cue_vjp(cue, dy);
            let write = cue.pullback(std::array::from_fn(|j| b * adj.key[j] + dk[j]));
            std::array::from_fn(|i| dq[i] + write[i] + b * adj.value[i] + dv[i])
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
        let dt = self.mass + b * b * da;
        self.mass = r * dt;
        (dx, dt * prev.mass)
    }
}
