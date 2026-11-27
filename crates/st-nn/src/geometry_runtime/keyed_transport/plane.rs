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
    // Each column stores a transported value times one unrotated key coordinate.
    cross: [V; 2],
}

impl Plane {
    fn turn_values(&mut self, turn: PrefixRotation) {
        turn.apply(&mut self.value);
        for col in &mut self.cross {
            turn.apply(col);
        }
    }

    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, r: f64) {
        self.turn_values(turn);
        for i in 0..2 {
            self.value[i] = r * self.value[i] + cue.x[i];
            self.key[i] = r * self.key[i] + cue.key[i];
            for j in 0..2 {
                self.cross[j][i] = r * self.cross[j][i] + cue.x[i] * cue.key[j];
            }
        }
    }

    pub fn read(&self, q: V, mass: f64) -> (V, f64) {
        // Scores lie in [1-MATCH, 1+MATCH], so den >= mass/4.
        let den = mass + MATCH * dot(self.key, q);
        (
            std::array::from_fn(|i| {
                (self.value[i] + MATCH * (self.cross[0][i] * q[0] + self.cross[1][i] * q[1])) / den
            }),
            den,
        )
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Frame {
    pub plane: Plane,
    pub mass: f64,
}

impl Frame {
    pub fn advance(&mut self, cue: &Cue, turn: PrefixRotation, r: f64) {
        self.plane.advance(cue, turn, r);
        self.mass = r * self.mass + 1.;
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
        read: (V, f64),
        dy: V,
        turn: PrefixRotation,
        r: f64,
        need_input: bool,
    ) -> (V, f64) {
        let (prev, cur) = (&frames[0], &frames[1]);
        let (y, den) = read;
        let dn = dy.map(|v| v / den);
        let dm = -dot(dn, y);
        let mut dk = [0.; 2];
        self.0.mass += dm;
        let a = &mut self.0.plane;
        for j in 0..2 {
            a.value[j] += dn[j];
            a.key[j] += MATCH * dm * cue.key[j];
            for i in 0..2 {
                a.cross[j][i] += MATCH * cue.key[j] * dn[i];
            }
            if need_input {
                let query = MATCH * (dot(dn, cur.plane.cross[j]) + dm * cur.plane.key[j]);
                dk[j] = query + a.key[j] + dot(a.cross[j], cue.x);
            }
        }
        let dx = if need_input {
            let chart = cue.pullback(dk);
            std::array::from_fn(|i| {
                chart[i] + a.value[i] + a.cross[0][i] * cue.key[0] + a.cross[1][i] * cue.key[1]
            })
        } else {
            [0.; 2]
        };
        a.turn_values(turn.transpose());
        let dr = self.0.mass * prev.mass
            + dot(a.value, prev.plane.value)
            + dot(a.key, prev.plane.key)
            + dot(a.cross[0], prev.plane.cross[0])
            + dot(a.cross[1], prev.plane.cross[1]);
        self.0.mass *= r;
        for v in [&mut a.value, &mut a.key]
            .into_iter()
            .chain(a.cross.iter_mut())
        {
            for t in v {
                *t *= r;
            }
        }
        (dx, dr)
    }
}
