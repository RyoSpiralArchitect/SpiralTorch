//! Closed cells of an ordered two-weight clipped affine map.
use super::Bin;

#[derive(Clone, Copy)]
struct Point {
    a: f64,
    b: f64,
}
fn clip(poly: &[Point], da: f64, db: f64, c: f64) -> Vec<Point> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    let Some(mut p) = poly.last().copied() else {
        return out;
    };
    let dist = |s: Point| da * s.a + db * s.b - c;
    let mut v = dist(p);
    for &q in poly {
        let w = dist(q);
        if (v <= 0.) != (w <= 0.) {
            let k = v / (v - w);
            out.push(Point {
                a: p.a + k * (q.a - p.a),
                b: p.b + k * (q.b - p.b),
            });
        }
        if w <= 0. {
            out.push(q);
        }
        p = q;
        v = w;
    }
    out
}
#[derive(Default)]
struct Moments {
    p: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}
impl Moments {
    fn add(&mut self, g: Bin) {
        let y = 4. * g.mean - 2.;
        let total = self.p + g.p;
        let (dx, dy) = (g.x - self.x, y - self.y);
        let weight = self.p * (g.p / total);
        self.xx += weight * dx * dx;
        self.xy += weight * dx * dy;
        self.x += dx * (g.p / total);
        self.y += dy * (g.p / total);
        self.p = total;
    }
    fn edge(&self, p: Point, q: Point) -> Point {
        let (da, db) = (q.a - p.a, q.b - p.b);
        let dm = da + db * self.x;
        let den = self.p * dm * dm + db * db * self.xx;
        let t = if den > 0. {
            ((self.p * dm * (self.y - (p.a + p.b * self.x)) + db * (self.xy - p.b * self.xx)) / den)
                .clamp(0., 1.)
        } else {
            0.
        };
        Point {
            a: p.a + t * da,
            b: p.b + t * db,
        }
    }
}

/// For each slope sign the middle (unclipped) coordinates form a contiguous
/// block; the exterior coordinates have constant predictions. Include empty
/// blocks, rail faces, both saturation knees, edges and interior LS solutions.
pub(super) fn visit(
    bins: &[Bin],
    l: f64,
    rail: Option<[f64; 2]>,
    bound: f64,
    mut emit: impl FnMut(f64, f64),
) -> usize {
    let mut faces = 0;
    for sign in [1., -1.] {
        let mut ds = bins.to_vec();
        if sign < 0. {
            ds.reverse();
            for v in &mut ds {
                v.x = -v.x;
            }
        }
        let mut domain = vec![
            Point { a: -l, b: 0. },
            Point { a: l, b: 0. },
            Point { a: l, b: l },
            Point { a: -l, b: l },
        ];
        if let Some([x, y]) = rail {
            domain = clip(&domain, 1., (sign * x).max(sign * y), -2.);
        }
        let n = ds.len();
        let mut prefix = vec![0.; n + 1];
        let mut suffix = vec![0.; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + ds[i].p * ds[i].mean.powi(2);
        }
        for i in (0..n).rev() {
            suffix[i] = suffix[i + 1] + ds[i].p * (1. - ds[i].mean).powi(2);
        }
        for i in 0..=n {
            if prefix[i] > bound {
                break;
            }
            let lower = if i > 0 {
                clip(&domain, 1., ds[i - 1].x, -2.)
            } else {
                domain.clone()
            };
            if lower.is_empty() {
                continue;
            }
            let active_start = if i < n {
                clip(&lower, -1., -ds[i].x, 2.)
            } else {
                vec![]
            };
            let mut mom = Moments::default();
            for j in i..=n {
                if j > i {
                    mom.add(ds[j - 1]);
                }
                if prefix[i] + suffix[j] > bound {
                    continue;
                }
                let mut poly = if j == i {
                    lower.clone()
                } else {
                    clip(&active_start, 1., ds[j - 1].x, 2.)
                };
                if j < n {
                    poly = clip(&poly, -1., -ds[j].x, -2.);
                }
                if poly.is_empty() {
                    continue;
                }
                faces += 1;
                if mom.xx > 0. {
                    let b = mom.xy / mom.xx;
                    if (0. ..=l).contains(&b) {
                        emit(mom.y - b * mom.x, sign * b);
                    }
                }
                let mut p = *poly.last().unwrap();
                for &q in &poly {
                    let z = mom.edge(p, q);
                    emit(q.a, sign * q.b);
                    emit(z.a, sign * z.b);
                    p = q;
                }
            }
        }
    }
    faces
}
