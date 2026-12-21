//! Separate the direction of modifier evidence from each governor's choice of polarity.
use super::*;
use std::collections::{BTreeSet, VecDeque};

type Contrast = (Vec<f32>, Vec<f32>, f64);
type Units = Vec<(usize, Vec<Contrast>)>;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Direction {
    field: Field,
    axis: Axis,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Route {
    field: Field,
    governor: usize,
    sign: i8,
    amplitude: Scalar,
}
impl Route {
    fn key(&self) -> (Field, usize) {
        (self.field, self.governor)
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    fields: Vec<Direction>,
    routes: Vec<Route>,
}

fn key(x: &[f32], width: usize) -> CausalLmResult<Vec<u32>> {
    if x.len() != width || !x.iter().all(|v| v.is_finite()) || !x.iter().any(|&v| v != 0.) {
        return Err("invalid or empty neutral modifier carrier".into());
    }
    Ok(x.iter()
        .map(|&v| if v == 0. { 0 } else { v.to_bits() })
        .collect())
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn shared_axis(points: [Vec<Vec<f32>>; 2], width: usize) -> CausalLmResult<Axis> {
    let [neg, pos] = points;
    if pos.is_empty() || neg.is_empty() {
        return Err("shared carrier needs both signs".into());
    }
    let mean = |rows: &[Vec<f32>], j: usize| {
        rows.iter().map(|x| f64::from(x[j])).sum::<f64>() / rows.len() as f64
    };
    let mut d: Vec<_> = (0..width).map(|j| mean(&pos, j) - mean(&neg, j)).collect();
    // Frank-Wolfe on the difference of the two convex hulls. The iteration cap is
    // not a certificate: only the two extremal scores after quantization admit the fit.
    for _ in 0..128 {
        let project = |x: &[f32]| {
            x.iter()
                .zip(&d)
                .map(|(&x, y)| f64::from(x) * y)
                .sum::<f64>()
        };
        let p = pos
            .iter()
            .min_by(|a, b| project(a).total_cmp(&project(b)))
            .unwrap();
        let n = neg
            .iter()
            .max_by(|a, b| project(a).total_cmp(&project(b)))
            .unwrap();
        let e: Vec<_> = p
            .iter()
            .zip(n)
            .zip(&d)
            .map(|((&p, &n), v)| f64::from(p) - f64::from(n) - v)
            .collect();
        let gap = -inner(&d, &e);
        let norm = inner(&e, &e);
        if norm == 0. || gap <= 1e-12 * inner(&d, &d) {
            break;
        }
        let step = (gap / norm).clamp(0., 1.);
        for (v, e) in d.iter_mut().zip(e) {
            *v += step * e;
        }
    }
    let peak = d.iter().copied().map(f64::abs).fold(0., f64::max);
    if peak == 0. {
        return Err("no certified shared carrier margin".into());
    }
    let q: Vec<i8> = d.iter().map(|x| (127. * x / peak).round() as i8).collect();
    let lo = neg
        .iter()
        .map(|x| dot(&q, x))
        .fold(f64::NEG_INFINITY, f64::max);
    let hi = pos.iter().map(|x| dot(&q, x)).fold(f64::INFINITY, f64::min);
    let a = Axis {
        q,
        lo: Scalar::new(lo),
        hi: Scalar::new(hi),
        amplitude: Scalar::new(1.),
    };
    if !a.valid(width, 1.) {
        return Err("no certified quantized shared carrier margin".into());
    }
    Ok(a)
}

fn link(field: Field, units: Units, width: usize) -> CausalLmResult<(Direction, Vec<Route>)> {
    if units.len() < 2 {
        return Err("a shared field needs at least two governors".into());
    }
    let mut seen: BTreeMap<Vec<u32>, Vec<(usize, i8)>> = BTreeMap::new();
    let mut amplitudes = Vec::with_capacity(units.len());
    for (i, (_, rows)) in units.iter().enumerate() {
        let mut contrasts = BTreeSet::new();
        let mut amp: f64 = 0.;
        for (good, bad, a) in rows {
            let (g, b) = (key(good, width)?, key(bad, width)?);
            if g == b || !contrasts.insert((g.clone(), b.clone())) {
                return Err("shared carrier requires distinct, informative contrasts".into());
            }
            seen.entry(g).or_default().push((i, 1));
            seen.entry(b).or_default().push((i, -1));
            amp = amp.max(*a);
        }
        amplitudes.push(amp);
    }
    let mut edges = vec![Vec::new(); units.len()];
    for hits in seen.values() {
        let (i, a) = hits[0];
        for &(j, b) in &hits[1..] {
            edges[i].push((j, a * b));
            edges[j].push((i, a * b));
        }
    }
    // Pin the arbitrary global sign to a coordinate, never to a label, token or unit order.
    let (root, label) = seen.first_key_value().ok_or("missing carrier rows")?.1[0];
    let mut signs = vec![0i8; units.len()];
    signs[root] = -label;
    let mut queue = VecDeque::from([root]);
    while let Some(i) = queue.pop_front() {
        for &(j, rel) in &edges[i] {
            let sign = signs[i] * rel;
            if signs[j] == 0 {
                signs[j] = sign;
                queue.push_back(j);
            } else if signs[j] != sign {
                return Err("inconsistent shared carrier orientations".into());
            }
        }
    }
    if signs.contains(&0) {
        return Err("disconnected shared carrier orientations".into());
    }
    let mut points = [Vec::new(), Vec::new()];
    for (row, hits) in seen {
        let (i, s) = hits[0];
        points[usize::from(signs[i] * s > 0)].push(row.into_iter().map(f32::from_bits).collect());
    }
    let axis = shared_axis(points, width)?;
    let routes = units
        .into_iter()
        .zip(signs)
        .zip(amplitudes)
        .map(|(((governor, _), sign), a)| Route {
            field,
            governor,
            sign,
            amplitude: Scalar::new(a),
        })
        .collect();
    Ok((Direction { field, axis }, routes))
}

impl Stored {
    pub(super) fn fit(groups: BTreeMap<Field, Units>, width: usize) -> CausalLmResult<Self> {
        let mut fields = Vec::new();
        let mut routes = Vec::new();
        for (field, units) in groups {
            let (axis, mut linked) = link(field, units, width)
                .map_err(|e| format!("{} field: {e}", ["prefix", "header"][field.index()]))?;
            fields.push(axis);
            routes.append(&mut linked);
        }
        Ok(Self { fields, routes })
    }
    pub(super) fn len(&self) -> usize {
        self.routes.len()
    }
    pub(super) fn contains(&self, field: Field, governor: usize) -> bool {
        self.routes
            .binary_search_by_key(&(field, governor), Route::key)
            .is_ok()
    }
    pub(super) fn valid(&self, width: usize, cap: f64) -> bool {
        !self.fields.is_empty()
            && self.fields.windows(2).all(|p| p[0].field < p[1].field)
            && self.routes.windows(2).all(|p| p[0].key() < p[1].key())
            && self.fields.iter().all(|f| {
                f.axis.valid(width, 1.)
                    && f.axis.amplitude.get() == 1.
                    && self.routes.iter().filter(|r| r.field == f.field).count() >= 2
            })
            && self.routes.iter().all(|r| {
                matches!(r.sign, -1 | 1)
                    && (0.0..=cap).contains(&r.amplitude.get())
                    && self.fields.iter().any(|f| f.field == r.field)
            })
    }
    pub(super) fn delta(&self, field: Field, governor: usize, raw: &[f32]) -> f64 {
        let Ok(i) = self
            .routes
            .binary_search_by_key(&(field, governor), Route::key)
        else {
            return 0.;
        };
        let r = &self.routes[i];
        let axis = &self.fields[self
            .fields
            .binary_search_by_key(&field, |f| f.field)
            .unwrap()]
        .axis;
        let carrier = &raw[..axis.q.len()];
        if !carrier.iter().any(|&v| v != 0.) {
            return 0.;
        }
        let d = r.amplitude.get() * f64::from(r.sign) * axis.delta(carrier);
        if d == 0. {
            0.
        } else {
            d
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn contrast(i: i16) -> Contrast {
        (vec![1., f32::from(i)], vec![-1., f32::from(i)], 0.5)
    }
    fn units() -> Units {
        vec![
            (5, vec![contrast(1), contrast(2)]),
            (9, vec![contrast(2), contrast(3)]),
            (21, vec![contrast(3), contrast(1)]),
        ]
    }
    fn flip(rows: &mut [Contrast]) {
        for (a, b, _) in rows {
            std::mem::swap(a, b);
        }
    }
    fn fit(u: Units) -> CausalLmResult<Stored> {
        Stored::fit(BTreeMap::from([(Field::Header, u)]), 2)
    }
    #[test]
    fn calibrated_routes_share_one_axis_and_an_independent_polarity() {
        let mut u = units();
        let a = fit(u.clone()).unwrap();
        flip(&mut u[1].1);
        for (_, r) in &mut u {
            r.reverse();
        }
        let b = fit(u).unwrap();
        let b: Stored = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
        assert!(b.valid(2, 1.));
        assert_eq!(b.fields.len(), 1);
        assert_eq!(b.len(), 3);
        assert_eq!(
            serde_json::to_vec(&a.fields).unwrap(),
            serde_json::to_vec(&b.fields).unwrap()
        );
        for g in [5, 9, 21] {
            for v in [-1., -0.5, 0.5, 1.] {
                let raw = [v, 1000., -1000., -v];
                let x = a.delta(Field::Header, g, &raw);
                assert_eq!(x, 0.5 * f64::from(v));
                assert_eq!(b.delta(Field::Header, g, &raw), if g == 9 { -x } else { x });
            }
        }
        for (f, g, r) in [
            (Field::Prefix, 9, [1., 2.]),
            (Field::Header, 6, [1., 2.]),
            (Field::Header, 9, [-0., 0.]),
        ] {
            assert_eq!(b.delta(f, g, &r).to_bits(), 0);
        }
        let mut bad = b.clone();
        bad.routes[0].sign = 0;
        assert!(!bad.valid(2, 1.));
        let mut bad = b.clone();
        bad.routes.reverse();
        assert!(!bad.valid(2, 1.));
        let mut bad = b;
        bad.fields[0].axis.amplitude = Scalar::new(0.5);
        assert!(!bad.valid(2, 1.));
    }
    #[test]
    fn no_guess_on_disconnected_inconsistent_duplicate_or_empty_evidence() {
        let mut u = units();
        u.truncate(1);
        assert!(fit(u).is_err());
        let mut u = units();
        u[2].1 = vec![contrast(7), contrast(8)];
        assert!(fit(u).err().unwrap().to_string().contains("disconnected"));
        let mut u = units();
        flip(&mut u[0].1[..1]);
        assert!(fit(u).err().unwrap().to_string().contains("inconsistent"));
        let mut u = units();
        u[0].1[1] = contrast(1);
        assert!(fit(u).is_err());
        let mut u = units();
        u[0].1[0].0 = vec![0., -0.];
        assert!(fit(u).is_err());
        assert_eq!(key(&[1., 0.], 2).unwrap(), key(&[1., -0.], 2).unwrap());
    }
    #[test]
    fn convex_hull_overlap_is_not_certified() {
        let xor = [
            vec![vec![-1., -1.], vec![1., 1.]],
            vec![vec![-1., 1.], vec![1., -1.]],
        ];
        assert!(shared_axis(xor, 2).is_err());
        // An oblique direction still certifies every point after quantization.
        let near = [
            vec![vec![0., 1.], vec![0., 2.]],
            vec![vec![1., 1.], vec![0., 3.]],
        ];
        let a = shared_axis(near.clone(), 2).unwrap();
        assert!(
            near[0].iter().all(|x| a.delta(x) == -1.) && near[1].iter().all(|x| a.delta(x) == 1.)
        );
        // These narrow parallel segments need a tiny nonzero second coefficient.
        assert!(shared_axis(
            [
                vec![vec![1., 0.], vec![0., 1024.]],
                vec![vec![1.001, 0.], vec![0.001, 1024.]]
            ],
            2
        )
        .is_err());
    }
}
