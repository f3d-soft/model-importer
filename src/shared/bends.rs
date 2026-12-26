//! A sweep's sharp bends put right. Where a path turns sharply from a straight leg into a curved
//! one, SolidCraft ends both legs on the bend's mitre plane; on the inside of the bend the curved
//! leg's walls meet the straight leg's before that plane, so a small step is left there. Fusion
//! runs the walls to where they meet. The step is trimmed off, or filled, by small extrudes across
//! each flat wall of the profile, following the path's own offset. Everything is read from the
//! sketch commands the sweep is made with.

use serde_json::{json, Value};

type P = [f64; 2];
type V = [f64; 3];

const PI2: f64 = 2.0 * std::f64::consts::PI;

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A curve of a sketch, from 0 to 1.
enum Cur {
    Line(P, P),
    Arc { c: P, r: f64, a0: f64, da: f64 },
    Spline { deg: usize, k: Vec<f64>, p: Vec<P> },
}

impl Cur {
    fn at(&self, t: f64) -> P {
        match self {
            Cur::Line(a, b) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])],
            Cur::Arc { c, r, a0, da } => [c[0] + r * (a0 + t * da).cos(), c[1] + r * (a0 + t * da).sin()],
            Cur::Spline { deg, k, p } => {
                // (de Boor)
                let (d, n) = (*deg, p.len());
                let u = k[d] + t * (k[n] - k[d]);
                let i = (d..n).rev().find(|&i| k[i] <= u && k[i] < k[i + 1]).unwrap_or(d);
                let mut q: Vec<P> = (0..=d).map(|j| p[i - d + j]).collect();
                for l in 1..=d {
                    for j in (l..=d).rev() {
                        let (lo, hi) = (k[i - d + j], k[i + 1 + j - l]);
                        let a = if hi > lo { (u - lo) / (hi - lo) } else { 0.0 };
                        q[j] = [0, 1].map(|x| (1.0 - a) * q[j - 1][x] + a * q[j][x]);
                    }
                }
                q[d]
            }
        }
    }
    /// The way along it, of length one.
    fn way(&self, t: f64) -> P {
        let h = 1e-6;
        let (a, b) = (self.at((t - h).max(0.0)), self.at((t + h).min(1.0)));
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-300);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    }
}

struct Sk {
    o: V,
    x: V,
    y: V,
    curs: Vec<Cur>,
}

fn sketch(c: &[Value]) -> Option<Sk> {
    let v = |a: &Value| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]);
    let p = |a: &Value| Some([a[0].as_f64()?, a[1].as_f64()?]);
    let pl = &c.first()?["params"]["plane"];
    let mut curs = Vec::new();
    for x in &c[1..] {
        let q = &x["params"];
        curs.push(match x["command"].as_str()? {
            "sketch.finish" => continue,
            "sketch.line" => {
                let a = q["points"].as_array().filter(|a| a.len() == 2)?;
                Cur::Line(p(&a[0])?, p(&a[1])?)
            }
            "sketch.circle.center" => Cur::Arc { c: p(&q["center"])?, r: q["radius"].as_f64()?, a0: 0.0, da: PI2 },
            "sketch.arc.three_point" => {
                let (a, b, e) = (p(&q["start"])?, p(&q["through"])?, p(&q["end"])?);
                let (bx, by, ex, ey) = (b[0] - a[0], b[1] - a[1], e[0] - a[0], e[1] - a[1]);
                let k = 2.0 * (bx * ey - by * ex);
                if k.abs() < 1e-12 {
                    return None;
                }
                let (b2, e2) = (bx * bx + by * by, ex * ex + ey * ey);
                let c = [a[0] + (ey * b2 - by * e2) / k, a[1] + (bx * e2 - ex * b2) / k];
                let g = |z: P| (z[1] - c[1]).atan2(z[0] - c[0]);
                let (a0, full, part) = (g(a), (g(e) - g(a)).rem_euclid(PI2), (g(b) - g(a)).rem_euclid(PI2));
                Cur::Arc { c, r: (a[0] - c[0]).hypot(a[1] - c[1]), a0, da: if part < full { full } else { full - PI2 } }
            }
            "sketch.spline.control_knots" => {
                let pts: Vec<P> = q["points"].as_array()?.iter().map(p).collect::<Option<_>>()?;
                let (deg, k): (usize, Vec<f64>) = (q["degree"].as_u64()? as usize, q["knots"].as_array()?.iter().filter_map(|k| k.as_f64()).collect());
                if !q["weights"].is_null() || deg == 0 || pts.len() <= deg || k.len() != pts.len() + deg + 1 {
                    return None;
                }
                Cur::Spline { deg, k, p: pts }
            }
            _ => return None,
        });
    }
    Some(Sk { o: v(&pl["origin"])?, x: v(&pl["x_dir"])?, y: v(&pl["y_dir"])?, curs })
}

/// Which side of each place in a drawing is inside it: every place its lines close off.
struct Inside {
    segs: Vec<(P, P)>,
    lo: P,
    step: P,
    out: Vec<bool>,
}

const N: usize = 121;

impl Inside {
    fn new(segs: Vec<(P, P)>) -> Self {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for q in segs.iter().flat_map(|s| [s.0, s.1]) {
            for i in 0..2 {
                lo[i] = lo[i].min(q[i]);
                hi[i] = hi[i].max(q[i]);
            }
        }
        // (a little past it all round, and off the round numbers drawings are made of)
        let step = [0, 1].map(|i| ((hi[i] - lo[i]) * 1.0573 + 1e-3) / (N - 1) as f64);
        let lo = [0, 1].map(|i| lo[i] - (step[i] * (N - 1) as f64 - (hi[i] - lo[i])) * 0.5137);
        let mut s = Inside { segs, lo, step, out: vec![false; N * N] };
        let mut todo = vec![0usize];
        s.out[0] = true;
        while let Some(k) = todo.pop() {
            let (i, j) = (k % N, k / N);
            for (a, b) in [(i.wrapping_sub(1), j), (i + 1, j), (i, j.wrapping_sub(1)), (i, j + 1)] {
                if a < N && b < N && !s.out[b * N + a] && s.free(s.node(i, j), s.node(a, b)) {
                    s.out[b * N + a] = true;
                    todo.push(b * N + a);
                }
            }
        }
        s
    }
    fn node(&self, i: usize, j: usize) -> P {
        [self.lo[0] + i as f64 * self.step[0], self.lo[1] + j as f64 * self.step[1]]
    }
    fn free(&self, a: P, b: P) -> bool {
        let side = |p: P, q: P, r: P| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        !self.segs.iter().any(|(p, q)| (side(a, b, *p) > 0.0) != (side(a, b, *q) > 0.0) && (side(*p, *q, a) > 0.0) != (side(*p, *q, b) > 0.0))
    }
    /// None when the drawing is too fine there to tell.
    fn has(&self, p: P) -> Option<bool> {
        let at = [0, 1].map(|i| ((p[i] - self.lo[i]) / self.step[i]).round() as i64);
        for r in 0..4i64 {
            for i in at[0] - r..=at[0] + r {
                for j in at[1] - r..=at[1] + r {
                    if i < 0 || j < 0 || i >= N as i64 || j >= N as i64 {
                        continue;
                    }
                    if self.free(p, self.node(i as usize, j as usize)) {
                        return Some(!self.out[j as usize * N + i as usize]);
                    }
                }
            }
        }
        None
    }
}

/// The extrudes that put right the bends of a sweep of the sketch `profile` (whole, no holes in
/// it to keep) along the sketch `path`, each given as its commands: empty when there are none to.
pub fn mend(profile: &[Value], path: &[Value], body: &str, name: &str) -> Vec<Value> {
    fixes(profile, path, body, name).unwrap_or_default()
}

fn fixes(profile: &[Value], path: &[Value], body: &str, name: &str) -> Option<Vec<Value>> {
    let (pr, pa) = (sketch(profile)?, sketch(path)?);
    let cross = |a: V, b: V| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let (n1, n2) = (cross(pr.x, pr.y), cross(pa.x, pa.y));
    if pa.curs.len() < 2 || dot(n1, n2).abs() > 1e-6 {
        return None;
    }
    let near = |a: P, b: P| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-3;
    // each curve of the path, and whether it is drawn against the way along
    let mut run: Vec<(&Cur, bool)> = Vec::new();
    for (i, c) in pa.curs.iter().enumerate() {
        let back = if i == 0 {
            let q = &pa.curs[1];
            [q.at(0.0), q.at(1.0)].iter().any(|e| near(c.at(0.0), *e))
        } else {
            let (z, b) = run[i - 1];
            near(c.at(1.0), z.at(if b { 0.0 } else { 1.0 }))
        };
        run.push((c, back));
    }
    // where the profile's plane crosses the path, and the path's left there
    let off = |p: P| dot([0, 1, 2].map(|k| pa.o[k] + p[0] * pa.x[k] + p[1] * pa.y[k] - pr.o[k]), n1);
    let mut cut: Option<(P, P)> = None;
    for (c, back) in &run {
        for i in 0..200 {
            let (mut a, mut b) = (i as f64 / 200.0, (i + 1) as f64 / 200.0);
            if off(c.at(a)).abs() > 1e-6 && off(c.at(b)).abs() > 1e-6 && (off(c.at(a)) > 0.0) == (off(c.at(b)) > 0.0) {
                continue;
            }
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                if (off(c.at(m)) > 0.0) == (off(c.at(a)) > 0.0) { a = m } else { b = m }
            }
            let t = if off(c.at(a)).abs() < off(c.at(b)).abs() { a } else { b };
            let w = c.way(t).map(|x| if *back { -x } else { x });
            cut = cut.or(Some((c.at(t), [-w[1], w[0]])));
        }
    }
    let (at, left) = cut?;
    // the profile as across the path's plane, and to the path's left
    let put = |p: P| -> P {
        let q = [0, 1, 2].map(|k| pr.o[k] + p[0] * pr.x[k] + p[1] * pr.y[k] - pa.o[k]);
        [dot(q, n2), (dot(q, pa.x) - at[0]) * left[0] + (dot(q, pa.y) - at[1]) * left[1]]
    };
    let mut segs: Vec<(P, P)> = Vec::new();
    let mut flats: Vec<(P, P)> = Vec::new();
    for c in &pr.curs {
        if let Cur::Line(a, b) = c {
            let (a, b) = (put(*a), put(*b));
            if (a[1] - b[1]).abs() < 1e-5 && (a[0] - b[0]).abs() > 1e-3 {
                flats.push(if a[0] < b[0] { (a, b) } else { (b, a) });
            }
            segs.push((a, b));
        } else {
            segs.extend((0..96).map(|i| (put(c.at(i as f64 / 96.0)), put(c.at((i + 1) as f64 / 96.0)))));
        }
    }
    if flats.is_empty() {
        return None;
    }
    let ends: Vec<P> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
    let ins = Inside::new(segs);
    // the flat walls, each stretch with what lies to either side: (its place, from, to, solid to
    // its left, solid to its right)
    let mut walls: Vec<(f64, f64, f64, bool, bool)> = Vec::new();
    for (a, b) in &flats {
        let mut hs: Vec<f64> = ends.iter().filter(|e| (e[1] - a[1]).abs() < 1e-5 && e[0] > a[0] - 1e-9 && e[0] < b[0] + 1e-9).map(|e| e[0]).collect();
        hs.sort_by(f64::total_cmp);
        hs.dedup_by(|x, y| (*x - *y).abs() < 1e-5);
        for w in hs.windows(2) {
            let m = 0.5 * (w[0] + w[1]);
            let (Some(l), Some(r)) = (ins.has([m, a[1] + 1e-3]), ins.has([m, a[1] - 1e-3])) else { return None };
            let z = (a[1], w[0], w[1], l, r);
            if l != r && !walls.iter().any(|q| (q.0 - z.0).abs() < 1e-5 && (q.1 - z.1).abs() < 1e-5) {
                walls.push(z);
            }
        }
    }
    walls.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut joined: Vec<(f64, f64, f64, bool, bool)> = Vec::new();
    for w in walls {
        match joined.last_mut() {
            Some(q) if (q.0 - w.0).abs() < 1e-5 && (q.2 - w.1).abs() < 1e-5 && q.3 == w.3 => q.2 = w.2,
            _ => joined.push(w),
        }
    }
    let r6 = |x: f64| (x * 1e6).round() / 1e6 + 0.0;
    let mut out: Vec<Value> = Vec::new();
    let mut made = 0;
    for i in 1..run.len() {
        // from the straight leg into the curved one, `flip` when that is against the path's way
        let (straight, flip) = match (run[i - 1].0, run[i].0) {
            (Cur::Line(..), Cur::Line(..)) => continue,
            (Cur::Line(..), _) => (i - 1, false),
            (_, Cur::Line(..)) => (i, true),
            _ => continue,
        };
        let (l, lb) = run[straight];
        let (c, cb) = run[if flip { i - 1 } else { i }];
        let w = l.way(0.5).map(|x| if lb != flip { -x } else { x });
        let g = |t: f64| c.at(if cb != flip { 1.0 - t } else { t });
        let gw = |t: f64| c.way(if cb != flip { 1.0 - t } else { t }).map(|x| if cb != flip { -x } else { x });
        let (j, t0) = (g(0.0), gw(0.0));
        let turn = w[0] * t0[1] - w[1] * t0[0];
        if turn.abs() < 0.01 || w[0] * t0[0] + w[1] * t0[1] < 0.0 {
            continue;
        }
        let up = [-w[1], w[0]];
        let mitre = [up[0] - t0[1], up[1] + t0[0]];
        for &(d, h0, h1, sl, _) in &joined {
            let (d, sl) = if flip { (-d, !sl) } else { (d, sl) };
            // (the inside of the bend only)
            if d * turn < 1e-6 {
                continue;
            }
            let o = |t: f64| -> P { let (p, v) = (g(t), gw(t)); [p[0] - d * v[1] - j[0], p[1] + d * v[0] - j[1]] };
            let flat = |t: f64| { let q = o(t); q[0] * up[0] + q[1] * up[1] - d };
            let slant = |t: f64| { let q = o(t); q[0] * mitre[1] - q[1] * mitre[0] };
            let root = |f: &dyn Fn(f64) -> f64| -> Option<f64> {
                let k = (0..400).find(|k| (f(*k as f64 / 400.0) > 0.0) != (f((k + 1) as f64 / 400.0) > 0.0))?;
                let (mut a, mut b) = (k as f64 / 400.0, (k + 1) as f64 / 400.0);
                for _ in 0..60 {
                    let m = 0.5 * (a + b);
                    if (f(m) > 0.0) == (f(a) > 0.0) { a = m } else { b = m }
                }
                Some(0.5 * (a + b))
            };
            let (Some(ta), Some(tb)) = (root(&flat), root(&slant)) else { continue };
            let (a, b) = (o(ta), o(tb));
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len < 5e-3 || tb <= ta {
                continue;
            }
            // (the tool runs a little past the straight leg's wall: into the open, or the solid)
            let past = d - d.signum() * 0.2f64.min(0.5 * d.abs());
            let m = past / (mitre[0] * up[0] + mitre[1] * up[1]);
            let q = [mitre[0] * m, mitre[1] * m];
            let s = a[0] * w[0] + a[1] * w[1];
            let e = [w[0] * s + up[0] * past, w[1] * s + up[1] * past];
            let (va, vb) = (gw(ta), gw(tb));
            let k = len / 3.0;
            let at = |p: P| json!([r6(p[0] + j[0]), r6(p[1] + j[1])]);
            made += 1;
            let label = format!("{name} (trims the bend{})", if made > 1 { format!(" {made}") } else { String::new() });
            let sname = format!("{label} profile");
            let org: Vec<f64> = (0..3).map(|k| r6(pa.o[k] + h0 * n2[k])).collect();
            out.push(json!({"command": "sketch.create", "params": {"name": sname, "plane": {"origin": org, "x_dir": pa.x, "y_dir": pa.y}}}));
            out.push(json!({"command": "sketch.spline.control_knots", "params": {"degree": 3, "knots": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], "points": [at(a), at([a[0] + k * va[0], a[1] + k * va[1]]), at([b[0] - k * vb[0], b[1] - k * vb[1]]), at(b)]}}));
            for (p, z) in [(b, q), (q, e), (e, a)] {
                out.push(json!({"command": "sketch.line", "params": {"points": [at(p), at(z)]}}));
            }
            out.push(json!({"command": "sketch.finish", "params": {}}));
            // (solid further in: the straight leg's wall runs on too far, and is cut back)
            let cut = sl == (d > 0.0);
            let mut p = json!({"direction": "positive", "distance": r6(h1 - h0), "name": label, "operation": if cut { "cut" } else { "join" }, "sketch": sname, "targets": [body]});
            if !cut {
                p["touching"] = json!("one_body");
            }
            out.push(json!({"command": "solid.extrude", "params": p}));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A channel's flange (an axle's own sizes) swept along a straight leg and down a curve.
    #[test]
    fn a_bend_is_trimmed_where_fusion_ends_it() {
        let ln = |a: P, b: P| json!({"command": "sketch.line", "params": {"points": [a, b]}});
        let new = |o: V, x: V, y: V| json!({"command": "sketch.create", "params": {"name": "s", "plane": {"origin": o, "x_dir": x, "y_dir": y}}});
        let pr = [new([0.0, -37.994169, 6.35], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]), ln([9.2075, 0.0], [9.2075, 10.16]), ln([9.2075, 10.16], [12.3825, 10.16]), ln([12.3825, 10.16], [12.3825, 13.335]), ln([12.3825, 13.335], [4.0, 13.335]), ln([4.0, 13.335], [4.0, 0.0]), ln([4.0, 0.0], [9.2075, 0.0])];
        let pa = [new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), ln([-85.195836, 13.97], [-72.495836, 13.97]), json!({"command": "sketch.spline.control_knots", "params": {"degree": 5, "knots": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "points": [[-72.495836, 13.97], [-69.850002, 13.0175], [-67.627502, 11.43], [-65.405002, 10.4775], [-59.690002, 8.89], [-52.705002, 6.985], [-44.555836, 6.35]]}}), ln([-44.555836, 6.35], [-31.432503, 6.35])];
        let c = mend(&pr, &pa, "b", "Sweep1");
        let ex: Vec<&Value> = c.iter().filter(|x| x["command"] == "solid.extrude").map(|x| &x["params"]).collect();
        assert_eq!(ex.len(), 2, "{c:#?}");
        let from = |op: &str| -> f64 {
            let i = c.iter().position(|x| x["params"]["operation"] == op).unwrap();
            let k = c[..i].iter().rposition(|x| x["command"] == "sketch.spline.control_knots").unwrap();
            c[k]["params"]["points"][0][0].as_f64().unwrap()
        };
        // (where Fusion's own edges are on the finished axle)
        assert!((from("cut") + 74.516624).abs() < 1e-3, "{}", from("cut"));
        assert!((from("join") + 75.27785).abs() < 1e-3, "{}", from("join"));
        // the same path drawn from its other end
        let back = [pa[0].clone(), pa[3].clone(), pa[2].clone(), pa[1].clone()];
        assert_eq!(mend(&pr, &back, "b", "Sweep1").iter().filter(|x| x["command"] == "solid.extrude").count(), 2);
    }
}
