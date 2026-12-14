//! A part made from several sides: its base the outlines it shows from three directions square
//! to each other (each the part's true outer edge seen from that side, with what goes right
//! through it), extruded and intersected. What the base holds that the part doesn't (blind
//! pockets, steps no side shows, holes, rounds) is left to the holes, pockets and rounds after.
//!
//! An outline is found from the faces lying along its direction (flat walls, cylinders along
//! it), seen end on as lines and arcs, split where they cross: a piece is the outline's where
//! the part covers one side of it and not the other, seen along the direction. What the part
//! covers is read from its faces' triangles.

use std::f64::consts::PI;

use crate::brep::*;
use crate::recognise::{close_outline, face_along_pub, frame_of_pub, Ent};

const EPS: f64 = 0.15;

/// The part's triangles seen along d, in the frame (u, w), each with its box.
struct Cover {
    tris: Vec<([[f64; 2]; 3], [f64; 4])>,
}

impl Cover {
    fn of(b: &Brep, u: V3, w: V3) -> Option<Cover> {
        let mut tris = Vec::new();
        for f in &b.faces {
            if f.tris.is_empty() {
                return None;
            }
            for t in &f.tris {
                let q = t.map(|p| [dot(p, u), dot(p, w)]);
                let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
                if area.abs() < 1e-12 {
                    continue;
                }
                let bx = [q[0][0].min(q[1][0]).min(q[2][0]), q[0][1].min(q[1][1]).min(q[2][1]), q[0][0].max(q[1][0]).max(q[2][0]), q[0][1].max(q[1][1]).max(q[2][1])];
                tris.push((q, bx));
            }
        }
        Some(Cover { tris })
    }
    /// Does the part cover this point, seen along the direction?
    fn covers(&self, p: [f64; 2]) -> bool {
        self.tris.iter().any(|(q, bx)| {
            if p[0] < bx[0] || p[0] > bx[2] || p[1] < bx[1] || p[1] > bx[3] {
                return false;
            }
            let s = |a: [f64; 2], c: [f64; 2]| (c[0] - a[0]) * (p[1] - a[1]) - (c[1] - a[1]) * (p[0] - a[0]);
            let (d0, d1, d2) = (s(q[0], q[1]), s(q[1], q[2]), s(q[2], q[0]));
            (d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0) || (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0)
        })
    }
}

/// A piece of an outline: a straight piece, or part of a circle (centre, radius, the angle
/// it starts at and how far it turns, anticlockwise).
#[derive(Clone, Copy, Debug)]
enum Prim {
    Seg([f64; 2], [f64; 2]),
    Circ([f64; 2], f64, f64, f64),
}

fn ang(c: [f64; 2], p: [f64; 2]) -> f64 {
    (p[1] - c[1]).atan2(p[0] - c[0])
}

impl Prim {
    fn of(e: &Ent) -> Option<Prim> {
        match e {
            Ent::Line(a, b) => Some(Prim::Seg(*a, *b)),
            Ent::Circle { c, r } => Some(Prim::Circ(*c, *r, 0.0, 2.0 * PI)),
            Ent::Arc { s, e, m } => {
                let (c, r) = crate::recognise::circle3_pub(*s, *m, *e)?;
                let (a0, am, a1) = (ang(c, *s), ang(c, *m), ang(c, *e));
                let ccw = (am - a0).rem_euclid(2.0 * PI) < (a1 - a0).rem_euclid(2.0 * PI);
                if ccw {
                    Some(Prim::Circ(c, r, a0, (a1 - a0).rem_euclid(2.0 * PI)))
                } else {
                    Some(Prim::Circ(c, r, a1, (a0 - a1).rem_euclid(2.0 * PI)))
                }
            }
            Ent::Ellipse { .. } | Ent::Spline { .. } => None,
        }
    }
    /// The parameter of a point on it (0..1 along a straight piece, the angle turned along an
    /// arc), if it lies on it.
    fn param(&self, p: [f64; 2]) -> Option<f64> {
        match *self {
            Prim::Seg(a, b) => {
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l2 = dx * dx + dy * dy;
                if l2 < 1e-18 {
                    return None;
                }
                let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2;
                let off = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / l2.sqrt();
                let tol = 1e-5 / l2.sqrt();
                (off < 1e-5 && t > -tol && t < 1.0 + tol).then_some(t.clamp(0.0, 1.0))
            }
            Prim::Circ(c, r, a0, sw) => {
                if ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() > 1e-5 {
                    return None;
                }
                let t = (ang(c, p) - a0).rem_euclid(2.0 * PI);
                let tol = 1e-5 / r.max(1e-9);
                if t <= sw + tol {
                    Some(t.min(sw))
                } else if 2.0 * PI - t < tol {
                    Some(0.0)
                } else {
                    None
                }
            }
        }
    }
    fn at(&self, t: f64) -> [f64; 2] {
        match *self {
            Prim::Seg(a, b) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t],
            Prim::Circ(c, r, a0, _) => [c[0] + r * (a0 + t).cos(), c[1] + r * (a0 + t).sin()],
        }
    }
    /// A unit normal at the parameter.
    fn normal(&self, t: f64) -> [f64; 2] {
        match *self {
            Prim::Seg(a, b) => {
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = dx.hypot(dy).max(1e-12);
                [-dy / l, dx / l]
            }
            Prim::Circ(_, _, a0, _) => [(a0 + t).cos(), (a0 + t).sin()],
        }
    }
    fn end(&self) -> f64 {
        match *self {
            Prim::Seg(..) => 1.0,
            Prim::Circ(_, _, _, sw) => sw,
        }
    }
    fn closed(&self) -> bool {
        matches!(*self, Prim::Circ(_, _, _, sw) if sw > 2.0 * PI - 1e-6)
    }
    /// Its candidate crossing points with another.
    fn crossings(&self, o: &Prim) -> Vec<[f64; 2]> {
        let mut pts = Vec::new();
        match (*self, *o) {
            (Prim::Seg(a, b), Prim::Seg(c, d)) => {
                let (r, s) = ([b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]);
                let den = r[0] * s[1] - r[1] * s[0];
                if den.abs() > 1e-12 {
                    let t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den;
                    pts.push([a[0] + r[0] * t, a[1] + r[1] * t]);
                }
                // (and where one runs along the other: each's ends)
                pts.extend([a, b, c, d]);
            }
            (Prim::Seg(a, b), Prim::Circ(c, rr, ..)) | (Prim::Circ(c, rr, ..), Prim::Seg(a, b)) => {
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let (fx, fy) = (a[0] - c[0], a[1] - c[1]);
                let (qa, qb, qc) = (dx * dx + dy * dy, 2.0 * (fx * dx + fy * dy), fx * fx + fy * fy - rr * rr);
                let disc = qb * qb - 4.0 * qa * qc;
                if qa > 1e-18 && disc >= -1e-9 {
                    let sq = disc.max(0.0).sqrt();
                    for t in [(-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)] {
                        pts.push([a[0] + dx * t, a[1] + dy * t]);
                    }
                }
                pts.extend([a, b]);
            }
            (Prim::Circ(c1, r1, ..), Prim::Circ(c2, r2, ..)) => {
                let dd = (c2[0] - c1[0]).hypot(c2[1] - c1[1]);
                if dd > 1e-9 && dd <= r1 + r2 + 1e-9 && dd >= (r1 - r2).abs() - 1e-9 {
                    let a = (r1 * r1 - r2 * r2 + dd * dd) / (2.0 * dd);
                    let h = (r1 * r1 - a * a).max(0.0).sqrt();
                    let (ux, uy) = ((c2[0] - c1[0]) / dd, (c2[1] - c1[1]) / dd);
                    let m = [c1[0] + ux * a, c1[1] + uy * a];
                    pts.push([m[0] - uy * h, m[1] + ux * h]);
                    pts.push([m[0] + uy * h, m[1] - ux * h]);
                }
            }
        }
        // (and its own ends, on the other)
        if let Prim::Circ(..) = *o {
            if !o.closed() {
                pts.push(o.at(0.0));
                pts.push(o.at(o.end()));
            }
        }
        if let Prim::Circ(..) = *self {
            if !self.closed() {
                pts.push(self.at(0.0));
                pts.push(self.at(self.end()));
            }
        }
        pts
    }
    /// The piece between two parameters.
    fn piece(&self, t0: f64, t1: f64) -> Prim {
        match *self {
            Prim::Seg(..) => Prim::Seg(self.at(t0), self.at(t1)),
            Prim::Circ(c, r, a0, _) => Prim::Circ(c, r, a0 + t0, t1 - t0),
        }
    }
    fn ent(&self) -> Ent {
        match *self {
            Prim::Seg(a, b) => Ent::Line(a, b),
            Prim::Circ(c, r, a0, sw) => {
                if sw > 2.0 * PI - 1e-6 {
                    Ent::Circle { c, r }
                } else {
                    let p = |a: f64| [c[0] + r * a.cos(), c[1] + r * a.sin()];
                    Ent::Arc { s: p(a0), e: p(a0 + sw), m: p(a0 + sw / 2.0) }
                }
            }
        }
    }
}

fn same_pt(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-5
}

/// The part's outline seen along d (in the frame u, w): its outer edge and anything that goes
/// right through it along d.
/// `leave`: faces left out of it (inside rounds rounded afterwards, all together, so they meet
/// as the original's do); the outline is then carried on to the sharp corner across them.
pub fn silhouette(b: &Brep, d: V3, u: V3, w: V3, leave: &[usize]) -> Result<Vec<Ent>, String> {
    let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
    let cover = Cover::of(b, u, w).ok_or("no mesh of the faces")?;
    let mut prims: Vec<Prim> = Vec::new();
    for i in 0..b.faces.len() {
        let along = match b.faces[i].surf {
            Surf::Plane { n, .. } => dot(n, d).abs() < 1e-4,
            Surf::Cyl { a, .. } => dot(a, d).abs() > 1.0 - 1e-4,
            _ => false,
        };
        if !along || leave.contains(&i) {
            continue;
        }
        // (a flat face's extent from its mesh: an edge that curves out past its corners, a lug's
        // rounded end, reaches further than they do)
        if let (Surf::Plane { o, n }, false) = (b.faces[i].surf.clone(), b.faces[i].tris.is_empty()) {
            let n2 = [dot(n, u), dot(n, w)];
            let l = n2[0].hypot(n2[1]);
            let n2 = [n2[0] / l, n2[1] / l];
            let h = dot(o, n) / l;
            let t2 = [-n2[1], n2[0]];
            let (s0, s1) = b.faces[i].tris.iter().flat_map(|t| t.iter()).map(|p| dot(*p, u) * t2[0] + dot(*p, w) * t2[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |m, s| (m.0.min(s), m.1.max(s)));
            if s1 - s0 > 1e-6 {
                let at = |s: f64| [n2[0] * h + t2[0] * s, n2[1] * h + t2[1] * s];
                prims.push(Prim::Seg(at(s0), at(s1)));
            }
            continue;
        }
        if let Some(p) = face_along_pub(b, i, d, u, w).as_ref().and_then(Prim::of) {
            prims.push(p);
        }
    }
    // a cylinder lying across d (a lug's rounded end seen from the side): its outermost lines,
    // where they lie on the face, over its length
    for (fi, f) in b.faces.iter().enumerate() {
        let Surf::Cyl { o, a, r } = f.surf else { continue };
        if dot(a, d).abs() > 1e-4 || f.tris.is_empty() || leave.contains(&fi) {
            continue;
        }
        let side = unit(cross(d, a));
        let pts: Vec<V3> = f.tris.iter().flat_map(|t| t.iter().copied()).collect();
        let (t0, t1) = pts.iter().map(|p| dot(sub(*p, o), a)).fold((f64::INFINITY, f64::NEG_INFINITY), |m, t| (m.0.min(t), m.1.max(t)));
        if !(t1 - t0 > 1e-4) {
            continue;
        }
        // (the face's angles round the axis, from its mesh: the line is the face's only where the
        // face reaches round to it, outside the widest gap between them)
        let x0 = side;
        let y0 = cross(a, x0);
        let mut angs: Vec<f64> = pts.iter().map(|p| {
            let v = sub(*p, o);
            dot(v, y0).atan2(dot(v, x0))
        }).collect();
        angs.sort_by(|p, q| p.total_cmp(q));
        let gaps: Vec<(f64, f64)> = (0..angs.len()).map(|k| {
            let (s, e) = (angs[k], if k + 1 < angs.len() { angs[k + 1] } else { angs[0] + 2.0 * PI });
            (s, e)
        }).collect();
        let widest = gaps.iter().copied().fold((0.0, 0.0), |m, g| if g.1 - g.0 > m.1 - m.0 { g } else { m });
        let in_gap = |t: f64| {
            let t = if t < widest.0 { t + 2.0 * PI } else { t };
            widest.1 - widest.0 > 0.2 && t > widest.0 + 1e-3 && t < widest.1 - 1e-3
        };
        for sgn in [1.0, -1.0] {
            let g = add(o, mul(side, sgn * r));
            let on = !in_gap(if sgn > 0.0 { 0.0 } else { PI });
            if on {
                let (p0, p1) = (add(g, mul(a, t0)), add(g, mul(a, t1)));
                prims.push(Prim::Seg([dot(p0, u), dot(p0, w)], [dot(p1, u), dot(p1, w)]));
            }
        }
    }
    // split every piece where any other crosses it or ends on it
    let mut pieces: Vec<Prim> = Vec::new();
    for (k, p) in prims.iter().enumerate() {
        let mut ts: Vec<f64> = vec![0.0, p.end()];
        for (j, o) in prims.iter().enumerate() {
            if j == k {
                continue;
            }
            for q in p.crossings(o) {
                if o.param(q).is_some() {
                    if let Some(t) = p.param(q) {
                        ts.push(t);
                    }
                }
            }
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        ts.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
        // (a whole circle no other piece meets: one piece, kept whole)
        if p.closed() && ts.len() == 2 {
            pieces.push(*p);
            continue;
        }
        for win in ts.windows(2) {
            let (t0, t1) = (win[0], win[1]);
            let q = p.piece(t0, t1);
            let len = match q {
                Prim::Seg(a, c) => (c[0] - a[0]).hypot(c[1] - a[1]),
                Prim::Circ(_, r, _, sw) => r * sw,
            };
            if len > 1e-4 {
                pieces.push(q);
            }
        }
    }
    // the outline's pieces: the part on one side of it only
    let mut keep: Vec<Prim> = Vec::new();
    for p in &pieces {
        let tm = p.end() / 2.0;
        let (m, n) = (p.at(tm), p.normal(tm));
        let side = |k: f64| cover.covers([m[0] + n[0] * EPS * k, m[1] + n[1] * EPS * k]);
        if side(1.0) == side(-1.0) {
            continue;
        }
        let dup = keep.iter().any(|k| match (k, p) {
            (Prim::Seg(a, c), Prim::Seg(e, f)) => same_pt(*a, *e) && same_pt(*c, *f) || same_pt(*a, *f) && same_pt(*c, *e),
            _ => {
                let (a0, a1, am) = (k.at(0.0), k.at(k.end()), k.at(k.end() / 2.0));
                let (b0, b1, bm) = (p.at(0.0), p.at(p.end()), p.at(p.end() / 2.0));
                same_pt(am, bm) && (same_pt(a0, b0) && same_pt(a1, b1) || same_pt(a0, b1) && same_pt(a1, b0))
            }
        });
        if !dup {
            keep.push(*p);
        }
    }
    // pieces of one line or one circle, end to end, as one
    loop {
        let mut merged = false;
        'outer: for i in 0..keep.len() {
            for j in 0..keep.len() {
                if i == j {
                    continue;
                }
                let joined = match (keep[i], keep[j]) {
                    (Prim::Seg(a, c), Prim::Seg(e, f)) => {
                        let ends = [(a, c, e, f), (a, c, f, e), (c, a, e, f), (c, a, f, e)];
                        ends.iter().find_map(|&(p0, p1, q0, q1)| {
                            // p1 meets q0; collinear
                            if !same_pt(p1, q0) {
                                return None;
                            }
                            let (v1, v2) = ([p1[0] - p0[0], p1[1] - p0[1]], [q1[0] - q0[0], q1[1] - q0[1]]);
                            let crossv = v1[0] * v2[1] - v1[1] * v2[0];
                            let dotv = v1[0] * v2[0] + v1[1] * v2[1];
                            let l = v1[0].hypot(v1[1]) * v2[0].hypot(v2[1]);
                            // (only where nothing else ends there: a corner of two outlines)
                            let others = keep.iter().enumerate().filter(|(k, x)| *k != i && *k != j && {
                                let (x0, x1) = (x.at(0.0), x.at(x.end()));
                                same_pt(x0, p1) || same_pt(x1, p1)
                            }).count();
                            (others == 0 && crossv.abs() < 1e-9 * l.max(1.0) && dotv > 0.0).then_some(Prim::Seg(p0, q1))
                        })
                    }
                    (Prim::Circ(c1, r1, a1, s1), Prim::Circ(c2, r2, a2, s2)) if same_pt(c1, c2) && (r1 - r2).abs() < 1e-5 => {
                        let others = |p: [f64; 2]| keep.iter().enumerate().filter(|(k, x)| *k != i && *k != j && (same_pt(x.at(0.0), p) || same_pt(x.at(x.end()), p))).count();
                        let e1 = (a1 + s1).rem_euclid(2.0 * PI);
                        if (e1 - a2.rem_euclid(2.0 * PI)).abs() < 1e-6 || ((e1 - a2.rem_euclid(2.0 * PI)).abs() - 2.0 * PI).abs() < 1e-6 {
                            (others(keep[j].at(0.0)) == 0).then_some(Prim::Circ(c1, r1, a1, (s1 + s2).min(2.0 * PI)))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(nw) = joined {
                    let (hi, lo) = (i.max(j), i.min(j));
                    keep.remove(hi);
                    keep.remove(lo);
                    keep.push(nw);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }
    let ents: Vec<Ent> = keep.iter().map(|p| p.ent()).collect();
    if dbg {
        eprintln!("silhouette along {d:?}: {} faces along, {} pieces, {} kept: {ents:?}", prims.len(), pieces.len(), ents.len());
    }
    if ents.is_empty() {
        return Err("no outline".into());
    }
    close_outline(ents, "a silhouette")
}

/// The three directions to look at a part from: the flat faces' commonest normal (by area),
/// the commonest square to it, and the third square to both.
pub fn frame(b: &Brep) -> [V3; 3] {
    let mut normals: Vec<(V3, f64)> = Vec::new();
    for f in &b.faces {
        if let Surf::Plane { n, .. } = f.surf {
            let n = canon_dir(n);
            match normals.iter_mut().find(|(m, _)| norm(sub(*m, n)) < 1e-4) {
                Some(e) => e.1 += f.area,
                None => normals.push((n, f.area)),
            }
        }
    }
    normals.sort_by(|a, b| b.1.total_cmp(&a.1));
    let e0 = normals.first().map(|x| x.0).unwrap_or([0.0, 0.0, 1.0]);
    let e1 = normals.iter().map(|x| x.0).find(|n| dot(*n, e0).abs() < 1e-4).unwrap_or_else(|| frame_of_pub(e0).0);
    [e0, e1, canon_dir(cross(e0, e1))]
}
