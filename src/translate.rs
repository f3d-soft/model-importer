//! The converter's SolidCraft command script, written as the design those commands would make.
//!
//! An importer runs no app commands, so the commands the recogniser plans (`recognise::script_with`)
//! become `document.json` features directly. SolidCraft works out what it derives when the design
//! opens (the model, edge and face names, the parameter table), so only what the commands state is
//! written: sketch geometry, feature settings, pick points and body names. Sketch constraints are
//! left out (the sketches open as drawn, not yet constrained); the extrude's profiles, which the app
//! finds when the command runs, are found here: closed loops, with the loops inside them as holes.

use serde_json::{json, Map, Value};
use std::collections::HashMap;

type P = [f64; 2];

#[derive(Default)]
struct Sketch {
    id: u64,
    name: String,
    plane: Value,
    points: Vec<Value>,
    curves: Vec<Value>,
    /// Per-letter curve counters (l, a, c, e) and the generic point counter, as the app numbers them.
    counters: HashMap<char, u32>,
    /// Point positions by index, and curve geometry for finding loops.
    pos: Vec<P>,
    geo: Vec<Geo>,
    /// Every point id the commands made, merged ones too, to its point.
    alias: HashMap<String, usize>,
    /// Constraints the script states (equal, coincident, symmetry...), resolved to indices.
    explicit: Vec<Value>,
    /// Texts: their words, font and place; SolidCraft draws the letters.
    links: Vec<Value>,
}

#[derive(Clone, Debug)]
enum Geo {
    Line { id: String, a: P, b: P },
    /// Counter-clockwise from `a` to `b` round `c`.
    Arc { id: String, a: P, b: P, c: P },
    Closed { id: String, centre: P, r: f64, major: Option<P> },
    /// A spline from its first control point to its last (clamped), its control polygon
    /// standing in for it where loops are measured.
    Spline { id: String, a: P, b: P, poles: Vec<P> },
}

impl Sketch {
    fn new(id: u64, name: &str, plane: Value) -> Self {
        let mut s = Sketch { id, name: name.into(), plane, ..Default::default() };
        s.point("origin", [0.0, 0.0], true);
        s
    }
    fn point(&mut self, id: &str, p: P, fixed: bool) -> usize {
        // A point landing exactly on an existing one is the same point, as sketch commands join
        // them (`connect`, on by default): the origin is left apart (it is joined by a constraint).
        if !fixed {
            if let Some(k) = self.pos.iter().enumerate().skip(1).find(|(_, q)| (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9).map(|(k, _)| k) {
                self.alias.insert(id.to_string(), k);
                return k;
            }
        }
        self.points.push(json!({"id": id, "fixed": fixed, "pos": p}));
        self.pos.push(p);
        self.alias.insert(id.to_string(), self.points.len() - 1);
        self.points.len() - 1
    }
    fn next(&mut self, letter: char) -> String {
        let n = self.counters.entry(letter).or_insert(0);
        *n += 1;
        format!("{letter}{n}")
    }
    fn generic_point(&mut self, p: P) -> usize {
        let id = self.next('p');
        self.point(&id, p, false)
    }
    fn line(&mut self, a: usize, b: usize, construction: bool) -> String {
        let id = self.next('l');
        self.curves.push(json!({"id": id, "type": "line", "a": a, "b": b, "construction": construction}));
        if !construction {
            self.geo.push(Geo::Line { id: id.clone(), a: self.pos[a], b: self.pos[b] });
        }
        id
    }
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().trim_end_matches("mm").trim().parse().ok()))
}

fn pt(v: &Value) -> Option<P> {
    let a = v.as_array()?;
    Some([num(a.first()?)?, num(a.get(1)?)?])
}

fn pt3(v: &Value) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    Some([num(a.first()?)?, num(a.get(1)?)?, num(a.get(2)?)?])
}

/// A number as the design keeps it: text, as the app writes what a command was given.
fn text(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-300);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// A plane given as origin and normal, as origin and two directions in it.
fn plane_from_normal(origin: [f64; 3], n: [f64; 3]) -> Value {
    let n = unit(n);
    // The app's choice for an axis normal: x along the next axis round (normal X gives x = Y).
    let helper = if n[0].abs() > 0.9 { [0.0, 1.0, 0.0] } else if n[1].abs() > 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let x = unit(cross(cross(n, helper), n));
    let x = if x.iter().all(|v| v.abs() < 1e-12) { helper } else { x };
    let y = cross(n, x);
    json!({"type": "custom", "plane": {"origin": origin, "x_dir": x, "y_dir": y}})
}

fn sketch_plane(v: &Value) -> Result<Value, String> {
    if let (Some(o), Some(x), Some(y)) = (pt3(&v["origin"]), pt3(&v["x_dir"]), pt3(&v["y_dir"])) {
        return Ok(json!({"type": "custom", "plane": {"origin": o, "x_dir": x, "y_dir": y}}));
    }
    if let (Some(o), Some(n)) = (pt3(&v["origin"]), pt3(&v["normal"])) {
        return Ok(plane_from_normal(o, n));
    }
    if let Some(s) = v.as_str() {
        let (name, n) = match s.to_ascii_lowercase().as_str() {
            "xy" => ("XY", 0),
            "xz" => ("XZ", 1),
            "yz" => ("YZ", 2),
            _ => return Err(format!("a sketch plane named {s}")),
        };
        let _ = n;
        return Ok(json!({"type": "origin", "name": name}));
    }
    Err(format!("a sketch plane the translator does not read: {v}"))
}

/// The centre of the circle through three points.
fn circumcentre(a: P, b: P, c: P) -> Option<P> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-12 {
        return None;
    }
    let sq = |p: P| p[0] * p[0] + p[1] * p[1];
    Some([
        (sq(a) * (b[1] - c[1]) + sq(b) * (c[1] - a[1]) + sq(c) * (a[1] - b[1])) / d,
        (sq(a) * (c[0] - b[0]) + sq(b) * (a[0] - c[0]) + sq(c) * (b[0] - a[0])) / d,
    ])
}

/// Whether the arc from `a` through `t` to `b` runs counter-clockwise: `t` lies to the right of
/// the chord from `a` to `b` (an arc from (50, 0) over (60, 10) to (70, 0) runs clockwise).
fn ccw(a: P, t: P, b: P) -> bool {
    (b[0] - a[0]) * (t[1] - a[1]) - (b[1] - a[1]) * (t[0] - a[0]) < 0.0
}

fn add_arc(s: &mut Sketch, start: P, end: P, centre: P, clockwise: bool, three_point: bool) -> String {
    let id = s.next('a');
    // Stored counter-clockwise from a to b; `reversed` when drawn the other way. A three-point
    // arc drawn clockwise has its start and end points swapped (its start is where it was drawn
    // to end); a centre-point arc keeps its points and swaps the curve's ends.
    let (a, b, ic) = if three_point {
        let (s0, s1) = if clockwise { (end, start) } else { (start, end) };
        let ic = s.point(&format!("{id}.center"), centre, false);
        let i0 = s.point(&format!("{id}.start"), s0, false);
        let i1 = s.point(&format!("{id}.end"), s1, false);
        (i0, i1, ic)
    } else {
        let i0 = s.point(&format!("{id}.start"), start, false);
        let i1 = s.point(&format!("{id}.end"), end, false);
        let ic = s.point(&format!("{id}.center"), centre, false);
        if clockwise { (i1, i0, ic) } else { (i0, i1, ic) }
    };
    let mut c = json!({"id": id, "type": "arc", "a": a, "b": b, "c": ic, "construction": false});
    if clockwise {
        c["reversed"] = json!(true);
    }
    s.curves.push(c);
    s.geo.push(Geo::Arc { id: id.clone(), a: s.pos[a], b: s.pos[b], c: centre });
    id
}

fn sketch_command(s: &mut Sketch, cmd: &str, p: &Value) -> Result<(), String> {
    let bad = || format!("{cmd} with parameters the translator does not read: {p}");
    match cmd {
        "sketch.text" => {
            let mut src = json!({"type": "text", "text": p["text"], "at": pt(&p["at"]).ok_or_else(bad)?, "height": num(&p["height"]).ok_or_else(bad)?, "angle": num(&p["angle"]).unwrap_or(0.0).to_radians()});
            if p["font"].is_string() {
                src["font"] = p["font"].clone();
            }
            let mut style = Map::new();
            for k in ["align", "bold", "letter_spacing"] {
                if !p[k].is_null() && p[k] != "left" {
                    style.insert(k.into(), p[k].clone());
                }
            }
            if !style.is_empty() {
                src["style"] = Value::Object(style);
            }
            s.links.push(json!({"id": format!("j{}", s.links.len() + 1), "kind": "text", "source": src}));
        }
        "sketch.line" => {
            let pts: Vec<P> = p["points"].as_array().ok_or_else(bad)?.iter().map(pt).collect::<Option<_>>().ok_or_else(bad)?;
            if pts.len() < 2 {
                return Err(bad());
            }
            // The first segment's start and each segment's end; a later segment starts where the
            // one before it ends.
            let n = s.counters.get(&'l').copied().unwrap_or(0) + 1;
            let mut prev = s.point(&format!("l{n}.start"), pts[0], false);
            for (k, q) in pts.iter().enumerate().skip(1) {
                let idn = n + (k as u32) - 1;
                let end = s.point(&format!("l{idn}.end"), *q, false);
                s.line(prev, end, false);
                prev = end;
            }
        }
        "sketch.circle.center" => {
            let c = pt(&p["center"]).ok_or_else(bad)?;
            let r = num(&p["radius"]).or_else(|| num(&p["diameter"]).map(|d| d / 2.0)).ok_or_else(bad)?;
            let id = s.next('c');
            let ic = s.point(&format!("{id}.center"), c, false);
            s.curves.push(json!({"id": id, "type": "circle", "c": ic, "r": r, "construction": false}));
            s.geo.push(Geo::Closed { id, centre: c, r, major: None });
        }
        "sketch.arc.three_point" => {
            let (a, b, t) = (pt(&p["start"]).ok_or_else(bad)?, pt(&p["end"]).ok_or_else(bad)?, pt(&p["through"]).ok_or_else(bad)?);
            let c = circumcentre(a, t, b).ok_or_else(|| format!("an arc through three points on a line: {p}"))?;
            add_arc(s, a, b, c, !ccw(a, t, b), true);
        }
        "sketch.arc.center_point" => {
            let (c, a, b) = (pt(&p["center"]).ok_or_else(bad)?, pt(&p["start"]).ok_or_else(bad)?, pt(&p["end"]).ok_or_else(bad)?);
            add_arc(s, a, b, c, p["clockwise"].as_bool().unwrap_or(false), false);
        }
        "sketch.ellipse" => {
            let c = pt(&p["center"]).ok_or_else(bad)?;
            let m = pt(&p["major"]).ok_or_else(bad)?;
            let r = num(&p["minor_radius"]).ok_or_else(bad)?;
            let ic = s.generic_point(c);
            let im = s.generic_point(m);
            let id = s.next('e');
            s.curves.push(json!({"id": id, "type": "ellipse", "c": ic, "m": im, "r": r, "construction": false}));
            s.geo.push(Geo::Closed { id, centre: c, r, major: Some(m) });
            if p["axes"].as_bool().unwrap_or(true) {
                // Its axes as construction lines, which take line numbers as the app's do.
                let (dx, dy) = (m[0] - c[0], m[1] - c[1]);
                let len = (dx * dx + dy * dy).sqrt().max(1e-300);
                let opp = s.generic_point([2.0 * c[0] - m[0], 2.0 * c[1] - m[1]]);
                let n0 = s.generic_point([c[0] - dy / len * r, c[1] + dx / len * r]);
                let n1 = s.generic_point([c[0] + dy / len * r, c[1] - dx / len * r]);
                s.line(opp, im, true);
                s.line(n1, n0, true);
            }
        }
        "sketch.spline.control_knots" => {
            let pts: Vec<P> = p["points"].as_array().ok_or_else(bad)?.iter().map(pt).collect::<Option<_>>().ok_or_else(bad)?;
            let deg = p["degree"].as_u64().ok_or_else(bad)?;
            let knots: Vec<f64> = p["knots"].as_array().ok_or_else(bad)?.iter().map(num).collect::<Option<_>>().ok_or_else(bad)?;
            if pts.len() < 2 || knots.len() != pts.len() + deg as usize + 1 {
                return Err(bad());
            }
            let idx: Vec<usize> = pts.iter().map(|q| s.generic_point(*q)).collect();
            let id = s.next('s');
            let mut nurbs = json!({"knots": knots});
            if let Some(w) = p["weights"].as_array() {
                nurbs["weights"] = json!(w);
            }
            s.curves.push(json!({"id": id, "type": "spline", "control": true, "degree": deg, "nurbs": nurbs, "pts": idx, "construction": false}));
            s.geo.push(Geo::Spline { id, a: pts[0], b: pts[pts.len() - 1], poles: pts });
        }
        "sketch.rectangle.two_point" => {
            let (a, b) = (pt(&p["p0"]).ok_or_else(bad)?, pt(&p["p1"]).ok_or_else(bad)?);
            let corners = [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]];
            let idx: Vec<usize> = corners.iter().map(|c| s.generic_point(*c)).collect();
            for k in 0..4 {
                s.line(idx[k], idx[(k + 1) % 4], false);
            }
        }
        "sketch.draw.dimensioned" => {
            let inner = p["command"].as_str().ok_or_else(bad)?;
            sketch_command(s, inner, &p["params"])?;
        }
        // The script's own constraints, kept by index; auto-constrain's are inferred at the end.
        "sketch.constraint.equal" | "sketch.constraint.coincident" | "sketch.constraint.horizontal" | "sketch.constraint.vertical"
        | "sketch.constraint.symmetry" => {
            explicit_constraint(s, cmd, p);
        }
        // Dimensions are not written yet (the sketch is constrained by its geometry, not sized).
        "sketch.auto_constrain" | "sketch.dimension" => {}
        _ => return Err(format!("a sketch command the translator does not write yet: {cmd}")),
    }
    Ok(())
}

// ---- Constraints ----

/// How much of auto-constrain's work the translator does. The importer tries them in turn and keeps
/// the first whose test build measures right: joining nearly concentric centres fixes one outline
/// and over-determines another, which only the app's solver can tell apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Every inferred constraint, centres of nearly concentric arcs joined too.
    Full,
    /// As Full, with centres left apart.
    NoCentres,
    /// No constraints: the geometry as drawn.
    Off,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Full, Level::NoCentres, Level::Off];
}

impl Sketch {
    fn curve_index(&self, id: &str) -> Option<usize> {
        self.curves.iter().position(|c| c["id"] == id)
    }
    fn point_index(&self, id: &str) -> Option<usize> {
        self.alias.get(id).copied()
    }
}

/// A constraint the script states, as the app keeps it (indices into the sketch's points and
/// curves). One it can't place (a sketch axis as a target, an unknown id) is left out: the
/// inferred ones still hold the geometry.
fn explicit_constraint(s: &mut Sketch, cmd: &str, p: &Value) {
    let mut found: Vec<Value> = Vec::new();
    match cmd {
        "sketch.constraint.equal" => {
            let ids: Vec<usize> = p["curves"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).filter_map(|i| s.curve_index(i)).collect();
            if let Some((first, rest)) = ids.split_first() {
                for b in rest {
                    found.push(json!({"type": "equal", "a": first, "b": b}));
                }
            }
        }
        "sketch.constraint.horizontal" | "sketch.constraint.vertical" => {
            let kind = if cmd.ends_with("horizontal") { "horizontal" } else { "vertical" };
            if let Some(ids) = p["points"].as_array() {
                let pts: Vec<usize> = ids.iter().filter_map(|v| v.as_str()).filter_map(|i| s.point_index(i)).collect();
                if pts.len() == 2 && pts[0] != pts[1] {
                    found.push(json!({"type": format!("{kind}_points"), "p": pts[0], "q": pts[1]}));
                }
            } else if let Some(l) = p["line"].as_str().or_else(|| p["curve"].as_str()).and_then(|i| s.curve_index(i)) {
                found.push(json!({"type": kind, "l": l}));
            }
        }
        "sketch.constraint.coincident" => {
            let (a, b) = (p["a"].as_str().unwrap_or(""), p["b"].as_str().unwrap_or(""));
            match (s.point_index(a), s.point_index(b), s.curve_index(b)) {
                (Some(x), Some(y), _) if x != y => found.push(json!({"type": "coincident", "p": x.min(y), "q": x.max(y)})),
                (Some(x), None, Some(c)) => found.push(json!({"type": "point_on_curve", "c": c, "p": x})),
                _ => {}
            }
        }
        "sketch.constraint.symmetry" => {
            let (a, b) = (p["a"].as_str().and_then(|i| s.point_index(i)), p["b"].as_str().and_then(|i| s.point_index(i)));
            if let (Some(a), Some(b), Some(l)) = (a, b, p["line"].as_str().and_then(|i| s.curve_index(i))) {
                found.push(json!({"type": "symmetric", "l": l, "p": a, "q": b}));
            }
        }
        _ => {}
    }
    s.explicit.extend(found);
}

/// The constraints auto-constrain would find in the drawn geometry: lines horizontal or vertical,
/// lines and arcs (or arcs and arcs) meeting tangentially, points that (nearly) meet, and points
/// lying on another curve. They snap the small mismatches a recognised profile carries, which a
/// fillet or a boolean on the result can trip over, and the app re-solves them when it opens the
/// design. With the script's own constraints, numbered k1, k2...
fn constraints(s: &Sketch, level: Level) -> Vec<Value> {
    if level == Level::Off {
        return Vec::new();
    }
    const NEAR: f64 = 1e-4;
    const ANGLE: f64 = 1e-4;
    // Tangent within 1e-5 rad: a recognised fillet's mismatch is far less (about 2e-7), while the
    // end of a sliver arc between two straight runs (a chord of 0.008 mm on a 6 mm radius turns
    // 7e-4) is not tangent, and calling both its ends tangent distorts it.
    const TANGENT: f64 = 1e-5;
    let mut out: Vec<Value> = Vec::new();
    let pos = |k: usize| s.pos[k];
    struct C {
        kind: char,
        a: usize,
        b: usize,
        c: usize,
        r: f64,
        construction: bool,
    }
    let cs: Vec<C> = s
        .curves
        .iter()
        .map(|c| {
            let g = |k: &str| c[k].as_u64().map(|v| v as usize).unwrap_or(usize::MAX);
            let kind = match c["type"].as_str().unwrap_or("") {
                "line" => 'l',
                "arc" => 'a',
                "circle" => 'c',
                _ => 'x',
            };
            let r = match kind {
                'c' => c["r"].as_f64().unwrap_or(0.0),
                'a' => {
                    let (p, q) = (s.pos[g("a")], s.pos[g("c")]);
                    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt()
                }
                _ => 0.0,
            };
            C { kind, a: g("a"), b: g("b"), c: g("c"), r, construction: c["construction"].as_bool().unwrap_or(false) }
        })
        .collect();
    // Lines horizontal or vertical.
    for (i, c) in cs.iter().enumerate() {
        if c.kind != 'l' || c.construction {
            continue;
        }
        let (p, q) = (pos(c.a), pos(c.b));
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let len = (dx * dx + dy * dy).sqrt();
        if len < NEAR {
            continue;
        }
        if dy.abs() <= ANGLE * len {
            out.push(json!({"type": "horizontal", "l": i}));
        } else if dx.abs() <= ANGLE * len {
            out.push(json!({"type": "vertical", "l": i}));
        }
    }
    // Tangency where two curves share an end point.
    let ends = |c: &C| -> Vec<usize> {
        match c.kind {
            'l' | 'a' => vec![c.a, c.b],
            _ => vec![],
        }
    };
    let unit = |v: P| {
        let l = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-300);
        [v[0] / l, v[1] / l]
    };
    // The direction a curve has at its end point `k` (a line's direction, an arc's radius there).
    let dir = |c: &C, k: usize| -> P {
        match c.kind {
            'l' => unit([pos(c.b)[0] - pos(c.a)[0], pos(c.b)[1] - pos(c.a)[1]]),
            _ => unit([pos(k)[0] - pos(c.c)[0], pos(k)[1] - pos(c.c)[1]]),
        }
    };
    for i in 0..cs.len() {
        for j in i + 1..cs.len() {
            let (a, b) = (&cs[i], &cs[j]);
            if a.construction || b.construction || (a.kind == 'l' && b.kind == 'l') || !matches!(a.kind, 'l' | 'a') || !matches!(b.kind, 'l' | 'a') {
                continue;
            }
            for k in ends(a) {
                if !ends(b).contains(&k) {
                    continue;
                }
                let (u, v) = (dir(a, k), dir(b, k));
                let tangent = if a.kind == 'l' || b.kind == 'l' {
                    // A line is tangent to an arc when it runs across the arc's radius.
                    (u[0] * v[0] + u[1] * v[1]).abs() < TANGENT
                } else {
                    // Two arcs, when their centres and the shared point are in a line.
                    (u[0] * v[1] - u[1] * v[0]).abs() < TANGENT
                };
                if tangent {
                    out.push(json!({"type": "tangent", "a": i, "b": j}));
                }
            }
        }
    }
    // Points that nearly meet (merged ones already share a point), and the origin.
    let used: std::collections::BTreeSet<usize> = cs.iter().filter(|c| !c.construction).flat_map(|c| [c.a, c.b, c.c]).filter(|&k| k < s.pos.len()).collect();
    let used: Vec<usize> = used.into_iter().collect();
    // Centres are left apart: nearly concentric arcs (three-point arcs' centres differ by a few
    // millionths) joined on top of their tangencies over-determine an outline, and auto-constrain
    // does not join them either. End points that nearly meet are joined.
    let centres: std::collections::BTreeSet<usize> = cs.iter().filter(|c| matches!(c.kind, 'a' | 'c')).map(|c| c.c).collect();
    for (x, &i) in used.iter().enumerate() {
        for &j in &used[x + 1..] {
            if level == Level::NoCentres && (centres.contains(&i) || centres.contains(&j)) {
                continue;
            }
            let (p, q) = (pos(i), pos(j));
            if (p[0] - q[0]).hypot(p[1] - q[1]) < NEAR {
                out.push(json!({"type": "coincident", "p": i.min(j), "q": i.max(j)}));
            }
        }
        if i != 0 && pos(i)[0].hypot(pos(i)[1]) < NEAR {
            out.push(json!({"type": "coincident", "p": 0, "q": i}));
        }
    }
    // End points lying on another curve (not one of its own ends).
    for &k in &used {
        let p = pos(k);
        for (ci, c) in cs.iter().enumerate() {
            if c.construction || c.a == k || c.b == k || c.c == k {
                continue;
            }
            let on = match c.kind {
                'l' => {
                    let (a, b) = (pos(c.a), pos(c.b));
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let l2 = dx * dx + dy * dy;
                    if l2 < NEAR * NEAR {
                        false
                    } else {
                        let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2;
                        t > 1e-6 && t < 1.0 - 1e-6 && ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / l2.sqrt() < NEAR
                    }
                }
                'a' | 'c' => {
                    let o = pos(c.c);
                    let d = ((p[0] - o[0]).hypot(p[1] - o[1]) - c.r).abs() < NEAR;
                    if c.kind == 'a' && d {
                        // Within the arc's sweep, counter-clockwise from a to b.
                        let ang = |q: P| (q[1] - o[1]).atan2(q[0] - o[0]);
                        let (t0, t1, t) = (ang(pos(c.a)), ang(pos(c.b)), ang(p));
                        let span = (t1 - t0).rem_euclid(std::f64::consts::TAU);
                        let at = (t - t0).rem_euclid(std::f64::consts::TAU);
                        at > 1e-6 && at < span - 1e-6
                    } else {
                        d
                    }
                }
                _ => false,
            };
            if on {
                out.push(json!({"type": "point_on_curve", "c": ci, "p": k}));
            }
        }
    }
    // The script's own, unless already there.
    for c in &s.explicit {
        if !out.contains(c) {
            out.push(c.clone());
        }
    }
    for (n, c) in out.iter_mut().enumerate() {
        c["id"] = json!(format!("k{}", n + 1));
    }
    out
}

// ---- Profiles: closed loops and their holes ----

const TOL: f64 = 1e-6;

fn same(a: P, b: P) -> bool {
    (a[0] - b[0]).abs() < TOL && (a[1] - b[1]).abs() < TOL
}

/// A loop as a polygon (arcs and closed curves sampled), for area and containment: each curve
/// taken the way the loop runs (`rev`: from its end to its start).
fn polygon(curves: &[(&Geo, bool)]) -> Vec<P> {
    let mut out = Vec::new();
    for (g, rev) in curves {
        match g {
            Geo::Line { a, b, .. } => {
                if *rev { out.push(*b) } else { out.push(*a) }
            }
            Geo::Arc { a, b, c, .. } => {
                let r = ((a[0] - c[0]).powi(2) + (a[1] - c[1]).powi(2)).sqrt();
                let t0 = (a[1] - c[1]).atan2(a[0] - c[0]);
                let mut t1 = (b[1] - c[1]).atan2(b[0] - c[0]);
                while t1 <= t0 {
                    t1 += std::f64::consts::TAU;
                }
                let mut pts: Vec<P> = (0..32).map(|k| {
                    let t = t0 + (t1 - t0) * k as f64 / 32.0;
                    [c[0] + r * t.cos(), c[1] + r * t.sin()]
                }).collect();
                if *rev {
                    // From its end back to its start.
                    pts = (1..=32).map(|k| {
                        let t = t1 - (t1 - t0) * (k - 1) as f64 / 32.0;
                        [c[0] + r * t.cos(), c[1] + r * t.sin()]
                    }).collect();
                }
                out.extend(pts);
            }
            Geo::Spline { poles, .. } => {
                if *rev {
                    out.extend(poles.iter().rev().take(poles.len() - 1));
                } else {
                    out.extend(poles.iter().take(poles.len() - 1));
                }
            }
            Geo::Closed { centre, r, major, .. } => {
                let (u, v) = match major {
                    Some(m) => {
                        let (dx, dy) = (m[0] - centre[0], m[1] - centre[1]);
                        let len = (dx * dx + dy * dy).sqrt().max(1e-300);
                        ([dx, dy], [-dy / len * r, dx / len * r])
                    }
                    None => ([*r, 0.0], [0.0, *r]),
                };
                for k in 0..64 {
                    let t = std::f64::consts::TAU * k as f64 / 64.0;
                    out.push([centre[0] + u[0] * t.cos() + v[0] * t.sin(), centre[1] + u[1] * t.cos() + v[1] * t.sin()]);
                }
            }
        }
    }
    out
}

fn area(poly: &[P]) -> f64 {
    let n = poly.len();
    (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum::<f64>() / 2.0
}

fn inside(p: P, poly: &[P]) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    c
}

/// The sketch's closed loops, outer boundaries with the loops directly inside them as holes, as
/// `whole_boundaries` profiles. Refused for curves that don't close into simple loops.
fn profiles(s: &Sketch) -> Result<Value, String> {
    profiles_of(s, false)
}

/// As `profiles`; `loose`: curves that don't close into a loop are passed over, as the app
/// passes them over when a command names no profile.
fn profiles_of(s: &Sketch, loose: bool) -> Result<Value, String> {
    let mut loops: Vec<Vec<(&Geo, bool)>> = Vec::new();
    let mut open: Vec<&Geo> = Vec::new();
    for g in &s.geo {
        match g {
            Geo::Closed { .. } => loops.push(vec![(g, false)]),
            _ => open.push(g),
        }
    }
    let ends = |g: &Geo| match g {
        Geo::Line { a, b, .. } | Geo::Arc { a, b, .. } | Geo::Spline { a, b, .. } => (*a, *b),
        Geo::Closed { .. } => unreachable!(),
    };
    let mut used = vec![false; open.len()];
    for i in 0..open.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (start, mut at) = ends(open[i]);
        let mut chain = vec![(open[i], false)];
        let mut closed = true;
        while !same(at, start) {
            let next = (0..open.len()).find(|&j| !used[j] && { let (a, b) = ends(open[j]); same(a, at) || same(b, at) });
            let Some(j) = next else {
                if loose {
                    closed = false;
                    break;
                }
                return Err(format!("sketch {}: curves that don't close into a loop", s.name));
            };
            used[j] = true;
            let (a, b) = ends(open[j]);
            let rev = !same(a, at);
            at = if rev { a } else { b };
            chain.push((open[j], rev));
        }
        if closed {
            loops.push(chain);
        }
    }
    let polys: Vec<Vec<P>> = loops.iter().map(|l| polygon(l)).collect();
    let areas: Vec<f64> = polys.iter().map(|p| area(p).abs()).collect();
    // Each loop's parent: the smallest loop holding a point of it.
    let probe = |k: usize| -> P {
        // A point just inside the loop's boundary would be better; its first vertex nudged toward
        // its centroid serves for the nested shapes the converter draws.
        let p = &polys[k];
        let cx = p.iter().map(|q| q[0]).sum::<f64>() / p.len() as f64;
        let cy = p.iter().map(|q| q[1]).sum::<f64>() / p.len() as f64;
        [p[0][0] + (cx - p[0][0]) * 1e-3, p[0][1] + (cy - p[0][1]) * 1e-3]
    };
    let parent: Vec<Option<usize>> = (0..loops.len())
        .map(|k| {
            let q = probe(k);
            (0..loops.len()).filter(|&o| o != k && areas[o] > areas[k] && inside(q, &polys[o])).min_by(|&x, &y| areas[x].total_cmp(&areas[y]))
        })
        .collect();
    let depth = |mut k: usize| {
        let mut d = 0;
        while let Some(p) = parent[k] {
            d += 1;
            k = p;
        }
        d
    };
    let ids = |k: usize| -> Vec<String> {
        let mut v: Vec<String> = loops[k]
            .iter()
            .map(|(g, _)| match g {
                Geo::Line { id, .. } | Geo::Arc { id, .. } | Geo::Closed { id, .. } | Geo::Spline { id, .. } => id.clone(),
            })
            .collect();
        v.sort();
        v
    };
    let mut out = Vec::new();
    for k in 0..loops.len() {
        if depth(k) % 2 == 0 {
            let holes: Vec<Vec<String>> = (0..loops.len()).filter(|&h| parent[h] == Some(k)).map(ids).collect();
            out.push(json!({"outer": ids(k), "holes": holes}));
        }
    }
    if out.is_empty() {
        return Err(format!("sketch {}: no closed loop to extrude", s.name));
    }
    // Without holes every loop is a profile on its own: named as its curves in order, the form
    // the app keeps when it picks loops ("curves"), which still finds them after the sketch's
    // constraints have been solved (a region named by "all" or by its boundary may not).
    if out.iter().all(|p| p["holes"].as_array().is_some_and(|h| h.is_empty())) {
        let ordered: Vec<Vec<String>> = loops
            .iter()
            .enumerate()
            .filter(|(k, _)| depth(*k) % 2 == 0)
            .map(|(_, l)| l.iter().map(|(g, _)| match g {
                Geo::Line { id, .. } | Geo::Arc { id, .. } | Geo::Closed { id, .. } | Geo::Spline { id, .. } => id.clone(),
            }).collect())
            .collect();
        return Ok(json!({"type": "curves", "loops": ordered}));
    }
    Ok(json!({"type": "whole_boundaries", "profiles": out}))
}

// ---- The document ----

pub struct Translator {
    features: Vec<Value>,
    next_id: u64,
    sketch: Option<Sketch>,
    /// The last finished sketch, and sketches by name.
    last_sketch: Option<(u64, usize)>,
    sketches: HashMap<String, (u64, usize)>,
    finished: Vec<Sketch>,
    by_name: HashMap<String, u64>,
    level: Level,
}

fn operation(v: &Value) -> &str {
    match v.as_str().unwrap_or("new") {
        "new" | "new_body" => "new_body",
        "cut" => "cut",
        "join" => "join",
        "intersect" => "intersect",
        other => other,
    }
}

/// The profiles a command names (`[{loops: [{curves, outer}, ...]}, ...]`, each region by its
/// outer loop and its holes), as the app keeps them: each region's outer curves, the holes found
/// again when the design opens. `None`: the command names none.
fn named_profiles(v: &Value) -> Option<Value> {
    let regions = v.as_array()?;
    // (each region by a point inside it)
    if !regions.is_empty() && regions.iter().all(|r| pt(&r["point"]).is_some()) {
        return Some(json!({"type": "points", "points": regions.iter().filter_map(|r| pt(&r["point"])).collect::<Vec<_>>()}));
    }
    let mut loops = Vec::new();
    for r in regions {
        let outer = r["loops"].as_array()?.iter().find(|l| l["outer"] == true)?;
        loops.push(outer["curves"].clone());
    }
    Some(json!({"type": "curves", "loops": loops}))
}

fn names(v: &Value) -> Value {
    match v {
        Value::Array(_) => v.clone(),
        Value::String(s) => json!([s]),
        _ => json!([]),
    }
}

impl Translator {
    /// Start after the features of `base` (an existing design's), or from nothing.
    pub fn new(base: Option<&Value>, level: Level) -> Self {
        let mut t = Translator { features: Vec::new(), next_id: 1, sketch: None, last_sketch: None, sketches: HashMap::new(), finished: Vec::new(), by_name: HashMap::new(), level };
        if let Some(b) = base {
            for f in b["features"].as_array().cloned().unwrap_or_default() {
                if let Some(id) = f["id"].as_u64() {
                    t.next_id = t.next_id.max(id + 1);
                    if let Some(n) = f["name"].as_str() {
                        t.by_name.insert(n.into(), id);
                    }
                }
                t.features.push(f);
            }
            if let Some(n) = b["next_id"].as_u64() {
                t.next_id = t.next_id.max(n);
            }
        }
        t
    }

    /// The level the sketches from here on are written at.
    pub fn set_level(&mut self, level: Level) {
        self.level = level;
    }

    fn id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push(&mut self, mut f: Map<String, Value>, name: &Value) -> u64 {
        let id = self.id();
        f.insert("id".into(), json!(id));
        f.insert("suppressed".into(), json!(false));
        if let Some(n) = name.as_str() {
            f.insert("name".into(), json!(n));
            self.by_name.insert(n.into(), id);
        }
        self.features.push(Value::Object(f));
        id
    }

    fn sketch_ref(&self, v: &Value) -> Result<(u64, usize), String> {
        match v.as_str() {
            Some(n) => self.sketches.get(n).copied().ok_or_else(|| format!("no sketch named {n}")),
            None => self.last_sketch.ok_or_else(|| "a feature with no sketch before it".to_string()),
        }
    }

    fn new_body_names(f: &mut Map<String, Value>, p: &Value) {
        if let Some(n) = p["body_name"].as_str() {
            f.insert("requested_body_names".into(), json!([n]));
            f.insert("body_names".into(), json!([n]));
        }
    }

    /// One command of the script.
    pub fn command(&mut self, cmd: &str, p: &Value) -> Result<(), String> {
        let bad = || format!("{cmd} with parameters the translator does not read: {p}");
        if cmd.starts_with("sketch.") && cmd != "sketch.create" && cmd != "sketch.finish" {
            let s = self.sketch.as_mut().ok_or_else(|| format!("{cmd} outside a sketch"))?;
            return sketch_command(s, cmd, p);
        }
        let mut f = Map::new();
        match cmd {
            "sketch.create" => {
                let id = self.id();
                let name = p["name"].as_str().unwrap_or("Sketch").to_string();
                self.sketch = Some(Sketch::new(id, &name, sketch_plane(&p["plane"])?));
            }
            "sketch.finish" => {
                let s = self.sketch.take().ok_or("sketch.finish with no sketch open")?;
                let mut feature = json!({
                    "id": s.id, "name": s.name, "type": "sketch", "suppressed": false, "plane": s.plane,
                    "sketch": {"points": s.points, "curves": s.curves, "constraints": constraints(&s, self.level)},
                });
                if !s.links.is_empty() {
                    feature["sketch"]["links"] = json!(s.links);
                }
                self.by_name.insert(s.name.clone(), s.id);
                self.features.push(feature);
                let k = self.finished.len();
                self.sketches.insert(s.name.clone(), (s.id, k));
                self.last_sketch = Some((s.id, k));
                self.finished.push(s);
            }
            "solid.extrude" => {
                // (drawn from a face already there: written another way in the file, not known yet)
                if !p["faces"].is_null() {
                    return Err(bad());
                }
                let (sid, k) = self.sketch_ref(&p["sketch"])?;
                let d = num(&p["distance"]).ok_or_else(bad)?;
                let mut extent = Map::new();
                extent.insert("convention".into(), json!("total_distance"));
                let dir = p["direction"].as_str().unwrap_or(if d < 0.0 { "negative" } else { "positive" });
                extent.insert("direction".into(), json!(dir));
                extent.insert("distance".into(), json!(text(d)));
                for k2 in ["distance2", "taper", "taper2"] {
                    if let Some(v) = num(&p[k2]) {
                        extent.insert(k2.into(), json!(text(v)));
                    }
                }
                if let Some(c) = p["corner"].as_str() {
                    extent.insert("corner".into(), json!(c));
                }
                if let Some(o) = num(&p["start_offset"]) {
                    extent.insert("start_offset".into(), json!(text(o)));
                }
                f.insert("type".into(), json!("extrude"));
                f.insert("sketch".into(), json!(sid));
                f.insert("extent".into(), Value::Object(extent));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                f.insert("profiles".into(), match named_profiles(&p["profiles"]) {
                    Some(v) => v,
                    // ("auto": every profile the sketch holds, as the app keeps a command naming
                    // none: its closed loops, or all of them where the curves don't close into
                    // simple loops)
                    // (a text's letters: all of them)
                    None if !self.finished[k].links.is_empty() => json!({"type": "all"}),
                    None if p["profiles"] == "auto" => profiles_of(&self.finished[k], true).unwrap_or_else(|_| json!({"type": "all"})),
                    None => profiles(&self.finished[k])?,
                });
                if p["touching"].is_string() {
                    f.insert("touching".into(), p["touching"].clone());
                }
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    // (none named: every body the step meets)
                    if !p["targets"].is_null() {
                        f.insert("targets".into(), names(&p["targets"]));
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.revolve" => {
                let (sid, _) = self.sketch_ref(&p["sketch"])?;
                let ax = &p["axis"];
                // (a line of the step's own sketch, by its id, or a line in space)
                let axis = match ax.as_str() {
                    Some(l) if l.strip_prefix('l').is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) => json!({"type": "sketch_line", "curve": l}),
                    Some(_) => return Err(bad()),
                    None => json!({"type": "line", "origin": pt3(&ax["origin"]).ok_or_else(bad)?, "dir": pt3(&ax["dir"]).ok_or_else(bad)?}),
                };
                f.insert("type".into(), json!("revolve"));
                f.insert("sketch".into(), json!(sid));
                f.insert("angle".into(), json!(p["angle"].as_str().map(String::from).or_else(|| num(&p["angle"]).map(|a| format!("{} deg", text(a)))).unwrap_or_else(|| "360 deg".into())));
                f.insert("axis".into(), axis);
                f.insert("convention".into(), json!("sketch_normal"));
                f.insert("join_profile_arcs".into(), json!(true));
                f.insert("join_profile_curves".into(), json!(true));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                f.insert("profiles".into(), named_profiles(&p["profiles"]).unwrap_or_else(|| json!({"type": "all"})));
                // (a revolve both ways isn't written yet)
                if !p["direction"].is_null() {
                    return Err(bad());
                }
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    // (none named: every body the step meets)
                    if !p["targets"].is_null() {
                        f.insert("targets".into(), names(&p["targets"]));
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.loft" => {
                let mut sections = Vec::new();
                for sec in p["sections"].as_array().filter(|a| a.len() > 1).ok_or_else(bad)? {
                    // (a body's face as a section is a linked sketch in the file: not written yet)
                    if !sec["face"].is_null() {
                        return Err(bad());
                    }
                    let (sid, _) = self.sketch_ref(&sec["sketch"])?;
                    sections.push(json!({"sketch": sid, "profiles": named_profiles(&sec["profiles"]).unwrap_or_else(|| json!({"type": "all"}))}));
                }
                f.insert("type".into(), json!("loft"));
                f.insert("sections".into(), json!(sections));
                f.insert("measured_spacing".into(), json!(true));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    if !p["targets"].is_null() {
                        f.insert("targets".into(), names(&p["targets"]));
                    }
                    if p["touching"].is_string() {
                        f.insert("touching".into(), p["touching"].clone());
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.shell" => {
                f.insert("type".into(), json!("shell"));
                f.insert("body".into(), p["body"].clone());
                f.insert("faces".into(), p["faces"].clone());
                f.insert("thickness".into(), json!(text(num(&p["thickness"]).ok_or_else(bad)?)));
                match p["direction"].as_str() {
                    None | Some("inside") => {}
                    Some(d) => {
                        f.insert("direction".into(), json!(d));
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.scale" => {
                f.insert("type".into(), json!("scale"));
                f.insert("bodies".into(), names(&p["bodies"]));
                f.insert("factor".into(), json!(text(num(&p["factor"]).ok_or_else(bad)?)));
                f.insert("origin".into(), json!(pt3(&p["origin"]).ok_or_else(bad)?));
                self.push(f, &p["name"]);
            }
            "solid.cylinder" => {
                f.insert("type".into(), json!("cylinder"));
                f.insert("axis".into(), json!(pt3(&p["axis"]).ok_or_else(bad)?));
                f.insert("base".into(), json!(pt3(&p["base"]).ok_or_else(bad)?));
                f.insert("height".into(), json!(text(num(&p["height"]).ok_or_else(bad)?)));
                f.insert("radius".into(), json!(text(num(&p["radius"]).ok_or_else(bad)?)));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    f.insert("participants".into(), names(&p["targets"]));
                }
                self.push(f, &p["name"]);
            }
            "solid.box" => {
                // length along x, width along y, height along z, from its corner
                let (l, w, h) = (num(&p["length"]).ok_or_else(bad)?, num(&p["width"]).ok_or_else(bad)?, num(&p["height"]).ok_or_else(bad)?);
                let corner = match (pt3(&p["corner"]), pt3(&p["center"])) {
                    (Some(c), _) => c,
                    (None, Some(c)) => [c[0] - l / 2.0, c[1] - w / 2.0, c[2] - h / 2.0],
                    (None, None) => [0.0, 0.0, 0.0],
                };
                f.insert("type".into(), json!("box"));
                f.insert("length".into(), json!(text(l)));
                f.insert("width".into(), json!(text(w)));
                f.insert("height".into(), json!(text(h)));
                f.insert("corner".into(), json!(corner));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    f.insert("participants".into(), names(&p["targets"]));
                }
                self.push(f, &p["name"]);
            }
            "solid.thread" => {
                f.insert("type".into(), json!("thread"));
                let own = p["designation"].as_str().map(own_series);
                f.insert("designation".into(), json!(own));
                if let Some(series) = own.as_deref().and_then(thread_series) {
                    f.insert("series".into(), json!(series));
                }
                f.insert("face".into(), json!(pt3(&p["face"]).ok_or_else(bad)?));
                f.insert("continuous_flanks".into(), json!(true));
                f.insert("cone_tip".into(), json!(true));
                if let Some(from) = pt3(&p["from"]) {
                    f.insert("from".into(), json!(from));
                }
                if let Some(l) = num(&p["length"]) {
                    f.insert("length".into(), json!(text(l)));
                }
                if p["modeled"].as_bool() == Some(true) {
                    f.insert("modeled".into(), json!(true));
                    if p["class"].is_string() {
                        f.insert("class".into(), p["class"].clone());
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.offset_face" => {
                f.insert("type".into(), json!("offset_face"));
                f.insert("body".into(), p["body"].clone());
                f.insert("faces".into(), p["faces"].clone());
                f.insert("distance".into(), json!(text(num(&p["distance"]).ok_or_else(bad)?)));
                self.push(f, &p["name"]);
            }
            "solid.fillet" | "solid.chamfer" => {
                let fillet = cmd == "solid.fillet";
                f.insert("type".into(), json!(if fillet { "fillet" } else { "chamfer" }));
                f.insert("body".into(), p["body"].clone());
                f.insert("edges".into(), p["edges"].clone());
                f.insert("tangent_chain".into(), json!(p["tangent_chain"].as_bool().unwrap_or(false)));
                if fillet {
                    f.insert("radius".into(), json!(text(num(&p["radius"]).ok_or_else(bad)?)));
                    f.insert("turn".into(), json!("auto"));
                } else {
                    f.insert("distance".into(), json!(text(num(&p["distance"]).ok_or_else(bad)?)));
                }
                self.push(f, &p["name"]);
            }
            "solid.pattern.circular" => {
                let ax = &p["axis"];
                let feats: Vec<u64> = p["features"]
                    .as_array()
                    .ok_or_else(bad)?
                    .iter()
                    .map(|n| n.as_str().and_then(|n| self.by_name.get(n).copied()).ok_or_else(|| format!("a pattern of a feature not made before it: {n}")))
                    .collect::<Result<_, _>>()?;
                f.insert("type".into(), json!("pattern"));
                f.insert("features".into(), json!(feats));
                f.insert(
                    "pattern".into(),
                    json!({"type": "circular", "angle": "360 deg", "count": text(num(&p["count"]).ok_or_else(bad)?), "axis": pt3(&ax["dir"]).ok_or_else(bad)?, "origin": pt3(&ax["origin"]).ok_or_else(bad)?}),
                );
                self.push(f, &p["name"]);
            }
            "solid.pattern.rectangular" => {
                let feats: Vec<u64> = p["features"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|n| n.as_str().and_then(|n| self.by_name.get(n).copied()).ok_or_else(|| format!("a pattern of a feature not made before it: {n}")))
                    .collect::<Result<_, _>>()?;
                let mut run = json!({"type": "rectangular"});
                for k in 1..=2 {
                    let (dir, count, spacing) = (format!("dir{k}"), format!("count{k}"), format!("spacing{k}"));
                    if k == 2 && p[&dir].is_null() {
                        break;
                    }
                    run[&dir] = json!(pt3(&p[&dir]).ok_or_else(bad)?);
                    run[&count] = json!(text(num(&p[&count]).ok_or_else(bad)?));
                    run[&spacing] = json!(text(num(&p[&spacing]).ok_or_else(bad)?));
                }
                f.insert("type".into(), json!("pattern"));
                f.insert("blend_copies_together".into(), json!(true));
                f.insert("features".into(), json!(feats));
                if !p["bodies"].is_null() {
                    f.insert("bodies".into(), names(&p["bodies"]));
                    f.insert("requested_body_names".into(), p["body_names"].clone());
                    f.insert("body_names".into(), p["body_names"].clone());
                }
                f.insert("pattern".into(), run);
                self.push(f, &p["name"]);
            }
            "solid.hole" => {
                // (a plain hole with a point is a drilled one, as SolidCraft keeps it)
                let kind = match p["type"].as_str().unwrap_or("simple") {
                    "simple" if num(&p["tip_angle"]).is_some() => "drilled",
                    k => k,
                };
                let sizes: &[&str] = match kind {
                    "simple" => &[],
                    "drilled" => &["tip_angle"],
                    "counterbore" => &["cb_diameter", "cb_depth"],
                    "countersink" => &["cs_diameter", "cs_angle"],
                    _ => return Err(bad()),
                };
                let mut hole = json!({"type": kind});
                for k in sizes {
                    hole[*k] = json!(text(num(&p[*k]).ok_or_else(bad)?));
                }
                if let Some(t) = num(&p["tip_angle"]) {
                    hole["tip_angle"] = json!(text(t));
                }
                f.insert("type".into(), json!("hole"));
                f.insert("hole".into(), hole);
                f.insert("diameter".into(), json!(text(num(&p["diameter"]).ok_or_else(bad)?)));
                if let Some(d) = num(&p["depth"]) {
                    f.insert("depth".into(), json!(text(d)));
                }
                f.insert("position".into(), json!(pt3(&p["position"]).ok_or_else(bad)?));
                f.insert("direction".into(), json!(pt3(&p["direction"]).ok_or_else(bad)?));
                f.insert("measure_from".into(), p["measure_from"].clone());
                if !p["targets"].is_null() {
                    f.insert("participants".into(), names(&p["targets"]));
                }
                self.push(f, &p["name"]);
            }
            "solid.coil" => {
                let (sid, _) = self.sketch_ref(&p["sketch"])?;
                f.insert("type".into(), json!("coil"));
                f.insert("sketch".into(), json!(sid));
                f.insert("axis".into(), json!(pt3(&p["axis"]).ok_or_else(bad)?));
                f.insert("base".into(), json!(pt3(&p["base"]).ok_or_else(bad)?));
                f.insert("pitch".into(), json!(text(num(&p["pitch"]).ok_or_else(bad)?)));
                f.insert("turns".into(), json!(text(num(&p["revolutions"]).or_else(|| num(&p["turns"])).ok_or_else(bad)?)));
                f.insert("section".into(), json!("circular"));
                f.insert("clockwise".into(), json!(p["clockwise"].as_bool().unwrap_or(false)));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                Self::new_body_names(&mut f, p);
                self.push(f, &p["name"]);
            }
            "solid.sweep" => {
                let (sid, _) = self.sketch_ref(&p["sketch"])?;
                let (pid, _) = self.sketch_ref(&p["path_sketch"])?;
                f.insert("type".into(), json!("sweep"));
                f.insert("sketch".into(), json!(sid));
                f.insert("path_sketch".into(), json!(pid));
                f.insert("path".into(), p["path"].clone());
                f.insert("whole_curves".into(), json!(true));
                // (held parallel is written another way in the file: not known yet)
                if !p["orientation"].is_null() && p["orientation"] != "perpendicular" {
                    return Err(bad());
                }
                f.insert("profiles".into(), named_profiles(&p["profiles"]).unwrap_or_else(|| json!({"type": "all"})));
                f.insert("operation".into(), json!(operation(&p["operation"])));
                if operation(&p["operation"]) == "new_body" {
                    Self::new_body_names(&mut f, p);
                } else {
                    if !p["targets"].is_null() {
                        f.insert("targets".into(), names(&p["targets"]));
                    }
                    if p["touching"].is_string() {
                        f.insert("touching".into(), p["touching"].clone());
                    }
                }
                self.push(f, &p["name"]);
            }
            "solid.mirror" => {
                let pl = &p["plane"];
                let plane = sketch_plane(pl)?;
                f.insert("type".into(), json!("mirror"));
                f.insert("bodies".into(), names(&p["bodies"]));
                let feats: Vec<u64> = p["features"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|n| n.as_str().and_then(|n| self.by_name.get(n).copied()).ok_or_else(|| format!("a mirror of a feature not made before it: {n}")))
                    .collect::<Result<_, _>>()?;
                f.insert("features".into(), json!(feats));
                f.insert("plane".into(), plane);
                Self::new_body_names(&mut f, p);
                self.push(f, &p["name"]);
            }
            "solid.combine" => {
                f.insert("type".into(), json!("combine"));
                f.insert("operation".into(), json!(p["operation"].as_str().unwrap_or("join")));
                f.insert("target".into(), p["target"].clone());
                f.insert("tools".into(), names(&p["tools"]));
                f.insert("keep_tools".into(), json!(p["keep_tools"].as_bool().unwrap_or(false)));
                if p["touching"].is_string() {
                    f.insert("touching".into(), p["touching"].clone());
                }
                self.push(f, &p["name"]);
            }
            "solid.split_body" => {
                // (cut by planes and one piece kept: the file holds a plain plane beside them)
                let planes: Vec<Value> = p["trim_planes"].as_array().ok_or_else(bad)?.iter().map(sketch_plane).collect::<Result<_, _>>()?;
                if planes.is_empty() || p["trim_piece"]["sides"].as_array().is_none_or(|s| s.len() != planes.len()) {
                    return Err(bad());
                }
                f.insert("type".into(), json!("split"));
                f.insert("body".into(), p["body"].clone());
                f.insert("plane".into(), json!({"type": "origin", "name": "XY"}));
                f.insert("plane_trim".into(), json!({"planes": planes, "keep_piece": p["trim_piece"]}));
                self.push(f, &p["name"]);
            }
            "solid.move" => {
                // a rigid placement (a 3x4 matrix, rows): rotation about the origin, then a move
                // (or the move alone)
                let t = &p["translate"];
                let straight = json!([[1.0, 0.0, 0.0, t[0]], [0.0, 1.0, 0.0, t[1]], [0.0, 0.0, 1.0, t[2]]]);
                let m = if p["matrix"].is_null() { &straight } else { &p["matrix"] };
                let m = m.as_array().filter(|r| r.len() == 3).ok_or_else(bad)?;
                let mut r = [[0.0; 4]; 3];
                for (i, row) in m.iter().enumerate() {
                    for j in 0..4 {
                        r[i][j] = row[j].as_f64().ok_or_else(bad)?;
                    }
                }
                let (axis, angle) = axis_angle(&r).ok_or_else(|| "a placement that isn't a rotation".to_string())?;
                f.insert("type".into(), json!("move"));
                f.insert("bodies".into(), names(&p["bodies"]));
                f.insert("angle".into(), json!(format!("{angle} rad")));
                f.insert("rotate_axis".into(), json!(axis));
                f.insert("origin".into(), json!(["0 mm", "0 mm", "0 mm"]));
                f.insert("translate".into(), json!([format!("{} mm", r[0][3]), format!("{} mm", r[1][3]), format!("{} mm", r[2][3])]));
                self.push(f, &p["name"]);
            }
            "solid.remove" => {
                f.insert("type".into(), json!("remove"));
                f.insert("bodies".into(), names(&p["bodies"]));
                self.push(f, &p["name"]);
            }
            // Read-only or bookkeeping steps the script may hold.
            "inspect.measure" | "edit.checkpoint" | "parameters.list" => {}
            _ => return Err(format!("a command the translator does not write yet: {cmd}")),
        }
        Ok(())
    }

    /// The design: `base`'s other fields (components, occurrences, units) with the features.
    pub fn document(self, base: Option<&Value>, name: &str) -> Value {
        let mut d = base.cloned().unwrap_or_else(|| json!({"format": crate::FORMAT, "name": name, "units": "mm", "params": []}));
        d["features"] = json!(self.features);
        d["next_id"] = json!(self.next_id);
        d
    }
}

/// A designation under the series SolidCraft knows it by: Fusion calls every fine pitch UNF
/// (`#0-72 UNF`), where one outside the standard's fine series is UNS.
fn own_series(d: &str) -> String {
    const FINE: [&str; 24] = [
        "#0-80", "#1-72", "#2-64", "#3-56", "#4-48", "#5-44", "#6-40", "#8-36", "#10-32", "#12-28", "1/4-28", "5/16-24", "3/8-24", "7/16-20", "1/2-20", "9/16-18", "5/8-18", "3/4-16",
        "7/8-14", "1-12", "1 1/8-12", "1 1/4-12", "1 3/8-12", "1 1/2-12",
    ];
    match d.split_once(" UNF") {
        Some((size, "")) if size.starts_with('#') && !FINE.contains(&size) => format!("{size} UNS"),
        _ => d.to_string(),
    }
}

/// The thread series SolidCraft records for a designation: none for ISO metric coarse (its
/// default), as its Thread command writes it.
fn thread_series(d: &str) -> Option<&'static str> {
    let d = d.trim();
    if d.len() > 2 && d[..2].eq_ignore_ascii_case("tr") && d.as_bytes()[2].is_ascii_digit() {
        return Some("trapezoidal");
    }
    for (tag, s) in [(" UNS", "uns"), (" UNEF", "unef"), (" UNF", "unf"), (" UNC", "unc"), (" UN", "un_constant_pitch")] {
        if d.contains(tag) {
            return Some(s);
        }
    }
    let m = d.strip_prefix('M')?;
    let (size, pitch) = m.split_once(['x', 'X'])?;
    let (size, pitch): (f64, f64) = (size.trim().parse().ok()?, pitch.trim().parse().ok()?);
    const COARSE: [(f64, f64); 23] = [
        (1.6, 0.35), (2.0, 0.4), (2.5, 0.45), (3.0, 0.5), (3.5, 0.6), (4.0, 0.7), (5.0, 0.8), (6.0, 1.0), (8.0, 1.25), (10.0, 1.5), (12.0, 1.75), (14.0, 2.0),
        (16.0, 2.0), (18.0, 2.5), (20.0, 2.5), (22.0, 2.5), (24.0, 3.0), (27.0, 3.0), (30.0, 3.5), (33.0, 3.5), (36.0, 4.0), (42.0, 4.5), (48.0, 5.0),
    ];
    match COARSE.iter().find(|(m, _)| (m - size).abs() < 1e-6) {
        Some((_, p)) if (p - pitch).abs() < 1e-6 => None,
        _ => Some("iso_metric_fine"),
    }
}

/// A rotation matrix's axis and angle (radians); None for one that isn't a rotation (a mirror,
/// a scale).
pub fn axis_angle(m: &[[f64; 4]; 3]) -> Option<([f64; 3], f64)> {
    let r = |i: usize, j: usize| m[i][j];
    // orthonormal, determinant +1
    for i in 0..3 {
        for j in 0..3 {
            let d: f64 = (0..3).map(|k| r(k, i) * r(k, j)).sum();
            if (d - if i == j { 1.0 } else { 0.0 }).abs() > 1e-6 {
                return None;
            }
        }
    }
    let det = r(0, 0) * (r(1, 1) * r(2, 2) - r(1, 2) * r(2, 1)) - r(0, 1) * (r(1, 0) * r(2, 2) - r(1, 2) * r(2, 0)) + r(0, 2) * (r(1, 0) * r(2, 1) - r(1, 1) * r(2, 0));
    if det < 0.0 {
        return None;
    }
    let c = ((r(0, 0) + r(1, 1) + r(2, 2) - 1.0) / 2.0).clamp(-1.0, 1.0);
    let angle = c.acos();
    // (no turn: rounding in the matrix leaves acos a few 1e-8 off zero, and then the axis below
    // would come out of noise, a near-identity read as a half turn)
    if angle < 1e-6 {
        return Some(([0.0, 0.0, 1.0], 0.0));
    }
    let v = [r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1)];
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if angle < std::f64::consts::PI - 1e-6 {
        return Some((v.map(|x| x / n), angle));
    }
    // a half turn: the axis from the diagonal, its signs from the off-diagonal terms
    let mut a = [0, 1, 2].map(|i| ((r(i, i) + 1.0) / 2.0).max(0.0).sqrt());
    let k = (0..3).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
    for i in 0..3 {
        if i != k && (r(k, i) + r(i, k)) < 0.0 {
            a[i] = -a[i];
        }
    }
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    Some((a.map(|x| x / n), std::f64::consts::PI))
}

/// A whole script (`{"commands": [...]}` or a list) as a design.
pub fn translate(script: &Value, base: Option<&Value>, name: &str, level: Level) -> Result<Value, String> {
    let cmds = script["commands"].as_array().or_else(|| script.as_array()).ok_or("a script with no commands")?;
    let mut t = Translator::new(base, level);
    for c in cmds {
        let cmd = c["command"].as_str().ok_or("a step with no command")?;
        t.command(cmd, &c["params"]).map_err(|e| format!("{cmd}: {e}"))?;
    }
    if t.sketch.is_some() {
        return Err("a sketch left open at the end".into());
    }
    Ok(t.document(base, name))
}
