//! Fusion's timeline replayed as SolidCraft commands: the design as Fusion built it, step by
//! step, from cadmpeg's full decode of the file (`cad::to_cadir_full`).
//!
//! Each extrude gets a sketch of its own on its sketch's plane, holding only the curves of the
//! regions it extrudes (cadmpeg doesn't say which of a sketch's curves are construction lines,
//! and another extrude's curves could split a region): every profile drawn there is extruded,
//! a loop inside another being its hole. Anything the replay can't say exactly refuses it, and
//! the recogniser rebuilds the part instead. Whatever the replay makes is checked against the
//! original as any rebuild is.

use serde_json::{json, Value};
use std::collections::HashMap;

type V3 = [f64; 3];

fn v3(v: &Value) -> Option<V3> {
    Some([v["x"].as_f64()?, v["y"].as_f64()?, v["z"].as_f64()?])
}

fn uv(v: &Value) -> Option<[f64; 2]> {
    Some([v["u"].as_f64()?, v["v"].as_f64()?])
}

/// (a sloped sketch's plane: rounded to 1e-6, what is made on it falls short of the face it stands
/// on, and SolidCraft leaves two bodies)
fn r9(x: f64) -> f64 {
    let y = (x * 1e9).round() / 1e9;
    if y == 0.0 { 0.0 } else { y }
}

fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

/// A sketch's plane: its origin and axes.
struct Plane {
    o: V3,
    x: V3,
    y: V3,
}

/// What the timeline gives, read once.
struct Design<'a> {
    feats: HashMap<&'a str, &'a Value>,
    order: Vec<&'a str>,
    sketches: HashMap<&'a str, Plane>,
    entities: HashMap<&'a str, &'a Value>,
    /// Fusion's own text records, by the id a text entity's `native_ref` gives.
    texts: HashMap<&'a str, &'a Value>,
    params: HashMap<&'a str, f64>,
    /// The finished model's geometry (`geometry`), for points on the faces a step picks.
    geom: &'a Value,
    /// Each face and edge of the finished model, and each body itself: the body it is part of.
    body_of: HashMap<&'a str, &'a str>,
    /// Each finished body's box (from its edges' ends).
    boxes: HashMap<&'a str, [f64; 6]>,
}

fn read(d: &Value) -> Result<Design<'_>, String> {
    let ds = &d["design"];
    let mut feats = HashMap::new();
    for f in ds["features"].as_array().into_iter().flatten() {
        if let Some(id) = f["id"].as_str() {
            feats.insert(id, f);
        }
    }
    let mut order = Vec::new();
    for c in ds["containers"].as_array().into_iter().flatten() {
        for m in c["value"]["members"].as_array().into_iter().flatten() {
            if let Some(id) = m["value"].as_str() {
                order.push(id);
            }
        }
    }
    let mut sketches = HashMap::new();
    for s in ds["sketches"].as_array().into_iter().flatten() {
        let r = &s["plane"]["resolved"];
        let (Some(id), Some(o), Some(x), Some(y)) = (s["id"].as_str(), v3(&r["origin"]), v3(&r["x_axis"]), v3(&r["y_axis"])) else { continue };
        sketches.insert(id, Plane { o, x, y });
    }
    let mut entities = HashMap::new();
    for e in ds["sketch_entities"].as_array().into_iter().flatten() {
        if let Some(id) = e["id"].as_str() {
            entities.insert(id, e);
        }
    }
    let mut params = HashMap::new();
    for p in ds["parameters"].as_array().into_iter().flatten() {
        if let (Some(id), Some(v)) = (p["id"].as_str(), p["value"]["value"].as_f64()) {
            params.insert(id, v);
        }
    }
    if order.is_empty() {
        return Err("no timeline".into());
    }
    let body_of = body_map(&d["geometry"]);
    let boxes = body_boxes(&d["geometry"], &body_of);
    let texts = d["native"]["f3d"]["sketch_texts"].as_array().into_iter().flatten().filter_map(|t| Some((t["id"].as_str()?, t))).collect();
    Ok(Design { feats, order, sketches, entities, texts, params, geom: &d["geometry"], body_of, boxes })
}

/// A curve lying on a plane, as a flat sketch's curve: `on` gives a point's place in the plane.
fn on_plane(g: &Value, range: Option<(f64, f64)>, x: V3, y: V3, z: V3, on: &dyn Fn(V3) -> Option<P2>) -> Option<Value> {
    let u2 = |p: P2| json!({"u": p[0], "v": p[1]});
    match g["kind"].as_str()? {
        "line" => {
            let (p, w, (a, b)) = (v3(&g["origin"])?, v3(&g["direction"])?, range?);
            let end = |t: f64| on([p[0] + w[0] * t, p[1] + w[1] * t, p[2] + w[2] * t]);
            Some(json!({"kind": "line", "value": {"start": u2(end(a)?), "end": u2(end(b)?)}}))
        }
        "circle" => {
            let (c, ax, rf, r) = (on(v3(&g["center"])?)?, v3(&g["axis"])?, v3(&g["ref_direction"])?, g["radius"].as_f64()?);
            let up = dot(ax, z);
            if up.abs() < 1.0 - 1e-9 {
                return None;
            }
            let tau = 2.0 * std::f64::consts::PI;
            let Some((a, b)) = range.filter(|(a, b)| (b - a).abs() < tau - 1e-9) else {
                return Some(json!({"kind": "circle", "value": {"center": u2(c), "radius": r}}));
            };
            let a0 = dot(rf, y).atan2(dot(rf, x));
            let (s, e) = if up > 0.0 { (a0 + a, a0 + b) } else { (a0 - b, a0 - a) };
            let s1 = s.rem_euclid(tau);
            Some(json!({"kind": "arc", "value": {"center": u2(c), "radius": r, "start": s1, "end": s1 + (e - s)}}))
        }
        "nurbs" => {
            let knots = g["knots"].as_array()?;
            // (a piece of a longer spline isn't drawn)
            if range.is_some_and(|(a, b)| knots.first().and_then(|k| k.as_f64()).is_none_or(|k| (k - a).abs() > 1e-9) || knots.last().and_then(|k| k.as_f64()).is_none_or(|k| (k - b).abs() > 1e-9)) {
                return None;
            }
            let mut n = g.clone();
            n.as_object_mut()?.remove("kind");
            let poly = g["poles"]["kind"] == "polynomial";
            for p in n["poles"]["points"].as_array_mut()? {
                if poly {
                    *p = u2(on(v3(p)?)?);
                } else {
                    p["point"] = u2(on(v3(&p["point"])?)?);
                }
            }
            Some(json!({"kind": "nurbs", "value": n}))
        }
        _ => None,
    }
}

/// The last design read for the replay: its file, size and time, and the design.
type Kept = (std::path::PathBuf, u64, Option<std::time::SystemTime>, std::sync::Arc<Value>);
static DESIGN: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);

/// A design's full decode, ready to replay. Each of its bodies replays it, some several times
/// over, and a big one takes seconds to read: it's read and made ready once.
pub fn design(p: &std::path::Path) -> Option<std::sync::Arc<Value>> {
    let m = std::fs::metadata(p).ok()?;
    let (len, at) = (m.len(), m.modified().ok());
    let mut kept = DESIGN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((q, l, t, d)) = kept.as_ref() {
        if q == p && *l == len && *t == at {
            return Some(d.clone());
        }
    }
    *kept = None;
    let mut d: Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
    if let Some(f) = flattened(&d) {
        d = f;
    }
    d.as_object_mut()?.insert("flattened".into(), json!(true));
    let d = std::sync::Arc::new(d);
    *kept = Some((p.to_path_buf(), len, at, d.clone()));
    Some(d)
}

/// A sketch cadmpeg calls spatial that Fusion drew on a plane (it holds an edge taken in from
/// off the plane), as the flat sketch it is: its plane from Fusion's own placement record, and
/// the curves lying on it. None when the design has no such sketch.
fn flattened(cadir: &Value) -> Option<Value> {
    let ds = &cadir["design"];
    let spatial = ds["spatial_sketches"].as_array().map(|a| a.as_slice()).unwrap_or_default();
    let places: HashMap<&str, &Value> = cadir["native"]["f3d"]["design_sketch_placements"].as_array().into_iter().flatten().filter_map(|p| Some((p["id"].as_str()?, &p["transform"]))).collect();
    let (mut sketches, mut entities) = (Vec::new(), Vec::new());
    for s in spatial {
        let Some(t) = s["native_ref"].as_str().and_then(|r| places.get(r)) else { continue };
        let at = |i: usize, j: usize| t[i][j].as_f64();
        let col = |j: usize, k: f64| -> Option<V3> { Some([at(0, j)? * k, at(1, j)? * k, at(2, j)? * k]) };
        // (Fusion keeps centimetres)
        let (Some(x), Some(y), Some(z), Some(o)) = (col(0, 1.0), col(1, 1.0), col(2, 1.0), col(3, 10.0)) else { continue };
        let xyz = |p: V3| json!({"x": p[0], "y": p[1], "z": p[2]});
        // (curves can lie on planes beside the sketch's own: each such level a sketch of its own)
        let mut levels: Vec<f64> = vec![0.0];
        let level = std::cell::Cell::new(None::<f64>);
        // (a point in the plane; None off the level the curve's first point is on)
        let on = |p: V3| -> Option<P2> {
            let q = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
            let h = dot(q, z);
            if level.get().is_none() {
                level.set(Some(h));
            }
            level.get().is_some_and(|l| (h - l).abs() < 1e-4).then(|| [dot(q, x), dot(q, y)])
        };
        for e in ds["spatial_sketch_entities"].as_array().into_iter().flatten().filter(|e| e["sketch"] == s["id"]) {
            let v = curve_of(e);
            level.set(None);
            let u2 = |p: P2| json!({"u": p[0], "v": p[1]});
            let flat = (|| -> Option<Value> {
                if v["kind"] == "point" {
                    return Some(json!({"kind": "point", "value": u2(on(v3(&v["value"])?)?)}));
                }
                let range = v["value"]["range"].as_array().and_then(|r| Some((r.first()?.as_f64()?, r.get(1)?.as_f64()?)));
                on_plane(&v["value"]["carrier"], range, x, y, z, &on)
            })();
            if let (Some(flat), Some(h)) = (flat, level.get()) {
                let k = levels.iter().position(|l| (l - h).abs() < 1e-4).unwrap_or_else(|| {
                    levels.push(h);
                    levels.len() - 1
                });
                let on = if k == 0 { s["id"].clone() } else { json!(format!("{}~{k}", s["id"].as_str().unwrap_or(""))) };
                entities.push(json!({"id": e["id"], "sketch": on, "construction": e["construction"], "definition": {"kind": "free", "value": flat}}));
            }
        }
        for (k, h) in levels.iter().enumerate() {
            let id = if k == 0 { s["id"].clone() } else { json!(format!("{}~{k}", s["id"].as_str().unwrap_or(""))) };
            let at: V3 = std::array::from_fn(|i| o[i] + z[i] * h);
            sketches.push(json!({"id": id, "owner": s["owner"], "plane": {"resolved": {"origin": xyz(at), "x_axis": xyz(x), "y_axis": xyz(y), "z_axis": xyz(z)}}}));
        }
    }
    // (steps name them as they would a flat one)
    fn renamed(v: &mut Value) {
        match v {
            Value::Object(o) => {
                match o.get("kind").and_then(|k| k.as_str()) {
                    Some("spatial_sketch") => {
                        o.insert("kind".into(), json!("sketch"));
                    }
                    Some("spatial_sketch_entity") => {
                        o.insert("kind".into(), json!("sketch_entity"));
                    }
                    _ => {}
                }
                o.values_mut().for_each(renamed);
            }
            Value::Array(a) => a.iter_mut().for_each(renamed),
            _ => {}
        }
    }
    let bottoms = bottom_outlines(cadir, &places);
    if sketches.is_empty() && bottoms.is_empty() {
        return None;
    }
    let mut out = cadir.clone();
    renamed(&mut out["design"]["features"]);
    for (id, sketch, curves, region) in bottoms {
        for f in out["design"]["features"].as_array_mut().into_iter().flatten().filter(|f| f["id"] == *id) {
            f["definition"]["operation"]["value"]["profile"]["picks"]["value"] = json!([{"target": {"kind": "sketch_region", "value": {"sketch": sketch["id"], "region": region}}}]);
        }
        sketches.push(sketch);
        entities.extend(curves);
    }
    for (key, more) in [("sketches", sketches), ("sketch_entities", entities)] {
        match out["design"][key].as_array_mut() {
            Some(a) => a.extend(more),
            None => out["design"][key] = json!(more),
        }
    }
    Some(out)
}

/// The outlines of extrudes that start a body when Fusion's file gives them only by a number in a
/// sketch: each is the body's own face on the sketch's plane, from the design's history. Each as
/// (the step, a sketch of its own, its curves, the region).
fn bottom_outlines<'a>(cadir: &'a Value, places: &HashMap<&str, &Value>) -> Vec<(&'a str, Value, Vec<Value>, Value)> {
    let ds = &cadir["design"];
    let mut out = Vec::new();
    for f in ds["features"].as_array().into_iter().flatten() {
        let op = &f["definition"]["operation"];
        let v = &op["value"];
        let Some(picks) = v["profile"]["picks"]["value"].as_array() else { continue };
        if op["kind"] != "extrude" || f["suppressed"]["value"] == true || v["output"]["boolean"]["kind"] != "new_body" || picks.is_empty() || v["origin"]["kind"] != "profile_plane" {
            continue;
        }
        let within = &picks[0]["target"]["value"]["within"]["value"];
        if !within.is_string() || picks.iter().any(|p| p["target"]["kind"] != "native" || p["target"]["value"]["within"]["value"] != *within) {
            continue;
        }
        let made = (|| {
            let id = f["id"].as_str()?;
            let evals = ds["evaluations"].as_array()?;
            let e = evals.iter().find(|e| e["of"]["value"]["kind"] == "after" && e["of"]["value"]["value"]["value"] == id)?;
            // (what it differs from says which faces the step before had: the one told from this one)
            let was = evals.iter().find(|x| x["content"]["base"]["value"] == e["id"]);
            let now = state_of(cadir, e)?;
            let was = match was {
                Some(w) => Some(state_of(cadir, w)?),
                None => None,
            };
            let sk = ["sketches", "spatial_sketches"].iter().find_map(|k| ds[*k].as_array()?.iter().find(|s| s["id"] == *within))?;
            let t = places.get(sk["native_ref"].as_str()?)?;
            let col = |j: usize, k: f64| -> Option<V3> { Some([t[0][j].as_f64()? * k, t[1][j].as_f64()? * k, t[2][j].as_f64()? * k]) };
            let (x, y, z, o) = (col(0, 1.0)?, col(1, 1.0)?, col(2, 1.0)?, col(3, 10.0)?);
            let on = |p: V3| -> Option<P2> {
                let q = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
                (dot(q, z).abs() < 1e-4).then(|| [dot(q, x), dot(q, y)])
            };
            let mut faces = now["faces"].iter().filter(|(fid, _)| was.as_ref().is_none_or(|w| !w["faces"].contains_key(*fid))).filter(|(_, face)| {
                face["surface"].as_str().and_then(|s| now["surfaces"].get(s)).is_some_and(|s| {
                    let g = &s["geometry"]["value"];
                    g["kind"] == "plane" && v3(&g["normal"]).is_some_and(|n| dot(n, z).abs() > 1.0 - 1e-9) && v3(&g["origin"]).and_then(on).is_some()
                })
            });
            let (face, None) = (faces.next()?.1, faces.next()) else { return None };
            let sid = format!("{id}~bottom");
            let mut curves: Vec<Value> = Vec::new();
            // (each loop's edges, and how far it reaches: the farthest is the outside)
            let mut loops: Vec<(f64, Vec<Value>)> = Vec::new();
            for l in face["loops"]["loops"].as_array()? {
                let (mut ids, mut reach) = (Vec::new(), [f64::MAX, f64::MIN]);
                for ce in now["loops"].get(l.as_str()?)?["boundary"]["coedges"].as_array()? {
                    let edge = now["edges"].get(now["coedges"].get(ce.as_str()?)?["edge"].as_str()?)?;
                    let c = &edge["carrier"];
                    let r = c["param_range"].as_array()?;
                    let g = &now["curves"].get(c["curve"].as_str()?)?["geometry"];
                    let g = if g["kind"] == "solved" { &g["value"] } else { g };
                    let (a, b) = (r.first()?.as_f64()?, r.get(1)?.as_f64()?);
                    for k in 0..=16 {
                        let q = on(curve_at(g, a + (b - a) * k as f64 / 16.0)?)?;
                        reach = [reach[0].min(q[0]), reach[1].max(q[0])];
                    }
                    let flat = on_plane(g, Some((a, b)), x, y, z, &on)?;
                    let eid = format!("{sid}:{:04}", curves.len());
                    curves.push(json!({"id": eid, "sketch": sid, "construction": false, "definition": {"kind": "free", "value": flat}}));
                    ids.push(json!({"entity": eid}));
                }
                loops.push((reach[1] - reach[0], ids));
            }
            loops.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut loops = loops.into_iter().map(|l| l.1);
            let region = json!({"outer": loops.next()?, "holes": loops.collect::<Vec<_>>()});
            let xyz = |p: V3| json!({"x": p[0], "y": p[1], "z": p[2]});
            let sketch = json!({"id": sid, "owner": sk["owner"], "plane": {"resolved": {"origin": xyz(o), "x_axis": xyz(x), "y_axis": xyz(y), "z_axis": xyz(z)}}});
            Some((id, sketch, curves, region))
        })();
        out.extend(made);
    }
    out
}

/// The outline an extrude took when Fusion's file gives it only by a number: the curves of an
/// earlier sketch that the step's new walls stand on, by the design's history. None when they
/// don't tell, or don't close.
#[allow(clippy::type_complexity)]
fn told_outline<'a>(cadir: &Value, d: &Design<'a>, id: &str, v: &Value) -> Option<(&'a str, Vec<&'a str>, Option<Vec<(Vec<&'a str>, Vec<Vec<&'a str>>)>>)> {
    let picks = v["profile"]["picks"]["value"].as_array().filter(|p| !p.is_empty())?;
    // (where the file does give the sketch, the whole of it is the better guess)
    if picks.iter().any(|p| p["target"]["kind"] != "native" || !p["target"]["value"]["within"].is_null()) {
        return None;
    }
    // the walls the step made: flat ones and round ones
    let evals = cadir["design"]["evaluations"].as_array()?;
    let after = |f: &str| evals.iter().find(|e| e["of"]["value"]["kind"] == "after" && e["of"]["value"]["value"]["value"] == f);
    let at = d.order.iter().position(|x| *x == id)?;
    let now = match after(id) {
        Some(e) => state_of(cadir, e)?,
        // (the last step: the finished design is what it left)
        None => {
            let shapes = |x: &&str| d.feats.get(*x).is_some_and(|f| f["suppressed"]["value"] != true && !matches!(f["definition"]["operation"]["kind"].as_str(), Some("sketch" | "spatial_sketch" | "datum" | "place" | "joint" | "rigid_group" | "native")));
            if d.order[at + 1..].iter().any(|x| shapes(x)) {
                return None;
            }
            finished_state(cadir)
        }
    };
    let was = d.order[..at].iter().rev().find_map(|f| after(f)).and_then(|e| state_of(cadir, e));
    let (mut flats, mut rounds): (Vec<(V3, V3)>, Vec<(V3, V3, f64)>) = (Vec::new(), Vec::new());
    for (fid, f) in &now["faces"] {
        if was.as_ref().is_some_and(|w| w["faces"].contains_key(fid)) {
            continue;
        }
        let Some(g) = f["surface"].as_str().and_then(|s| now["surfaces"].get(s)).map(|s| &s["geometry"]["value"]) else { continue };
        match g["kind"].as_str().unwrap_or("") {
            "plane" => flats.extend(v3(&g["origin"]).zip(v3(&g["normal"]))),
            "cylinder" => rounds.extend(v3(&g["origin"]).zip(v3(&g["axis"])).zip(g["radius"].as_f64()).map(|((o, a), r)| (o, a, r))),
            _ => {}
        }
    }
    // (an earlier sketch: the last one whose curves the walls stand on and close)
    let owners: HashMap<&str, usize> = cadir["design"]["sketches"].as_array().into_iter().flatten().filter_map(|s| Some((s["id"].as_str()?, d.order.iter().position(|x| Some(*x) == s["owner"].as_str())?))).collect();
    let mut cands: Vec<(usize, &'a str)> = d.sketches.keys().filter_map(|s| Some((*owners.get(s)?, *s))).filter(|(k, _)| *k < at).collect();
    cands.sort();
    for (_, sk) in cands.into_iter().rev() {
        let pl = &d.sketches[sk];
        let z = [pl.x[1] * pl.y[2] - pl.x[2] * pl.y[1], pl.x[2] * pl.y[0] - pl.x[0] * pl.y[2], pl.x[0] * pl.y[1] - pl.x[1] * pl.y[0]];
        let up = |p: P2| -> V3 { std::array::from_fn(|k| pl.o[k] + pl.x[k] * p[0] + pl.y[k] * p[1]) };
        let off = |p: V3, o: V3| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
        let mut ids: Vec<&'a str> = d.entities.iter().filter(|(_, e)| e["sketch"].as_str() == Some(sk) && e["construction"] != true && curve_of(e)["kind"] != "point").map(|(i, _)| *i).collect();
        ids.sort();
        let (mut walls, mut rest): (Vec<(&'a str, Vec<P2>, bool)>, Vec<(&'a str, Vec<P2>, bool)>) = (Vec::new(), Vec::new());
        for i in ids {
            let e = d.entities[i];
            let Some((p, closed)) = polyline(e) else { continue };
            let c = curve_of(e);
            let stands = match c["kind"].as_str().unwrap_or("") {
                "line" => flats.iter().any(|(o, n)| dot(*n, z).abs() < 1e-6 && p.iter().all(|q| dot(off(up(*q), *o), *n).abs() < 1e-4)),
                "circle" | "arc" => uv(&c["value"]["center"]).zip(c["value"]["radius"].as_f64()).is_some_and(|(m, r)| {
                    rounds.iter().any(|(o, a, r2)| {
                        let q = off(up(m), *o);
                        let t = dot(q, *a);
                        dot(*a, z).abs() > 1.0 - 1e-9 && (r - r2).abs() < 1e-4 && (dot(q, q) - t * t).max(0.0).sqrt() < 1e-4
                    })
                }),
                _ => false,
            };
            if stands { walls.push((i, p, closed)) } else { rest.push((i, p, closed)) }
        }
        if let Some(loops) = closed_loops(walls, rest) {
            // each loop with those just inside it as its holes
            let inside = |p: P2, l: &[P2]| -> bool {
                (0..l.len()).filter(|&i| {
                    let (a, b) = (l[i], l[(i + 1) % l.len()]);
                    (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
                }).count() % 2 == 1
            };
            let depth: Vec<usize> = loops.iter().enumerate().map(|(i, l)| loops.iter().enumerate().filter(|(j, m)| *j != i && inside(l.1[0], &m.1)).count()).collect();
            let regions = (0..loops.len()).filter(|&i| depth[i] % 2 == 0).map(|i| {
                let holes = (0..loops.len()).filter(|&j| depth[j] == depth[i] + 1 && inside(loops[j].1[0], &loops[i].1)).map(|j| loops[j].0.clone()).collect();
                (loops[i].0.clone(), holes)
            }).collect();
            let all: Vec<&str> = loops.iter().flat_map(|l| l.0.iter().copied()).collect();
            DRAWN.with(|x| *x.borrow_mut() = all.iter().map(|s| s.to_string()).collect());
            return Some((sk, all, Some(regions)));
        }
    }
    None
}

/// Curves joined end to end into closed loops, each with its outline: every one of `walls` in
/// one, with those of `rest` that close a gap (a wall that fell in with one already there).
fn closed_loops<'a>(walls: Vec<(&'a str, Vec<P2>, bool)>, rest: Vec<(&'a str, Vec<P2>, bool)>) -> Option<Vec<(Vec<&'a str>, Vec<P2>)>> {
    let near = |a: P2, b: P2| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-3;
    let mut out: Vec<(Vec<&str>, Vec<P2>)> = Vec::new();
    let (round, mut open): (Vec<_>, Vec<_>) = walls.into_iter().partition(|w| w.2);
    out.extend(round.into_iter().map(|(i, p, _)| (vec![i], p)));
    let mut rest: Vec<_> = rest.into_iter().filter(|r| !r.2).collect();
    while let Some((i, mut line, _)) = open.pop() {
        let mut ids = vec![i];
        while !near(line[0], *line.last()?) {
            let end = *line.last()?;
            let meets = |c: &(&str, Vec<P2>, bool)| near(c.1[0], end) || c.1.last().is_some_and(|q| near(*q, end));
            let (_, p, _) = {
                // (a wall first; else the only other curve that goes on from here)
                let c = if let Some(k) = open.iter().position(meets) {
                    open.remove(k)
                } else {
                    let ks: Vec<usize> = (0..rest.len()).filter(|&k| meets(&rest[k])).collect();
                    let [k] = ks[..] else { return None };
                    rest.remove(k)
                };
                ids.push(c.0);
                c
            };
            let fwd = near(p[0], end);
            let more: Vec<P2> = if fwd { p.into_iter().skip(1).collect() } else { p.into_iter().rev().skip(1).collect() };
            line.extend(more);
        }
        line.pop();
        out.push((ids, line));
    }
    (!out.is_empty()).then_some(out)
}

/// Each finished body's box, from the ends of its edges.
fn body_boxes<'a>(g: &'a Value, body_of: &HashMap<&'a str, &'a str>) -> HashMap<&'a str, [f64; 6]> {
    let ids = |k: &str| g[k].as_array().into_iter().flatten();
    let pts: HashMap<&str, V3> = ids("points").filter_map(|p| Some((p["id"].as_str()?, v3(&p["position"])?))).collect();
    let verts: HashMap<&str, V3> = ids("vertices").filter_map(|v| Some((v["id"].as_str()?, *pts.get(v["point"].as_str()?)?))).collect();
    let mut out: HashMap<&str, [f64; 6]> = HashMap::new();
    for e in ids("edges") {
        let Some(b) = e["id"].as_str().and_then(|id| body_of.get(id)) else { continue };
        for end in ["start", "end"] {
            let Some(p) = e["ends"][end].as_str().and_then(|v| verts.get(v)) else { continue };
            let bx = out.entry(b).or_insert([f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
            for k in 0..3 {
                bx[k] = bx[k].min(p[k]);
                bx[k + 3] = bx[k + 3].max(p[k]);
            }
        }
    }
    out
}

/// Points a step works at: its sketch profile's curves (on the sketch's plane) and the points and
/// surface origins its picks carry. For telling which body it acts on when its picks don't say.
fn step_points(d: &Design, v: &Value) -> Vec<V3> {
    let mut out = Vec::new();
    for pk in v["profile"]["picks"]["value"].as_array().into_iter().flatten() {
        let t = &pk["target"]["value"];
        let Some(pl) = t["sketch"].as_str().and_then(|s| d.sketches.get(s)) else { continue };
        let ents = t["region"]["outer"].as_array().into_iter().flatten().chain(t["region"]["holes"].as_array().into_iter().flatten().flat_map(|h| h.as_array().into_iter().flatten()));
        for en in ents {
            let Some(cmd) = en["entity"].as_str().and_then(|id| d.entities.get(id)).and_then(|e| curve_cmd(e, r6).ok()) else { continue };
            fn uv(x: &Value, acc: &mut Vec<[f64; 2]>) {
                if let Some(a) = x.as_array() {
                    if a.len() == 2 && a.iter().all(|n| n.is_number()) {
                        acc.push([a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]);
                    } else {
                        a.iter().for_each(|y| uv(y, acc));
                    }
                } else if let Some(o) = x.as_object() {
                    o.values().for_each(|y| uv(y, acc));
                }
            }
            let mut acc = Vec::new();
            uv(&cmd["params"], &mut acc);
            for [u, w] in acc {
                out.push([pl.o[0] + pl.x[0] * u + pl.y[0] * w, pl.o[1] + pl.x[1] * u + pl.y[1] * w, pl.o[2] + pl.x[2] * u + pl.y[2] * w]);
            }
        }
    }
    fn wit(x: &Value, out: &mut Vec<V3>) {
        match x {
            Value::Object(o) => {
                if let Some(w) = o.get("witness") {
                    if let Some(p) = v3(&w["point"]).or_else(|| v3(&w["surface"]["origin"])) {
                        out.push(p);
                    }
                }
                o.iter().filter(|(k, _)| *k != "witness").for_each(|(_, y)| wit(y, out));
            }
            Value::Array(a) => a.iter().for_each(|y| wit(y, out)),
            _ => {}
        }
    }
    wit(v, &mut out);
    out
}

/// The finished body a step whose picks don't say acts on, by where its points lie: the one
/// whose box holds more of them than any other's. None when no box holds one or two tie.
fn body_by_place<'a>(d: &Design<'a>, v: &Value) -> Option<&'a str> {
    let pts = step_points(d, v);
    if pts.is_empty() {
        return None;
    }
    let mut score: Vec<(&str, usize)> = d
        .boxes
        .iter()
        .map(|(b, bx)| {
            let pad = 1e-3 * (0..3).map(|k| bx[k + 3] - bx[k]).fold(1.0, f64::max);
            (*b, pts.iter().filter(|p| (0..3).all(|k| p[k] >= bx[k] - pad && p[k] <= bx[k + 3] + pad)).count())
        })
        .collect();
    score.sort_by(|a, b| b.1.cmp(&a.1));
    match score.as_slice() {
        [(b, n), rest @ ..] if *n > 0 && rest.first().is_none_or(|r| r.1 < *n) => Some(b),
        _ => None,
    }
}

/// The finished model's faces, edges and bodies, each to the id of its body.
fn body_map(g: &Value) -> HashMap<&str, &str> {
    let ids = |k: &str| g[k].as_array().into_iter().flatten();
    let mut m: HashMap<&str, &str> = HashMap::new();
    let mut region: HashMap<&str, &str> = HashMap::new();
    for b in ids("bodies") {
        if let Some(id) = b["id"].as_str() {
            m.insert(id, id);
        }
    }
    for r in ids("regions") {
        if let (Some(id), Some(b)) = (r["id"].as_str(), r["body"].as_str()) {
            region.insert(id, b);
        }
    }
    let mut shell: HashMap<&str, &str> = HashMap::new();
    for sh in ids("shells") {
        if let (Some(id), Some(b)) = (sh["id"].as_str(), sh["region"].as_str().and_then(|r| region.get(r))) {
            shell.insert(id, b);
        }
    }
    let mut face: HashMap<&str, &str> = HashMap::new();
    for f in ids("faces") {
        if let (Some(id), Some(b)) = (f["id"].as_str(), f["shell"].as_str().and_then(|x| shell.get(x))) {
            face.insert(id, b);
            m.insert(id, b);
        }
    }
    let mut lp: HashMap<&str, &str> = HashMap::new();
    for l in ids("loops") {
        if let (Some(id), Some(b)) = (l["id"].as_str(), l["face"].as_str().and_then(|x| face.get(x))) {
            lp.insert(id, b);
        }
    }
    for ce in ids("coedges") {
        if let (Some(e), Some(b)) = (ce["edge"].as_str(), ce["owner_loop"].as_str().and_then(|x| lp.get(x))) {
            m.insert(e, b);
        }
    }
    m
}

/// The finished bodies a step's picks resolve to (its targets, faces, edges), or None when
/// none of its picks says.
fn step_bodies<'a>(d: &Design<'a>, v: &'a Value) -> Option<Vec<&'a str>> {
    fn walk<'a>(d: &Design<'a>, v: &'a Value, out: &mut Vec<&'a str>, unknown: &mut bool) {
        match v {
            Value::Object(o) => {
                if let Some(rs) = o.get("resolved").and_then(|r| r.as_array()) {
                    for r in rs {
                        if let Some(id) = r["value"].as_str() {
                            match d.body_of.get(id) {
                                Some(b) => {
                                    if !out.contains(b) {
                                        out.push(b)
                                    }
                                }
                                // (a pick of a face or edge a later step took away; a
                                // sketch's or a plane's pick says nothing of the body)
                                None if id.contains(":brep:") => *unknown = true,
                                None => {}
                            }
                        }
                    }
                }
                for (k, x) in o {
                    if k != "resolved" {
                        walk(d, x, out, unknown);
                    }
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(d, x, out, unknown)),
            _ => {}
        }
    }
    let (mut out, mut unknown) = (Vec::new(), false);
    // (a feature that adds to or cuts bodies names them as its targets)
    let t = &v["output"]["boolean"]["targets"];
    walk(d, if t.is_null() { v } else { t }, &mut out, &mut unknown);
    (!out.is_empty() && !unknown).then_some(out)
}

/// In `ONE_OF`, for the n-th body started: every body that ends up in the finished one.
const FAMILY: usize = 1000;

/// Fusion's own number for a finished body, or for one a later step used up.
fn body_no(id: &str) -> Option<usize> {
    id.strip_prefix("f3d:brep:entity#")?.parse().ok()
}

/// The numbers of the bodies a selection names, used up later or not.
fn body_nos(sel: &Value) -> Vec<usize> {
    let picks = sel["picks"]["value"].as_array().into_iter().flatten();
    picks.flat_map(|p| p["resolved"].as_array().into_iter().flatten()).filter(|r| r["kind"] == "body").filter_map(|r| body_no(r["value"].as_str()?)).collect()
}

/// The bodies a step names as those it works on, by number (empty: it names none).
fn step_nos(kind: &str, v: &Value) -> Vec<usize> {
    match kind {
        "combine" => body_nos(&v["target"]),
        "pattern" if v["seeds"]["kind"] == "bodies" => body_nos(&v["seeds"]["bodies"]),
        _ => body_nos(&v["output"]["boolean"]["targets"]),
    }
}

/// The bodies that end up in the finished `solid`: itself, and those joined to it or cut from it
/// on the way, by number.
fn family(d: &Design, solid: &str) -> Vec<usize> {
    let Some(own) = body_no(solid) else { return Vec::new() };
    // (another finished body that shows is not part of this one)
    let others: Vec<usize> = d.geom["bodies"].as_array().into_iter().flatten().filter(|b| b["kind"] == "solid" && b["visible"] != false).filter_map(|b| body_no(b["id"].as_str()?)).filter(|n| *n != own).collect();
    let mut fam = vec![own];
    loop {
        let was = fam.len();
        for f in d.order.iter().filter_map(|id| d.feats.get(id)).filter(|f| f["suppressed"]["value"] != true) {
            let op = &f["definition"]["operation"];
            let v = &op["value"];
            let nos = if op["kind"] == "combine" {
                let mut t = body_nos(&v["target"]);
                if !t.iter().any(|n| fam.contains(n)) {
                    continue;
                }
                t.extend(body_nos(&v["tools"]));
                t
            } else if v["output"]["boolean"]["op"]["kind"] == "join" {
                body_nos(&v["output"]["boolean"]["targets"])
            } else {
                continue;
            };
            if nos.iter().any(|n| fam.contains(n)) {
                for n in nos {
                    if !fam.contains(&n) && !others.contains(&n) {
                        fam.push(n);
                    }
                }
            }
        }
        if fam.len() == was {
            return fam;
        }
    }
}

/// The names of the features a pattern or mirror copies. None when one of them isn't known.
fn seed_names(d: &Design, v: &Value) -> Option<Vec<String>> {
    let picks = v["seeds"]["features"]["picks"]["value"].as_array()?;
    picks.iter().map(|p| d.feats.get(p["target"]["value"].as_str()?)?["name"].as_str().map(String::from)).collect()
}

/// For a design of several bodies, the ways the timeline might make one of them: the n-th body a
/// step starts (in timeline order) paired with a finished solid it could become. Empty for a
/// design of one body.
pub fn body_candidates(cadir: &Value) -> Vec<(usize, String)> {
    let Ok(d) = read(cadir) else { return Vec::new() };
    let starts = d
        .order
        .iter()
        .filter_map(|id| d.feats.get(id))
        .filter(|f| f["suppressed"]["value"] != true && f["definition"]["operation"]["value"]["output"]["boolean"]["kind"] == "new_body")
        .count();
    let solids: Vec<String> = d.geom["bodies"].as_array().into_iter().flatten().filter(|b| b["kind"] == "solid" && b["visible"] != false).filter_map(|b| b["id"].as_str().map(String::from)).collect();
    if starts < 2 && solids.len() < 2 {
        return Vec::new();
    }
    let mut c = Vec::new();
    // (a body others were joined into: all of them followed together, first)
    for s in &solids {
        let pieces = split_pieces(&d);
        if family(&d, s).len() > 1 || pieces.contains(&s.as_str()) && family(&d, pieces[0]).len() > 1 {
            c.push((FAMILY, s.clone()));
        }
    }
    for k in 0..starts.min(6) {
        for s in &solids {
            c.push((k, s.clone()));
        }
    }
    c
}

/// The ways the timeline might make `solid` (`body_candidates`), when it is a piece of a body one
/// split cut in two; empty for any other. (File Importer replays only these of several bodies.)
#[allow(dead_code)]
pub fn split_candidates(cadir: &Value, solid: &str) -> Vec<(usize, String)> {
    let Ok(d) = read(cadir) else { return Vec::new() };
    let own: Vec<(usize, String)> = body_candidates(cadir).into_iter().filter(|c| c.1 == solid).collect();
    if split_pieces(&d).contains(&solid) || own.iter().any(|(k, _)| *k != FAMILY && split_from(&d, *k, solid).is_some()) {
        own
    } else {
        Vec::new()
    }
}

/// An amount: a number, a parameter, or either negated.
fn amount(d: &Design, a: &Value) -> Option<f64> {
    match a["kind"].as_str()? {
        "literal" | "number" => a["value"].as_f64(),
        "parameter" => d.params.get(a["value"].as_str()?).copied(),
        "negated" => {
            let v = &a["value"];
            if let Some(id) = v.as_str() {
                d.params.get(id).map(|x| -x)
            } else {
                amount(d, v).map(|x| -x)
            }
        }
        _ => None,
    }
}

/// Whether the script's body was started from more than one region at once: spokes, say, that a
/// later rim joins. SolidCraft 0.69 makes such an extrude a body for each piece, named alike
/// but for a number; a step naming no target takes in every one it meets.
fn started_in_pieces(c: &[Value]) -> bool {
    c.iter().any(|x| x["params"]["operation"] == "new" && x["params"]["touching"].is_null() && x["params"]["profiles"].as_array().is_some_and(|a| a.len() > 1))
}

/// The radius of the finished part's plain cylinder on the axis (o, ax) between t0 and t1, when
/// that is all there is there: one cylinder between the thread's minor and major radii that goes
/// right round over most of the length. A cut thread leaves only strips of one.
fn plain_radius(o: V3, ax: V3, t0: f64, t1: f64, minor: f64, major: f64) -> Option<f64> {
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let mut area: Vec<(f64, f64)> = Vec::new();
    for (co, ca, r, tris) in ROUNDS.with(|x| x.borrow().clone()) {
        let v = [co[0] - o[0], co[1] - o[1], co[2] - o[2]];
        let h = dot(v, ax);
        if dot(ca, ax).abs() < 1.0 - 1e-6 || (dot(v, v) - h * h).max(0.0).sqrt() > 1e-3 || r < minor - 0.02 || r > major + 0.02 {
            continue;
        }
        for t in &tris {
            let mid = [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0 - o[k]);
            if dot(mid, ax) < t0 - 1e-3 || dot(mid, ax) > t1 + 1e-3 {
                continue;
            }
            let (a, b) = ([0, 1, 2].map(|k| t[1][k] - t[0][k]), [0, 1, 2].map(|k| t[2][k] - t[0][k]));
            let s = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let s = dot(s, s).sqrt() / 2.0;
            match area.iter_mut().find(|q| (q.0 - r).abs() < 1e-4) {
                Some(q) => q.1 += s,
                None => area.push((r, s)),
            }
        }
    }
    match area.as_slice() {
        [(r, s)] if *s > 0.8 * std::f64::consts::TAU * r * (t1 - t0) => Some(*r),
        _ => None,
    }
}

/// The circles drawn so far of radius `r` round the axis (o, ax), made radius `to`. False when
/// there is none.
fn resize_circle(c: &mut [Value], o: V3, ax: V3, r: f64, to: f64) -> bool {
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let arr = |v: &Value| Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?]);
    let mut plane: Option<(V3, V3, V3)> = None;
    let mut done = false;
    for x in c.iter_mut() {
        if x["command"] == "sketch.create" {
            let p = &x["params"]["plane"];
            plane = arr(&p["origin"]).zip(arr(&p["x_dir"])).zip(arr(&p["y_dir"])).map(|((o, x), y)| (o, x, y));
        } else if x["command"] == "sketch.circle.center" {
            let p = &x["params"];
            let (Some((po, px, py)), Some(cr), Some(u), Some(v)) = (plane, p["radius"].as_f64(), p["center"][0].as_f64(), p["center"][1].as_f64()) else { continue };
            let at = [0, 1, 2].map(|k| po[k] + px[k] * u + py[k] * v - o[k]);
            let h = dot(at, ax);
            if (cr - r).abs() < 1e-4 && dot(px, ax).abs() < 1e-6 && dot(py, ax).abs() < 1e-6 && (dot(at, at) - h * h).max(0.0).sqrt() < 1e-3 {
                x["params"]["radius"] = json!(r6(to));
                done = true;
            }
        }
    }
    done
}

/// As `resize_circle`, for a face turned from a sketch through the axis: its line at radius `r`,
/// its middle between the face's ends, moved to `to`; each of its ends slides along the line it
/// meets there (a tapered shoulder meets the wider face sooner). False, and nothing moved, where
/// there is no such line or it doesn't meet another line at both ends.
fn resize_turned(c: &mut [Value], o: V3, ax: V3, (t0, t1): (f64, f64), r: f64, to: f64) -> bool {
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let arr = |v: &Value| Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?]);
    let near = |a: P2, b: P2| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-5;
    // each sketch the axis lies in: its plane, and where its lines' points are in the script
    let mut sketches: Vec<((V3, V3, V3), Vec<(usize, usize, P2, P2)>)> = Vec::new();
    let mut open = false;
    for (i, x) in c.iter().enumerate() {
        let p = &x["params"];
        if x["command"] == "sketch.create" {
            let q = &p["plane"];
            let plane = arr(&q["origin"]).zip(arr(&q["x_dir"])).zip(arr(&q["y_dir"])).map(|((o, x), y)| (o, x, y)).filter(|(po, px, py)| {
                let n = [px[1] * py[2] - px[2] * py[1], px[2] * py[0] - px[0] * py[2], px[0] * py[1] - px[1] * py[0]];
                dot(n, ax).abs() < 1e-6 && dot([0, 1, 2].map(|k| o[k] - po[k]), n).abs() < 1e-3
            });
            open = plane.is_some();
            sketches.extend(plane.map(|q| (q, Vec::new())));
        } else if open && x["command"] == "sketch.line" {
            let pts: Vec<P2> = p["points"].as_array().into_iter().flatten().filter_map(|q| Some([q[0].as_f64()?, q[1].as_f64()?])).collect();
            if let Some(s) = sketches.last_mut() {
                s.1.extend(pts.windows(2).enumerate().map(|(k, w)| (i, k, w[0], w[1])));
            }
        }
    }
    let mut moves: Vec<(usize, usize, P2)> = Vec::new();
    for ((po, px, py), lines) in &sketches {
        let place = |q: P2| -> (f64, f64) {
            let at = [0, 1, 2].map(|k| po[k] + px[k] * q[0] + py[k] * q[1] - o[k]);
            let h = dot(at, ax);
            (h, (dot(at, at) - h * h).max(0.0).sqrt())
        };
        for &(i, k, a, b) in lines {
            let ((ha, ra), (hb, rb)) = (place(a), place(b));
            let mid = (ha + hb) / 2.0;
            if (ra - r).abs() > 1e-4 || (rb - r).abs() > 1e-4 || mid < t0 || mid > t1 {
                continue;
            }
            for end in [a, b] {
                // the line met there, and the point on it (or on past it) at the new radius
                let Some(far) = lines.iter().filter(|l| (l.0, l.1) != (i, k)).find_map(|l| if near(l.2, end) { Some(l.3) } else if near(l.3, end) { Some(l.2) } else { None }) else { return false };
                let rf = place(far).1;
                if (rf - r).abs() < 1e-6 {
                    return false;
                }
                let g = (to - r) / (rf - r);
                let new = [r6(end[0] + (far[0] - end[0]) * g), r6(end[1] + (far[1] - end[1]) * g)];
                for l in lines.iter() {
                    if near(l.2, end) {
                        moves.push((l.0, l.1, new));
                    }
                    if near(l.3, end) {
                        moves.push((l.0, l.1 + 1, new));
                    }
                }
            }
        }
    }
    for (i, k, m) in &moves {
        c[*i]["params"]["points"][*k] = json!(m);
    }
    !moves.is_empty()
}

/// The square edges the finished part's rounds of radius `r` were made on, each by its middle,
/// but those `known` already: a quarter round's one edge, or a half round's two (a lug's top
/// rounded right over).
fn rounded_edges(r: f64, known: &[V3]) -> Vec<V3> {
    let mut out: Vec<V3> = Vec::new();
    for (o, a, _, tris) in ROUNDS.with(|x| x.borrow().clone()).iter().filter(|c| (c.2 - r).abs() < 1e-3) {
        let cross = |p: V3, q: V3| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
        let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let off = |p: &V3| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
        let pts: Vec<V3> = tris.iter().flatten().map(off).collect();
        // the face's middle direction, and how far it turns either side of it
        let mut m = [0.0; 3];
        for t in tris {
            let c = [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0 - o[k]);
            let h = dot(c, *a);
            let s = cross([0, 1, 2].map(|k| t[1][k] - t[0][k]), [0, 1, 2].map(|k| t[2][k] - t[0][k]));
            let w = dot(s, s).sqrt();
            for k in 0..3 {
                m[k] += (c[k] - h * a[k]) * w;
            }
        }
        let len = dot(m, m).sqrt();
        if len < 1e-9 {
            continue;
        }
        let m = m.map(|v| v / len);
        let side = cross(*a, m);
        let turn = pts.iter().map(|p| dot(*p, side).atan2(dot(*p, m)).abs()).fold(0.0, f64::max).to_degrees();
        let (t0, t1) = pts.iter().map(|p| dot(*p, *a)).fold((f64::INFINITY, f64::NEG_INFINITY), |b, t| (b.0.min(t), b.1.max(t)));
        let at: &[f64] = if (turn - 45.0).abs() < 1.0 { &[0.0] } else if (turn - 90.0).abs() < 1.0 { &[-45.0, 45.0] } else { continue };
        for g in at {
            let (s, c) = g.to_radians().sin_cos();
            let q = r * std::f64::consts::SQRT_2;
            let p = [0, 1, 2].map(|k| o[k] + a[k] * (t0 + t1) / 2.0 + (m[k] * c + side[k] * s) * q);
            // (one of the edges known: on this line, within the face's length)
            let have = known.iter().chain(out.iter()).any(|w| {
                let v = [w[0] - p[0], w[1] - p[1], w[2] - p[2]];
                let h = dot(v, *a);
                h.abs() <= (t1 - t0) / 2.0 + 0.01 && (dot(v, v) - h * h).max(0.0).sqrt() < 0.01
            });
            if !have {
                out.push(p);
            }
        }
    }
    out
}

/// A sketch entity's curve ({kind, value}): its own where it is drawn, or, where it is made
/// from something else (a face's edge projected into the sketch), as Fusion last solved it.
/// Null for a text and the like.
fn curve_of(e: &Value) -> &Value {
    let def = &e["definition"];
    if def["kind"] == "free" { &def["value"] } else { &def["value"]["solved"] }
}

/// One sketch curve as a SolidCraft sketch command, or why it can't be one.
fn curve_cmd(e: &Value, r: fn(f64) -> f64) -> Result<Value, String> {
    let def = curve_of(e);
    if def.is_null() {
        return Err(format!("a sketch curve cadmpeg gives as {}", e["definition"]["kind"]));
    }
    let v = &def["value"];
    match def["kind"].as_str().unwrap_or("") {
        "line" => {
            let (a, b) = (uv(&v["start"]).ok_or("a line without ends")?, uv(&v["end"]).ok_or("a line without ends")?);
            Ok(json!({"command": "sketch.line", "params": {"points": [[r(a[0]), r(a[1])], [r(b[0]), r(b[1])]]}}))
        }
        "circle" => {
            let c = uv(&v["center"]).ok_or("a circle without a centre")?;
            let r = v["radius"].as_f64().ok_or("a circle without a radius")?;
            Ok(json!({"command": "sketch.circle.center", "params": {"center": [r6(c[0]), r6(c[1])], "radius": r6(r)}}))
        }
        "arc" => {
            let c = uv(&v["center"]).ok_or("an arc without a centre")?;
            let ra = v["radius"].as_f64().ok_or("an arc without a radius")?;
            let (t0, t1) = (v["start"].as_f64().ok_or("an arc without a start")?, v["end"].as_f64().ok_or("an arc without an end")?);
            // (counter-clockwise from start to end)
            let t1 = if t1 < t0 { t1 + 2.0 * std::f64::consts::PI } else { t1 };
            let at = |t: f64| [r(c[0] + ra * t.cos()), r(c[1] + ra * t.sin())];
            Ok(json!({"command": "sketch.arc.three_point", "params": {"start": at(t0), "through": at((t0 + t1) / 2.0), "end": at(t1)}}))
        }
        "nurbs" => {
            let deg = v["degree"].as_u64().ok_or("a spline without a degree")?;
            let knots: Vec<f64> = v["knots"].as_array().ok_or("a spline without knots")?.iter().filter_map(|k| k.as_f64()).collect();
            let poles = &v["poles"];
            let raw = poles["points"].as_array().ok_or("a spline without poles")?;
            // (rational: each pole a point and its weight; all one weight is polynomial)
            let (pts, w): (Vec<[f64; 2]>, Vec<f64>) = if poles["kind"] == "polynomial" {
                (raw.iter().filter_map(uv).collect(), Vec::new())
            } else {
                (raw.iter().filter_map(|q| uv(&q["point"])).collect(), raw.iter().filter_map(|q| q["weight"].as_f64()).collect())
            };
            if pts.len() != raw.len() {
                return Err("a spline pole without a place".into());
            }
            let mut p = json!({"points": pts.iter().map(|q| [r6(q[0]), r6(q[1])]).collect::<Vec<_>>(), "degree": deg, "knots": knots});
            if !w.is_empty() && w.iter().any(|x| (x - w[0]).abs() > 1e-12) {
                if deg != 2 {
                    return Err("a rational spline of a degree SolidCraft can't draw".into());
                }
                p["weights"] = json!(w);
            }
            Ok(json!({"command": "sketch.spline.control_knots", "params": p}))
        }
        "ellipse" => {
            let c = uv(&v["center"]).ok_or("an ellipse without a centre")?;
            let m = v["major"].as_array().ok_or("an ellipse without its axis")?;
            let r = v["radii"].as_array().ok_or("an ellipse without radii")?;
            let (mx, my, ra, rb) = (m[0].as_f64().unwrap_or(1.0), m[1].as_f64().unwrap_or(0.0), r[0].as_f64().unwrap_or(0.0), r[1].as_f64().unwrap_or(0.0));
            // (part of one: SolidCraft has no such curve, but a rational spline is it exactly)
            if let Some((t0, t1)) = part_of_ellipse(v) {
                let n = ((t1 - t0) / std::f64::consts::FRAC_PI_2 - 1e-9).ceil().max(1.0) as usize;
                let half = (t1 - t0) / n as f64 / 2.0;
                let at = |t: f64, k: f64| {
                    let (a, b) = (ra * t.cos() / k, rb * t.sin() / k);
                    [r6(c[0] + a * mx - b * my), r6(c[1] + a * my + b * mx)]
                };
                let (mut pts, mut w, mut knots) = (vec![at(t0, 1.0)], vec![1.0], vec![0.0; 3]);
                for i in 0..n {
                    let t = t0 + half * (2 * i + 1) as f64;
                    pts.extend([at(t, half.cos()), at(t + half, 1.0)]);
                    w.extend([half.cos(), 1.0]);
                    knots.extend(vec![(i + 1) as f64; if i + 1 == n { 3 } else { 2 }]);
                }
                return Ok(json!({"command": "sketch.spline.control_knots", "params": {"points": pts, "degree": 2, "knots": knots, "weights": w}}));
            }
            Ok(json!({"command": "sketch.ellipse", "params": {"center": [r6(c[0]), r6(c[1])], "major": [r6(c[0] + mx * ra), r6(c[1] + my * ra)], "minor_radius": r6(rb), "axes": false}}))
        }
        other => Err(format!("a sketch {other} the replay can't draw yet")),
    }
}

/// The timeline as SolidCraft commands making `body`, or why it can't be replayed.
pub fn script(cadir: &Value, body: &str) -> Result<Vec<Value>, String> {
    let (c, _, stop) = script_upto(cadir, body)?;
    match stop {
        Some(e) => Err(e),
        None if BODIES_MADE.with(|b| b.get()) != 1 => Err("two bodies: a pattern half and its mirror".into()),
        None => Ok(c),
    }
}

/// The timeline as SolidCraft commands making `body`, as far as it can be replayed: the commands,
/// how many solid-making steps they hold, and why the replay stopped there (None: the whole
/// timeline). Err when not even its start makes one solid.
pub fn script_upto(cadir: &Value, body: &str) -> Result<(Vec<Value>, usize, Option<String>), String> {
    THREADS.with(|th| th.borrow_mut().clear());
    TEXTS.with(|t| t.borrow_mut().clear());
    HAS_TEXT.with(|t| t.set(false));
    // (a flat sketch cadmpeg calls spatial, as a flat one)
    let flat = if cadir["flattened"] == true { None } else { flattened(cadir) };
    let cadir = flat.as_ref().unwrap_or(cadir);
    let d = read(cadir)?;
    let mut c: Vec<Value> = Vec::new();
    let mut bodies = 0usize;
    let mut n = 0usize;
    let mut stop: Option<String> = None;
    let mut halted = false;
    // (how many bodies the timeline has started so far, this one's and the others')
    let mut starts = 0usize;
    // (bodies made beside the first until a join takes them in, by name; and where the first of
    // them was started: the commands then, the solid steps, its step's name)
    let mut extra: Vec<String> = Vec::new();
    let mut extra_from: Option<(usize, usize, String)> = None;
    // (every body made so far by name, in order, joined in or not: Fusion numbers them so)
    let mut made: Vec<String> = Vec::new();
    // (one body of several, a piece of one split across a plane: the body it was till then)
    let whole: Option<&str> = ONE_OF.with(|o| o.borrow().clone()).and_then(|(k, solid)| split_from(&d, k, &solid));
    // (the pieces of a split made later: one body till then)
    let pieces = split_pieces(&d);
    let one_of = ONE_OF.with(|o| o.borrow().clone());
    let whole = whole.or_else(|| one_of.as_ref().filter(|(_, s)| pieces.contains(&s.as_str())).map(|_| pieces[0]));
    let cut_from = whole;
    // (or the mirror image of another, which it was till then)
    let image_of: Option<&str> = ONE_OF.with(|o| o.borrow().clone()).filter(|(k, _)| *k != FAMILY && cut_from.is_none()).and_then(|(_, solid)| mirrored_from(&d, &solid));
    let mut whole = whole.or(image_of);
    // (one body others are joined into: all their numbers)
    let mut fam: Vec<usize> = ONE_OF.with(|o| o.borrow().clone()).filter(|(k, _)| *k == FAMILY).map_or(Vec::new(), |(_, s)| family(&d, &s));
    if let Some((_, s)) = one_of.as_ref().filter(|(k, s)| *k == FAMILY && pieces.contains(&s.as_str())) {
        fam = family(&d, pieces[0]);
        fam.extend(body_no(s).filter(|n| !fam.contains(n)));
    }
    // (after a split into pattern halves: the finished half kept)
    let mut kept_half: Option<String> = None;
    // (its side: a point on the plane, and the way to it)
    let mut kept_side: Option<(V3, V3)> = None;
    // (edges a round takes as one loop: the point given, and the other half's left out)
    let mut twins: Vec<[V3; 2]> = Vec::new();
    for id in &d.order {
        let Some(f) = d.feats.get(id) else { continue };
        if f["suppressed"]["value"] == true {
            continue;
        }
        let op = &f["definition"]["operation"];
        let mut name = f["name"].as_str().unwrap_or("Feature").to_string();
        // (Fusion lets two steps have one name; SolidCraft doesn't)
        let taken = |s: &str| c.iter().any(|x| x["params"]["name"].as_str().is_some_and(|m| m == s || m.strip_suffix(" profile") == Some(s)));
        if taken(&name) {
            name = (2..).map(|k| format!("{name} ({k})")).find(|s| !taken(s)).unwrap_or(name);
        }
        let (before, b0, n0, e0, m0) = (c.len(), bodies, n, extra.clone(), made.clone());
        // (after a split: a step on the other half is left out)
        if let Some(keep) = kept_half.as_deref() {
            if let Some(bs) = step_bodies(&d, &op["value"]) {
                if !bs.contains(&keep) {
                    continue;
                }
                if bs.len() > 1 && op["value"]["output"]["boolean"]["op"]["kind"] != "cut" {
                    stop = Some(format!("{name}: a step on both halves"));
                    break;
                }
            }
        }
        // (one body of several: a step on another body is left out)
        if let Some((k, solid)) = ONE_OF.with(|o| o.borrow().clone()) {
            let v = &op["value"];
            let kind = op["kind"].as_str().unwrap_or("");
            // (the only body there is till the split: every step before it is on that)
            let sole = whole == Some("");
            let solid = whole.map_or(solid, |w| w.to_string());
            if kind == "split" || image_of.is_some() && kind == "pattern" && v["layout"]["kind"] == "mirror" && v["seeds"]["kind"] == "bodies" {
                whole = None;
                // (from here on, only what names this piece)
                if kind == "split" && k == FAMILY && pieces.contains(&one_of.as_ref().map_or("", |x| x.1.as_str())) {
                    fam = one_of.as_ref().and_then(|x| body_no(&x.1)).into_iter().collect();
                }
            }
            if !matches!(kind, "sketch" | "datum" | "place" | "native" | "spatial_sketch" | "joint" | "rigid_group") {
                if v["output"]["boolean"]["kind"] == "new_body" {
                    let this = starts;
                    starts += 1;
                    if k == FAMILY {
                        if !fam.contains(&(this + 1)) {
                            // (another body: its number kept)
                            made.push(String::new());
                            continue;
                        }
                    } else if this != k {
                        continue;
                    }
                } else if let Some(seeds) = (kind == "pattern" && v["seeds"]["kind"] == "features").then(|| seed_names(&d, v)).flatten().filter(|s| !s.is_empty()) {
                    // (copies of features: on this body when those are)
                    let here = seeds.iter().filter(|s| c.iter().any(|x| x["params"]["name"] == s.as_str())).count();
                    if here == 0 {
                        continue;
                    }
                    if here < seeds.len() {
                        stop = Some(format!("{name}: copies of features on two bodies"));
                        break;
                    }
                } else if let Some(nos) = Some(step_nos(kind, v)).filter(|n| k == FAMILY && !n.is_empty()) {
                    if !nos.iter().any(|n| fam.contains(n)) {
                        continue;
                    }
                    if v["output"]["boolean"]["op"]["kind"] != "cut" && !nos.iter().all(|n| fam.contains(n)) {
                        stop = Some(format!("{name}: a step on two bodies"));
                        break;
                    }
                    if bodies == 0 {
                        stop = Some(format!("{name}: a step on a body made before it"));
                        break;
                    }
                } else if !sole {
                    match step_bodies(&d, v) {
                        Some(bs) if bs.iter().all(|b| *b == solid) => {
                            if bodies == 0 {
                                stop = Some(format!("{name}: a step on a body made before it"));
                                break;
                            }
                        }
                        // (on the piece a later split makes of this one)
                        Some(bs) if whole.is_some() && bs.iter().all(|b| *b == solid || pieces.contains(b)) => {
                            if bodies == 0 {
                                stop = Some(format!("{name}: a step on a body made before it"));
                                break;
                            }
                        }
                        Some(bs) if !bs.contains(&solid.as_str()) && !(kind == "split" && one_of.as_ref().is_some_and(|(_, s)| pieces.contains(&s.as_str()))) => continue,
                        // (a cut through several: here, through this one)
                        Some(_) if v["output"]["boolean"]["op"]["kind"] == "cut" || kind == "split" => {}
                        // (rounds on both sides of a mirror: those on this one's)
                        Some(_) if matches!(kind, "fillet" | "chamfer") && kept_side.is_some() => {}
                        Some(_) => {
                            stop = Some(format!("{name}: a step on two bodies"));
                            break;
                        }
                        // (a step whose picks don't say: on this body when it is the only one made)
                        None if starts <= 1 || bodies == 0 && starts <= k => {
                            if bodies == 0 {
                                continue;
                            }
                        }
                        // (one that names other bodies, used up since)
                        None if body_no(&solid).is_some_and(|own| {
                            let nos = step_nos(kind, v);
                            !nos.is_empty() && !nos.contains(&own)
                        }) => continue,
                        // (and otherwise by where its profile and picks lie)
                        None => match body_by_place(&d, v) {
                            Some(b) if b == solid || whole.is_some() && pieces.contains(&b) => {}
                            Some(_) => continue,
                            // (on this one, as far as can be told: the check catches one that isn't)
                            None if bodies > 0 => {}
                            None => {
                                stop = Some(format!("{name}: a step on one of {starts} bodies"));
                                break;
                            }
                        },
                    }
                }
            }
        }
        let r = (|| -> Result<(), String> {
        match op["kind"].as_str().unwrap_or("") {
            // (sketches are drawn with the features that use them; planes are in the sketches;
            // a one-body design's component, placed where it was drawn, needs no step)
            "sketch" | "datum" | "place" | "joint" | "rigid_group" => {}
            "native" if ["f3d:NewComponent", "f3d:Position", "f3d:Ground", "f3d:A917FE80-93D6-45AD-B741-93BB1ACA5E61", "f3d:Canvas"].contains(&op["value"]["kind"].as_str().unwrap_or("")) => {}
            // (a joint's own point or a joint cadmpeg couldn't read: nothing in the shape)
            "unresolved" if matches!(op["value"]["family"].as_str(), Some("datum" | "joint" | "place")) => {}
            // (an outline Fusion gives only by a number, for a step that changed nothing)
            "extrude" if op["value"]["output"]["boolean"]["kind"] == "apply"
                && op["value"]["profile"]["picks"]["value"].as_array().is_some_and(|p| !p.is_empty() && p.iter().all(|p| p["target"]["kind"] == "native" && p["target"]["value"]["within"].is_null()))
                && changed_nothing(cadir, &d, id) => {}
            "extrude" => {
                n += 1;
                let v = &op["value"];
                // (a flat face of the body as the profile, not a sketch)
                if let Some(faces) = face_profile(v) {
                    c.push(extrude_faces(&d, v, &faces, bodies, body, &name)?);
                    return Ok(());
                }
                // (Fusion text: SolidCraft's own text written)
                let text_sk = text_profile(&d, v);
                let (sk, curves, regions) = match &text_sk {
                    Some((s, _)) => (*s, Vec::new(), None),
                    // (a profile given only by a number: by the walls it made, else the whole sketch)
                    None => match told_outline(cadir, &d, id, v) {
                        Some(t) => t,
                        None => profile_curves(&d, v, &name)?,
                    },
                };
                let pl = d.sketches.get(sk).ok_or(format!("{name}: its sketch's plane isn't known"))?;
                // how far, which way
                // (a start on a plane parallel to the sketch's: its offset along the sketch's normal)
                let nrm = [pl.x[1] * pl.y[2] - pl.x[2] * pl.y[1], pl.x[2] * pl.y[0] - pl.x[0] * pl.y[2], pl.x[0] * pl.y[1] - pl.x[1] * pl.y[0]];
                let mut start_offset = 0.0;
                let mut from: Option<V3> = None;
                let way = if v["direction"]["reversed"]["value"] == true { -1.0 } else { 1.0 };
                let along = [nrm[0] * way, nrm[1] * way, nrm[2] * way];
                if v["origin"]["kind"] == "faces" {
                    // (From Object: the face the profile meets, along the extrude's way or against it)
                    let srf = one_surface(&v["origin"]["value"]["faces"]).ok_or(format!("{name}: starts off its sketch's plane"))?;
                    let p0 = profile_point(&d, v, pl).ok_or(format!("{name}: starts off its sketch's plane"))?;
                    let back = [-along[0], -along[1], -along[2]];
                    let q = meets(srf, p0, along).or_else(|| meets(srf, p0, back)).ok_or(format!("{name}: starts on a face its profile doesn't meet"))?;
                    if flat_across(srf, nrm) {
                        start_offset = (0..3).map(|k| (q[k] - pl.o[k]) * nrm[k]).sum();
                    } else {
                        from = Some(q);
                    }
                } else if v["origin"]["kind"] != "profile_plane" {
                    let r = &v["origin"]["value"]["resolved"];
                    let (Some(po), Some(pn)) = (v3(&r["origin"]), v3(&r["normal"])) else { return Err(format!("{name}: starts off its sketch's plane")) };
                    let dn = pn[0] * nrm[0] + pn[1] * nrm[1] + pn[2] * nrm[2];
                    if dn.abs() < 1.0 - 1e-6 {
                        return Err(format!("{name}: starts on a plane at a slant to its sketch"));
                    }
                    start_offset = (po[0] - pl.o[0]) * nrm[0] + (po[1] - pl.o[1]) * nrm[1] + (po[2] - pl.o[2]) * nrm[2];
                }
                let mut rev = v["direction"]["reversed"]["value"] == true;
                if v["direction"]["kind"] != "profile_normal" {
                    return Err(format!("{name}: a direction other than the sketch's normal"));
                }
                let span = &v["span"];
                // (Two Sides: the second side's length, against the first side's way)
                let mut dist2: Option<f64> = None;
                let mut through_all = false;
                let mut to: Option<(V3, f64)> = None;
                let (dir, dist) = match span["kind"].as_str().unwrap_or("") {
                    "between" if span["start"]["kind"] == "at_origin" && span["end"]["kind"] == "through_all" => {
                        through_all = true;
                        (if rev { "negative" } else { "positive" }, 1.0)
                    }
                    "between" if span["start"]["kind"] == "amount" && span["end"]["kind"] == "amount" => {
                        // (Fusion's Two Sides: the first side runs `end` along the way, the second
                        // `start` the other way; a negative one turns its own side over)
                        let e = amount(&d, &span["end"]["value"]).ok_or(format!("{name}: its distance isn't known"))?;
                        let s0 = amount(&d, &span["start"]["value"]).ok_or(format!("{name}: its second distance isn't known"))?;
                        if e.abs() < 1e-9 && s0.abs() < 1e-9 {
                            return Err(format!("{name}: no distance"));
                        }
                        dist2 = Some(TWO_SIDES_SIGN * s0);
                        (if rev { "negative" } else { "positive" }, e)
                    }
                    // (To Object: a flat face across the way gives the distance; any other is
                    // picked where the profile meets it)
                    "between" if span["start"]["kind"] == "at_origin" && span["end"]["kind"] == "to_geometry" => {
                        let e = &span["end"]["value"];
                        let not = || format!("{name}: an extent the replay can't give yet (to an object)");
                        let past = match &e["offset"] {
                            o if o.is_null() => 0.0,
                            o => amount(&d, o).or_else(|| amount(&d, &o["value"])).ok_or_else(not)?,
                        };
                        let srf = one_surface(&e["target"]).ok_or_else(not)?;
                        let p0 = profile_point(&d, v, pl).ok_or_else(not)?;
                        let p0: V3 = std::array::from_fn(|k| p0[k] + start_offset * nrm[k]);
                        let back = [-along[0], -along[1], -along[2]];
                        let (q, w) = meets(srf, p0, along).map(|q| (q, way)).or_else(|| meets(srf, p0, back).map(|q| (q, -way))).ok_or(format!("{name}: ends on a face its profile doesn't meet"))?;
                        let far = (0..3).map(|k| (q[k] - p0[k]) * nrm[k] * w).sum::<f64>();
                        let dir = if w < 0.0 { "negative" } else { "positive" };
                        if flat_across(srf, nrm) && from.is_none() {
                            (dir, far + past)
                        } else {
                            to = Some((q, past));
                            (dir, far)
                        }
                    }
                    "between" => {
                        if span["start"]["kind"] != "at_origin" || span["end"]["kind"] != "amount" {
                            return Err(format!("{name}: an extent the replay can't give yet ({} to {})", span["start"]["kind"], span["end"]["kind"]));
                        }
                        let a = amount(&d, &span["end"]["value"]).ok_or(format!("{name}: its distance isn't known"))?;
                        if a < 0.0 {
                            rev = !rev;
                        }
                        (if rev { "negative" } else { "positive" }, a.abs())
                    }
                    "symmetric" => {
                        let a = amount(&d, &span["amount"]).ok_or(format!("{name}: its distance isn't known"))?;
                        // (Fusion's symmetric distance is each side's, unless it says whole)
                        let whole = span["measure"]["kind"] == "whole" || span["whole"]["value"] == true;
                        ("symmetric", if whole { a.abs() } else { 2.0 * a.abs() })
                    }
                    other => return Err(format!("{name}: an extent the replay can't give yet ({other})")),
                };
                if dist2.is_none() && dist < 1e-9 {
                    return Err(format!("{name}: no distance"));
                }
                let out = &v["output"];
                if out["body"]["kind"] != "solid" {
                    return Err(format!("{name}: a surface extrude"));
                }
                let mut merge: Vec<String> = Vec::new();
                let mut on_one = body.to_string();
                let (operation, targets): (&str, Option<Value>) = match out["boolean"]["kind"].as_str().unwrap_or("") {
                    "new_body" => ("new", None),
                    "apply" => {
                        let k = out["boolean"]["op"]["kind"].as_str().unwrap_or("");
                        let o2 = match k {
                            "cut" => "cut",
                            "join" => "join",
                            "intersect" => "intersect",
                            _ => return Err(format!("{name}: a {k} extrude")),
                        };
                        // (a join that takes in every body made so far: into the first, then the
                        // others joined to it)
                        let (rest, on) = acts_on(&out["boolean"]["targets"], o2, bodies, &made, &extra, body).ok_or_else(|| format!("{name}: a {o2} with {bodies} bodies to choose from"))?;
                        merge = rest;
                        on_one = on[0].clone();
                        (o2, Some(json!(on)))
                    }
                    other => return Err(format!("{name}: an extrude that {other}s")),
                };
                let mut new_name = body.to_string();
                if operation == "new" {
                    if bodies >= 1 {
                        // (another body beside the first, while a later join takes it in)
                        if ONE_OF.with(|o| o.borrow().is_some()) && fam.is_empty() || HALF_ONLY.with(|h| h.get()) || extra.len() >= 8 && !c.iter().any(|x| x["command"] == "solid.pattern.rectangular") {
                            return Err(format!("{name}: a second body"));
                        }
                        new_name = format!("{body} ({})", bodies + 1);
                        if extra.is_empty() {
                            extra_from = Some((before, n0, name.clone()));
                        }
                        extra.push(new_name.clone());
                        whole_starts(&mut c);
                    }
                    made.push(new_name.clone());
                    bodies += 1;
                }
                // its own sketch, its regions' curves only
                let sname = format!("{name} profile");
                // (regions picked by points draw every curve round them; by curves, the merged set)
                let pts = if text_sk.is_some() { None } else { region_points(&d, v) };
                let drawn: Vec<String> = DRAWN.with(|x| x.borrow().clone());
                let dr: Vec<&str> = drawn.iter().map(|s| s.as_str()).collect();
                let ids = sketch_cmds(&d, &mut c, sk, if pts.is_some() && !dr.is_empty() { &dr } else { &curves }, &sname, &name)?;
                if text_sk.is_some() {
                    // (the letters' tops or floors lie at the extrude's far end)
                    // (on the extrude's own side only: another text may lie on the other)
                    let hs: Vec<f64> = match dir {
                        "symmetric" => vec![dist / 2.0, -dist / 2.0],
                        "negative" => vec![start_offset - dist],
                        _ => vec![start_offset + dist],
                    };
                    let faces = PLANAR.with(|p| p.borrow().clone());
                    // (SolidCraft's font didn't match: the letters drawn from the part's own)
                    HAS_TEXT.with(|t| t.set(true));
                    let outlined = OUTLINES.with(|x| x.get());
                    let work = WORK.with(|w| w.borrow().clone()).ok_or(format!("{name}: text, and nowhere to read it"))?;
                    if outlined {
                        let shape = SHAPE.with(|x| x.borrow().clone()).ok_or(format!("{name}: text, and no shape to read it from"))?;
                        let letters = crate::recognise::letter_outlines(&shape, pl.o, nrm, pl.x, pl.y, &hs).map_err(|e| format!("{name}: text: {e}"))?;
                        let fin = c.pop();
                        for l in &letters {
                            crate::recognise::push_ents(&mut c, l);
                        }
                        c.extend(fin);
                    } else {
                        let specs = text_specs(text_sk.as_ref().map_or(&[][..], |t| &t.1)).map_err(|e| format!("{name}: text: {e}"))?;
                        let first = TEXTS.with(|t| t.borrow().iter().map(|r| r.lines.len()).sum());
                        let read = crate::text::place(&specs, &faces, pl.o, pl.x, pl.y, &hs, &work, first).map_err(|e| if e == crate::text::WAITING { e } else { format!("{name}: text: {e}") })?;
                        let fin = c.pop();
                        for l in &read.lines {
                            c.push(json!({"command": "sketch.text", "params": l.params()}));
                        }
                        c.extend(fin);
                        TEXTS.with(|t| t.borrow_mut().push(read));
                    }
                }
                let mut p = json!({"sketch": sname, "distance": r6(dist), "direction": dir, "operation": operation, "name": name});
                // (each Fusion region by a point inside it; else by its curves)
                if let Some(pts) = pts {
                    p["profiles"] = json!(pts.iter().map(|q| json!({"point": q})).collect::<Vec<_>>());
                } else if let Some(pr) = profiles_param(&regions, &ids) {
                    p["profiles"] = pr;
                }
                if start_offset.abs() > 1e-9 {
                    p["start_offset"] = json!(r6(start_offset));
                }
                if let Some(d2) = dist2 {
                    p["distance2"] = json!(r6(d2));
                }
                if through_all {
                    p.as_object_mut().unwrap().remove("distance");
                    p["through_all"] = json!(true);
                }
                if let Some(q) = from {
                    p["from"] = json!(q.map(r6));
                }
                if let Some((q, past)) = to {
                    p.as_object_mut().unwrap().remove("distance");
                    p["to"] = json!(q.map(r6));
                    p["extend_to_face"] = json!(true);
                    if past.abs() > 1e-9 {
                        p["to_offset"] = json!(r6(past));
                    }
                }
                if operation == "new" {
                    p["body_name"] = json!(new_name);
                    // (one body of several, from regions apart: one by name, so that later steps
                    // are on it and not on the bodies beside it)
                    if (bodies > 1 || ONE_OF.with(|o| o.borrow().is_some())) && p["profiles"].as_array().is_some_and(|a| a.len() > 1) {
                        p["touching"] = json!("one_body");
                    }
                }
                // (a body started from several regions may be in pieces until this step meets
                // them: named by its one name it would take in the first alone)
                if let Some(t) = targets.filter(|_| !merge.is_empty() || bodies != 1 || !started_in_pieces(&c)) {
                    p["targets"] = t;
                }
                // (a draft: Fusion's taper angle, its walls leaning from the start plane)
                let dr = &v["draft"];
                // (cadmpeg gives some drafts only as Fusion's own number, its sign the other way)
                if dr.is_null() {
                    let own = &v["native_options"]["f3d:TaperAngle"];
                    if !own.is_null() {
                        let a = amount(&d, &own["value"]).ok_or(format!("{name}: its draft angle isn't known"))?;
                        if a.abs() > 1e-12 {
                            p["taper"] = json!(r6(a.to_degrees()));
                        }
                    }
                }
                if !dr.is_null() {
                    if dr.as_object().is_some_and(|o| o.keys().any(|k| k != "end" && k != "start" && k != "neutral" && k != "holes")) || !(dr["neutral"].is_null() || dr["neutral"] == "origin") {
                        return Err(format!("{name}: a draft the replay can't give yet"));
                    }
                    let a = match amount(&d, &dr["end"]) {
                        Some(a) => a,
                        None if dr["end"].is_null() && !dr["start"].is_null() && dist2.is_some() => 0.0,
                        None => return Err(format!("{name}: its draft angle isn't known")),
                    };
                    // (the second side's own angle, when Fusion's file gives it)
                    if !dr["start"].is_null() {
                        if dist2.is_none() {
                            return Err(format!("{name}: a draft the replay can't give yet"));
                        }
                        let s0 = amount(&d, &dr["start"]).ok_or(format!("{name}: its second draft angle isn't known"))?;
                        p["taper"] = json!(0.0);
                        p["taper2"] = json!(r6(TAPER_SIGN * s0.to_degrees()));
                    }
                    if a.abs() > 1e-12 {
                        // (both ways: SolidCraft drafts a symmetric extrude's halves from the start
                        // plane, and a second side by `taper2`, the first side's angle unless given;
                        // Fusion's decode gives the one angle, so both sides take it, and the build
                        // check catches a part where they differ)
                        p["taper"] = json!(r6(TAPER_SIGN * a.to_degrees()));
                    }
                }
                // (a join keeps one body in Fusion, even where its pieces meet only along an edge)
                if operation == "join" {
                    p["touching"] = json!("one_body");
                }
                c.push(json!({"command": "solid.extrude", "params": p}));
                if !merge.is_empty() {
                    let stays = on_one;
                    c.push(json!({"command": "solid.combine", "params": {"target": stays, "tools": merge, "operation": "join", "touching": "one_body", "name": format!("{name} (joins the bodies)")}}));
                    joined(&merge, &stays, &mut made, &mut extra, &mut bodies);
                    if extra.is_empty() {
                        extra_from = None;
                    }
                }
            }
            "revolve" => {
                n += 1;
                let v = &op["value"];
                let (sk, curves, regions) = profile_curves(&d, v, &name)?;
                let r = &v["axis"]["resolved"];
                let (Some(ao), Some(ad)) = (v3(&r["origin"]), v3(&r["direction"])) else { return Err(format!("{name}: its axis isn't known")) };
                let span = &v["span"];
                let (angle, symmetric) = match span["kind"].as_str().unwrap_or("") {
                    "between" => {
                        if span["start"]["kind"] != "at_origin" || span["end"]["kind"] != "amount" {
                            return Err(format!("{name}: a revolve to {}", span["end"]["kind"]));
                        }
                        (amount(&d, &span["end"]["value"]).ok_or(format!("{name}: its angle isn't known"))?, false)
                    }
                    "symmetric" => (amount(&d, &span["amount"]).ok_or(format!("{name}: its angle isn't known"))? * 2.0, true),
                    other => return Err(format!("{name}: a revolve of {other}")),
                };
                let deg = angle.to_degrees();
                if deg.abs() < 1e-6 {
                    return Err(format!("{name}: no angle"));
                }
                let out = &v["output"];
                // (one that cuts or joins a body is solid, though the file may not say so)
                if out["body"]["kind"] != "solid" && !(out["body"].is_null() && out["boolean"]["kind"] == "apply") {
                    return Err(format!("{name}: a surface revolve"));
                }
                let operation = match out["boolean"]["kind"].as_str().unwrap_or("") {
                    "new_body" => "new",
                    "apply" => match out["boolean"]["op"]["kind"].as_str().unwrap_or("") {
                        "cut" => "cut",
                        "join" => "join",
                        "intersect" => "intersect",
                        k => return Err(format!("{name}: a {k} revolve")),
                    },
                    other => return Err(format!("{name}: a revolve that {other}s")),
                };
                let mut new_name = body.to_string();
                let (mut merge, mut on) = (Vec::new(), vec![body.to_string()]);
                if operation == "new" {
                    if bodies >= 1 {
                        // (another body beside the first, while a later join takes it in)
                        if ONE_OF.with(|o| o.borrow().is_some()) && fam.is_empty() || HALF_ONLY.with(|h| h.get()) || extra.len() >= 8 && !c.iter().any(|x| x["command"] == "solid.pattern.rectangular") {
                            return Err(format!("{name}: a second body"));
                        }
                        new_name = format!("{body} ({})", bodies + 1);
                        if extra.is_empty() {
                            extra_from = Some((before, n0, name.clone()));
                        }
                        extra.push(new_name.clone());
                        whole_starts(&mut c);
                    }
                    made.push(new_name.clone());
                    bodies += 1;
                } else {
                    (merge, on) = acts_on(&out["boolean"]["targets"], operation, bodies, &made, &extra, body).ok_or_else(|| format!("{name}: a {operation} with {bodies} bodies to choose from"))?;
                }
                let sname = format!("{name} profile");
                // (regions picked by points draw every curve round them; by curves, the merged set)
                let pts = region_points(&d, v);
                let drawn: Vec<String> = DRAWN.with(|x| x.borrow().clone());
                let dr: Vec<&str> = drawn.iter().map(|s| s.as_str()).collect();
                let ids = sketch_cmds(&d, &mut c, sk, if pts.is_some() && !dr.is_empty() { &dr } else { &curves }, &sname, &name)?;
                // (Fusion turns the other way round its axis for a negative angle)
                let (dir, deg) = if deg < 0.0 { ([-ad[0], -ad[1], -ad[2]], -deg) } else { (ad, deg) };
                // (a whole turn about a line of its own sketch: that line, so that the profile's side on
                // the axis stays on it; else the axis unrounded, as a slight slope counts far out)
                let r12 = |x: f64| (x * 1e12).round() / 1e12 + 0.0;
                let own = v["axis"]["inputs"][0]["reference"]["value"]["picks"]["value"][0]["target"].as_object().filter(|t| t["kind"] == "sketch_entity" && deg > 360.0 - 1e-9).and_then(|t| t["value"].as_str()).and_then(|e| ids.get(e)).filter(|l| l.starts_with('l'));
                let axis = match own {
                    Some(l) => json!(l),
                    None => json!({"origin": ao.map(r9), "dir": dir.map(r12)}),
                };
                let mut p = json!({"sketch": sname, "axis": axis, "angle": r6(deg.min(360.0)), "operation": operation, "name": name});
                if symmetric {
                    p["direction"] = json!("symmetric");
                }
                // (each Fusion region by a point inside it; else by its curves)
                if let Some(pts) = pts {
                    p["profiles"] = json!(pts.iter().map(|q| json!({"point": q})).collect::<Vec<_>>());
                } else if let Some(pr) = profiles_param(&regions, &ids) {
                    p["profiles"] = pr;
                }
                if operation == "new" {
                    p["body_name"] = json!(new_name);
                } else if !merge.is_empty() || bodies != 1 || !started_in_pieces(&c) {
                    p["targets"] = json!(on.clone());
                }
                if operation == "join" {
                    p["touching"] = json!("one_body");
                }
                c.push(json!({"command": "solid.revolve", "params": p}));
                if !merge.is_empty() {
                    let stays = on[0].clone();
                    c.push(json!({"command": "solid.combine", "params": {"target": stays, "tools": merge, "operation": "join", "touching": "one_body", "name": format!("{name} (joins the bodies)")}}));
                    joined(&merge, &stays, &mut made, &mut extra, &mut bodies);
                    if extra.is_empty() {
                        extra_from = None;
                    }
                }
            }
            // a shell: the faces it opens, by a point on each face's surface
            // a thread on a cylindrical face, found again by a point halfway along it
            "thread" => {
                let v = &op["value"];
                if bodies == 0 {
                    return Err(format!("{name}: no body to thread"));
                }
                let sp = &v["spec"];
                let size = sp["standard"]["size"]["value"].as_str().ok_or(format!("{name}: a thread of no standard size"))?;
                let (designation, _) = crate::recognise::sc_size(size).ok_or(format!("{name}: a thread size SolidCraft doesn't read ({size})"))?;
                let length = match sp["length"]["kind"].as_str().unwrap_or("") {
                    "full" => None,
                    "blind" => Some(amount(&d, &sp["length"]["value"]).ok_or(format!("{name}: its length isn't known"))?),
                    other => return Err(format!("{name}: a thread length given as {other}")),
                };
                // (a modelled thread is made cosmetic, as the recogniser makes it: SolidCraft's own
                // groove isn't Fusion's, so the check allows for the grooves instead)
                let modeled = sp["modeled"]["value"] == true;
                let minor = sp["minor_diameter"]["value"].as_f64().map(|d| d / 2.0);
                let picks = v["face"]["picks"]["value"].as_array().ok_or(format!("{name}: no face"))?;
                for pk in picks {
                    let s = &pk["witness"]["surface"];
                    let (Some(o), Some(ax), Some(rf), Some(r)) = (v3(&s["origin"]), v3(&s["axis"]), v3(&s["ref_direction"]), s["radius"].as_f64()) else {
                        return Err(format!("{name}: a face that isn't a known cylinder"));
                    };
                    // (the face as the finished model has it; one a later step replaced, as a modelled
                    // thread replaces its own face, by the finished model's face on the same axis)
                    let fid = pk["resolved"][0]["value"].as_str().unwrap_or("");
                    let (t0, t1) = face_span(&d, fid, o, ax).or_else(|| coaxial_span(&d, o, ax, r)).ok_or(format!("{name}: its face's ends aren't known"))?;
                    let t = (t0 + t1) / 2.0;
                    let mi = minor.unwrap_or(r * 0.8).min(r);
                    let major = sp["major_diameter"]["value"].as_f64().map(|d| d / 2.0).unwrap_or(r).max(r);
                    // (Fusion's file may call a cosmetic thread modelled: the finished face tells.
                    // Fusion sizes a cosmetic thread's face to the thread, so it is drawn at that)
                    let plain = plain_radius(o, ax, t0, t1, mi, major);
                    let sized = plain.filter(|q| (q - r).abs() < 1e-4 || resize_circle(&mut c, o, ax, r, *q) || resize_turned(&mut c, o, ax, (t0, t1), r, *q));
                    let modeled = modeled && sized.is_none();
                    let r = sized.unwrap_or(r);
                    let pt = [o[0] + ax[0] * t + rf[0] * r, o[1] + ax[1] * t + rf[1] * r, o[2] + ax[2] * t + rf[2] * r];
                    let mut p = json!({"face": [r6(pt[0]), r6(pt[1]), r6(pt[2])], "designation": designation, "modeled": false, "name": name});
                    if modeled {
                        let cosmetic = plain.is_some();
                        let class = sp["standard"]["class"].as_str().filter(|c| !c.trim().is_empty()).map(|c| c.trim().to_string());
                        THREADS.with(|th| th.borrow_mut().push(ThreadAllowance { o, ax, r, minor: mi, major, name: name.to_string(), class, cosmetic, t0, t1 }));
                    }
                    if let Some(l) = length {
                        p["length"] = json!(r6(l.abs()));
                    }
                    if sp["hand"] == "left" {
                        p["hand"] = json!("left");
                    }
                    c.push(json!({"command": "solid.thread", "params": p}));
                }
                n += 1;
            }
            // bodies made apart, put together: a join of all there are, or a cut that uses up the
            // others (the first body goes on; which of a join's bodies does makes no difference).
            // Bodies that touch only along an edge are one in Fusion, and so kept one here
            "loft" => {
                n += 1;
                let v = &op["value"];
                let some = |k: &str| v[k].as_array().is_some_and(|a| !a.is_empty());
                if !v["start"].is_null() || !v["end"].is_null() {
                    return Err(format!("{name}: a loft to a point"));
                }
                if some("guides") || some("cross") || !v["spine"].is_null() {
                    return Err(format!("{name}: a loft along rails"));
                }
                if v["shape"]["closed"]["value"] == true {
                    return Err(format!("{name}: a loft closed into a ring"));
                }
                let out = &v["output"];
                if out["body"]["kind"] != "solid" {
                    return Err(format!("{name}: a surface loft"));
                }
                let operation = match out["boolean"]["kind"].as_str().unwrap_or("") {
                    "new_body" => "new",
                    "apply" => match out["boolean"]["op"]["kind"].as_str().unwrap_or("") {
                        "cut" => "cut",
                        "join" => "join",
                        "intersect" => "intersect",
                        k => return Err(format!("{name}: a {k} loft")),
                    },
                    other => return Err(format!("{name}: a loft that {other}s")),
                };
                // the sections first, on the bodies as they are
                let secs = v["sections"].as_array().filter(|a| a.len() > 1).ok_or(format!("{name}: a loft without its sections"))?;
                // (Fusion lofts the outsides alone when the outlines don't all have holes)
                let forms: Vec<Value> = secs.iter().map(|s| one_outline(&s["form"])).collect();
                let region = |f: &Value| f["picks"]["value"][0]["target"]["value"]["region"].clone();
                let solid_one = forms.iter().map(region).any(|r| r.is_object() && r["holes"].as_array().is_none_or(|h| h.is_empty()));
                let mut draw: Vec<Value> = Vec::new();
                let mut sections: Vec<Value> = Vec::new();
                for (k, sec) in secs.iter().enumerate() {
                    if !sec["condition"].is_null() || sec["form"]["kind"] != "profile" {
                        return Err(format!("{name}: a loft section the replay can't give yet"));
                    }
                    if let Some(q) = loft_face(cadir, &sec["form"]) {
                        let mut f = json!({"face": q.map(r6)});
                        if bodies == 1 {
                            f["body"] = json!(body);
                        }
                        sections.push(f);
                        continue;
                    }
                    let mut one = json!({"profile": forms[k]});
                    if solid_one && region(&forms[k])["holes"].is_array() {
                        one["profile"]["picks"]["value"][0]["target"]["value"]["region"]["holes"] = json!([]);
                    }
                    let (sk, curves, regions) = profile_curves(&d, &one, &name)?;
                    let sname = format!("{name} section {}", k + 1);
                    let pts = region_points(&d, &one);
                    let ids = sketch_cmds(&d, &mut draw, sk, &curves, &sname, &name)?;
                    trim_lines(&mut draw, &one, &ids);
                    let mut f = json!({"sketch": sname});
                    if let Some(pts) = pts.filter(|p| p.len() == 1) {
                        f["profiles"] = json!([{"point": pts[0]}]);
                    } else if let Some(pr) = profiles_param(&regions, &ids) {
                        f["profiles"] = pr;
                    }
                    sections.push(f);
                }
                let mut new_name = body.to_string();
                let (mut merge, mut on) = (Vec::new(), vec![body.to_string()]);
                if operation == "new" {
                    if bodies >= 1 {
                        // (another body beside the first, while a later join takes it in)
                        if ONE_OF.with(|o| o.borrow().is_some()) && fam.is_empty() || HALF_ONLY.with(|h| h.get()) || extra.len() >= 8 && !c.iter().any(|x| x["command"] == "solid.pattern.rectangular") {
                            return Err(format!("{name}: a second body"));
                        }
                        new_name = format!("{body} ({})", bodies + 1);
                        if extra.is_empty() {
                            extra_from = Some((before, n0, name.clone()));
                        }
                        extra.push(new_name.clone());
                        whole_starts(&mut c);
                    }
                    made.push(new_name.clone());
                    bodies += 1;
                } else {
                    (merge, on) = acts_on(&out["boolean"]["targets"], operation, bodies, &made, &extra, body).ok_or_else(|| format!("{name}: a {operation} with {bodies} bodies to choose from"))?;
                }
                c.extend(draw);
                let mut p = json!({"sections": sections, "operation": operation, "name": name});
                if operation == "new" {
                    p["body_name"] = json!(new_name);
                } else if !merge.is_empty() || bodies != 1 || !started_in_pieces(&c) {
                    p["targets"] = json!(on);
                }
                if operation == "join" {
                    p["touching"] = json!("one_body");
                }
                c.push(json!({"command": "solid.loft", "params": p}));
                if !merge.is_empty() {
                    let stays = on[0].clone();
                    c.push(json!({"command": "solid.combine", "params": {"target": stays, "tools": merge, "operation": "join", "touching": "one_body", "name": format!("{name} (joins the bodies)")}}));
                    joined(&merge, &stays, &mut made, &mut extra, &mut bodies);
                    if extra.is_empty() {
                        extra_from = None;
                    }
                }
            }
            // a profile carried along a path of one sketch's curves, all the way
            "sweep" => {
                n += 1;
                let v = &op["value"];
                let some = |k: &str| v[k].as_array().is_some_and(|a| !a.is_empty()) || v[k].as_object().is_some_and(|a| !a.is_empty());
                if some("guides") || some("limits") {
                    return Err(format!("{name}: a sweep along rails"));
                }
                // (a turn or a taper along the way isn't given yet)
                if v["controls"].as_object().is_some_and(|c| c.keys().any(|k| k != "orientation")) {
                    return Err(format!("{name}: a sweep that turns or tapers"));
                }
                let parallel = match v["controls"]["orientation"]["kind"].as_str() {
                    None | Some("follow_path") => false,
                    Some("parallel") => true,
                    Some(k) => return Err(format!("{name}: a sweep held {k}")),
                };
                // (all the way from the profile, or all of it backwards when the path ends there)
                let part = |k: &str| amount(&d, &v["extent"][k]);
                let whole_way = part("along").is_none_or(|t| (t - 1.0).abs() < 1e-9) || part("along").is_some_and(|t| t.abs() < 1e-9) && part("against").is_some_and(|t| (t - 1.0).abs() < 1e-9);
                if !whole_way {
                    return Err(format!("{name}: a sweep part of the way"));
                }
                let out = &v["output"];
                if out["body"]["kind"] != "solid" {
                    return Err(format!("{name}: a surface sweep"));
                }
                let operation = match out["boolean"]["kind"].as_str().unwrap_or("") {
                    "new_body" => "new",
                    "apply" => match out["boolean"]["op"]["kind"].as_str().unwrap_or("") {
                        "cut" => "cut",
                        "join" => "join",
                        "intersect" => "intersect",
                        k => return Err(format!("{name}: a {k} sweep")),
                    },
                    other => return Err(format!("{name}: a sweep that {other}s")),
                };
                if v["section"]["kind"] != "profile" {
                    return Err(format!("{name}: a sweep section the replay can't give yet"));
                }
                let mut draw: Vec<Value> = Vec::new();
                let one = json!({"profile": v["section"]});
                let (sk, curves, regions) = profile_curves(&d, &one, &name)?;
                let sname = format!("{name} profile");
                let pts = region_points(&d, &one);
                let drawn: Vec<String> = DRAWN.with(|x| x.borrow().clone());
                let dr: Vec<&str> = drawn.iter().map(|s| s.as_str()).collect();
                let ids = sketch_cmds(&d, &mut draw, sk, if pts.is_some() && !dr.is_empty() { &dr } else { &curves }, &sname, &name)?;
                let picked = match pts {
                    Some(pts) => Some(json!(pts.iter().map(|q| json!({"point": q})).collect::<Vec<_>>())),
                    None => profiles_param(&regions, &ids),
                };
                // the path, in the order Fusion's file gives it
                let mut way: Vec<&str> = Vec::new();
                for pk in v["path"]["picks"]["value"].as_array().ok_or(format!("{name}: no path"))? {
                    let e = pk["target"]["value"].as_str().filter(|e| pk["target"]["kind"] == "sketch_entity" && d.entities.contains_key(e)).ok_or(format!("{name}: a path that isn't a sketch's curves"))?;
                    way.push(e);
                }
                let psk = way.first().and_then(|e| d.entities[e]["sketch"].as_str()).ok_or(format!("{name}: no path"))?;
                if way.iter().any(|e| d.entities[e]["sketch"].as_str() != Some(psk)) {
                    return Err(format!("{name}: a path over two sketches"));
                }
                let pname = format!("{name} path");
                let pids = sketch_cmds(&d, &mut draw, psk, &way, &pname, &name)?;
                let along: Vec<String> = way.iter().filter_map(|e| pids.get(*e).cloned()).collect();
                let mut new_name = body.to_string();
                let (mut merge, mut on) = (Vec::new(), vec![body.to_string()]);
                if operation == "new" {
                    if bodies >= 1 {
                        // (another body beside the first, while a later join takes it in)
                        if ONE_OF.with(|o| o.borrow().is_some()) && fam.is_empty() || HALF_ONLY.with(|h| h.get()) || extra.len() >= 8 && !c.iter().any(|x| x["command"] == "solid.pattern.rectangular") {
                            return Err(format!("{name}: a second body"));
                        }
                        new_name = format!("{body} ({})", bodies + 1);
                        if extra.is_empty() {
                            extra_from = Some((before, n0, name.clone()));
                        }
                        extra.push(new_name.clone());
                        whole_starts(&mut c);
                    }
                    made.push(new_name.clone());
                    bodies += 1;
                } else {
                    (merge, on) = acts_on(&out["boolean"]["targets"], operation, bodies, &made, &extra, body).ok_or_else(|| format!("{name}: a {operation} with {bodies} bodies to choose from"))?;
                }
                // (a sharp bend's inside, which SolidCraft's sweep leaves a small step at)
                let holes = regions.iter().flatten().any(|(_, h)| !h.is_empty());
                let bends = match draw.iter().rposition(|x| x["command"] == "sketch.create") {
                    Some(k) if operation == "new" && !parallel && !holes => crate::bends::mend(&draw[..k], &draw[k..], &new_name, &name),
                    _ => Vec::new(),
                };
                c.extend(draw);
                let mut p = json!({"sketch": sname, "path_sketch": pname, "path": along, "operation": operation, "name": name});
                if let Some(pr) = picked {
                    p["profiles"] = pr;
                }
                if parallel {
                    p["orientation"] = json!("parallel");
                }
                if operation == "new" {
                    p["body_name"] = json!(new_name);
                } else if !merge.is_empty() || bodies != 1 || !started_in_pieces(&c) {
                    p["targets"] = json!(on);
                }
                if operation == "join" {
                    p["touching"] = json!("one_body");
                }
                c.push(json!({"command": "solid.sweep", "params": p}));
                c.extend(bends);
                if !merge.is_empty() {
                    let stays = on[0].clone();
                    c.push(json!({"command": "solid.combine", "params": {"target": stays, "tools": merge, "operation": "join", "touching": "one_body", "name": format!("{name} (joins the bodies)")}}));
                    joined(&merge, &stays, &mut made, &mut extra, &mut bodies);
                    if extra.is_empty() {
                        extra_from = None;
                    }
                }
            }
            "combine" => {
                let v = &op["value"];
                let k = v["op"]["kind"].as_str().unwrap_or("");
                if !matches!(k, "join" | "cut") || v["tools_after"] != "consumed" || !v["new_component"].is_null() {
                    return Err(format!("{name}: a combine the replay can't make yet"));
                }
                let target = live_body(&v["target"], &made, &extra, body).ok_or(format!("{name}: its target isn't known"))?;
                let picks = v["tools"]["picks"]["value"].as_array().ok_or(format!("{name}: its tools aren't known"))?;
                let mut all = vec![target.clone()];
                for pk in picks {
                    let t = body_named(pk, &made, &extra, body).filter(|t| *t != target).ok_or(format!("{name}: a tool that isn't known"))?;
                    // (Fusion may list one tool twice)
                    if !all.contains(&t) {
                        all.push(t);
                    }
                }
                // (the first body used up as a tool of the one that goes on, which takes its name)
                let mut target = target;
                if k == "cut" && target != body && all.len() == bodies && all.iter().any(|b| b == body) {
                    c.iter_mut().for_each(|x| swap_names(&mut x["params"], &target, body));
                    let swap = |b: &mut String| {
                        if *b == target {
                            *b = body.to_string();
                        } else if b == body {
                            *b = target.clone();
                        }
                    };
                    all.iter_mut().for_each(swap);
                    made.iter_mut().for_each(swap);
                    target = body.to_string();
                }
                // (the first body goes on when it is one of a join's; else the target does)
                let stays = if k == "join" && all.iter().any(|b| b == body) { body.to_string() } else { target.clone() };
                if all.len() < 2 || all.len() > bodies || (stays != body && all.iter().any(|b| b == body)) {
                    return Err(format!("{name}: a {k} of {} bodies of {bodies}", all.len()));
                }
                n += 1;
                let tools: Vec<String> = all.iter().filter(|b| **b != stays).cloned().collect();
                c.push(json!({"command": "solid.combine", "params": {"target": stays, "tools": tools, "operation": k, "touching": "one_body", "name": name}}));
                joined(&tools, &stays, &mut made, &mut extra, &mut bodies);
                if extra.is_empty() {
                    extra_from = None;
                }
            }
            // faces moved along their normals, each picked by a point where it lay before the step
            "offset" => {
                let v = &op["value"];
                if bodies == 0 {
                    return Err(format!("{name}: an offset with {bodies} bodies"));
                }
                if v["result"]["kind"] != "move" {
                    return Err(format!("{name}: an offset that makes a {}", v["result"]["kind"]));
                }
                let sets = v["sets"].as_array().filter(|s| !s.is_empty()).ok_or(format!("{name}: no faces"))?;
                for set in sets {
                    let dist = amount(&d, &set["distance"]).ok_or(format!("{name}: its distance isn't known"))?;
                    let mut faces: Vec<Value> = Vec::new();
                    let picks = set["faces"]["picks"]["value"].as_array().map(|a| a.as_slice()).unwrap_or_default();
                    let told = if picks.iter().any(|p| p["resolved"][0].is_null()) && sets.len() == 1 { moved_faces(cadir, &d, id, dist, picks.len()) } else { None };
                    for q in told.iter().flatten() {
                        faces.push(json!(q.map(r6)));
                    }
                    for pk in picks.iter().filter(|_| told.is_none()) {
                        let fid = pk["resolved"][0]["value"].as_str().filter(|_| pk["resolved"][0]["kind"] == "face").ok_or(format!("{name}: a face that isn't known"))?;
                        let Some((q, m)) = finished_face_point(&d, fid) else {
                            // (used up by a later step: where the history has it)
                            if let Some(q) = picked_face(cadir, pk) {
                                faces.push(json!(q.map(r6)));
                                continue;
                            }
                            if let Some(q) = round_step(cadir, &d, id).and_then(|(b, _)| inside_state(&b, pk, fid)) {
                                faces.push(json!(q.map(r6)));
                                continue;
                            }
                            let lost = offset_by_distance(&c, dist).filter(|p| !faces.contains(p));
                            faces.push(lost.ok_or(format!("{name}: a face the finished part doesn't have"))?);
                            continue;
                        };
                        // (the finished part has it where this step and any after it left it)
                        let back = moved_from(&d, id, fid).ok_or(format!("{name}: a later offset of its face isn't known"))?;
                        faces.push(json!([0, 1, 2].map(|k| r6(q[k] - m[k] * back))));
                    }
                    if faces.is_empty() {
                        return Err(format!("{name}: no faces"));
                    }
                    c.push(json!({"command": "solid.offset_face", "params": {"faces": faces, "distance": r6(dist), "name": name}}));
                    on_the_one(&mut c, bodies, body);
                }
                n += 1;
            }
            "shell" => {
                let v = &op["value"];
                if bodies == 0 {
                    return Err(format!("{name}: no body to shell"));
                }
                let mut faces: Vec<Value> = Vec::new();
                for sd in v["removed"]["picks"]["value"].as_array().into_iter().flatten() {
                    let srf = &sd["witness"]["surface"];
                    // (the plane's own origin may lie on the face's edge, or beside another face: well
                    // inside what the finished part has left of the face, its rim)
                    let inside = || on_flat(v3(&srf["origin"])?, v3(&srf["normal"])?);
                    let pt = v3(&sd["witness"]["point"]).or_else(inside).or_else(|| picked_face(cadir, sd)).or_else(|| v3(&srf["origin"])).ok_or(format!("{name}: a face without a point on it"))?;
                    faces.push(json!([r6(pt[0]), r6(pt[1]), r6(pt[2])]));
                }
                let th = &v["thickness"];
                if th["kind"] != "one_side" {
                    return Err(format!("{name}: a shell of {} thickness", th["kind"]));
                }
                let t = amount(&d, &th["value"]["value"]).ok_or(format!("{name}: its thickness isn't known"))?;
                let side = match th["value"]["side"]["kind"].as_str().unwrap_or("inside") {
                    "outside" => "outside",
                    "both" | "center" => "both",
                    _ => "inside",
                };
                c.push(json!({"command": "solid.shell", "params": {"faces": faces, "thickness": r6(t.abs()), "direction": side, "name": name}}));
                on_the_one(&mut c, bodies, body);
            }
            // the body made larger or smaller about a point
            "transform_bodies" if op["value"]["transformation"]["steps"][0]["kind"] == "scale" || bodies != 1 || !extra.is_empty() => {
                let v = &op["value"];
                let steps = v["transformation"]["steps"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
                let (1, "scale", "move", 1) = (steps.len(), steps.first().and_then(|t| t["kind"].as_str()).unwrap_or(""), v["mode"]["kind"].as_str().unwrap_or(""), bodies) else {
                    return Err(format!("{name}: a transform_bodies step the replay can't make yet"));
                };
                let t = &steps[0]["value"];
                let o = v3(&t["center"]["resolved"]).ok_or(format!("{name}: its centre isn't known"))?;
                let f = &t["factors"];
                let mut p = json!({"bodies": [body], "origin": o.map(r6), "name": name});
                if f["kind"] == "uniform" {
                    p["factor"] = json!(amount(&d, &f["value"]).filter(|k| *k > 1e-9).ok_or(format!("{name}: its factor isn't known"))?);
                } else {
                    return Err(format!("{name}: a scale by different factors"));
                }
                n += 1;
                c.push(json!({"command": "solid.scale", "params": p}));
            }
            // faces taken off, the faces round them run on to close the gap
            "delete_faces" => {
                let v = &op["value"];
                if bodies == 0 || v["heal"]["kind"] != "extend" {
                    return Err(format!("{name}: a delete_faces step the replay can't make yet"));
                }
                // (an earlier round's own face taken off, which leaves its edge sharp again: that
                // edge left out of the round instead)
                let picks = v["faces"]["picks"]["value"].as_array().cloned().unwrap_or_default();
                let mut undone = c.clone();
                let mut all = !picks.is_empty();
                for sd in &picks {
                    let f = &sd["witness"]["surface"];
                    let hit = (f["kind"] == "cylinder").then(|| Some((v3(&f["origin"])?, v3(&f["axis"])?, f["radius"].as_f64()?))).flatten().and_then(|(o, a, r)| {
                        let mut best: Option<(f64, usize, usize)> = None;
                        for (k, x) in undone.iter().enumerate() {
                            if x["command"] != "solid.fillet" || x["params"]["radius"].as_f64().is_none_or(|q| (q - r).abs() > 1e-4) {
                                continue;
                            }
                            for (m, e) in x["params"]["edges"].as_array().into_iter().flatten().enumerate() {
                                let Some(e) = (0..3).map(|t| e[t].as_f64()).collect::<Option<Vec<f64>>>() else { continue };
                                let d = [e[0] - o[0], e[1] - o[1], e[2] - o[2]];
                                let t = d[0] * a[0] + d[1] * a[1] + d[2] * a[2];
                                let off = (0..3).map(|q| (d[q] - t * a[q]).powi(2)).sum::<f64>().sqrt();
                                // (a square corner is r√2 from the round's axis)
                                let miss = (off - r * std::f64::consts::SQRT_2).abs();
                                if off > r && miss < 0.6 * r && best.is_none_or(|b| miss < b.0) {
                                    best = Some((miss, k, m));
                                }
                            }
                        }
                        best
                    });
                    let Some((_, k, m)) = hit else {
                        all = false;
                        break;
                    };
                    let left = undone[k]["params"]["edges"].as_array_mut().map_or(0, |e| {
                        e.remove(m);
                        e.len()
                    });
                    if left == 0 {
                        undone.remove(k);
                    }
                }
                if all {
                    c = undone;
                    return Ok(());
                }
                let mut faces: Vec<Value> = Vec::new();
                let picks = v["faces"]["picks"]["value"].as_array().map(|a| a.as_slice()).unwrap_or_default();
                let told = if picks.iter().any(|p| p["resolved"][0].is_null()) { deleted_faces(cadir, &d, id, picks) } else { None };
                for q in told.iter().flatten() {
                    faces.push(json!(q.map(r6)));
                }
                for sd in picks.iter().filter(|_| told.is_none()) {
                    let pt = v3(&sd["witness"]["point"]).or_else(|| v3(&sd["witness"]["surface"]["origin"]).filter(|_| sd["witness"]["surface"]["kind"] == "plane")).or_else(|| picked_face(cadir, sd)).ok_or(format!("{name}: a face without a point on it"))?;
                    faces.push(json!(pt.map(r6)));
                }
                if faces.is_empty() {
                    return Err(format!("{name}: no faces to delete"));
                }
                n += 1;
                c.push(json!({"command": "face.delete", "params": {"faces": faces}}));
                on_the_one(&mut c, bodies, body);
            }
            // rounds and chamfers: on the edges Fusion picked, found again by a point on each
            "fillet" | "chamfer" => {
                let fillet = op["kind"] == "fillet";
                let v = &op["value"];
                if bodies == 0 {
                    return Err(format!("{name}: no body to round"));
                }
                if fillet && v["controls"]["corner_style"]["kind"].as_str().is_some_and(|k| k != "rolling_ball") {
                    return Err(format!("{name}: corners other than rolling ball"));
                }
                for set in v["sets"].as_array().ok_or(format!("{name}: no edges"))? {
                    // (a chamfer's set comes with its edges and no kind)
                    if set["kind"] != "edges" && !(set["kind"].is_null() && set["edges"].is_object()) {
                        return Err(format!("{name}: a {} set", set["kind"]));
                    }
                    let mut edges: Vec<Value> = Vec::new();
                    // (edges listed one by one, each with a point on it)
                    if set["edges"]["picks"]["kind"] == "named" {
                        let picks = set["edges"]["picks"]["value"].as_array().map(|a| a.as_slice()).unwrap_or_default();
                        let (pts, tw) = edge_points(cadir, picks);
                        twins.extend(tw);
                        for w in pts {
                            let w = w.ok_or(format!("{name}: an edge without a point on it"))?;
                            let w = json!([r6(w[0]), r6(w[1]), r6(w[2])]);
                            if !edges.contains(&w) {
                                edges.push(w);
                            }
                        }
                    }
                    let terms = if set["edges"]["picks"]["kind"] == "named" { Vec::new() } else {
                        set["edges"]["picks"]["value"]["terms"].as_array().cloned().ok_or(format!("{name}: edges given another way"))?
                    };
                    // (a seed cadmpeg couldn't place on its own: the set's resolved
                    // edges carry the points instead)
                    let bare = terms.iter().flat_map(|t| t["seeds"].as_array().into_iter().flatten()).any(|sd| v3(&sd["witness"]["point"]).is_none());
                    let resolved: Vec<[f64; 3]> = set["edges"]["picks"]["value"]["resolved"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|r| v3(&r["witness"]["point"]))
                        .collect();
                    if bare && !resolved.is_empty() {
                        for w in &resolved {
                            edges.push(json!([r6(w[0]), r6(w[1]), r6(w[2])]));
                        }
                        // (more picked than cadmpeg could place: the rest from the rounds of
                        // this radius on the finished part, when exactly that many are left)
                        let picked: usize = terms.iter().map(|t| t["seeds"].as_array().map_or(0, |s| s.len())).sum();
                        let r = if fillet && set["section"]["size"]["kind"] == "radius" { amount(&d, &set["section"]["size"]["value"]) } else { None };
                        if let (true, Some(r)) = (picked > resolved.len(), r) {
                            let rest = rounded_edges(r.abs(), &resolved);
                            if rest.len() == picked - resolved.len() {
                                edges.extend(rest.iter().map(|w| json!([r6(w[0]), r6(w[1]), r6(w[2])])));
                            }
                        }
                    }
                    // (none placed: every round of this radius on the finished part; those that
                    // are other rounds' are left out when their turn comes, see mend_rounds)
                    let mut found = false;
                    // (not when the design's history places every one of them: the finished part may
                    // hold more such rounds, as a half mirrored later does)
                    let told = bare && resolved.is_empty() && terms.iter().all(|t| edge_points(cadir, t["seeds"].as_array().map(|a| a.as_slice()).unwrap_or_default()).0.iter().all(|p| p.is_some()));
                    if bare && !told && resolved.is_empty() && fillet && set["section"]["size"]["kind"] == "radius" {
                        if let (Some(r), Some(b)) = (amount(&d, &set["section"]["size"]["value"]), SHAPE.with(|x| x.borrow().clone())) {
                            for fl in crate::recognise::edge_fillets(&b).iter().filter(|fl| (fl.r - r.abs()).abs() < 1e-3) {
                                edges.push(json!([r6(fl.at[0]), r6(fl.at[1]), r6(fl.at[2])]));
                                found = true;
                            }
                        }
                    }
                    for t in terms.iter().filter(|_| !(found || bare && !resolved.is_empty())) {
                        // (an operand group: its edges, each with a point on it)
                        if t["rule"]["kind"] != "explicit" && t["rule"]["value"] != "f3d:operand_group" {
                            return Err(format!("{name}: edges chosen by a {} rule", t["rule"]["kind"]));
                        }
                        // (seeds chained by tangency: those cadmpeg gives a point for find the
                        // chain, which SolidCraft's round follows as Fusion's does; the check
                        // catches a chain that isn't the same)
                        let chained = t["propagation"]["kind"] == "connected";
                        let placed = t["seeds"].as_array().into_iter().flatten().any(|sd| v3(&sd["witness"]["point"]).is_some());
                        let (pts, tw) = edge_points(cadir, t["seeds"].as_array().map(|a| a.as_slice()).unwrap_or_default());
                        twins.extend(tw);
                        for (k, w) in pts.into_iter().enumerate() {
                            let w = match w.or_else(|| edge_gone(cadir, &d, id, &t["seeds"][k])) {
                                Some(w) => w,
                                None if chained && placed => continue,
                                None => return Err(format!("{name}: an edge without a point on it")),
                            };
                            let w = json!([r6(w[0]), r6(w[1]), r6(w[2])]);
                            if !edges.contains(&w) {
                                edges.push(w);
                            }
                        }
                    }
                    if edges.is_empty() {
                        return Err(format!("{name}: no edges"));
                    }
                    // (edges the step rounded that those picked don't lead to, across a notch)
                    if let (true, Some(r)) = (fillet && !found && v["sets"].as_array().is_some_and(|s| s.len() == 1), if set["section"]["size"]["kind"] == "radius" { amount(&d, &set["section"]["size"]["value"]) } else { None }) {
                        let at: Vec<V3> = edges.iter().filter_map(|e| Some([e[0].as_f64()?, e[1].as_f64()?, e[2].as_f64()?])).collect();
                        for w in also_rounded(cadir, &d, id, r.abs(), &at) {
                            edges.push(json!(w.map(r6)));
                        }
                    }
                    // (after a split: edges of the half not kept)
                    if let Some((o, a)) = kept_side {
                        edges.retain(|e| (0..3).map(|k| (e[k].as_f64().unwrap_or(0.0) - o[k]) * a[k]).sum::<f64>() > -1e-3);
                        if edges.is_empty() {
                            continue;
                        }
                    }
                    let sec = if fillet { &set["section"] } else { set };
                    let size = &sec["size"];
                    let p = if fillet {
                        if size["kind"] != "radius" || sec["profile"]["kind"].as_str().is_some_and(|k| k != "circular") {
                            return Err(format!("{name}: a round that isn't circular of one radius"));
                        }
                        let r = amount(&d, &size["value"]).ok_or(format!("{name}: its radius isn't known"))?;
                        json!({"edges": edges, "radius": r6(r.abs()), "tangent_chain": true, "name": name})
                    } else {
                        // (a distance and 45 degrees is the same distance on both sides)
                        let even = size["kind"] == "distance_angle" && amount(&d, &size["value"]["angle"]).is_some_and(|a| (a - std::f64::consts::FRAC_PI_4).abs() < 1e-6);
                        if size["kind"] != "distance" && !even {
                            return Err(format!("{name}: a chamfer of {}", size["kind"]));
                        }
                        let a = amount(&d, if even { &size["value"]["distance"] } else { &size["value"] }).ok_or(format!("{name}: its distance isn't known"))?;
                        json!({"edges": edges, "distance": r6(a.abs()), "tangent_chain": true, "name": name})
                    };
                    c.push(json!({"command": if fillet { "solid.fillet" } else { "solid.chamfer" }, "params": p}));
                    on_the_one(&mut c, bodies, body);
                }
            }
            // a pattern's features turned round an axis
            "pattern" if op["value"]["layout"]["kind"] == "circular" && op["value"]["seeds"]["kind"] == "features" => {
                let v = &op["value"];
                if bodies != 1 {
                    return Err(format!("{name}: a pattern with {bodies} bodies"));
                }
                let seeds = seed_features(&d, &c, v, &name)?;
                let l = &v["layout"]["value"];
                let ax = &l["axis"]["resolved"];
                let (Some(ao), Some(ad)) = (v3(&ax["origin"]), v3(&ax["direction"])) else { return Err(format!("{name}: its axis isn't known")) };
                let sp = &l["angular"]["spacing"];
                if sp["kind"] != "span" || !(l["angular"]["sides"]["kind"].is_null() || l["angular"]["sides"]["kind"] == "one") {
                    return Err(format!("{name}: a pattern spaced as {}", sp["kind"]));
                }
                let count = amount(&d, &sp["value"]["count"]).ok_or(format!("{name}: its count isn't known"))?.round();
                let span = amount(&d, &sp["value"]["span"]).ok_or(format!("{name}: its angle isn't known"))?.to_degrees();
                if count < 1.0 || span.abs() < 1e-6 {
                    return Err(format!("{name}: no copies"));
                }
                let (dir, span) = if span < 0.0 { ([-ad[0], -ad[1], -ad[2]], -span) } else { (ad, span) };
                n += 1;
                c.push(json!({"command": "solid.pattern.circular", "params": {"features": seeds, "axis": {"origin": [r6(ao[0]), r6(ao[1]), r6(ao[2])], "dir": [r6(dir[0]), r6(dir[1]), r6(dir[2])]}, "count": count as i64, "angle": r6(span.min(360.0)), "name": name}}));
            }
            // a split into two pattern halves across a plane: the half shown in Fusion kept
            "split" => {
                let v = &op["value"];
                let m = &v["mode"];
                let keep = SPLIT_KEEP.with(|k| k.borrow().clone()).or_else(|| cut_from.is_some().then(|| ONE_OF.with(|o| o.borrow().as_ref().map(|x| x.1.clone()))).flatten()).or_else(|| one_shown(cadir)).ok_or(format!("{name}: a split step the replay can't make yet"))?;
                // (a plane the file doesn't give: where the two pieces meet)
                let met = if m["tools"]["kind"] == "geometry" && pieces.contains(&keep.as_str()) { meeting_plane(&d, pieces[0], pieces[1]) } else { None };
                if bodies != 1 || m["kind"] != "by_tools" || m["tools"]["kind"] != "plane" && met.is_none() || m["kept"]["kind"] != "all" {
                    return Err(format!("{name}: a split the replay can't make yet"));
                }
                let (po, pn) = met.or_else(|| split_plane(&d, &m["tools"])).ok_or(format!("{name}: its plane isn't known"))?;
                let bx = d.boxes.get(keep.as_str()).ok_or(format!("{name}: the half kept isn't known"))?;
                let ctr = [(bx[0] + bx[3]) / 2.0, (bx[1] + bx[4]) / 2.0, (bx[2] + bx[5]) / 2.0];
                let side = (ctr[0] - po[0]) * pn[0] + (ctr[1] - po[1]) * pn[1] + (ctr[2] - po[2]) * pn[2];
                if side.abs() < 1e-6 {
                    return Err(format!("{name}: the half kept straddles its plane"));
                }
                n += 1;
                let cut = json!({"command": "solid.split_body", "params": {"body": body, "trim_planes": [{"origin": [r6(po[0]), r6(po[1]), r6(po[2])], "normal": [r6(pn[0]), r6(pn[1]), r6(pn[2])]}], "trim_piece": {"sides": [side > 0.0]}, "name": name}});
                let a = if side > 0.0 { pn } else { [-pn[0], -pn[1], -pn[2]] };
                split_then_round(&mut c, cut, po, a, &twins);
                kept_half = Some(keep);
                kept_side = Some((po, a));
            }
            // (other bodies taken away, never this one, which the finished design has)
            "delete_bodies" if extra.is_empty() && op["value"]["retain"] == "delete_selected" && {
                let own = kept_half.clone().or_else(|| ONE_OF.with(|o| o.borrow().as_ref().map(|x| x.1.clone())));
                let gone: Vec<&str> = op["value"]["bodies"]["picks"]["value"].as_array().into_iter().flatten().filter_map(|p| p["resolved"][0]["value"].as_str()).collect();
                own.is_some_and(|o| !gone.is_empty() && !gone.contains(&o.as_str()))
            } => {}
            // (the only body so far taken away, before the one the finished design has is started)
            "delete_bodies" if bodies == 1 && extra.is_empty() && kept_half.is_none() && ONE_OF.with(|o| o.borrow().is_none()) && op["value"]["retain"] == "delete_selected" && {
                let gone: Vec<&str> = op["value"]["bodies"]["picks"]["value"].as_array().into_iter().flatten().filter_map(|p| p["resolved"][0]["value"].as_str()).collect();
                let kept: Vec<&str> = d.geom["bodies"].as_array().into_iter().flatten().filter(|b| b["kind"] == "solid" && b["visible"] != false).filter_map(|b| b["id"].as_str()).collect();
                !gone.is_empty() && gone.iter().all(|g| !kept.contains(g))
            } => {
                c.clear();
                n = 0;
                bodies = 0;
            }
            // a body moved or turned as a whole
            "transform_bodies" if op["value"]["mode"]["kind"] == "move" && bodies == 1 && extra.is_empty() => {
                let rows: Vec<Vec<f64>> = op["value"]["transformation"]["resolved"].as_array().into_iter().flatten().map(|r| r.as_array().into_iter().flatten().filter_map(|x| x.as_f64()).collect()).collect();
                if rows.len() < 3 || rows.iter().take(3).any(|r| r.len() != 4) {
                    return Err(format!("{name}: a move that isn't known"));
                }
                let col = |k: usize| [rows[0][k], rows[1][k], rows[2][k]];
                let rigid = (0..3).all(|i| (0..3).all(|j| (dot(col(i), col(j)) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-7));
                let (u, v, w) = (col(0), col(1), col(2));
                let hand = dot([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], w);
                if !rigid || hand < 0.0 {
                    return Err(format!("{name}: a move that isn't rigid"));
                }
                let turned = (0..3).any(|i| (rows[i][i] - 1.0).abs() > 1e-9);
                let by = col(3);
                if turned || by.iter().any(|x| x.abs() > 1e-6) {
                    n += 1;
                    c.push(if turned {
                        json!({"command": "solid.move", "params": {"bodies": [body], "matrix": rows[..3], "tolerance": 1e-6, "name": name}})
                    } else {
                        json!({"command": "solid.move", "params": {"bodies": [body], "translate": by.map(r6), "name": name}})
                    });
                }
            }
            // a pattern's features mirrored across a plane
            // copies in a row, or rows of them: of features, or of one body as bodies beside it
            "pattern" if op["value"]["layout"]["kind"] == "linear" && matches!(op["value"]["seeds"]["kind"].as_str(), Some("features" | "bodies")) => {
                let v = &op["value"];
                if v["instances"]["value"].as_array().is_some_and(|a| !a.is_empty()) {
                    return Err(format!("{name}: a pattern with copies left out"));
                }
                let mut p = json!({"name": name});
                let mut copies = 1usize;
                let mut k = 0;
                for row in ["first", "second"].map(|w| &v["layout"]["value"][w]).into_iter().filter(|r| !r.is_null()) {
                    let sp = &row["run"]["spacing"];
                    if !(row["run"]["sides"].is_null() || row["run"]["sides"]["kind"] == "one") || row["run"]["increments"].as_array().is_some_and(|a| !a.is_empty()) {
                        return Err(format!("{name}: a pattern both ways, or with uneven steps"));
                    }
                    let count = amount(&d, &sp["value"]["count"]).ok_or(format!("{name}: its count isn't known"))?.round();
                    if count < 2.0 {
                        continue;
                    }
                    let step = match sp["kind"].as_str() {
                        Some("pitch") => amount(&d, &sp["value"]["pitch"]),
                        Some("span") => amount(&d, &sp["value"]["span"]).map(|s| s / (count - 1.0)),
                        _ => None,
                    }
                    .filter(|s| s.abs() > 1e-6)
                    .ok_or(format!("{name}: its spacing isn't known"))?;
                    let dir = v3(&row["direction"]["resolved"]).ok_or(format!("{name}: its direction isn't known"))?;
                    k += 1;
                    copies *= count as usize;
                    p[format!("dir{k}")] = json!(dir.map(|x| r6(x * step.signum())));
                    p[format!("count{k}")] = json!(count as i64);
                    p[format!("spacing{k}")] = json!(r6(step.abs()));
                }
                if copies > 400 {
                    return Err(format!("{name}: a pattern of {copies} copies"));
                }
                if copies > 1 {
                    if v["seeds"]["kind"] == "features" {
                        if bodies != 1 {
                            return Err(format!("{name}: a pattern with {bodies} bodies"));
                        }
                        p["features"] = json!(seed_features(&d, &c, v, &name)?);
                    } else {
                        if ONE_OF.with(|o| o.borrow().is_some()) && fam.is_empty() || HALF_ONLY.with(|h| h.get()) {
                            return Err(format!("{name}: a pattern of bodies"));
                        }
                        let seed = live_body(&v["seeds"]["bodies"], &made, &extra, body).ok_or(format!("{name}: the body it copies isn't known"))?;
                        let names: Vec<String> = (1..copies).map(|i| format!("{body} ({})", bodies + i)).collect();
                        if names.iter().any(|m| made.contains(m)) {
                            return Err(format!("{name}: a pattern after bodies were joined"));
                        }
                        p["bodies"] = json!([seed]);
                        p["body_names"] = json!(names);
                        if extra.is_empty() {
                            extra_from = Some((before, n0, name.clone()));
                        }
                        whole_starts(&mut c);
                        bodies += names.len();
                        made.extend(names.iter().cloned());
                        extra.extend(names);
                    }
                    n += 1;
                    c.push(json!({"command": "solid.pattern.rectangular", "params": p}));
                }
            }
            // drilled holes: plain, counterbored or countersunk, to a depth or right through
            "hole" => {
                let v = &op["value"];
                if bodies == 0 {
                    return Err(format!("{name}: no body to drill"));
                }
                let targets = match bodies {
                    1 => None,
                    _ => Some(acts_on(&v["targets"], "cut", bodies, &made, &extra, body).ok_or(format!("{name}: a hole with {bodies} bodies to choose from"))?.1),
                };
                let sh = &v["shape"];
                if sh["kind"] != "bore" {
                    return Err(format!("{name}: a {} hole", sh["kind"]));
                }
                let known = |a: &Value, what: &str| amount(&d, a).ok_or(format!("{name}: its {what} isn't known"));
                let mut p = json!({"name": name, "type": "simple", "diameter": r6(known(&sh["diameter"], "diameter")?)});
                match v["extent"]["kind"].as_str() {
                    Some("amount") => p["depth"] = json!(r6(known(&v["extent"]["value"], "depth")?)),
                    Some("through_all") => {}
                    other => return Err(format!("{name}: a hole that ends {}", other.unwrap_or("somewhere"))),
                }
                match sh["bottom"]["kind"].as_str() {
                    None | Some("flat") => {}
                    Some("drill_point") if sh["bottom"]["value"]["depth_to"] == "shoulder" => {
                        p["type"] = json!("drilled");
                        p["tip_angle"] = json!(r6(known(&sh["bottom"]["value"]["angle"], "point's angle")?.to_degrees()));
                    }
                    Some(other) => return Err(format!("{name}: a hole with a {other} bottom")),
                }
                let head = &sh["head"]["value"];
                match sh["head"]["kind"].as_str() {
                    None | Some("plain") => {}
                    Some("counterbore") => {
                        p["type"] = json!("counterbore");
                        p["cb_diameter"] = json!(r6(known(&head["diameter"], "counterbore")?));
                        p["cb_depth"] = json!(r6(known(&head["depth"], "counterbore's depth")?));
                    }
                    Some("countersink") => {
                        p["type"] = json!("countersink");
                        p["cs_diameter"] = json!(r6(known(&head["diameter"], "countersink")?));
                        p["cs_angle"] = json!(r6(known(&head["angle"], "countersink's angle")?.to_degrees()));
                    }
                    Some(other) => return Err(format!("{name}: a hole with a {other} head")),
                }
                let pos = &v["positions"];
                let at: Option<Vec<V3>> = match pos["kind"].as_str() {
                    Some("placed") => pos["value"].as_array().and_then(|a| a.iter().map(|q| v3(&q["resolved"])).collect()),
                    Some("points") => pos["value"]["points"]["picks"]["value"].as_array().and_then(|a| a.iter().map(|pk| sketch_point(&d, pk)).collect()),
                    _ => None,
                };
                let at = at.filter(|a| !a.is_empty()).ok_or(format!("{name}: where it is isn't known"))?;
                let dir = v3(&v["direction"]["resolved"]).ok_or(format!("{name}: its direction isn't known"))?;
                n += 1;
                for (i, q) in at.iter().enumerate() {
                    let mut p = p.clone();
                    // (measured from the point itself, on a face or not, as Fusion does)
                    p["position"] = json!(q.map(r6));
                    p["direction"] = json!(dir.map(r6));
                    p["measure_from"] = json!("position");
                    if let Some(t) = &targets {
                        p["targets"] = json!(t);
                    }
                    if i > 0 {
                        p["name"] = json!(format!("{name}, {}", i + 1));
                    }
                    c.push(json!({"command": "solid.hole", "params": p}));
                }
            }
            "pattern" if op["value"]["layout"]["kind"] == "mirror" && op["value"]["seeds"]["kind"] == "features" => {
                if bodies != 1 {
                    return Err(format!("{name}: a mirror with {bodies} bodies"));
                }
                let seeds = seed_names(&d, &op["value"]).filter(|s| !s.is_empty()).ok_or(format!("{name}: a mirror of a feature not known"))?;
                for s in &seeds {
                    match c.iter().find(|x| x["params"]["name"] == s.as_str()) {
                        None => return Err(format!("{name}: a mirror of {s}, which the replay didn't make")),
                        Some(x) if x["params"]["operation"] == "new" => return Err(format!("{name}: a mirror of the body's first step")),
                        Some(_) => {}
                    }
                }
                let Some((po, pn)) = mirror_plane(&d, op) else { return Err(format!("{name}: its plane isn't known")) };
                n += 1;
                c.push(json!({"command": "solid.mirror", "params": {"features": seeds, "plane": {"origin": po, "normal": pn}, "name": name}}));
            }
            "pattern" if op["value"]["layout"]["kind"] == "mirror" && op["value"]["seeds"]["kind"] == "bodies" => {
                // (a pattern half: the body mirrored as a second body, not joined to it)
                if bodies != 1 {
                    return Err(format!("{name}: a mirror of {bodies} bodies"));
                }
                let seeds = op["value"]["seeds"]["bodies"]["picks"]["value"].as_array().map(|a| a.len()).unwrap_or(0);
                if seeds != 1 {
                    return Err(format!("{name}: a mirror of {seeds} bodies"));
                }
                let Some((po, pn)) = mirror_plane(&d, op) else { return Err(format!("{name}: its plane isn't known")) };
                // (one of the two alone: this half as it is, or its image with the first taken away)
                if let Some((_, solid)) = ONE_OF.with(|o| o.borrow().clone()).filter(|(k, _)| *k != FAMILY) {
                    let bx = d.boxes.get(solid.as_str()).ok_or(format!("{name}: the half kept isn't known"))?;
                    let side = (0..3).map(|k| ((bx[k] + bx[k + 3]) / 2.0 - po[k]) * pn[k]).sum::<f64>();
                    if image_of.is_some() {
                        let first = format!("{body} (first half)");
                        for x in c.iter_mut() {
                            swap_names(x, body, &first);
                        }
                        n += 1;
                        c.push(json!({"command": "solid.mirror", "params": {"bodies": [first], "plane": {"origin": po, "normal": pn}, "body_name": body, "name": name}}));
                        c.push(json!({"command": "solid.remove", "params": {"bodies": [first], "name": format!("{name} (its image kept)")}}));
                    }
                    if side.abs() > 1e-6 {
                        kept_side = Some((po, if side > 0.0 { pn } else { [-pn[0], -pn[1], -pn[2]] }));
                    }
                    return Ok(());
                }
                if HALF_ONLY.with(|h| h.get()) {
                    // (the half alone: the mirror is made after it, by the caller)
                    halted = true;
                    return Ok(());
                }
                n += 1;
                c.push(json!({"command": "solid.mirror", "params": {"bodies": [body], "plane": {"origin": po, "normal": pn}, "body_name": mirror_name(body), "name": name}}));
                // (one solid on both sides of the plane in the end: Fusion joined the two)
                let solids: Vec<&str> = d.geom["bodies"].as_array().into_iter().flatten().filter(|b| b["kind"] == "solid").filter_map(|b| b["id"].as_str()).collect();
                let both = match solids[..] {
                    [one] => d.boxes.get(one).is_some_and(|b| {
                        let far = |up: bool| (0..3).map(|k| if (pn[k] > 0.0) == up { (b[k + 3] - po[k]) * pn[k] } else { (b[k] - po[k]) * pn[k] }).sum::<f64>();
                        far(true) > 1e-3 && far(false) < -1e-3
                    }),
                    _ => false,
                };
                if both {
                    c.push(json!({"command": "solid.combine", "params": {"target": body, "tools": [mirror_name(body)], "operation": "join", "touching": "one_body", "name": format!("{name} (joins the halves)")}}));
                } else {
                    bodies += 1;
                }
            }
            other => {
                let what = if other == "native" || other == "unresolved" { format!("{other} {}{}", op["value"]["kind"].as_str().unwrap_or(""), op["value"]["family"].as_str().unwrap_or("")) } else { other.to_string() };
                return Err(format!("{name}: a {what} step the replay can't make yet"));
            }
        }
        Ok(())
        })();
        if let Err(e) = r {
            c.truncate(before);
            bodies = b0;
            n = n0;
            extra = e0;
            made = m0;
            stop = Some(e);
            break;
        }
        // (after a split: a cut from its plane into the half not kept does nothing to this one)
        if kept_side.is_some_and(|(o, a)| only_beyond(&c[before..], o, a)) {
            c.truncate(before);
            n = n0;
        }
        if halted {
            break;
        }
    }
    // (a body made beside the first that no join took in: the replay ends where it was started)
    if let Some((at, n_at, step)) = extra_from.take().filter(|_| !extra.is_empty()) {
        if let Some(why) = stop.as_deref().filter(|_| std::env::var_os("F3DCONVERT_DEBUG").is_some()) {
            eprintln!("  replay with a second body from {step}, then: {why}");
        }
        c.truncate(at);
        n = n_at;
        bodies = 1;
        stop = Some(format!("{step}: a second body"));
    }
    if bodies == 0 || n == 0 {
        return Err(stop.unwrap_or_else(|| "no one solid made".into()));
    }
    BODIES_MADE.with(|b| b.set(bodies));
    Ok((c, n, stop))
}

/// The body a pick names, among those made so far (`made`, in order) and still apart. Fusion's
/// bodies are numbered in the order they were started; the check catches a design where not.
fn body_named(pick: &Value, made: &[String], extra: &[String], first: &str) -> Option<String> {
    let rs = pick["resolved"].as_array().filter(|r| r.len() == 1 && r[0]["kind"] == "body")?;
    let k: usize = rs[0]["value"].as_str()?.rsplit_once('#')?.1.parse().ok()?;
    made.get(k.checked_sub(1)?).filter(|b| *b == first || extra.contains(b)).cloned()
}

/// The split `cut` put after the commands, or before the rounds just made when one goes round a
/// loop across its plane: with a mould's draft reversed there, SolidCraft leaves slivers at the
/// bend, and none when only the kept half (the side `a` points to from `o`) is rounded. An edge in
/// the plane itself is rounded before the split, as the split makes another edge of it.
fn split_then_round(c: &mut Vec<Value>, cut: Value, o: V3, a: V3, twins: &[[V3; 2]]) {
    let off = |p: V3| (0..3).map(|k| (p[k] - o[k]) * a[k]).sum::<f64>();
    let from = c.iter().rposition(|x| !matches!(x["command"].as_str(), Some("solid.fillet" | "solid.chamfer"))).map_or(0, |i| i + 1);
    let at = |e: &Value| Some([e[0].as_f64()?, e[1].as_f64()?, e[2].as_f64()?]);
    let near = |p: V3, q: V3| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-4);
    let edges = |x: &Value| -> Vec<V3> { x["params"]["edges"].as_array().into_iter().flatten().filter_map(at).collect() };
    let crosses = |p: V3| twins.iter().any(|[u, v]| near(*u, p) && off(*u) * off(*v) < 0.0);
    if !c[from..].iter().any(|x| edges(x).into_iter().any(crosses)) {
        c.push(cut);
        return;
    }
    let rounds = c.split_off(from);
    let (mut first, mut after) = (Vec::new(), Vec::new());
    let mut seen: Vec<(V3, String)> = Vec::new();
    for x in rounds {
        let (mut on, mut kept) = (Vec::new(), Vec::new());
        for p in edges(&x) {
            let p = if off(p) < -1e-3 { twins.iter().find(|[u, v]| near(*u, p) && off(*v) > 1e-3).map_or(p, |t| t[1]) } else { p };
            // (the same edge named by two of a round's sets)
            let size = x["params"]["radius"].to_string();
            if off(p) < -1e-3 || seen.iter().any(|(q, r)| near(*q, p) && *r == size) {
                continue;
            }
            seen.push((p, size));
            if off(p) > 1e-3 { &mut kept } else { &mut on }.push(json!([r6(p[0]), r6(p[1]), r6(p[2])]));
        }
        for (set, to) in [(on, &mut first), (kept, &mut after)] {
            if !set.is_empty() {
                let mut y = x.clone();
                y["params"]["edges"] = json!(set);
                to.push(y);
            }
        }
    }
    c.extend(first);
    c.push(cut);
    c.extend(after);
}

/// Whether a step's commands are one sketched cut that starts at or beyond the plane through `o`
/// and goes away from the side `a` points to.
fn only_beyond(step: &[Value], o: V3, a: V3) -> bool {
    let (Some(sk), Some(x)) = (step.first(), step.last()) else { return false };
    let (pl, p) = (&sk["params"]["plane"], &x["params"]);
    if sk["command"] != "sketch.create" || x["command"] != "solid.extrude" || p["operation"] != "cut" || !p["start_offset"].is_null() {
        return false;
    }
    let sign = match p["direction"].as_str() {
        Some("positive") => 1.0,
        Some("negative") => -1.0,
        _ => return false,
    };
    let get = |v: &Value| Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?]);
    let (Some(q), Some(x), Some(y)) = (get(&pl["origin"]), get(&pl["x_dir"]), get(&pl["y_dir"])) else { return false };
    let nrm = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    let dot = |u: V3, v: V3| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    dot([q[0] - o[0], q[1] - o[1], q[2] - o[2]], a) < 1e-6 && sign * dot(nrm, a) < -0.999
}

/// The one body the design shows, its others hidden (a pattern's other half): its id.
fn one_shown(cadir: &Value) -> Option<String> {
    let mut shown = cadir["geometry"]["bodies"].as_array()?.iter().filter(|b| b["visible"] != false && b["kind"] == "solid");
    let one = shown.next()?["id"].as_str()?;
    shown.next().is_none().then(|| one.to_string())
}

/// A point on each edge a step picks: the one cadmpeg gives, else the middle of the edge's own
/// curve, kept in the design's history. An edge that may be any of several alike (a pattern's
/// copies) counts only when every one of them is picked, each then taken once.
fn edge_points(cadir: &Value, picks: &[Value]) -> (Vec<Option<V3>>, Vec<[V3; 2]>) {
    let given: Vec<Option<V3>> = picks.iter().map(|sd| v3(&sd["witness"]["point"])).collect();
    // (one that is only the middle of the straight line between the edge's ends: off a curved edge)
    let chord = |sd: &Value| -> Option<[V3; 2]> {
        let w = &sd["witness"];
        let (p, a, b) = (v3(&w["point"])?, v3(&w["endpoints"][0])?, v3(&w["endpoints"][1])?);
        let far = (0..3).any(|k| (a[k] - b[k]).abs() > 1e-3);
        (far && (0..3).all(|k| (p[k] - 0.5 * (a[k] + b[k])).abs() < 1e-3)).then_some([a, b])
    };
    if given.iter().all(|g| g.is_some()) && !picks.iter().any(|sd| chord(sd).is_some()) {
        return (given, Vec::new());
    }
    // (an earlier state's edges first: the finished part's may be cut shorter)
    let mut edges: HashMap<&str, &Value> = HashMap::new();
    let mut curves: HashMap<&str, &Value> = HashMap::new();
    let old = cadir["design"]["evaluations"].as_array().into_iter().flatten().map(|e| &e["content"]["delta"]["records"]);
    for r in old.chain(std::iter::once(&cadir["geometry"])) {
        for (k, m) in [("edges", &mut edges), ("curves", &mut curves)] {
            for x in r[k].as_array().into_iter().flatten() {
                if let Some(id) = x["id"].as_str() {
                    m.entry(id).or_insert(x);
                }
            }
        }
    }
    let middle = |id: &str| -> Option<V3> {
        let c = &edges.get(id)?["carrier"];
        let r = c["param_range"].as_array()?;
        curve_at(&curves.get(c["curve"].as_str()?)?["geometry"], 0.5 * (r.first()?.as_f64()? + r.get(1)?.as_f64()?))
    };
    let mut out = given;
    let mut spans: Option<Vec<(V3, V3, V3)>> = None;
    for (i, sd) in picks.iter().enumerate() {
        let (Some([a, b]), Some(p)) = (chord(sd), out[i]) else { continue };
        let spans = spans.get_or_insert_with(|| {
            edges.values().filter_map(|e| {
                let c = &e["carrier"];
                let g = &curves.get(c["curve"].as_str()?)?["geometry"];
                let r = c["param_range"].as_array()?;
                let (t0, t1) = (r.first()?.as_f64()?, r.get(1)?.as_f64()?);
                Some((curve_at(g, t0)?, curve_at(g, t1)?, curve_at(g, 0.5 * (t0 + t1))?))
            }).collect()
        });
        let d = |u: V3, v: V3| (0..3).map(|k| (u[k] - v[k]).powi(2)).sum::<f64>();
        let same = |s: &&(V3, V3, V3)| d(s.0, a).max(d(s.1, b)).min(d(s.0, b).max(d(s.1, a))) < 1e-6;
        if let Some(s) = spans.iter().filter(same).min_by(|x, y| d(x.2, p).total_cmp(&d(y.2, p))) {
            out[i] = Some(s.2);
        }
    }
    let mut took: Vec<Option<&str>> = picks.iter().map(|sd| sd["resolved"][0]["value"].as_str()).collect();
    for i in 0..picks.len() {
        if out[i].is_some() {
            continue;
        }
        if let Some([one]) = picks[i]["resolved"].as_array().map(|a| a.as_slice()) {
            out[i] = one["value"].as_str().and_then(middle);
            continue;
        }
        let alike = &picks[i]["resolution"]["candidates"];
        let Some(all) = alike.as_array().filter(|a| !a.is_empty()) else { continue };
        let same: Vec<usize> = (0..picks.len()).filter(|&j| picks[j]["resolution"]["candidates"] == *alike).collect();
        if same.len() == all.len() {
            let k = same.iter().position(|&j| j == i).unwrap_or(0);
            took[i] = all[k]["value"].as_str();
            out[i] = took[i].and_then(middle);
        }
    }
    // (two halves of one smooth loop, as where a round spoke meets a rim: SolidCraft's round
    // follows the loop from either, and picked twice it fails. Both given as the first's point)
    let ends = |id: &str| -> Option<[(&str, V3, V3); 2]> {
        let e = edges.get(id)?;
        let c = &e["carrier"];
        let g = &curves.get(c["curve"].as_str()?)?["geometry"];
        let r = c["param_range"].as_array()?;
        let (a, b) = (r.first()?.as_f64()?, r.get(1)?.as_f64()?);
        let h = (b - a) * 1e-3;
        let way = |p: V3, q: V3| {
            let v = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let (p, q) = (curve_at(g, a)?, curve_at(g, b)?);
        Some([(e["ends"]["start"].as_str()?, p, way(p, curve_at(g, a + h)?)), (e["ends"]["end"].as_str()?, q, way(q, curve_at(g, b - h)?))])
    };
    // (several it could be, and one of them alone goes on from the other edges picked)
    let corners: Vec<V3> = picks.iter().flat_map(|sd| [v3(&sd["witness"]["endpoints"][0]), v3(&sd["witness"]["endpoints"][1])]).flatten().collect();
    for i in 0..picks.len() {
        if out[i].is_some() {
            continue;
        }
        let near = |v: V3| corners.iter().any(|c| (0..3).all(|k| (c[k] - v[k]).abs() < 1e-3));
        let on: Vec<&str> = picks[i]["resolution"]["candidates"].as_array().into_iter().flatten().filter_map(|x| x["value"].as_str()).filter(|id| !took.contains(&Some(*id)) && ends(id).is_some_and(|e| near(e[0].1) || near(e[1].1))).collect();
        if let [one] = on[..] {
            took[i] = Some(one);
            out[i] = middle(one);
        }
    }
    // (a mould's corner, bent a few degrees where its draft turns at the parting plane, picked as
    // two halves: cadmpeg can take the parting line's own edge, which starts at the bend, for the
    // second half. The half that goes on from the first instead, when nothing picked it)
    let gap = |p: V3, q: V3| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt();
    let turn = |p: V3, q: V3| (0..3).map(|k| p[k] * q[k]).sum::<f64>();
    let mine: Vec<Option<[(&str, V3, V3); 2]>> = took.iter().map(|t| t.and_then(ends)).collect();
    let mut all: Option<Vec<(&str, [(&str, V3, V3); 2])>> = None;
    for i in 0..picks.len() {
        let Some(me) = mine[i] else { continue };
        let mut on: Option<&str> = None;
        // (where the edge ended when it was picked: history can hold it longer, to the next corner)
        let w = &picks[i]["witness"]["endpoints"];
        let own: Vec<V3> = [&w[0], &w[1]].into_iter().filter_map(v3).collect();
        for b in (0..picks.len()).filter(|&j| j != i).filter_map(|j| mine[j]) {
            for v in b.iter().filter(|v| own.is_empty() || own.iter().any(|p| gap(*p, v.1) < 1e-3)).filter(|v| me.iter().any(|m| gap(m.1, v.1) < 1e-3 && turn(m.2, v.2).abs() < 0.5)) {
                let all = all.get_or_insert_with(|| edges.keys().filter_map(|id| Some((*id, ends(id)?))).collect());
                let bend = |e: &[(&str, V3, V3); 2]| e.iter().filter(|x| gap(x.1, v.1) < 1e-3).map(|x| turn(x.2, v.2)).fold(1.0, f64::min);
                on = on.or_else(|| {
                    all.iter()
                        .filter(|(_, e)| (-0.9999..-0.985).contains(&bend(e)))
                        // (the same edge can be in the history under two names)
                        .filter(|(id, _)| middle(id).is_some_and(|m| !out.iter().flatten().any(|o| gap(*o, m) < 1e-3)))
                        .min_by(|x, y| bend(&x.1).total_cmp(&bend(&y.1)).then(x.0.cmp(y.0)))
                        .map(|x| x.0)
                });
            }
        }
        if let Some((id, p)) = on.and_then(|id| Some((id, middle(id)?))) {
            took[i] = Some(id);
            out[i] = Some(p);
        }
    }
    let mut twins = Vec::new();
    for i in 1..picks.len() {
        let Some(me) = took[i].and_then(ends).filter(|e| e[0].0 != e[1].0) else { continue };
        let twin = (0..i).find(|&j| {
            took[j].and_then(ends).is_some_and(|o| {
                me.iter().all(|m| {
                    o.iter().any(|x| {
                        let gap = (0..3).map(|k| (m.1[k] - x.1[k]).powi(2)).sum::<f64>().sqrt();
                        // (the two leave their shared end opposite ways, as good as: a mould's
                        // draft either side of its parting plane bends them a few degrees)
                        let along: f64 = (0..3).map(|k| m.2[k] * x.2[k]).sum();
                        gap < 1e-3 && along < -0.985
                    })
                })
            })
        });
        if let Some(j) = twin {
            if let (Some(a), Some(b)) = (out[j], out[i]) {
                twins.push([a, b]);
            }
            out[i] = out[j];
        }
    }
    (out, twins)
}

/// The point at `t` on a curve as cadmpeg gives it: a line, a circle or a spline.
fn curve_at(g: &Value, t: f64) -> Option<V3> {
    let g = if g["kind"] == "solved" { &g["value"] } else { g };
    match g["kind"].as_str()? {
        "line" => {
            let (o, d) = (v3(&g["origin"])?, v3(&g["direction"])?);
            Some([o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]])
        }
        "circle" => {
            let (o, a, x, r) = (v3(&g["center"])?, v3(&g["axis"])?, v3(&g["ref_direction"])?, g["radius"].as_f64()?);
            let y = [a[1] * x[2] - a[2] * x[1], a[2] * x[0] - a[0] * x[2], a[0] * x[1] - a[1] * x[0]];
            let (s, c) = t.sin_cos();
            Some([0, 1, 2].map(|i| o[i] + r * (c * x[i] + s * y[i])))
        }
        "nurbs" => {
            let p = g["degree"].as_u64()? as usize;
            let u: Vec<f64> = g["knots"].as_array()?.iter().filter_map(|k| k.as_f64()).collect();
            // (a rational one, whose poles come with weights, isn't read)
            if g["poles"]["kind"] != "polynomial" {
                return None;
            }
            let q: Vec<V3> = g["poles"]["points"].as_array()?.iter().filter_map(v3).collect();
            if q.len() <= p || u.len() != q.len() + p + 1 {
                return None;
            }
            let k = (p..q.len()).rev().find(|&k| u[k] <= t && u[k] < u[k + 1])?;
            let mut w: Vec<V3> = q[k - p..=k].to_vec();
            for r in 1..=p {
                for j in (r..=p).rev() {
                    let (lo, hi) = (u[j + k - p], u[j + 1 + k - r]);
                    let f = if hi > lo { (t - lo) / (hi - lo) } else { 0.0 };
                    w[j] = [0, 1, 2].map(|i| (1.0 - f) * w[j - 1][i] + f * w[j][i]);
                }
            }
            Some(w[p])
        }
        _ => None,
    }
}

/// The bodies `tools` used up by a step, now part of `stays`: a later step may name any of them.
fn joined(tools: &[String], stays: &str, made: &mut [String], extra: &mut Vec<String>, bodies: &mut usize) {
    *bodies -= tools.len();
    extra.retain(|b| !tools.contains(b));
    for m in made.iter_mut().filter(|m| tools.contains(m)) {
        *m = stays.to_string();
    }
}

/// Two bodies' names changed for each other in a command, its own name and those of features and
/// sketches left as they are.
fn swap_names(v: &mut Value, a: &str, b: &str) {
    match v {
        Value::String(s) if s == a => *s = b.to_string(),
        Value::String(s) if s == b => *s = a.to_string(),
        Value::Array(l) => l.iter_mut().for_each(|x| swap_names(x, a, b)),
        Value::Object(o) => o.iter_mut().filter(|(k, _)| !matches!(k.as_str(), "name" | "features" | "sketch")).for_each(|(_, x)| swap_names(x, a, b)),
        _ => {}
    }
}

/// The features a pattern copies, by name, each made by the commands so far.
fn seed_features(d: &Design, c: &[Value], v: &Value, name: &str) -> Result<Vec<String>, String> {
    let mut seeds: Vec<String> = Vec::new();
    for pk in v["seeds"]["features"]["picks"]["value"].as_array().into_iter().flatten() {
        let fname = pk["target"]["value"].as_str().and_then(|id| d.feats.get(id)).and_then(|f| f["name"].as_str()).ok_or(format!("{name}: a pattern of a feature not known"))?;
        if !c.iter().any(|x| x["params"]["name"] == fname) {
            return Err(format!("{name}: a pattern of {fname}, which the replay didn't make"));
        }
        seeds.push(fname.to_string());
    }
    if seeds.is_empty() {
        return Err(format!("{name}: a pattern of no features"));
    }
    Ok(seeds)
}

/// Where a picked sketch point lies in the model.
fn sketch_point(d: &Design, pick: &Value) -> Option<V3> {
    let e = d.entities.get(pick["target"]["value"].as_str().filter(|_| pick["target"]["kind"] == "sketch_entity")?)?;
    let g = &e["definition"]["value"];
    let (u, v) = (g["value"]["u"].as_f64().filter(|_| g["kind"] == "point")?, g["value"]["v"].as_f64()?);
    let s = d.sketches.get(e["sketch"].as_str()?)?;
    Some([0, 1, 2].map(|k| s.o[k] + s.x[k] * u + s.y[k] * v))
}

/// The bodies a cut or join works on, while several are apart: those a join takes into the one
/// it is on, and that one (a cut: each it is on). None when that isn't known.
fn acts_on(sel: &Value, op: &str, bodies: usize, made: &[String], extra: &[String], first: &str) -> Option<(Vec<String>, Vec<String>)> {
    if bodies == 1 {
        return Some((Vec::new(), vec![first.to_string()]));
    }
    let picks = sel["picks"]["value"].as_array()?;
    let mut live: Vec<String> = Vec::new();
    for b in picks.iter().filter_map(|p| body_named(p, made, extra, first)) {
        if !live.contains(&b) {
            live.push(b);
        }
    }
    if op == "join" {
        // (all there are; one step may have started several, so more may be named than were made)
        let mut nos = body_nos(sel);
        nos.sort();
        let every = nos.len() > bodies && nos.iter().enumerate().all(|(i, n)| *n == i + 1);
        if picks.len() == bodies || live.len() == bodies || every {
            return Some((extra.to_vec(), vec![first.to_string()]));
        }
        if live.len() == picks.len() && !live.is_empty() {
            let stays = live.iter().find(|b| *b == first).unwrap_or(&live[0]).clone();
            live.retain(|b| *b != stays);
            return Some((live, vec![stays]));
        }
        return None;
    }
    // (a cut on bodies that can't be told: on each there is, which the check catches if wrong)
    if op == "cut" && live.is_empty() {
        live = std::iter::once(first.to_string()).chain(extra.iter().cloned()).collect();
    }
    let one = live.len() == 1 && picks.len() == 1;
    (one || op == "cut" && !live.is_empty()).then_some((Vec::new(), live))
}

/// The last command, on the one body there is; while several are apart, its points tell which.
fn on_the_one(c: &mut [Value], bodies: usize, body: &str) {
    if let Some(x) = c.last_mut().filter(|_| bodies == 1) {
        x["params"]["body"] = json!(body);
    }
}

/// With a second body beside it, a body started from several regions is kept as one by its name,
/// pieces apart or not: SolidCraft would number them, as the bodies beside it are.
fn whole_starts(c: &mut [Value]) {
    for x in c.iter_mut().filter(|x| x["command"] == "solid.extrude" && x["params"]["operation"] == "new") {
        if x["params"]["profiles"].as_array().is_some_and(|a| a.len() > 1) {
            x["params"]["touching"] = json!("one_body");
        }
    }
}

/// The commands with a region SolidCraft can't find by its curves (its own error, naming the
/// step) left to the sketch, which holds only its regions' curves; or a thread it knows by another
/// name, under that name. None for any other error.
pub fn whole_sketch(cmds: &[Value], err: &str) -> Option<Vec<Value>> {
    let k: usize = err.split("error: step ").nth(1)?.split(' ').next()?.parse().ok()?;
    let mut out = cmds.to_vec();
    // (a thread whose series Fusion names otherwise: SolidCraft's error gives its own name for it)
    if let Some(own) = err.split("its size and pitch are `").nth(1).and_then(|t| t.split('`').next()) {
        let p = &mut out.get_mut(k.checked_sub(1)?)?["params"];
        if p["designation"] == own || !p["designation"].is_string() {
            return None;
        }
        p["designation"] = json!(own);
        return Some(out);
    }
    if !err.contains("is bounded by exactly the curves") {
        return None;
    }
    out.get_mut(k.checked_sub(1)?)?["params"].as_object_mut()?.remove("profiles")?;
    Some(out)
}

/// The commands with the regions SolidCraft can't find by their curves (its own error, naming the
/// step) each picked by a point well inside it instead: a line that starts on a region's edge and
/// runs into it is part of the region's boundary to SolidCraft, and not to Fusion. None for any
/// other error, or a region no such point is found for.
pub fn regions_by_points(cmds: &[Value], err: &str) -> Option<Vec<Value>> {
    if !err.contains("is bounded by exactly the curves") {
        return None;
    }
    let k = err.split("error: step ").nth(1)?.split(' ').next()?.parse::<usize>().ok()?.checked_sub(1)?;
    let step = cmds.get(k)?;
    let first = cmds[..k].iter().rposition(|x| x["command"] == "sketch.create" && x["params"]["name"] == step["params"]["sketch"])?;
    // the sketch's curves as polylines, under the names SolidCraft gives them
    let pt = |v: &Value| -> Option<P2> { Some([v[0].as_f64()?, v[1].as_f64()?]) };
    let round = |c: P2, r: f64, t0: f64, t1: f64| -> Vec<P2> {
        let n = (((t1 - t0).abs() / 0.05).ceil() as usize).max(4);
        (0..=n).map(|i| t0 + (t1 - t0) * i as f64 / n as f64).map(|t| [c[0] + r * t.cos(), c[1] + r * t.sin()]).collect()
    };
    let mut curves: HashMap<String, Vec<P2>> = HashMap::new();
    let mut count: HashMap<char, usize> = HashMap::new();
    for x in cmds[first + 1..k].iter().take_while(|x| x["command"] != "sketch.finish") {
        let p = &x["params"];
        let (letter, line) = match x["command"].as_str()? {
            "sketch.line" => ('l', p["points"].as_array()?.iter().map(pt).collect::<Option<Vec<_>>>()?),
            "sketch.circle.center" => ('c', round(pt(&p["center"])?, p["radius"].as_f64()?, 0.0, 2.0 * std::f64::consts::PI)),
            "sketch.arc.three_point" => {
                let (a, m, b) = (&pt(&p["start"])?, &pt(&p["through"])?, &pt(&p["end"])?);
                let d = 2.0 * (a[0] * (m[1] - b[1]) + m[0] * (b[1] - a[1]) + b[0] * (a[1] - m[1]));
                if d.abs() < 1e-12 {
                    return None;
                }
                let sq = |p: &P2| p[0] * p[0] + p[1] * p[1];
                let o = [(sq(a) * (m[1] - b[1]) + sq(m) * (b[1] - a[1]) + sq(b) * (a[1] - m[1])) / d, (sq(a) * (b[0] - m[0]) + sq(m) * (a[0] - b[0]) + sq(b) * (m[0] - a[0])) / d];
                let at = |p: &P2| (p[1] - o[1]).atan2(p[0] - o[0]);
                let (tau, t0) = (2.0 * std::f64::consts::PI, at(a));
                let (tm, t1) = ((at(m) - t0).rem_euclid(tau), (at(b) - t0).rem_euclid(tau));
                ('a', round(o, (sq(&[a[0] - o[0], a[1] - o[1]])).sqrt(), t0, if tm <= t1 { t0 + t1 } else { t0 + t1 - tau }))
            }
            _ => return None,
        };
        let n = count.entry(letter).or_insert(0);
        *n += 1;
        curves.insert(format!("{letter}{n}"), line);
    }
    // (in a loop when a ray from the point crosses its curves an odd number of times)
    let within = |q: P2, lp: &Value| -> Option<bool> {
        let mut odd = false;
        for c in lp["curves"].as_array()? {
            for w in curves.get(c.as_str()?)?.windows(2) {
                if (w[0][1] > q[1]) != (w[1][1] > q[1]) && q[0] < w[0][0] + (q[1] - w[0][1]) / (w[1][1] - w[0][1]) * (w[1][0] - w[0][0]) {
                    odd = !odd;
                }
            }
        }
        Some(odd)
    };
    let clear = |q: P2| -> f64 {
        curves.values().flat_map(|c| c.windows(2)).map(|w| {
            let (e, f) = ([w[1][0] - w[0][0], w[1][1] - w[0][1]], [q[0] - w[0][0], q[1] - w[0][1]]);
            let t = ((e[0] * f[0] + e[1] * f[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-30)).clamp(0.0, 1.0);
            (f[0] - t * e[0]).hypot(f[1] - t * e[1])
        }).fold(f64::MAX, f64::min)
    };
    let mut picks = Vec::new();
    for pr in step["params"]["profiles"].as_array()? {
        let Some(loops) = pr["loops"].as_array() else {
            picks.push(pr.clone());
            continue;
        };
        let (outer, holes): (Vec<&Value>, Vec<&Value>) = loops.iter().partition(|l| l["outer"] == true);
        let [outer] = outer.as_slice() else { return None };
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for q in outer["curves"].as_array()?.iter().filter_map(|c| curves.get(c.as_str()?)).flatten() {
            for i in 0..2 {
                lo[i] = lo[i].min(q[i]);
                hi[i] = hi[i].max(q[i]);
            }
        }
        const N: usize = 48;
        let mut best: Option<(f64, P2)> = None;
        for i in 0..N * N {
            let q = [lo[0] + (hi[0] - lo[0]) * ((i % N) as f64 + 0.5) / N as f64, lo[1] + (hi[1] - lo[1]) * ((i / N) as f64 + 0.5) / N as f64];
            if !within(q, outer)? || holes.iter().any(|h| within(q, h) != Some(false)) {
                continue;
            }
            let r = clear(q);
            if best.is_none_or(|(b, _)| r > b) {
                best = Some((r, q));
            }
        }
        picks.push(json!({"point": best.filter(|b| b.0 > 1e-3)?.1.map(r6)}));
    }
    let mut out = cmds.to_vec();
    out[k]["params"]["profiles"] = json!(picks);
    Some(out)
}

/// The one body a step's selection names (`body_named`).
fn live_body(sel: &Value, made: &[String], extra: &[String], first: &str) -> Option<String> {
    match sel["picks"]["value"].as_array()?.as_slice() {
        [one] => body_named(one, made, extra, first),
        _ => None,
    }
}

/// How far the face `fid` is moved by the offset step `from` and every one after it. None when
/// one of them moves it by a distance that isn't known.
fn moved_from(d: &Design, from: &str, fid: &str) -> Option<f64> {
    let mut sum = 0.0;
    for id in d.order.iter().skip_while(|id| **id != from) {
        let Some(f) = d.feats.get(id).filter(|f| f["suppressed"]["value"] != true) else { continue };
        let op = &f["definition"]["operation"];
        if op["kind"] != "offset" {
            continue;
        }
        for set in op["value"]["sets"].as_array().into_iter().flatten() {
            if set["faces"]["picks"]["value"].as_array().into_iter().flatten().any(|p| p["resolved"][0]["value"] == fid) {
                sum += amount(d, &set["distance"])?;
            }
        }
    }
    Some(sum)
}

/// The middle of the largest triangle of the finished part's flat faces that lie in this plane and
/// face its way.
fn on_flat(o: V3, n: V3) -> Option<V3> {
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let sub = |p: V3, q: V3| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    PLANAR.with(|p| {
        let p = p.borrow();
        let of = p.iter().filter(|f| dot(f.n, n) > 1.0 - 1e-6 && dot(sub(f.o, o), n).abs() < 1e-3).flat_map(|f| &f.tris);
        let size = |t: &[V3; 3]| {
            let (a, b) = (sub(t[1], t[0]), sub(t[2], t[0]));
            dot(a, a) * dot(b, b) - dot(a, b) * dot(a, b)
        };
        let t = of.max_by(|a, b| size(a).total_cmp(&size(b)))?;
        Some([0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0))
    })
}

/// A point well inside a face of the finished part, and the way out of the material there. For
/// flat faces and cylinders: the middle of the largest triangle of the original's face (`PLANAR`,
/// `ROUNDS`) that has all this one's corners.
/// A point on the face an offset by `dist` moved, when the face itself is no longer known: the
/// largest flat of the finished part that lies `dist` from a flat an extrude so far has made.
/// The check decides whether it was the right one.
fn offset_by_distance(c: &[Value], dist: f64) -> Option<Value> {
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let cross = |a: V3, b: V3| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    if dist.abs() < 1e-6 {
        return None;
    }
    // (every flat the extrudes make: both ends, and a wall for each straight line)
    let mut flats: Vec<(V3, V3)> = Vec::new();
    let mut plane: Option<(V3, V3, V3)> = None;
    let mut walls: Vec<(V3, V3)> = Vec::new();
    for x in c {
        let p = &x["params"];
        match x["command"].as_str().unwrap_or("") {
            "sketch.create" => {
                walls.clear();
                let at = |k: &str| -> Option<V3> {
                    let q = &p["plane"][k];
                    Some([q[0].as_f64()?, q[1].as_f64()?, q[2].as_f64()?])
                };
                plane = (|| Some((at("origin")?, at("x_dir")?, at("y_dir")?)))();
            }
            "sketch.line" => {
                let Some((o, u, v)) = plane else { continue };
                let at: Vec<V3> = p["points"].as_array().into_iter().flatten().filter_map(|q| {
                    let (a, b) = (q[0].as_f64()?, q[1].as_f64()?);
                    Some([0, 1, 2].map(|k| o[k] + u[k] * a + v[k] * b))
                }).collect();
                for w in at.windows(2) {
                    let n = cross([0, 1, 2].map(|k| w[1][k] - w[0][k]), cross(u, v));
                    let l = dot(n, n).sqrt();
                    if l > 1e-6 {
                        walls.push((w[0], n.map(|t| t / l)));
                    }
                }
            }
            "solid.extrude" => {
                let (Some((o, u, v)), Some(h)) = (plane, p["distance"].as_f64()) else { continue };
                let n = cross(u, v);
                let h = if p["direction"] == "negative" { -h } else { h };
                flats.push((o, n));
                flats.push(([0, 1, 2].map(|k| o[k] + n[k] * h), n));
                flats.append(&mut walls);
            }
            _ => {}
        }
    }
    PLANAR.with(|p| {
        let p = p.borrow();
        let mut best: Option<(f64, V3)> = None;
        for f in p.iter() {
            let was = [0, 1, 2].map(|k| f.o[k] - f.n[k] * dist);
            if !flats.iter().any(|(o, n)| dot(*n, f.n).abs() > 1.0 - 1e-6 && dot([0, 1, 2].map(|k| o[k] - was[k]), f.n).abs() < 2e-3) {
                continue;
            }
            for t in &f.tris {
                let s = cross([0, 1, 2].map(|k| t[1][k] - t[0][k]), [0, 1, 2].map(|k| t[2][k] - t[0][k]));
                let area = dot(s, s).sqrt();
                if best.is_none_or(|b| area > b.0) {
                    best = Some((area, [0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0 - f.n[k] * dist)));
                }
            }
        }
        best.map(|b| json!(b.1.map(r6)))
    })
}

fn finished_face_point(d: &Design, fid: &str) -> Option<(V3, V3)> {
    let g = d.geom;
    let by_id = |k: &str, id: &str| g[k].as_array().and_then(|a| a.iter().find(|x| x["id"] == id));
    let dot = |p: V3, q: V3| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let sub = |p: V3, q: V3| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let face = by_id("faces", fid)?;
    let mut corners: Vec<V3> = Vec::new();
    for lid in face["loops"]["loops"].as_array()? {
        for ce in by_id("loops", lid.as_str()?)?["boundary"]["coedges"].as_array().into_iter().flatten() {
            let e = by_id("edges", by_id("coedges", ce.as_str()?)?["edge"].as_str()?)?;
            for end in ["start", "end"] {
                let Some(v) = e["ends"][end].as_str() else { continue };
                corners.push(v3(&by_id("points", by_id("vertices", v)?["point"].as_str()?)?["position"])?);
            }
        }
    }
    if corners.is_empty() {
        return None;
    }
    let has = |tris: &[[V3; 3]]| corners.iter().all(|c| tris.iter().flatten().any(|p| { let v = sub(*p, *c); dot(v, v) < 1e-4 }));
    let middle = |tris: &[[V3; 3]]| -> Option<V3> {
        let area = |t: &[V3; 3]| {
            let (a, b) = (sub(t[1], t[0]), sub(t[2], t[0]));
            let s = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            dot(s, s)
        };
        let t = tris.iter().max_by(|a, b| area(a).total_cmp(&area(b)))?;
        Some([0, 1, 2].map(|k| (t[0][k] + t[1][k] + t[2][k]) / 3.0))
    };
    let out = if face["sense"] == "reversed" { -1.0 } else { 1.0 };
    let s = &by_id("surfaces", face["surface"].as_str()?)?["geometry"]["value"];
    let o = v3(&s["origin"])?;
    match s["kind"].as_str()? {
        "plane" => {
            let m = v3(&s["normal"])?.map(|x| x * out);
            let q = PLANAR.with(|p| p.borrow().iter().filter(|f| dot(f.n, m) > 1.0 - 1e-6 && dot(sub(f.o, o), m).abs() < 1e-3 && has(&f.tris)).find_map(|f| middle(&f.tris)))?;
            Some((q, m))
        }
        "cylinder" => {
            let (ax, r) = (v3(&s["axis"])?, s["radius"].as_f64()?);
            let q = ROUNDS.with(|x| {
                let on = |co: V3, ca: V3, cr: f64| {
                    let v = sub(co, o);
                    let h = dot(v, ax);
                    (cr - r).abs() < 1e-3 && dot(ca, ax).abs() > 1.0 - 1e-6 && (dot(v, v) - h * h).max(0.0).sqrt() < 1e-3
                };
                x.borrow().iter().filter(|c| on(c.0, c.1, c.2) && has(&c.3)).find_map(|c| middle(&c.3))
            })?;
            let h = dot(sub(q, o), ax);
            let v = [0, 1, 2].map(|k| q[k] - o[k] - ax[k] * h);
            let l = dot(v, v).sqrt();
            if l < 1e-9 {
                return None;
            }
            let u = v.map(|x| x / l);
            Some(([0, 1, 2].map(|k| o[k] + ax[k] * h + u[k] * r), u.map(|x| x * out)))
        }
        _ => None,
    }
}

/// The plane of a mirror that ends the timeline, making a pattern half's other half as a second
/// body: (a point on it, its normal). None when the timeline ends otherwise.
pub fn final_mirror(cadir: &Value) -> Option<([f64; 3], [f64; 3])> {
    let d = read(cadir).ok()?;
    let mut last: Option<&Value> = None;
    for id in &d.order {
        let Some(f) = d.feats.get(id) else { continue };
        if f["suppressed"]["value"] == true {
            continue;
        }
        let op = &f["definition"]["operation"];
        match op["kind"].as_str().unwrap_or("") {
            "sketch" | "datum" | "place" | "joint" | "rigid_group" => {}
            "native" if ["f3d:NewComponent", "f3d:Position", "f3d:Ground", "f3d:A917FE80-93D6-45AD-B741-93BB1ACA5E61", "f3d:Canvas"].contains(&op["value"]["kind"].as_str().unwrap_or("")) => {}
            _ => last = Some(op),
        }
    }
    let op = last?;
    if op["kind"] != "pattern" || op["value"]["layout"]["kind"] != "mirror" || op["value"]["seeds"]["kind"] != "bodies" {
        return None;
    }
    if op["value"]["seeds"]["bodies"]["picks"]["value"].as_array()?.len() != 1 {
        return None;
    }
    mirror_plane(&d, op)
}

/// A mirror's plane: a face (by the point and normal Fusion keeps on it) or a construction plane.
/// How far along `ax` from `o` the face `fid` of the finished model runs: the span of its
/// edges' end points.
fn face_span(d: &Design, fid: &str, o: V3, ax: V3) -> Option<(f64, f64)> {
    let g = d.geom;
    let by_id = |k: &str, id: &str| g[k].as_array().and_then(|a| a.iter().find(|x| x["id"] == id));
    let face = by_id("faces", fid)?;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for lid in face["loops"]["loops"].as_array()? {
        let lp = by_id("loops", lid.as_str()?)?;
        for ce in lp["boundary"]["coedges"].as_array().into_iter().flatten() {
            let Some(e) = by_id("coedges", ce.as_str()?).and_then(|c| by_id("edges", c["edge"].as_str()?)) else { continue };
            for end in ["start", "end"] {
                let Some(p) = e["ends"][end].as_str().and_then(|vid| by_id("vertices", vid)).and_then(|v| by_id("points", v["point"].as_str()?)) else { continue };
                let Some(q) = v3(&p["position"]) else { continue };
                let t = (q[0] - o[0]) * ax[0] + (q[1] - o[1]) * ax[1] + (q[2] - o[2]) * ax[2];
                lo = lo.min(t);
                hi = hi.max(t);
            }
        }
    }
    (lo.is_finite() && hi > lo).then_some((lo, hi))
}

/// The span along `ax` of the finished model's cylinder faces on the axis through `o` along `ax`
/// whose radius is within a fifth of `r` (a modelled thread's face is set to the thread's own
/// size): the face a step picked, when a later step replaced it.
fn coaxial_span(d: &Design, o: V3, ax: V3, r: f64) -> Option<(f64, f64)> {
    let g = d.geom;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for f in g["faces"].as_array()? {
        let Some(sid) = f["surface"].as_str() else { continue };
        let Some(s) = g["surfaces"].as_array().and_then(|a| a.iter().find(|x| x["id"] == sid)) else { continue };
        let s = &s["geometry"]["value"];
        if s["kind"] != "cylinder" {
            continue;
        }
        let (Some(so), Some(sa), Some(sr)) = (v3(&s["origin"]), v3(&s["axis"]), s["radius"].as_f64()) else { continue };
        let dot = sa[0] * ax[0] + sa[1] * ax[1] + sa[2] * ax[2];
        if dot.abs() < 1.0 - 1e-6 || (sr - r).abs() > 0.2 * r {
            continue;
        }
        // (on the same line: the offset between origins along the axis only)
        let dv = [so[0] - o[0], so[1] - o[1], so[2] - o[2]];
        let along = dv[0] * ax[0] + dv[1] * ax[1] + dv[2] * ax[2];
        let off = ((dv[0] - along * ax[0]).powi(2) + (dv[1] - along * ax[1]).powi(2) + (dv[2] - along * ax[2]).powi(2)).sqrt();
        if off > 1e-3 {
            continue;
        }
        if let Some((a, b)) = f["id"].as_str().and_then(|id| face_span(d, id, o, ax)) {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    (lo.is_finite() && hi > lo).then_some((lo, hi))
}

fn mirror_plane(d: &Design, op: &Value) -> Option<([f64; 3], [f64; 3])> {
    let inputs = op["value"]["layout"]["value"]["plane"]["inputs"].as_array()?;
    if inputs.len() != 1 {
        return None;
    }
    let pick = &inputs[0]["reference"]["value"]["picks"]["value"][0];
    let w = &pick["witness"];
    if let (Some(p), Some(n)) = (v3(&w["point"]), v3(&w["direction"])) {
        return Some((p, n));
    }
    if pick["target"]["kind"] == "datum" {
        let f = d.feats.get(pick["target"]["value"]["feature"].as_str()?)?;
        let el = &f["definition"]["operation"]["value"]["element"];
        if el["kind"] == "plane" {
            let r = &el["value"]["resolved"];
            return Some((v3(&r["origin"])?, v3(&r["normal"])?));
        }
    }
    let r = &op["value"]["layout"]["value"]["plane"]["resolved"];
    Some((v3(&r["origin"])?, v3(&r["normal"])?))
}

/// A modelled thread the replay made cosmetic (SolidCraft's grooves aren't Fusion's), for the
/// check: its axis (origin, direction), the face's radius (its crests), the thread's minor
/// radius, and its span along the axis.
#[derive(Clone, Debug)]
pub struct ThreadAllowance {
    pub o: V3,
    pub ax: V3,
    pub r: f64,
    pub minor: f64,
    /// Fusion's own crest radius: a modelled thread sizes its face to the thread's major diameter.
    pub major: f64,
    /// The thread step's name and Fusion's tolerance class (2A, 6g), to make it modelled again.
    pub name: String,
    pub class: Option<String>,
    /// Cosmetic in Fusion after all (its finished face is plain), though its file says modelled.
    pub cosmetic: bool,
    pub t0: f64,
    pub t1: f64,
}

thread_local! {
    /// The original part's flat faces, for reading the text a step extrudes (set by the converter).
    pub static PLANAR: std::cell::RefCell<Vec<crate::text::PFace>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The original part's cylinders (origin, axis, radius, triangles), for the edges a round
    /// was made on.
    #[allow(clippy::type_complexity)]
    pub static ROUNDS: std::cell::RefCell<Vec<(V3, V3, f64, Vec<[V3; 3]>)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Where a text is measured.
    pub static WORK: std::cell::RefCell<Option<std::path::PathBuf>> = const { std::cell::RefCell::new(None) };
    /// The text the last script wrote: for the check's allowance.
    pub static TEXTS: std::cell::RefCell<Vec<crate::text::Read>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A profile that is Fusion text alone: its sketch and the texts' records.
fn text_profile<'a>(d: &Design<'a>, v: &'a Value) -> Option<(&'a str, Vec<&'a Value>)> {
    let picks = v["profile"]["picks"]["value"].as_array()?;
    let mut sk: Option<&str> = None;
    let mut out: Vec<&Value> = Vec::new();
    for pk in picks {
        let (s, found): (&str, Vec<&Value>) = match pk["target"]["kind"].as_str()? {
            "sketch_entity" => {
                let e = d.entities.get(pk["target"]["value"].as_str()?)?;
                let form = &e["definition"]["value"]["form"];
                if e["definition"]["kind"] != "defined" || (form["kind"] != "text" && form["value"] != "f3d:text") {
                    return None;
                }
                (e["sketch"].as_str()?, vec![*d.texts.get(e["native_ref"].as_str()?)?])
            }
            // (a region bounded by nothing drawn in the sketch, only by edges projected into
            // it, in a sketch with text: the letters' own outlines, which cadmpeg can't name)
            "sketch_region" => {
                let r = &pk["target"]["value"];
                let drawn = r["region"]["outer"].as_array()?.iter().any(|c| c["entity"].as_str().and_then(|c| d.entities.get(c)).is_none_or(|e| e["definition"]["kind"] == "free"));
                if drawn {
                    return None;
                }
                let s = r["sketch"].as_str()?;
                (s, sketch_texts(d, s))
            }
            _ => return None,
        };
        if found.is_empty() || sk.is_some_and(|k| k != s) {
            return None;
        }
        sk = Some(s);
        for t in found {
            if !out.iter().any(|o| o["id"] == t["id"]) {
                out.push(t);
            }
        }
    }
    Some((sk?, out))
}

/// The text records a sketch owns ("...sketch#f3d%3A<stream>@<record>").
fn sketch_texts<'a>(d: &Design<'a>, sketch: &str) -> Vec<&'a Value> {
    let Some((stream, rec)) = sketch.rsplit_once('@') else { return Vec::new() };
    let mut out: Vec<&Value> = d
        .texts
        .iter()
        .filter(|(id, t)| t["owner_reference"].as_u64().is_some_and(|o| rec == o.to_string()) && id.strip_prefix("f3d:").and_then(|i| i.split_once(":sketch-text")).is_some_and(|(p, _)| stream.ends_with(p)))
        .map(|(_, t)| *t)
        .collect();
    out.sort_by_key(|t| t["byte_offset"].as_u64());
    out
}

/// The texts a profile picks, as Fusion states them.
fn text_specs(texts: &[&Value]) -> Result<Vec<crate::text::Spec>, String> {
    let mut out = Vec::new();
    // (Fusion's own records: cadmpeg's neutral text leaves out one whose words are a parameter)
    for t in texts {
        let anchor = uv(&t["anchor"]).ok_or("it runs along a curve")?;
        let text = t["text"].as_str().filter(|s| !s.trim().is_empty()).ok_or("a text without words")?.replace("\r\n", "\n");
        let height = t["height"].as_f64().filter(|h| *h > 0.0);
        let angle = t["rotation"].as_f64().unwrap_or(0.0);
        // (about where its letters lie, to tell the texts of one step apart: from the anchor
        // along the baseline, and down from it, or up, by its alignment)
        let h = height.unwrap_or(1.0);
        let wide = 0.7 * h * text.lines().map(|l| l.chars().count()).max().unwrap_or(1) as f64;
        let tall = 1.6 * h * text.lines().count() as f64;
        let (s, c) = angle.sin_cos();
        let down = if t["vertical_alignment"] == 2 { 1.0 } else { -1.0 };
        let along = if t["horizontal_alignment"] == 2 { -1.0 } else { 1.0 };
        let at = |a: f64, b: f64| [anchor[0] + a * c - b * s, anchor[1] + a * s + b * c];
        out.push(crate::text::Spec {
            text,
            font: t["font_family"].as_str().map(str::to_string),
            // (Fusion's weights: 400 and 500 its normal, 700 and 750 its bold)
            bold: t["font_weight"].as_i64().unwrap_or(400) > 600,
            height,
            angle: angle.to_degrees(),
            align: match t["horizontal_alignment"].as_i64() {
                Some(3) => "center",
                Some(2) => "right",
                _ => "left",
            },
            frame: vec![anchor, at(along * wide, 0.0), at(0.0, down * tall), at(along * wide, down * tall)],
        });
    }
    Ok(out)
}

thread_local! {
    /// The body being replayed, for the outlines of its letters.
    pub static SHAPE: std::cell::RefCell<Option<std::rc::Rc<crate::brep::Brep>>> = const { std::cell::RefCell::new(None) };
    /// Set to draw a text's letters from the part's own instead of in SolidCraft's font.
    pub static OUTLINES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Every sketch to 1e-9, as Fusion has it, not only the sloped ones.
    pub static FINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether the last script came to a text.
    pub static HAS_TEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The modelled threads the last script made cosmetic.
    pub static THREADS: std::cell::RefCell<Vec<ThreadAllowance>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Set while a pattern half is replayed alone: the timeline stops at its mirror.
    pub static HALF_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while one body of several is replayed: the n-th body the timeline starts, and the
    /// finished solid it becomes. Steps on the other bodies are left out.
    pub static ONE_OF: std::cell::RefCell<Option<(usize, String)>> = const { std::cell::RefCell::new(None) };
    /// Set while a pattern half split from its other half is replayed: the finished half kept.
    pub static SPLIT_KEEP: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// How many bodies the last script_upto made (1, or 2 for a pattern half and its mirror).
    pub static BODIES_MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Which way Fusion's draft angle turns into SolidCraft's taper.
/// Which way cadmpeg's Two Sides `start` length runs against SolidCraft's `distance2`.
const TWO_SIDES_SIGN: f64 = 1.0;
const TAPER_SIGN: f64 = -1.0;

/// The second body a mirror makes.
/// The name Fusion shows for the design's component (from cadmpeg's full decode, `native`),
/// or, where Fusion keeps none for it ("(Unsaved)", a design never saved under a name of its
/// own), the file's name (`file_stem`).
pub fn design_name(full: &Value, file_stem: &str) -> Option<String> {
    let shown = full["native"]["f3d"]["act_component_links"].as_array().and_then(|ls| {
        ls.iter().find_map(|l| l["display_name"].as_str().map(str::trim).filter(|n| !n.is_empty() && *n != "(Unsaved)"))
    });
    let n = shown.unwrap_or(file_stem).trim();
    (!n.is_empty()).then(|| n.to_string())
}

pub fn mirror_name(body: &str) -> String {
    format!("{body} (mirror)")
}

/// The one surface a pick of faces lies on (None: several faces, or one Fusion doesn't describe).
fn one_surface(sel: &Value) -> Option<&Value> {
    match sel["picks"]["value"].as_array()?.as_slice() {
        [p] => Some(&p["witness"]["surface"]).filter(|s| s.is_object()),
        _ => None,
    }
}

/// A point inside an extrude's profile, in space.
fn profile_point(d: &Design, v: &Value, pl: &Plane) -> Option<V3> {
    let q = *region_points(d, v)?.first()?;
    Some(std::array::from_fn(|k| pl.o[k] + q[0] * pl.x[k] + q[1] * pl.y[k]))
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Whether a surface is a plane square to `n`.
fn flat_across(srf: &Value, n: V3) -> bool {
    srf["kind"] == "plane" && v3(&srf["normal"]).is_some_and(|m| dot(m, n).abs() > 1.0 - 1e-9)
}

/// Where a line from `p` along `w` first meets a plane or a cylinder; None for another surface.
fn meets(srf: &Value, p: V3, w: V3) -> Option<V3> {
    let o = v3(&srf["origin"])?;
    let e: V3 = std::array::from_fn(|k| p[k] - o[k]);
    let ts = match srf["kind"].as_str()? {
        "plane" => {
            let n = v3(&srf["normal"])?;
            let k = dot(n, w);
            if k.abs() < 1e-9 {
                return None;
            }
            vec![-dot(e, n) / k]
        }
        "cylinder" => {
            let (a, r) = (v3(&srf["axis"])?, srf["radius"].as_f64()?);
            let (ea, wa) = (dot(e, a), dot(w, a));
            let ep: V3 = std::array::from_fn(|k| e[k] - ea * a[k]);
            let wp: V3 = std::array::from_fn(|k| w[k] - wa * a[k]);
            let (qa, qb, qc) = (dot(wp, wp), dot(ep, wp), dot(ep, ep) - r * r);
            let disc = qb * qb - qa * qc;
            if qa < 1e-12 || disc < 0.0 {
                return None;
            }
            vec![(-qb - disc.sqrt()) / qa, (-qb + disc.sqrt()) / qa]
        }
        _ => return None,
    };
    let t = ts.into_iter().find(|t| *t > 1e-6)?;
    Some(std::array::from_fn(|k| p[k] + t * w[k]))
}

/// An extrude's profile when it is flat faces of the body, not sketch regions: a point on each
/// and the way each faces.
fn face_profile(v: &Value) -> Option<Vec<(V3, V3)>> {
    let picks = v["profile"]["picks"]["value"].as_array().filter(|a| !a.is_empty())?;
    picks
        .iter()
        .map(|pk| {
            let srf = &pk["witness"]["surface"];
            if pk["target"]["kind"] != "native" || !pk["target"]["value"]["within"].is_null() || srf["kind"] != "plane" {
                return None;
            }
            Some((v3(&pk["witness"]["point"]).or_else(|| v3(&srf["origin"]))?, v3(&srf["normal"])?))
        })
        .collect()
}

/// An extrude of the body's own flat faces, by a distance.
fn extrude_faces(d: &Design, v: &Value, faces: &[(V3, V3)], bodies: usize, body: &str, name: &str) -> Result<Value, String> {
    let not = || format!("{name}: a face extruded in a way the replay can't give yet");
    let (span, out) = (&v["span"], &v["output"]);
    let op = match out["boolean"]["op"]["kind"].as_str() {
        Some(k @ ("join" | "cut")) if bodies == 1 && out["body"]["kind"] == "solid" => k,
        _ => return Err(not()),
    };
    let straight = v["origin"]["kind"] == "profile_plane" && v["direction"]["kind"] == "profile_normal" && span["kind"] == "between" && span["start"]["kind"] == "at_origin" && span["end"]["kind"] == "amount" && v["draft"].is_null();
    if !straight || faces.iter().any(|f| dot(f.1, faces[0].1) < 1.0 - 1e-6) {
        return Err(not());
    }
    let a = amount(d, &span["end"]["value"]).filter(|a| a.abs() > 1e-9).ok_or_else(not)?;
    let back = (v["direction"]["reversed"]["value"] == true) != (a < 0.0);
    let pts: Vec<V3> = faces.iter().map(|f| f.0.map(r6)).collect();
    Ok(json!({"command": "solid.extrude", "params": {"faces": pts, "face_body": body, "distance": r6(a.abs()), "direction": if back { "negative" } else { "positive" }, "operation": op, "targets": [body], "name": name}}))
}

thread_local! {
    /// The curves round a feature's regions before rings and their fillings are merged.
    static DRAWN: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A loft section's picks with regions that lie side by side as the one region they make: the
/// pieces of curve between two of them dropped. Any other picks as they are.
fn one_outline(form: &Value) -> Value {
    let whole = form["value"].clone();
    let whole = if whole.is_null() { form.clone() } else { whole };
    let Some(picks) = whole["picks"]["value"].as_array().filter(|a| a.len() > 1) else { return whole };
    if picks.iter().any(|k| k["target"]["kind"] != "sketch_region" || k["target"]["value"]["sketch"] != picks[0]["target"]["value"]["sketch"]) {
        return whole;
    }
    let key = |p: &Value| (p["entity"].as_str().unwrap_or("").to_string(), p["fragment"]["index"].as_u64());
    let regs = || picks.iter().map(|k| &k["target"]["value"]["region"]);
    let every: Vec<_> = regs().flat_map(|r| r["outer"].as_array().into_iter().flatten().chain(r["holes"].as_array().into_iter().flatten().flat_map(|h| h.as_array().into_iter().flatten()))).map(key).collect();
    let once = |p: &&Value| every.iter().filter(|k| **k == key(p)).count() == 1;
    let outer: Vec<Value> = regs().flat_map(|r| r["outer"].as_array().into_iter().flatten()).filter(once).cloned().collect();
    let holes: Vec<Value> = regs().flat_map(|r| r["holes"].as_array().into_iter().flatten()).filter_map(|h| Some(h.as_array()?.iter().filter(once).cloned().collect::<Vec<_>>())).filter(|h| !h.is_empty()).map(|h| json!(h)).collect();
    if outer.is_empty() {
        return whole;
    }
    let mut out = whole.clone();
    let mut first = picks[0].clone();
    first["target"]["value"]["region"]["outer"] = json!(outer);
    first["target"]["value"]["region"]["holes"] = json!(holes);
    out["picks"]["value"] = json!([first]);
    out
}

/// The straight curves of a sketch just drawn cut to the pieces its one region takes: the rest of
/// them would split the region.
fn trim_lines(c: &mut [Value], v: &Value, ids: &HashMap<String, String>) {
    let reg = &v["profile"]["picks"]["value"][0]["target"]["value"]["region"];
    let mut ends: HashMap<&str, Vec<P2>> = HashMap::new();
    for p in reg["outer"].as_array().into_iter().flatten().chain(reg["holes"].as_array().into_iter().flatten().flat_map(|h| h.as_array().into_iter().flatten())) {
        let (Some(id), Some(a), Some(b)) = (p["entity"].as_str(), uv(&p["fragment"]["ends"][0]), uv(&p["fragment"]["ends"][1])) else { continue };
        ends.entry(id).or_default().extend([a, b]);
    }
    let from = c.iter().rposition(|x| x["command"] == "sketch.create").unwrap_or(0);
    for (id, at) in ends {
        let Some(k) = ids.get(id).and_then(|l| l.strip_prefix('l')).and_then(|k| k.parse::<usize>().ok()) else { continue };
        let Some(line) = c[from..].iter_mut().filter(|x| x["command"] == "sketch.line").nth(k - 1) else { continue };
        let q = |i: usize| -> Option<P2> { Some([line["params"]["points"][i][0].as_f64()?, line["params"]["points"][i][1].as_f64()?]) };
        let (Some(a), Some(b)) = (q(0), q(1)) else { continue };
        let along = |p: &P2| (p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1]);
        let (Some(lo), Some(hi)) = (at.iter().min_by(|x, y| along(x).total_cmp(&along(y))), at.iter().max_by(|x, y| along(x).total_cmp(&along(y)))) else { continue };
        line["params"]["points"] = json!([lo.map(r9), hi.map(r9)]);
    }
}

/// A point on the flat face a loft section picks.
fn loft_face(cadir: &Value, form: &Value) -> Option<V3> {
    let picks = if form["value"].is_null() { &form["picks"]["value"] } else { &form["value"]["picks"]["value"] };
    let [pk] = picks.as_array()?.as_slice() else { return None };
    picked_face(cadir, pk)
}

/// A point well inside a flat face a step picks, from the face's outline in the design's history
/// (the finished part may no longer have the face).
fn picked_face(cadir: &Value, pk: &Value) -> Option<V3> {
    if pk["target"]["kind"] != "native" || !pk["target"]["value"]["within"].is_null() {
        return None;
    }
    inside_face(cadir, pk, pk["resolved"][0]["value"].as_str().filter(|_| pk["resolved"][0]["kind"] == "face")?)
}

/// The design as it stood after a step, from its history: each kind's records by id.
type State<'a> = HashMap<&'static str, HashMap<&'a str, &'a Value>>;

const KINDS: [(&str, &str); 6] = [("face", "faces"), ("loop", "loops"), ("coedge", "coedges"), ("edge", "edges"), ("curve", "curves"), ("surface", "surfaces")];

/// The finished design as a state.
fn finished_state(cadir: &Value) -> State<'_> {
    KINDS.iter().map(|(_, many)| (*many, cadir["geometry"][many].as_array().into_iter().flatten().filter_map(|x| Some((x["id"].as_str()?, x))).collect())).collect()
}

fn state_of<'a>(cadir: &'a Value, eval: &'a Value) -> Option<State<'a>> {
    // (each state is told as what differs from another, back to the finished design)
    let evals = cadir["design"]["evaluations"].as_array()?;
    let mut way = vec![eval];
    while way.last()?["content"]["base"]["kind"] == "evaluation" {
        let id = &way.last()?["content"]["base"]["value"];
        way.push(evals.iter().find(|e| e["id"] == *id)?);
        if way.len() > evals.len() + 1 {
            return None;
        }
    }
    let mut out = finished_state(cadir);
    for e in way.iter().rev() {
        let d = &e["content"]["delta"];
        for x in d["removed"].as_array().into_iter().flatten() {
            if let (Some((_, many)), Some(id)) = (KINDS.iter().find(|k| x["kind"] == k.0), x["value"].as_str()) {
                out.get_mut(many)?.remove(id);
            }
        }
        for (_, many) in KINDS {
            for x in d["records"][many].as_array().into_iter().flatten() {
                if let Some(id) = x["id"].as_str() {
                    out.get_mut(many)?.insert(id, x);
                }
            }
        }
    }
    Some(out)
}

/// The design just before and just after the step `id`.
fn round_step<'a>(cadir: &'a Value, d: &Design, id: &str) -> Option<(State<'a>, State<'a>)> {
    let after = |f: &str| cadir["design"]["evaluations"].as_array()?.iter().find(|e| e["of"]["value"]["kind"] == "after" && e["of"]["value"]["value"]["value"] == f);
    let at = d.order.iter().position(|x| *x == id)?;
    let before = d.order[..at].iter().rev().find_map(|f| after(f))?;
    Some((state_of(cadir, before)?, state_of(cadir, after(id)?)?))
}

/// Whether the design's history says a step left every face and edge as it was. (Each state is
/// told as what differs from the one after it.)
fn changed_nothing(cadir: &Value, d: &Design, id: &str) -> bool {
    let after = |f: &str| cadir["design"]["evaluations"].as_array()?.iter().find(|e| e["of"]["value"]["kind"] == "after" && e["of"]["value"]["value"]["value"] == f);
    let Some(at) = d.order.iter().position(|x| *x == id) else { return false };
    let (Some(before), Some(now)) = (d.order[..at].iter().rev().find_map(|f| after(f)), after(id)) else { return false };
    let delta = &before["content"]["delta"];
    before["content"]["base"]["kind"] == "evaluation"
        && before["content"]["base"]["value"] == now["id"]
        && delta["removed"].as_array().is_none_or(|r| r.is_empty())
        && delta["records"].as_object().is_some_and(|r| r.iter().all(|(k, v)| k == "bodies" || v.as_array().is_none_or(|v| v.is_empty())))
}

/// The one edge of several a pick could be that was there before the step and gone after it: the
/// one it rounded or broke. A point on it.
fn edge_gone(cadir: &Value, d: &Design, id: &str, pick: &Value) -> Option<V3> {
    let could = pick["resolution"]["candidates"].as_array().filter(|a| !a.is_empty())?;
    let (before, after) = round_step(cadir, d, id)?;
    let middle = |st: &State, e: &str| -> Option<V3> {
        let c = &st["edges"].get(e)?["carrier"];
        let r = c["param_range"].as_array()?;
        curve_at(&st["curves"].get(c["curve"].as_str()?)?["geometry"], 0.5 * (r.first()?.as_f64()? + r.get(1)?.as_f64()?))
    };
    let mut gone: Vec<&str> = could.iter().filter_map(|x| x["value"].as_str()).filter(|e| before["edges"].contains_key(e) && !after["edges"].contains_key(e)).collect();
    // (one only cut shorter leaves an edge on the same line or circle)
    if gone.len() > 1 {
        let fresh: Vec<V3> = after["edges"].keys().filter(|e| !before["edges"].contains_key(*e)).filter_map(|e| middle(&after, e)).collect();
        gone.retain(|e| {
            let Some(g) = before["edges"][e]["carrier"]["curve"].as_str().and_then(|c| before["curves"].get(c)).map(|c| &c["geometry"]) else { return true };
            let g = if g["kind"] == "solved" { &g["value"] } else { g };
            let off = |p: V3, o: V3, a: V3| {
                let q = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
                let t = dot(q, a);
                (t, (dot(q, q) - t * t).max(0.0).sqrt())
            };
            let on = |p: &V3| match g["kind"].as_str() {
                Some("circle") => v3(&g["center"]).zip(v3(&g["axis"])).zip(g["radius"].as_f64()).is_some_and(|((o, a), r)| {
                    let (t, h) = off(*p, o, a);
                    t.abs() < 1e-3 && (h - r).abs() < 1e-3
                }),
                Some("line") => v3(&g["origin"]).zip(v3(&g["direction"])).is_some_and(|(o, a)| off(*p, o, a).1 < 1e-3),
                _ => false,
            };
            !fresh.iter().any(on)
        });
    }
    let [one] = gone[..] else { return None };
    middle(&before, one)
}

fn inside_state(st: &State, pk: &Value, fid: &str) -> Option<V3> {
    inside_face_of(&|k: &str, id: &str| st.get(k)?.get(id).copied(), pk, fid)
}

/// The faces a step deletes when Fusion's file doesn't say which: those there before it and gone
/// after, or the round one of them (a hole's wall, its floor gone with it).
fn deleted_faces(cadir: &Value, d: &Design, id: &str, picks: &[Value]) -> Option<Vec<V3>> {
    let (before, after) = round_step(cadir, d, id)?;
    let known: Vec<&str> = picks.iter().filter_map(|p| p["resolved"][0]["value"].as_str()).collect();
    let lost = picks.len() - known.len();
    let mut gone: Vec<&str> = before["faces"].keys().copied().filter(|f| !after["faces"].contains_key(f) && !known.contains(f)).collect();
    gone.sort();
    if gone.len() != lost {
        gone.retain(|f| before["faces"][f]["surface"].as_str().and_then(|s| before["surfaces"].get(s)).is_some_and(|s| s["geometry"]["value"]["kind"] == "cylinder"));
    }
    if lost == 0 || gone.len() != lost {
        return None;
    }
    known.into_iter().chain(gone).map(|f| inside_state(&before, &Value::Null, f)).collect()
}

/// The flat faces a step moves by `dist` when Fusion's file doesn't say which: a point on each.
fn moved_faces(cadir: &Value, d: &Design, id: &str, dist: f64, count: usize) -> Option<Vec<V3>> {
    let (before, after) = round_step(cadir, d, id)?;
    let plane = |st: &State, f: &str| -> Option<(V3, V3)> {
        let face = st["faces"].get(f)?;
        let g = &st["surfaces"].get(face["surface"].as_str()?)?["geometry"]["value"];
        let n = v3(&g["normal"]).filter(|_| g["kind"] == "plane")?;
        Some((v3(&g["origin"])?, if face["sense"] == "reversed" { n.map(|x| -x) } else { n }))
    };
    let mut ids: Vec<&str> = before["faces"].keys().copied().collect();
    ids.sort();
    let mut out = Vec::new();
    for f in ids {
        let (Some((o, n)), Some((o2, n2))) = (plane(&before, f), plane(&after, f)) else { continue };
        if dot(n, n2) > 1.0 - 1e-9 && (dot([o2[0] - o[0], o2[1] - o[1], o2[2] - o[2]], n) - dist).abs() < 1e-4 {
            out.push(inside_state(&before, &Value::Null, f)?);
        }
    }
    (out.len() == count).then_some(out)
}

/// Edges a round took that the edges picked don't lead to, by the design's history: a point on one
/// edge of each such run. (Fusion's round goes on past a notch in the edge it was given.)
fn also_rounded(cadir: &Value, d: &Design, id: &str, r: f64, picked: &[V3]) -> Vec<V3> {
    let Some((before, after)) = round_step(cadir, d, id) else { return Vec::new() };
    // each edge as its two ends, its middle and, when straight, its direction
    let shape = |st: &State, e: &str| -> Option<(V3, V3, V3, Option<V3>)> {
        let c = &st["edges"].get(e)?["carrier"];
        let g = &st["curves"].get(c["curve"].as_str()?)?["geometry"];
        let t = c["param_range"].as_array()?;
        let (t0, t1) = (t.first()?.as_f64()?, t.get(1)?.as_f64()?);
        let (a, b, m) = (curve_at(g, t0)?, curve_at(g, t1)?, curve_at(g, 0.5 * (t0 + t1))?);
        let g = if g["kind"] == "solved" { &g["value"] } else { g };
        Some((a, b, m, if g["kind"] == "line" { v3(&g["direction"]) } else { None }))
    };
    let less = |a: V3, b: V3| -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
    let len = |a: V3| dot(a, a).sqrt();
    let off = |p: V3, o: V3, a: V3| -> (f64, f64) {
        let v = less(p, o);
        let h = dot(v, a);
        (len([v[0] - h * a[0], v[1] - h * a[1], v[2] - h * a[2]]), h)
    };
    // the rounds the step made
    let rounds: Vec<&Value> = after["faces"].iter().filter(|(f, _)| !before["faces"].contains_key(*f)).filter_map(|(_, f)| Some(&after["surfaces"].get(f["surface"].as_str()?)?["geometry"]["value"])).collect();
    let by_round = |m: V3, dir: Option<V3>| -> bool {
        rounds.iter().any(|g| {
            let Some(a) = v3(&g["axis"]) else { return false };
            let gap = match (g["kind"].as_str(), dir) {
                (Some("cylinder"), Some(u)) if (g["radius"].as_f64().unwrap_or(0.0) - r).abs() < 1e-3 && dot(u, a).abs() > 1.0 - 1e-6 => v3(&g["origin"]).map(|o| off(m, o, a).0),
                (Some("torus"), None) if (g["minor_radius"].as_f64().unwrap_or(0.0) - r).abs() < 1e-3 => v3(&g["center"]).map(|o| {
                    let (rho, h) = off(m, o, a);
                    (rho - g["major_radius"].as_f64().unwrap_or(0.0)).hypot(h)
                }),
                _ => None,
            };
            // (a square corner stands off its round's axis by the radius times root two; an edge the
            // round only swallows is anywhere)
            gap.is_some_and(|x| (x - std::f64::consts::SQRT_2 * r).abs() < 0.01 * r)
        })
    };
    let still: Vec<(V3, V3, V3, Option<V3>)> = after["edges"].keys().filter_map(|e| shape(&after, e)).collect();
    let on = |p: V3, s: &(V3, V3, V3, Option<V3>)| -> bool {
        let Some(u) = s.3 else { return len(less(p, s.2)) < 1e-4 };
        let (rho, _) = off(p, s.0, u);
        rho < 1e-4 && dot(less(p, s.0), less(p, s.1)) <= 0.0
    };
    let mut ids: Vec<&str> = before["edges"].keys().copied().filter(|e| !after["edges"].contains_key(e)).collect();
    ids.sort();
    let gone: Vec<(V3, V3, V3, Option<V3>)> = ids.iter().filter_map(|e| shape(&before, e)).filter(|s| by_round(s.2, s.3) && !still.iter().any(|t| on(s.2, t))).collect();
    // from the edges picked along those that meet them; what is left is picked too
    let mut seen: Vec<bool> = gone.iter().map(|s| picked.iter().any(|p| on(*p, s) || len(less(*p, s.2)) < 1e-3)).collect();
    if !seen.contains(&true) {
        return Vec::new();
    }
    let mut out = Vec::new();
    loop {
        while let Some(i) = (0..gone.len()).find(|&i| !seen[i] && (0..gone.len()).any(|j| seen[j] && [gone[i].0, gone[i].1].iter().any(|p| [gone[j].0, gone[j].1].iter().any(|q| len(less(*p, *q)) < 1e-3)))) {
            seen[i] = true;
        }
        let Some(i) = (0..gone.len()).find(|&i| !seen[i] && gone[i].3.is_some()) else { return out };
        seen[i] = true;
        out.push(gone[i].2);
    }
}

fn inside_face(cadir: &Value, pk: &Value, fid: &str) -> Option<V3> {
    let old = cadir["design"]["evaluations"].as_array().into_iter().flatten().map(|e| &e["content"]["delta"]["records"]);
    let states: Vec<&Value> = old.chain(std::iter::once(&cadir["geometry"])).collect();
    inside_face_of(&|k: &str, id: &str| states.iter().find_map(|r| r[k].as_array()?.iter().find(|x| x["id"] == id)), pk, fid)
}

fn inside_face_of<'a>(get: &dyn Fn(&str, &str) -> Option<&'a Value>, pk: &Value, fid: &str) -> Option<V3> {
    let srf = &pk["witness"]["surface"];
    let face = get("faces", fid)?;
    // (a round wall: at some way round it, the middle of the widest stretch between its edges)
    let g = &get("surfaces", face["surface"].as_str()?)?["geometry"]["value"];
    // (a cone's widens along its axis)
    let slope = if g["kind"] == "cone" && (g["ratio"].is_null() || g["ratio"] == 1.0) { g["half_angle"].as_f64().map(f64::tan) } else { None };
    if let (true, Some(o), Some(a), Some(rad)) = (g["kind"] == "cylinder" || slope.is_some(), v3(&g["origin"]), v3(&g["axis"]), g["radius"].as_f64()) {
        let k = (0..3).min_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))?;
        let mut x = [0.0; 3];
        x[k] = 1.0;
        let h = dot(x, a);
        let x: V3 = std::array::from_fn(|i| x[i] - h * a[i]);
        let l = dot(x, x).sqrt();
        let x = x.map(|t| t / l);
        let y = [a[1] * x[2] - a[2] * x[1], a[2] * x[0] - a[0] * x[2], a[0] * x[1] - a[1] * x[0]];
        let turn = 2.0 * std::f64::consts::PI;
        let mut segs: Vec<(P2, P2)> = Vec::new();
        for lid in face["loops"]["loops"].as_array()? {
            for ce in get("loops", lid.as_str()?)?["boundary"]["coedges"].as_array()? {
                let car = &get("edges", get("coedges", ce.as_str()?)?["edge"].as_str()?)?["carrier"];
                let c = &get("curves", car["curve"].as_str()?)?["geometry"];
                let r = car["param_range"].as_array()?;
                let (u, v) = (r.first()?.as_f64()?, r.get(1)?.as_f64()?);
                let at = |i: usize| -> Option<P2> {
                    let q = curve_at(c, u + (v - u) * i as f64 / 48.0)?;
                    let q: V3 = std::array::from_fn(|j| q[j] - o[j]);
                    Some([dot(q, y).atan2(dot(q, x)), dot(q, a)])
                };
                for i in 0..48 {
                    segs.push((at(i)?, at(i + 1)?));
                }
            }
        }
        let mut best: Option<(f64, f64, f64)> = None;
        for i in 0..24 {
            let th = (i as f64 + 0.37) * turn / 24.0;
            let mut ts: Vec<f64> = segs
                .iter()
                .filter_map(|(p, q)| {
                    // (each angle measured from this one, the short way round)
                    let near = |t: f64| (t - th + 0.5 * turn).rem_euclid(turn) - 0.5 * turn;
                    let (p0, q0) = (near(p[0]), near(q[0]));
                    ((p0 > 0.0) != (q0 > 0.0) && (p0 - q0).abs() < 0.25 * turn).then(|| p[1] + (q[1] - p[1]) * p0 / (p0 - q0))
                })
                .collect();
            ts.sort_by(f64::total_cmp);
            if ts.len() % 2 != 0 {
                continue;
            }
            for w in ts.chunks(2) {
                if best.is_none_or(|b| w[1] - w[0] > b.0 + 1e-6) {
                    best = Some((w[1] - w[0], th, 0.5 * (w[0] + w[1])));
                }
            }
        }
        let (_, th, t) = best.filter(|b| b.0 > 1e-3)?;
        let rad = rad + t * slope.unwrap_or(0.0);
        return Some(std::array::from_fn(|i| o[i] + rad * (th.cos() * x[i] + th.sin() * y[i]) + t * a[i]));
    }
    let (o, n) = match (v3(&srf["origin"]), v3(&srf["normal"])) {
        (Some(o), Some(n)) if srf["kind"] == "plane" => (o, n),
        _ => {
            let g = &get("surfaces", face["surface"].as_str()?)?["geometry"]["value"];
            (v3(&g["origin"]).filter(|_| g["kind"] == "plane")?, v3(&g["normal"])?)
        }
    };
    let k = (0..3).min_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))?;
    let mut x = [0.0; 3];
    x[k] = 1.0;
    let h = dot(x, n);
    let x: V3 = std::array::from_fn(|i| x[i] - h * n[i]);
    let l = dot(x, x).sqrt();
    let x = x.map(|t| t / l);
    let y = [n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]];
    let mut segs: Vec<(P2, P2)> = Vec::new();
    for lid in face["loops"]["loops"].as_array()? {
        for ce in get("loops", lid.as_str()?)?["boundary"]["coedges"].as_array()? {
            let car = &get("edges", get("coedges", ce.as_str()?)?["edge"].as_str()?)?["carrier"];
            let g = &get("curves", car["curve"].as_str()?)?["geometry"];
            let r = car["param_range"].as_array()?;
            let (a, b) = (r.first()?.as_f64()?, r.get(1)?.as_f64()?);
            let at = |i: usize| -> Option<P2> {
                let q = curve_at(g, a + (b - a) * i as f64 / 48.0)?;
                let q: V3 = std::array::from_fn(|j| q[j] - o[j]);
                Some([dot(q, x), dot(q, y)])
            };
            for i in 0..48 {
                segs.push((at(i)?, at(i + 1)?));
            }
        }
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in segs.iter().flat_map(|s| [s.0, s.1]) {
        for i in 0..2 {
            lo[i] = lo[i].min(q[i]);
            hi[i] = hi[i].max(q[i]);
        }
    }
    let clear = |p: P2| -> f64 {
        let (mut odd, mut near) = (false, f64::MAX);
        for (a, b) in &segs {
            if (a[1] > p[1]) != (b[1] > p[1]) && a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) > p[0] {
                odd = !odd;
            }
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l2 = dx * dx + dy * dy;
            let t = if l2 < 1e-30 { 0.0 } else { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) };
            near = near.min((p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy));
        }
        if odd { near } else { -1.0 }
    };
    let best = (0..41 * 41).map(|i| [lo[0] + (hi[0] - lo[0]) * ((i % 41) as f64 + 0.5) / 41.0, lo[1] + (hi[1] - lo[1]) * ((i / 41) as f64 + 0.5) / 41.0]).max_by(|a, b| clear(*a).total_cmp(&clear(*b)))?;
    (clear(best) > 1e-4).then(|| std::array::from_fn(|i| o[i] + best[0] * x[i] + best[1] * y[i]))
}

/// A feature's profiles: their sketch and the curves to draw (each region's outer loop and holes,
/// a ring and the region filling its hole as one).
#[allow(clippy::type_complexity)]
fn profile_curves<'a>(d: &Design<'a>, v: &'a Value, name: &str) -> Result<(&'a str, Vec<&'a str>, Option<Vec<(Vec<&'a str>, Vec<Vec<&'a str>>)>>), String> {
    // the regions: each a sketch region of one sketch
    let picks = v["profile"]["picks"]["value"].as_array().ok_or(format!("{name}: no profiles"))?;
    let mut sketch: Option<&str> = None;
    // each region: its outer loop and its holes, as sets of curve ids
    let mut regions: Vec<(Vec<&str>, Vec<Vec<&str>>)> = Vec::new();
    // (a profile taken as every region of a sketch: no loops to name)
    let mut every = false;
    for pk in picks {
        // (a closed curve picked as the profile: the region inside it; a whole sketch:
        // every curve in it)
        if pk["target"]["kind"] == "sketch_entity" {
            let eid = pk["target"]["value"].as_str().ok_or("a profile curve without its id")?;
            let e = d.entities.get(eid).ok_or(format!("{name}: its profile curve isn't known"))?;
            let sk = e["sketch"].as_str().ok_or("a curve without its sketch")?;
            if sketch.is_some_and(|s| s != sk) {
                return Err(format!("{name}: profiles from two sketches"));
            }
            let k = curve_of(e)["kind"].as_str().unwrap_or("");
            if !["circle", "ellipse", "nurbs"].contains(&k) {
                return Err(format!("{name}: a profile given as a {k}"));
            }
            sketch = Some(sk);
            regions.push((vec![eid], Vec::new()));
            continue;
        }
        // (a profile Fusion gives only by its own number within a sketch: taken as the whole
        // sketch, every region in it; the check says whether that was it)
        let whole_of = if pk["target"]["kind"] == "native" { pk["target"]["value"]["within"]["value"].as_str().filter(|_| pk["target"]["value"]["within"]["kind"] == "sketch") } else { None };
        if pk["target"]["kind"] == "sketch" || whole_of.is_some() {
            let sk = whole_of.or_else(|| pk["target"]["value"].as_str()).ok_or("a profile sketch without its id")?;
            if sketch.is_some_and(|s| s != sk) {
                return Err(format!("{name}: profiles from two sketches"));
            }
            sketch = Some(sk);
            let mut all: Vec<&str> = d.entities.iter().filter(|(_, e)| e["sketch"].as_str() == Some(sk) && curve_of(e)["kind"] != "point").map(|(id, _)| *id).collect();
            all.sort();
            regions.push((all, Vec::new()));
            every = true;
            continue;
        }
        if pk["target"]["kind"] != "sketch_region" {
            return Err(format!("{name}: a profile given as {}", pk["target"]["kind"]));
        }
        let t = &pk["target"]["value"];
        let sk = t["sketch"].as_str().ok_or("a region without its sketch")?;
        if sketch.is_some_and(|s| s != sk) {
            return Err(format!("{name}: profiles from two sketches"));
        }
        sketch = Some(sk);
        let reg = &t["region"];
        fn ids(a: &Value) -> Vec<&str> {
            let mut v: Vec<&str> = a.as_array().into_iter().flatten().filter_map(|e| e["entity"].as_str()).collect();
            v.sort();
            v
        }
        regions.push((ids(&reg["outer"]), reg["holes"].as_array().into_iter().flatten().map(ids).collect()));
    }
    // (every curve round the regions as Fusion gives them: drawn when the regions are picked
    // by points, each region on its own)
    let mut drawn: Vec<&str> = Vec::new();
    for (o, hs) in &regions {
        for eid in o.iter().chain(hs.iter().flatten()) {
            if !drawn.contains(eid) {
                drawn.push(eid);
            }
        }
    }
    DRAWN.with(|x| *x.borrow_mut() = drawn.iter().map(|s| s.to_string()).collect());
    // (a ring and the region filling its hole are one solid: the hole and the filling
    // region dropped, so that they extrude as one)
    loop {
        let mut merged = false;
        'r: for i in 0..regions.len() {
            for h in 0..regions[i].1.len() {
                if let Some(j) = (0..regions.len()).find(|&j| j != i && regions[j].0 == regions[i].1[h] && regions[j].1.is_empty()) {
                    regions[i].1.remove(h);
                    regions.remove(j);
                    merged = true;
                    break 'r;
                }
            }
        }
        if !merged {
            break;
        }
    }
    let mut curves: Vec<&str> = Vec::new();
    for (o, hs) in &regions {
        for eid in o.iter().chain(hs.iter().flatten()) {
            if !curves.contains(eid) {
                curves.push(eid);
            }
        }
    }
    let sk = sketch.ok_or(format!("{name}: no profiles"))?;
    Ok((sk, curves, (!every).then_some(regions)))
}

/// The commands drawing a feature's own sketch: its curves on its sketch's plane.
fn sketch_cmds(d: &Design, c: &mut Vec<Value>, sk: &str, curves: &[&str], sname: &str, name: &str) -> Result<HashMap<String, String>, String> {
    let pl = d.sketches.get(sk).ok_or(format!("{name}: its sketch's plane isn't known"))?;
    // (square to the axes, 1e-6 is exact enough, and it joins ends Fusion leaves a hair apart)
    let square = pl.x.iter().chain(&pl.y).all(|k| k.abs() < 1e-6 || k.abs() > 1.0 - 1e-6);
    let r: fn(f64) -> f64 = if square && !FINE.with(|x| x.get()) { r6 } else { r9 };
    c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": pl.o.map(r), "x_dir": pl.x.map(r), "y_dir": pl.y.map(r)}, "name": sname}}));
    // (each curve's id as SolidCraft numbers them, per kind in the order drawn)
    let mut ids: HashMap<String, String> = HashMap::new();
    let mut count: HashMap<char, u32> = HashMap::new();
    for eid in curves {
        let e = d.entities.get(eid).ok_or(format!("{name}: a region curve that isn't in its sketch"))?;
        let cmd = curve_cmd(e, r).map_err(|x| format!("{name}: {x}"))?;
        let letter = match cmd["command"].as_str().unwrap_or("") {
            "sketch.line" => 'l',
            "sketch.circle.center" => 'c',
            "sketch.arc.three_point" => 'a',
            "sketch.spline.control_knots" => 's',
            _ => 'e',
        };
        let k = count.entry(letter).or_insert(0);
        *k += 1;
        ids.insert(eid.to_string(), format!("{letter}{k}"));
        c.push(cmd);
    }
    c.push(json!({"command": "sketch.finish", "params": {}}));
    Ok(ids)
}

/// The profiles of named regions, as SolidCraft finds them: each its outer loop (made of these
/// curves or pieces of them) and its holes. `None`: every profile drawn.
fn profiles_param(regions: &Option<Vec<(Vec<&str>, Vec<Vec<&str>>)>>, ids: &HashMap<String, String>) -> Option<Value> {
    let regions = regions.as_ref()?;
    let names = |v: &Vec<&str>| -> Vec<String> {
        let mut out: Vec<String> = v.iter().filter_map(|e| ids.get(*e).cloned()).collect();
        out.dedup();
        out
    };
    let mut out = Vec::new();
    let mut seen: Vec<Vec<String>> = Vec::new();
    let mut twins = false;
    for (o, hs) in regions {
        let mut loops = vec![json!({"curves": names(o), "outer": true})];
        let mut key: Vec<String> = names(o);
        for h in hs {
            loops.push(json!({"curves": names(h)}));
            key.extend(names(h));
        }
        key.sort();
        key.dedup();
        if seen.contains(&key) {
            twins = true;
        }
        seen.push(key);
        out.push(json!({"loops": loops}));
    }
    // (two regions bounded by the same curves, told apart only by which piece of a curve they
    // take: SolidCraft can't pick them by curves. The sketch holds only these regions' curves,
    // so when every region is picked, extrude all of them; the check catches a wrong guess)
    if twins {
        return None;
    }
    Some(json!(out))
}


/// A split's plane: a principal plane or one cadmpeg resolves, as (a point on it, its normal).
fn split_plane(d: &Design, tools: &Value) -> Option<(V3, V3)> {
    let inp = tools["inputs"].as_array()?.first()?;
    let pk = inp["reference"]["value"]["picks"]["value"].as_array()?.first()?;
    if pk["target"]["kind"] == "principal" {
        let n = match pk["target"]["value"]["entity"].as_str()? {
            "xy_plane" => [0.0, 0.0, 1.0],
            "xz_plane" => [0.0, 1.0, 0.0],
            "yz_plane" => [1.0, 0.0, 0.0],
            _ => return None,
        };
        return Some(([0.0; 3], n));
    }
    if pk["target"]["kind"] == "datum" {
        let el = &d.feats.get(pk["target"]["value"]["feature"].as_str()?)?["definition"]["operation"]["value"]["element"];
        let r = &el["value"]["resolved"];
        return if el["kind"] == "plane" { Some((v3(&r["origin"])?, v3(&r["normal"])?)) } else { None };
    }
    let r = &pk["resolved"][0]["value"];
    Some((v3(&r["origin"])?, v3(&r["normal"])?))
}

/// The finished body that a split across a plane cut `solid` from (or `solid` itself, when it is
/// the piece that kept the body's name): what the steps before the split work on. Empty when the
/// file doesn't say which, but there is only one.
fn split_from<'a>(d: &Design<'a>, k: usize, solid: &str) -> Option<&'a str> {
    let live: Vec<&Value> = d.order.iter().filter_map(|id| d.feats.get(*id).copied()).filter(|f| f["suppressed"]["value"] != true).collect();
    let mut splits = live.iter().enumerate().filter(|(_, f)| f["definition"]["operation"]["kind"] == "split");
    let (at, f) = splits.next()?;
    let m = &f["definition"]["operation"]["value"]["mode"];
    if splits.next().is_some() || m["tools"]["kind"] != "plane" || m["kept"]["kind"] != "all" {
        return None;
    }
    let starts = live[..at].iter().filter(|f| f["definition"]["operation"]["value"]["output"]["boolean"]["kind"] == "new_body").count();
    // (several split at once: the one this body was started as)
    let at_once = step_bodies(d, &m["targets"]);
    let of = |b: &Vec<&'a str>| if b.len() == 1 { Some(b[0]) } else { b.iter().find(|x| **x == solid || body_no(x) == Some(k + 1)).copied() };
    if at_once.as_ref().is_some_and(|b| b.len() > 1 && of(b).is_none()) {
        return None;
    }
    let Some(from) = at_once.as_ref().and_then(of) else {
        return (starts == 1).then_some("");
    };
    let before = |b: &str| live[..at].iter().any(|f| step_bodies(d, &f["definition"]["operation"]["value"]).is_some_and(|x| x.contains(&b)));
    (from == solid || !before(solid)).then_some(from)
}

/// The plane two finished bodies meet at, when they lie on either side of one square to an axis:
/// a point on it and its normal. What split them, when the file doesn't say.
fn meeting_plane(d: &Design, a: &str, b: &str) -> Option<(V3, V3)> {
    let (p, q) = (d.boxes.get(a)?, d.boxes.get(b)?);
    let mut at: Option<(V3, V3)> = None;
    for k in 0..3 {
        for (hi, lo) in [(p[k + 3], q[k]), (q[k + 3], p[k])] {
            if (hi - lo).abs() < 1e-4 {
                if at.is_some() {
                    return None;
                }
                let (mut o, mut n) = ([0.0; 3], [0.0; 3]);
                o[k] = 0.5 * (hi + lo);
                n[k] = 1.0;
                at = Some((o, n));
            }
        }
    }
    at
}

/// The finished bodies that one split across a plane made of one body, the one that kept its name
/// first: until the split they are the same body, whichever of them a step's picks ended up on.
fn split_pieces<'a>(d: &Design<'a>) -> Vec<&'a str> {
    let live: Vec<&'a Value> = d.order.iter().filter_map(|id| d.feats.get(*id).copied()).filter(|f| f["suppressed"]["value"] != true).collect();
    let mut splits = live.iter().enumerate().filter(|(_, f)| f["definition"]["operation"]["kind"] == "split");
    let Some((at, f)) = splits.next() else { return Vec::new() };
    let m = &f["definition"]["operation"]["value"]["mode"];
    let unsaid = m["tools"]["kind"] == "geometry" && m["tools"]["tools"]["picks"]["value"].as_array().is_some_and(|p| p.len() == 1 && p[0]["resolved"].is_null());
    if splits.next().is_some() || m["tools"]["kind"] != "plane" && !unsaid || m["kept"]["kind"] != "all" {
        return Vec::new();
    }
    let Some(from) = step_bodies(d, &m["targets"]).filter(|b| b.len() == 1).map(|b| b[0]) else { return Vec::new() };
    // (numbered after every body there was before it)
    let made = live[..at]
        .iter()
        .filter(|f| {
            let op = &f["definition"]["operation"];
            op["value"]["output"]["boolean"]["kind"] == "new_body" || op["kind"] == "pattern" && op["value"]["seeds"]["kind"] == "bodies"
        })
        .count();
    let solids = d.geom["bodies"].as_array().into_iter().flatten().filter(|b| b["kind"] == "solid").filter_map(|b| b["id"].as_str());
    let mut new: Vec<&'a str> = solids.filter(|b| *b != from && body_no(b).is_some_and(|n| n > made)).collect();
    // (one more than the split could make: some other step's)
    if new.len() != 1 || live[at + 1..].iter().any(|f| f["definition"]["operation"]["value"]["output"]["boolean"]["kind"] == "new_body") {
        return Vec::new();
    }
    if unsaid && meeting_plane(d, from, new[0]).is_none() {
        return Vec::new();
    }
    new.insert(0, from);
    new
}

/// The finished body that `solid` was made from as its mirror image (a pattern's other half), when
/// one mirror of one body made it and no step before that worked on it.
fn mirrored_from<'a>(d: &Design<'a>, solid: &str) -> Option<&'a str> {
    let live: Vec<&'a Value> = d.order.iter().filter_map(|id| d.feats.get(*id).copied()).filter(|f| f["suppressed"]["value"] != true).collect();
    let of = |f: &Value| {
        let op = &f["definition"]["operation"];
        op["kind"] == "pattern" && op["value"]["layout"]["kind"] == "mirror" && op["value"]["seeds"]["kind"] == "bodies"
    };
    let at = live.iter().position(|f| of(f))?;
    if live[at + 1..].iter().any(|f| of(f)) {
        return None;
    }
    let picks = live[at]["definition"]["operation"]["value"]["seeds"]["bodies"]["picks"]["value"].as_array().filter(|p| p.len() == 1)?;
    let rs = picks[0]["resolved"].as_array().filter(|r| r.len() == 1)?;
    let from = rs[0]["value"].as_str().filter(|b| *b != solid && d.boxes.contains_key(b))?;
    // (numbered after the bodies started before it)
    let starts = live[..at].iter().filter(|f| f["definition"]["operation"]["value"]["output"]["boolean"]["kind"] == "new_body").count();
    let before = live[..at].iter().any(|f| step_bodies(d, &f["definition"]["operation"]["value"]).is_some_and(|x| x.contains(&solid)));
    (!before && body_no(solid).is_some_and(|n| n > starts)).then_some(from)
}

/// A design split into two pattern halves across a plane, kept as two bodies: the half Fusion
/// shows (the one the steps after the split work on, else the one split), its finished id and
/// box. None when the timeline has no such split.
pub fn split_half(cadir: &Value) -> Option<(String, [f64; 6])> {
    let d = read(cadir).ok()?;
    let live: Vec<&Value> = d.order.iter().filter_map(|id| d.feats.get(*id).copied()).filter(|f| f["suppressed"]["value"] != true).collect();
    let at = live.iter().position(|f| {
        let op = &f["definition"]["operation"];
        op["kind"] == "split" && op["value"]["mode"]["tools"]["kind"] == "plane" && op["value"]["mode"]["kept"]["kind"] == "all"
    })?;
    let split = &live[at]["definition"]["operation"]["value"];
    let target = step_bodies(&d, &split["mode"]["targets"])?.first().copied()?;
    let mut votes: HashMap<&str, usize> = HashMap::new();
    for f in &live[at + 1..] {
        if let Some(bs) = step_bodies(&d, &f["definition"]["operation"]["value"]) {
            for b in bs {
                *votes.entry(b).or_default() += 1;
            }
        }
    }
    // (with no step after it, nothing says one half matters more: both are kept)
    let keep = votes.iter().max_by_key(|(_, n)| **n).map(|(b, _)| *b)?;
    let _ = target;
    Some((keep.to_string(), *d.boxes.get(keep)?))
}

// ---- region points: each Fusion sketch region picked by a point inside it ----
//
// Fusion names a region by the curve pieces round it: a curve split where other curves meet
// it, each piece by its number along the curve (a line from its start, a circle or ellipse from
// its own zero angle, counter-clockwise). SolidCraft names a region by its curves, which can't
// tell apart two regions bounded by the same curves; a point inside the region can.

type P2 = [f64; 2];

/// Where part of an ellipse starts and ends, in its own angle; None for a whole one.
fn part_of_ellipse(v: &Value) -> Option<(f64, f64)> {
    let tau = 2.0 * std::f64::consts::PI;
    let (a, mut b) = (v["range"][0].as_f64()?, v["range"][1].as_f64()?);
    if b < a {
        b += tau;
    }
    (b - a > 1e-6 && b - a < tau - 1e-6).then_some((a, b))
}

/// A replay's own ellipse or spline command as points along it.
pub(crate) fn drawn_points(command: &str, p: &Value) -> Option<Vec<P2>> {
    let xy = |q: &Value| Some([q[0].as_f64()?, q[1].as_f64()?]);
    let named = |q: &Value| json!({"u": q[0], "v": q[1]});
    let g = match command {
        "sketch.ellipse" => {
            let (c, m) = (xy(&p["center"])?, xy(&p["major"])?);
            let ra = (m[0] - c[0]).hypot(m[1] - c[1]);
            json!({"kind": "ellipse", "value": {"center": named(&p["center"]), "major": [(m[0] - c[0]) / ra, (m[1] - c[1]) / ra], "radii": [ra, p["minor_radius"]]}})
        }
        "sketch.spline.control_knots" => {
            let poles = match p["weights"].as_array() {
                Some(w) => json!({"kind": "rational", "points": p["points"].as_array()?.iter().zip(w).map(|(q, w)| json!({"point": named(q), "weight": w})).collect::<Vec<_>>()}),
                None => json!({"kind": "polynomial", "points": p["points"].as_array()?.iter().map(named).collect::<Vec<_>>()}),
            };
            json!({"kind": "nurbs", "value": {"degree": p["degree"], "knots": p["knots"], "poles": poles}})
        }
        _ => return None,
    };
    let (mut pts, closed) = polyline_of(&g)?;
    if closed {
        pts.push(pts[0]);
    }
    Some(pts)
}

/// A sketch curve as a polyline, and whether it closes on itself (None: a kind not sampled).
fn polyline(e: &Value) -> Option<(Vec<P2>, bool)> {
    polyline_of(curve_of(e))
}

fn polyline_of(def: &Value) -> Option<(Vec<P2>, bool)> {
    let v = &def["value"];
    let tau = 2.0 * std::f64::consts::PI;
    match def["kind"].as_str()? {
        "line" => Some((vec![uv(&v["start"])?, uv(&v["end"])?], false)),
        "circle" => {
            let (c, r) = (uv(&v["center"])?, v["radius"].as_f64()?);
            let n = 1440;
            Some(((0..n).map(|i| {
                let t = tau * i as f64 / n as f64;
                [c[0] + r * t.cos(), c[1] + r * t.sin()]
            }).collect(), true))
        }
        "arc" => {
            let (c, r) = (uv(&v["center"])?, v["radius"].as_f64()?);
            let (t0, mut t1) = (v["start"].as_f64()?, v["end"].as_f64()?);
            if t1 < t0 {
                t1 += tau;
            }
            let n = (((t1 - t0) / tau * 1440.0).ceil() as usize).max(8);
            Some(((0..=n).map(|i| {
                let t = t0 + (t1 - t0) * i as f64 / n as f64;
                [c[0] + r * t.cos(), c[1] + r * t.sin()]
            }).collect(), false))
        }
        "ellipse" => {
            let c = uv(&v["center"])?;
            let m = v["major"].as_array()?;
            let r = v["radii"].as_array()?;
            let (mx, my, ra, rb) = (m[0].as_f64()?, m[1].as_f64()?, r[0].as_f64()?, r[1].as_f64()?);
            if let Some((t0, t1)) = part_of_ellipse(v) {
                let n = (((t1 - t0) / tau * 1440.0).ceil() as usize).max(8);
                return Some(((0..=n).map(|i| {
                    let t = t0 + (t1 - t0) * i as f64 / n as f64;
                    let (a, b) = (ra * t.cos(), rb * t.sin());
                    [c[0] + a * mx - b * my, c[1] + a * my + b * mx]
                }).collect(), false));
            }
            let n = 1440;
            Some(((0..n).map(|i| {
                let t = tau * i as f64 / n as f64;
                let (a, b) = (ra * t.cos(), rb * t.sin());
                [c[0] + a * mx - b * my, c[1] + a * my + b * mx]
            }).collect(), true))
        }
        "nurbs" => {
            let deg = v["degree"].as_u64()? as usize;
            let knots: Vec<f64> = v["knots"].as_array()?.iter().filter_map(|k| k.as_f64()).collect();
            let poles = &v["poles"];
            let raw = poles["points"].as_array()?;
            let (pts, w): (Vec<P2>, Vec<f64>) = if poles["kind"] == "polynomial" {
                (raw.iter().filter_map(uv).collect(), vec![1.0; raw.len()])
            } else {
                (raw.iter().filter_map(|q| uv(&q["point"])).collect(), raw.iter().filter_map(|q| q["weight"].as_f64()).collect())
            };
            if pts.len() != raw.len() || w.len() != pts.len() || knots.len() != pts.len() + deg + 1 || pts.len() <= deg {
                return None;
            }
            let (lo, hi) = (knots[deg], knots[pts.len()]);
            let at = |u: f64| -> P2 {
                // (de Boor in homogeneous coordinates)
                let mut k = deg;
                while k + 1 < pts.len() && u >= knots[k + 1] {
                    k += 1;
                }
                let mut dd: Vec<[f64; 3]> = (0..=deg).map(|j| {
                    let i = k - deg + j;
                    [pts[i][0] * w[i], pts[i][1] * w[i], w[i]]
                }).collect();
                for r in 1..=deg {
                    for j in (r..=deg).rev() {
                        let i = k - deg + j;
                        let den = knots[i + deg + 1 - r] - knots[i];
                        let a = if den.abs() < 1e-300 { 0.0 } else { (u - knots[i]) / den };
                        for q in 0..3 {
                            dd[j][q] = (1.0 - a) * dd[j - 1][q] + a * dd[j][q];
                        }
                    }
                }
                [dd[deg][0] / dd[deg][2], dd[deg][1] / dd[deg][2]]
            };
            let n = 64 * pts.len();
            Some(((0..=n).map(|i| at(lo + (hi - lo) * i as f64 / n as f64)).collect(), false))
        }
        _ => None,
    }
}

/// Where segment a0-a1 meets b0-b1, as the fraction along a (touching ends count).
fn seg_hit(a0: P2, a1: P2, b0: P2, b1: P2, eps: f64) -> Vec<f64> {
    let (dx, dy) = (a1[0] - a0[0], a1[1] - a0[1]);
    let (ex, ey) = (b1[0] - b0[0], b1[1] - b0[1]);
    let la = (dx * dx + dy * dy).sqrt();
    if la < 1e-15 {
        return vec![];
    }
    let den = dx * ey - dy * ex;
    let mut out = Vec::new();
    // (an end of b on a, or of a on b: a curve ending on another splits it)
    let near = |p: P2| -> Option<f64> {
        let t = ((p[0] - a0[0]) * dx + (p[1] - a0[1]) * dy) / (la * la);
        if !(-1e-9..=1.0 + 1e-9).contains(&t) {
            return None;
        }
        let q = [a0[0] + t * dx, a0[1] + t * dy];
        (((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() < eps).then_some(t.clamp(0.0, 1.0))
    };
    for p in [b0, b1] {
        if let Some(t) = near(p) {
            out.push(t);
        }
    }
    if den.abs() > 1e-15 * la * (ex * ex + ey * ey).sqrt() {
        let t = ((b0[0] - a0[0]) * ey - (b0[1] - a0[1]) * ex) / den;
        let s = ((b0[0] - a0[0]) * dy - (b0[1] - a0[1]) * dx) / den;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&s) {
            out.push(t);
        }
    }
    out
}

/// A point inside each picked region of a feature's profile, in its sketch's plane; None when
/// a pick isn't a region or a region's pieces can't be worked out (the curves are used then).
fn region_points(d: &Design, v: &Value) -> Option<Vec<P2>> {
    let picks = v["profile"]["picks"]["value"].as_array()?;
    let mut sk: Option<&str> = None;
    for pk in picks {
        if pk["target"]["kind"] != "sketch_region" {
            return None;
        }
        let s = pk["target"]["value"]["sketch"].as_str()?;
        if sk.is_some_and(|x| x != s) {
            return None;
        }
        sk = Some(s);
    }
    let sk = sk?;
    // (every drawn curve of the sketch splits the others; construction lines don't)
    let mut curves: Vec<(&str, Vec<P2>, bool)> = Vec::new();
    let mut ids: Vec<&&str> = d.entities.keys().collect();
    ids.sort();
    for id in ids {
        let e = d.entities[*id];
        if e["sketch"].as_str() != Some(sk) || e["construction"] == true || curve_of(e)["kind"] == "point" {
            continue;
        }
        let Some((p, closed)) = polyline(e) else { if std::env::var("F3D_REGION_DEBUG").is_ok() { eprintln!("region: no polyline for {}", curve_of(e)["kind"]); } return None };
        curves.push((id, p, closed));
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for (_, p, _) in &curves {
        for q in p {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    }
    let scale = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-3);
    let eps = 1e-6 * scale.max(1.0);
    // each curve's split places, as polyline parameters (segment index + fraction), sorted
    let mut cache: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut splits = |i: usize| -> Vec<f64> {
        if let Some(s) = cache.get(curves[i].0) {
            return s.clone();
        }
        let (_, a, closed) = &curves[i];
        let na = if *closed { a.len() } else { a.len() - 1 };
        let mut ts: Vec<f64> = Vec::new();
        for (j, (_, b, bc)) in curves.iter().enumerate() {
            if j == i {
                continue;
            }
            let nb = if *bc { b.len() } else { b.len() - 1 };
            for sa in 0..na {
                let (a0, a1) = (a[sa], a[(sa + 1) % a.len()]);
                let (x0, x1) = (a0[0].min(a1[0]) - eps, a0[0].max(a1[0]) + eps);
                let (y0, y1) = (a0[1].min(a1[1]) - eps, a0[1].max(a1[1]) + eps);
                for sb in 0..nb {
                    let (b0, b1) = (b[sb], b[(sb + 1) % b.len()]);
                    if b0[0].max(b1[0]) < x0 || b0[0].min(b1[0]) > x1 || b0[1].max(b1[1]) < y0 || b0[1].min(b1[1]) > y1 {
                        continue;
                    }
                    for t in seg_hit(a0, a1, b0, b1, eps) {
                        ts.push(sa as f64 + t);
                    }
                }
            }
        }
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
        // (one place per meeting: hits closer than eps along the curve merged; an open
        // curve's own ends aren't splits)
        let len_at = |t: f64| -> P2 {
            let s = (t.floor() as usize).min(na.saturating_sub(1));
            let f = t - s as f64;
            let (p0, p1) = (a[s], a[(s + 1) % a.len()]);
            [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])]
        };
        let dist = |x: P2, y: P2| ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)).sqrt();
        let mut out: Vec<f64> = Vec::new();
        for t in ts {
            let p = len_at(t);
            if !*closed && (dist(p, a[0]) < 100.0 * eps || dist(p, a[a.len() - 1]) < 100.0 * eps) {
                continue;
            }
            if out.last().is_some_and(|&u| dist(len_at(u), p) < 100.0 * eps) {
                continue;
            }
            out.push(t);
        }
        if *closed && out.len() > 1 && dist(len_at(out[0]), len_at(*out.last().unwrap())) < 100.0 * eps {
            out.pop();
        }
        cache.insert(curves[i].0, out.clone());
        out
    };
    // a loop's boundary as segments, from its pieces
    let mut loop_segs = |items: &Value| -> Option<Vec<(P2, P2)>> {
        let mut segs = Vec::new();
        for it in items.as_array()? {
            let eid = it["entity"].as_str()?;
            let i = curves.iter().position(|c| c.0 == eid)?;
            let pts = curves[i].1.clone();
            let closed = curves[i].2;
            let n = if closed { pts.len() } else { pts.len() - 1 };
            let at = |t: f64| -> P2 {
                let s = (t.floor() as usize).min(n - 1);
                let f = t - s as f64;
                let (p0, p1) = (pts[s], pts[(s + 1) % pts.len()]);
                [p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])]
            };
            let (t0, t1) = match it["fragment"].as_object() {
                None => (0.0, n as f64),
                Some(fr) => {
                    let (k, cnt) = (fr.get("index")?.as_u64()? as usize, fr.get("count")?.as_u64()? as usize);
                    let sp = splits(i);
                    if closed {
                        if sp.len() != cnt || k >= cnt {
                            if std::env::var("F3D_REGION_DEBUG").is_ok() { eprintln!("region: closed {eid} {} splits, Fusion {cnt}", sp.len()); }
                            return None;
                        }
                        let a = sp[k];
                        let b = if k + 1 < cnt { sp[k + 1] } else { sp[0] + n as f64 };
                        (a, b)
                    } else {
                        if sp.len() + 1 != cnt || k >= cnt {
                            if std::env::var("F3D_REGION_DEBUG").is_ok() { eprintln!("region: open {eid} {} splits, Fusion {cnt}: {:?}", sp.len(), sp.iter().map(|&t| { let s = (t.floor() as usize).min(n - 1); let f = t - s as f64; [pts[s][0] + f * (pts[s + 1][0] - pts[s][0]), pts[s][1] + f * (pts[s + 1][1] - pts[s][1])] }).collect::<Vec<_>>()); }
                            return None;
                        }
                        (if k == 0 { 0.0 } else { sp[k - 1] }, if k + 1 == cnt { n as f64 } else { sp[k] })
                    }
                }
            };
            let wrap = |t: f64| if closed && t >= n as f64 { t - n as f64 } else { t };
            if std::env::var("F3D_REGION_DEBUG").is_ok() {
                eprintln!("  piece {} {:?} t {t0:.3}-{t1:.3} of {n}: {:?} -> {:?}", &eid[eid.len().saturating_sub(10)..], it["fragment"], at(wrap(t0)), at(wrap(t1).min(n as f64)));
            }
            let mut prev = at(wrap(t0));
            let mut s = t0.floor() + 1.0;
            while s < t1 {
                let q = at(wrap(s));
                segs.push((prev, q));
                prev = q;
                s += 1.0;
            }
            let q = at(wrap(t1).min(n as f64));
            segs.push((prev, if t1 >= n as f64 && closed { at(t1 - n as f64) } else { q }));
        }
        // (a loop must close: every piece end meets another)
        let ends: Vec<P2> = segs.iter().flat_map(|s| [s.0, s.1]).collect();
        let tol = 1e-4 * scale.max(1.0);
        for (i, p) in ends.iter().enumerate() {
            if !ends.iter().enumerate().any(|(j, q)| j / 2 != i / 2 && ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() < tol) {
                if std::env::var("F3D_REGION_DEBUG").is_ok() { eprintln!("region: loop open at {p:?}"); }
                return None;
            }
        }
        Some(segs)
    };
    let inside = |segs: &[(P2, P2)], p: P2| -> bool {
        let mut odd = false;
        for (a, b) in segs {
            if (a[1] > p[1]) != (b[1] > p[1]) {
                let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                if x > p[0] {
                    odd = !odd;
                }
            }
        }
        odd
    };
    let seg_dist = |a: P2, b: P2, p: P2| -> f64 {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let t = if l2 < 1e-30 { 0.0 } else { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) };
        ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
    };
    let mut out = Vec::new();
    for pk in picks {
        let reg = &pk["target"]["value"]["region"];
        let outer = loop_segs(&reg["outer"])?;
        let holes: Vec<Vec<(P2, P2)>> = reg["holes"].as_array().into_iter().flatten().map(&mut loop_segs).collect::<Option<_>>()?;
        let (mut a, mut b) = ([f64::MAX; 2], [f64::MIN; 2]);
        for (p, q) in &outer {
            for k in 0..2 {
                a[k] = a[k].min(p[k]).min(q[k]);
                b[k] = b[k].max(p[k]).max(q[k]);
            }
        }
        // (the inside point farthest from the boundary, on a grid, then a finer grid round it)
        let all: Vec<&(P2, P2)> = outer.iter().chain(holes.iter().flatten()).collect();
        let clear = |p: P2| -> f64 {
            if !inside(&outer, p) || holes.iter().any(|h| inside(h, p)) {
                return -1.0;
            }
            all.iter().map(|(x, y)| seg_dist(*x, *y, p)).fold(f64::MAX, f64::min)
        };
        let mut best = (-1.0, [0.0; 2]);
        let (mut c0, mut c1) = (a, b);
        for _ in 0..3 {
            let g = 48;
            for i in 0..=g {
                for j in 0..=g {
                    // (off the grid's own lines by an odd fraction, so that no test point sits
                    // level with a straight edge or a vertex, where the crossing count is unsure)
                    let p = [c0[0] + (c1[0] - c0[0]) * (i as f64 + 0.3819) / (g + 1) as f64, c0[1] + (c1[1] - c0[1]) * (j as f64 + 0.4142) / (g + 1) as f64];
                    if p[0] < a[0] || p[0] > b[0] || p[1] < a[1] || p[1] > b[1] {
                        continue;
                    }
                    let cl = clear(p);
                    if cl > best.0 {
                        best = (cl, p);
                    }
                }
            }
            if best.0 <= 0.0 {
                break;
            }
            let (hx, hy) = ((c1[0] - c0[0]) / 12.0, (c1[1] - c0[1]) / 12.0);
            (c0, c1) = ([best.1[0] - hx, best.1[1] - hy], [best.1[0] + hx, best.1[1] + hy]);
        }
        // (clear of the boundary by more than the polyline's own error)
        if best.0 < 1e-4 * scale.max(1.0) {
            if std::env::var("F3D_REGION_DEBUG").is_ok() { eprintln!("region: no inside point (best {})", best.0); }
            return None;
        }
        if std::env::var("F3D_REGION_DEBUG").is_ok() {
            eprintln!("region: outer {} segs box {:?}-{:?}, {} holes, point {:?} clear {}", outer.len(), a, b, holes.len(), best.1, best.0);
        }
        out.push([r6(best.1[0]), r6(best.1[1])]);
    }
    Some(out)
}
