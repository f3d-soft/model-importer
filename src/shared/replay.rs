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
    params: HashMap<&'a str, f64>,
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
    Ok(Design { feats, order, sketches, entities, params })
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

/// One sketch curve as a SolidCraft sketch command, or why it can't be one.
fn curve_cmd(e: &Value) -> Result<Value, String> {
    let def = &e["definition"];
    if def["kind"] != "free" {
        return Err(format!("a sketch curve cadmpeg gives as {}", def["kind"]));
    }
    let v = &def["value"]["value"];
    match def["value"]["kind"].as_str().unwrap_or("") {
        "line" => {
            let (a, b) = (uv(&v["start"]).ok_or("a line without ends")?, uv(&v["end"]).ok_or("a line without ends")?);
            Ok(json!({"command": "sketch.line", "params": {"points": [[r6(a[0]), r6(a[1])], [r6(b[0]), r6(b[1])]]}}))
        }
        "circle" => {
            let c = uv(&v["center"]).ok_or("a circle without a centre")?;
            let r = v["radius"].as_f64().ok_or("a circle without a radius")?;
            Ok(json!({"command": "sketch.circle.center", "params": {"center": [r6(c[0]), r6(c[1])], "radius": r6(r)}}))
        }
        "arc" => {
            let c = uv(&v["center"]).ok_or("an arc without a centre")?;
            let r = v["radius"].as_f64().ok_or("an arc without a radius")?;
            let (t0, t1) = (v["start"].as_f64().ok_or("an arc without a start")?, v["end"].as_f64().ok_or("an arc without an end")?);
            // (counter-clockwise from start to end)
            let t1 = if t1 < t0 { t1 + 2.0 * std::f64::consts::PI } else { t1 };
            let at = |t: f64| [r6(c[0] + r * t.cos()), r6(c[1] + r * t.sin())];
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
    let d = read(cadir)?;
    let mut c: Vec<Value> = Vec::new();
    let mut bodies = 0usize;
    let mut n = 0usize;
    let mut stop: Option<String> = None;
    let mut halted = false;
    for id in &d.order {
        let Some(f) = d.feats.get(id) else { continue };
        if f["suppressed"]["value"] == true {
            continue;
        }
        let op = &f["definition"]["operation"];
        let name = f["name"].as_str().unwrap_or("Feature").to_string();
        let (before, b0, n0) = (c.len(), bodies, n);
        let r = (|| -> Result<(), String> {
        match op["kind"].as_str().unwrap_or("") {
            // (sketches are drawn with the features that use them; planes are in the sketches;
            // a one-body design's component, placed where it was drawn, needs no step)
            "sketch" | "datum" | "place" => {}
            "native" if ["f3d:NewComponent", "f3d:Position", "f3d:Ground", "f3d:A917FE80-93D6-45AD-B741-93BB1ACA5E61", "f3d:Canvas"].contains(&op["value"]["kind"].as_str().unwrap_or("")) => {}
            "extrude" => {
                n += 1;
                let v = &op["value"];
                let (sk, curves, regions) = profile_curves(&d, v, &name)?;
                let pl = d.sketches.get(sk).ok_or(format!("{name}: its sketch's plane isn't known"))?;
                // how far, which way
                // (a start on a plane parallel to the sketch's: its offset along the sketch's normal)
                let nrm = [pl.x[1] * pl.y[2] - pl.x[2] * pl.y[1], pl.x[2] * pl.y[0] - pl.x[0] * pl.y[2], pl.x[0] * pl.y[1] - pl.x[1] * pl.y[0]];
                let mut start_offset = 0.0;
                if v["origin"]["kind"] != "profile_plane" {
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
                let (dir, dist) = match span["kind"].as_str().unwrap_or("") {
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
                if dist < 1e-9 {
                    return Err(format!("{name}: no distance"));
                }
                let out = &v["output"];
                if out["body"]["kind"] != "solid" {
                    return Err(format!("{name}: a surface extrude"));
                }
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
                        if bodies != 1 {
                            return Err(format!("{name}: a {o2} with {bodies} bodies to choose from"));
                        }
                        (o2, Some(json!([body])))
                    }
                    other => return Err(format!("{name}: an extrude that {other}s")),
                };
                if operation == "new" {
                    if bodies >= 1 {
                        return Err(format!("{name}: a second body"));
                    }
                    bodies += 1;
                }
                // its own sketch, its regions' curves only
                let sname = format!("{name} profile");
                let ids = sketch_cmds(&d, &mut c, sk, &curves, &sname, &name)?;
                let mut p = json!({"sketch": sname, "distance": r6(dist), "direction": dir, "operation": operation, "name": name});
                if let Some(pr) = profiles_param(&regions, &ids) {
                    p["profiles"] = pr;
                }
                if start_offset.abs() > 1e-9 {
                    p["start_offset"] = json!(r6(start_offset));
                }
                if operation == "new" {
                    p["body_name"] = json!(body);
                }
                if let Some(t) = targets {
                    p["targets"] = t;
                }
                // (a draft: Fusion's taper angle, its walls leaning from the start plane)
                let dr = &v["draft"];
                if !dr.is_null() {
                    if dr.as_object().is_some_and(|o| o.keys().any(|k| k != "end" && k != "neutral" && k != "holes")) || !(dr["neutral"].is_null() || dr["neutral"] == "origin") {
                        return Err(format!("{name}: a draft the replay can't give yet"));
                    }
                    let a = amount(&d, &dr["end"]).ok_or(format!("{name}: its draft angle isn't known"))?;
                    if a.abs() > 1e-12 {
                        if symmetric_dir(&p) {
                            return Err(format!("{name}: a draft both ways"));
                        }
                        p["taper"] = json!(r6(TAPER_SIGN * a.to_degrees()));
                    }
                }
                c.push(json!({"command": "solid.extrude", "params": p}));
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
                if out["body"]["kind"] != "solid" {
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
                if operation == "new" {
                    if bodies >= 1 {
                        return Err(format!("{name}: a second body"));
                    }
                    bodies += 1;
                } else if bodies != 1 {
                    return Err(format!("{name}: a {operation} with {bodies} bodies to choose from"));
                }
                let sname = format!("{name} profile");
                let ids = sketch_cmds(&d, &mut c, sk, &curves, &sname, &name)?;
                // (Fusion turns the other way round its axis for a negative angle)
                let (dir, deg) = if deg < 0.0 { ([-ad[0], -ad[1], -ad[2]], -deg) } else { (ad, deg) };
                let mut p = json!({"sketch": sname, "axis": {"origin": [r6(ao[0]), r6(ao[1]), r6(ao[2])], "dir": [r6(dir[0]), r6(dir[1]), r6(dir[2])]}, "angle": r6(deg.min(360.0)), "operation": operation, "name": name});
                if symmetric {
                    p["direction"] = json!("symmetric");
                }
                if let Some(pr) = profiles_param(&regions, &ids) {
                    p["profiles"] = pr;
                }
                if operation == "new" {
                    p["body_name"] = json!(body);
                } else {
                    p["targets"] = json!([body]);
                }
                c.push(json!({"command": "solid.revolve", "params": p}));
            }
            // a shell: the faces it opens, by a point on each face's surface
            "shell" => {
                let v = &op["value"];
                if bodies != 1 {
                    return Err(format!("{name}: no body to shell"));
                }
                let mut faces: Vec<Value> = Vec::new();
                for sd in v["removed"]["picks"]["value"].as_array().into_iter().flatten() {
                    let srf = &sd["witness"]["surface"];
                    let pt = v3(&sd["witness"]["point"]).or_else(|| v3(&srf["origin"])).ok_or(format!("{name}: a face without a point on it"))?;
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
                c.push(json!({"command": "solid.shell", "params": {"faces": faces, "thickness": r6(t.abs()), "direction": side, "body": body, "name": name}}));
            }
            // rounds and chamfers: on the edges Fusion picked, found again by a point on each
            "fillet" | "chamfer" => {
                let fillet = op["kind"] == "fillet";
                let v = &op["value"];
                if bodies != 1 {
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
                        for sd in set["edges"]["picks"]["value"].as_array().into_iter().flatten() {
                            let w = v3(&sd["witness"]["point"]).ok_or(format!("{name}: an edge without a point on it"))?;
                            edges.push(json!([r6(w[0]), r6(w[1]), r6(w[2])]));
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
                    }
                    for t in terms.iter().filter(|_| !(bare && !resolved.is_empty())) {
                        // (an operand group: its edges, each with a point on it)
                        if t["rule"]["kind"] != "explicit" && t["rule"]["value"] != "f3d:operand_group" {
                            return Err(format!("{name}: edges chosen by a {} rule", t["rule"]["kind"]));
                        }
                        for sd in t["seeds"].as_array().into_iter().flatten() {
                            let w = v3(&sd["witness"]["point"]).ok_or(format!("{name}: an edge without a point on it"))?;
                            edges.push(json!([r6(w[0]), r6(w[1]), r6(w[2])]));
                        }
                    }
                    if edges.is_empty() {
                        return Err(format!("{name}: no edges"));
                    }
                    let sec = if fillet { &set["section"] } else { set };
                    let size = &sec["size"];
                    let p = if fillet {
                        if size["kind"] != "radius" || sec["profile"]["kind"].as_str().is_some_and(|k| k != "circular") {
                            return Err(format!("{name}: a round that isn't circular of one radius"));
                        }
                        let r = amount(&d, &size["value"]).ok_or(format!("{name}: its radius isn't known"))?;
                        json!({"edges": edges, "radius": r6(r.abs()), "tangent_chain": true, "body": body, "name": name})
                    } else {
                        if size["kind"] != "distance" {
                            return Err(format!("{name}: a chamfer of {}", size["kind"]));
                        }
                        let a = amount(&d, &size["value"]).ok_or(format!("{name}: its distance isn't known"))?;
                        json!({"edges": edges, "distance": r6(a.abs()), "tangent_chain": true, "body": body, "name": name})
                    };
                    c.push(json!({"command": if fillet { "solid.fillet" } else { "solid.chamfer" }, "params": p}));
                }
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
                if HALF_ONLY.with(|h| h.get()) {
                    // (the half alone: the mirror is made after it, by the caller)
                    halted = true;
                    return Ok(());
                }
                n += 1;
                bodies += 1;
                c.push(json!({"command": "solid.mirror", "params": {"bodies": [body], "plane": {"origin": po, "normal": pn}, "body_name": mirror_name(body), "name": name}}));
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
            stop = Some(e);
            break;
        }
        if halted {
            break;
        }
    }
    if bodies == 0 || n == 0 {
        return Err(stop.unwrap_or_else(|| "no one solid made".into()));
    }
    BODIES_MADE.with(|b| b.set(bodies));
    Ok((c, n, stop))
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
            "sketch" | "datum" | "place" => {}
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
    None
}

thread_local! {
    /// Set while a pattern half is replayed alone: the timeline stops at its mirror.
    pub static HALF_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How many bodies the last script_upto made (1, or 2 for a pattern half and its mirror).
    pub static BODIES_MADE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Which way Fusion's draft angle turns into SolidCraft's taper.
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

fn symmetric_dir(p: &Value) -> bool {
    p["direction"] == "symmetric"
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
            let k = e["definition"]["value"]["kind"].as_str().unwrap_or("");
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
            let mut all: Vec<&str> = d.entities.iter().filter(|(_, e)| e["sketch"].as_str() == Some(sk) && e["definition"]["value"]["kind"] != "point").map(|(id, _)| *id).collect();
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
    c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": [r6(pl.o[0]), r6(pl.o[1]), r6(pl.o[2])], "x_dir": [r6(pl.x[0]), r6(pl.x[1]), r6(pl.x[2])], "y_dir": [r6(pl.y[0]), r6(pl.y[1]), r6(pl.y[2])]}, "name": sname}}));
    // (each curve's id as SolidCraft numbers them, per kind in the order drawn)
    let mut ids: HashMap<String, String> = HashMap::new();
    let mut count: HashMap<char, u32> = HashMap::new();
    for eid in curves {
        let e = d.entities.get(eid).ok_or(format!("{name}: a region curve that isn't in its sketch"))?;
        let cmd = curve_cmd(e).map_err(|x| format!("{name}: {x}"))?;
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
    for (o, hs) in regions {
        let mut loops = vec![json!({"curves": names(o), "outer": true})];
        for h in hs {
            loops.push(json!({"curves": names(h)}));
        }
        out.push(json!({"loops": loops}));
    }
    Some(json!(out))
}

