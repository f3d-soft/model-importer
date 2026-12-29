//! Stage 2: each body rebuilt as native features where it can be, as the converter does it,
//! all inside the importer: cadmpeg reads the body's faces, the converter's recogniser plans
//! its features, the translator writes them into a design, and SolidCraft measures a test build
//! of it (`evaluate`). A body whose rebuild doesn't measure as the original stays imported.

use serde_json::{json, Value};

use crate::cadmem::{place, Doc, Placement, IDENTITY};
use crate::translate::{Level, Translator};
use crate::{brep, recognise};

/// Edge breaks this small (mm) are left sharp, as the converter does.
const BREAKS_MM: f64 = 0.254;
/// How many of the recogniser's plans a body is tried with.
const PLANS_TRIED: usize = 3;
/// After this long (ms) no more test builds are started: the bodies not yet rebuilt stay
/// imported, so the import ends well inside the app's deadline for it.
pub const BUDGET_MS: u64 = 120_000;
/// After this long (ms) no more ways to make a split part's half are tried, which leaves time for
/// the rest of the design.
const SPLIT_MS: u64 = 60_000;
const OUT_OF_TIME: &str = "out of time (SolidCraft's test builds took the time the import has)";

/// SolidCraft's test builds: a design staged, then read-only commands run on it.
pub trait Eval {
    fn stage(&mut self, design: &[u8]) -> Result<(), String>;
    fn run(&mut self, command: &str, args: &Value) -> Result<Value, String>;
    /// Milliseconds since the import started.
    fn elapsed_ms(&self) -> u64;
    /// A design staged and measured (`inspect.measure`).
    fn measure(&mut self, design: &[u8]) -> Result<Value, String> {
        self.stage(design)?;
        self.run("inspect.measure", &json!({}))
    }
}

/// A body's faces taken together: their area and its centre (area-weighted centroid). Unlike
/// the faces one by one, these don't change with how a face is split or which surface type
/// stands for it (Fusion's fillets often come as NURBS, the rebuild's as cylinders).
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub area: f64,
    pub centre: [f64; 3],
}

/// The staged design's body `body`, as `model.faces` gives it.
fn skin(ev: &mut dyn Eval, body: &str) -> Result<Skin, String> {
    let v = ev.run("model.faces", &json!({"body": body}))?;
    let mut area = 0.0;
    let mut m = [0.0; 3];
    for f in v["faces"].as_array().ok_or("no faces")? {
        let a = f["area"].as_f64().ok_or("a face with no area")?;
        let c = &f["centroid"];
        let c = [c[0].as_f64(), c[1].as_f64(), c[2].as_f64()];
        let [Some(x), Some(y), Some(z)] = c else { return Err("a face with no centroid".into()) };
        area += a;
        m = [m[0] + a * x, m[1] + a * y, m[2] + a * z];
    }
    if area <= 0.0 {
        return Err("no face area".into());
    }
    Ok(Skin { area, centre: m.map(|v| v / area) })
}

fn d3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// One body as SolidCraft measures it.
#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    pub volume: f64,
    pub bbox: [f64; 6],
    pub com: Option<[f64; 3]>,
}

/// The bodies of a measurement (CLI `eval --json-out` or `inspect.measure`'s reply).
pub fn bodies_of(v: &Value) -> Vec<Body> {
    let m = if v.get("bodies").is_some() { v } else { &v["measure"] };
    let mut out = Vec::new();
    for b in m["bodies"].as_array().into_iter().flatten() {
        let g = |k: &str, i: usize| b["bbox"][k][i].as_f64();
        let bb = (|| Some([g("min", 0)?, g("min", 1)?, g("min", 2)?, g("max", 0)?, g("max", 1)?, g("max", 2)?]))();
        if let (Some(n), Some(vol), Some(bb)) = (b["name"].as_str(), b["volume_mm3"].as_f64().filter(|v| v.abs() > 1e-9), bb) {
            let c = &b["center_of_mass"];
            let com = (|| Some([c[0].as_f64()?, c[1].as_f64()?, c[2].as_f64()?]))();
            out.push(Body { name: n.to_string(), volume: vol.abs(), bbox: bb, com });
        }
    }
    out
}

fn bbox_gap(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    (0..6).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
}

/// A body rebuilt and checked: its commands, the level its sketches were written at, and what
/// it holds.
pub struct Rebuilt {
    pub cmds: Vec<Value>,
    pub level: Level,
    pub pockets: usize,
    pub holes: usize,
    /// What its check allowed: volume (mm3) and box (mm).
    pub slack: f64,
    pub tol: f64,
    /// How Fusion's timeline went into it, when it was replayed: how many steps.
    pub replayed: Option<usize>,
}

/// The commands of one body's script, every feature's name (and a reference to one by name)
/// given the body's prefix, as the converter puts several bodies into one design.
fn prefixed(cmds: &[Value], prefix: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for c in cmds {
        let mut c = c.clone();
        if let Some(n) = c["params"]["name"].as_str().map(String::from) {
            c["params"]["name"] = json!(format!("{prefix}: {n}"));
        }
        for key in ["sketch", "path_sketch"] {
            if let Some(n) = c["params"][key].as_str().map(String::from) {
                c["params"][key] = json!(format!("{prefix}: {n}"));
            }
        }
        // (a loft's sections)
        if let Some(secs) = c["params"]["sections"].as_array_mut() {
            for sec in secs {
                if let Some(n) = sec["sketch"].as_str().map(String::from) {
                    sec["sketch"] = json!(format!("{prefix}: {n}"));
                }
            }
        }
        if let Some(fs) = c["params"]["features"].as_array().cloned() {
            c["params"]["features"] = json!(fs.iter().map(|v| v.as_str().map(|n| json!(format!("{prefix}: {n}"))).unwrap_or(v.clone())).collect::<Vec<_>>());
        }
        out.push(c);
    }
    out
}

/// One body (`part`, the design holding only it; `orig`, it as SolidCraft measures the import):
/// recognised, built on its own at each level and checked by its volume and box.
pub fn one_body(part: &Doc, tsv: &str, specs: &[(f64, String)], orig: &Body, orig_skin: Option<Skin>, native_name: &str, timeline: Option<&Value>, ways: &[(usize, String)], ev: &mut dyn Eval, cancelled: &dyn Fn() -> bool) -> Result<Rebuilt, String> {
    let cadir = part.geometry_json()?;
    let samples = part.face_samples();
    let read = brep::load_text(&cadir, tsv, Some(&samples));
    // Fusion's own timeline first, replayed step by step, when it can be; checked as any rebuild
    if let Some(t) = timeline {
        // (the replay places a text on the part's flat faces, and finds a round's edges by its
        // cylinders)
        if let Ok(b) = &read {
            crate::replay::PLANAR.with(|p| *p.borrow_mut() = b.faces.iter().filter_map(|f| f.plane_normal().map(|(o, n)| crate::text::PFace { o, n, tris: f.tris.clone(), area: f.area })).collect());
            crate::replay::ROUNDS.with(|p| *p.borrow_mut() = b.faces.iter().filter_map(|f| match f.surf { brep::Surf::Cyl { o, a, r } if !f.tris.is_empty() => Some((o, a, r, f.tris.clone())), _ => None }).collect());
            crate::replay::WORK.with(|w| *w.borrow_mut() = Some(std::path::PathBuf::new()));
        }
        // (a split part's half: each way the timeline might make it, until one checks)
        let mut tried = Vec::new();
        let each: Vec<Option<&(usize, String)>> = if ways.is_empty() { vec![None] } else { ways.iter().map(Some).collect() };
        for way in each {
            if cancelled() {
                return Err("cancelled".into());
            }
            if way.is_some() && ev.elapsed_ms() > SPLIT_MS {
                break;
            }
            crate::replay::ONE_OF.with(|x| *x.borrow_mut() = way.cloned());
            let made = script_measuring(t, native_name, ev);
            crate::replay::ONE_OF.with(|x| *x.borrow_mut() = None);
            let checked = match made {
                Ok(c) if tried.contains(&c) => continue,
                Ok(c) => {
                    tried.push(c.clone());
                    replayed(c, orig, orig_skin, native_name, ev)
                }
                Err(e) => Err(e),
            };
            match checked {
                Ok(r) => return Ok(r),
                Err(e) => {
                    if e == OUT_OF_TIME {
                        return Err(e);
                    }
                    if std::env::var_os("MI_DEBUG").is_some() {
                        eprintln!("replay{}: {e}", way.map_or(String::new(), |w| format!(" as body {} ({})", w.0.wrapping_add(1), w.1)));
                    }
                }
            }
        }
    }
    let b = read?;
    if b.bodies != 1 {
        return Err(format!("{} bodies where one was asked for", b.bodies));
    }
    let mut first_err: Option<String> = None;
    for k in 0..PLANS_TRIED {
        recognise::PLAN_SKIP.with(|c| c.set(k));
        let plan = recognise::plan(&b, orig.bbox, specs, BREAKS_MM);
        recognise::PLAN_SKIP.with(|c| c.set(0));
        let plan = match plan {
            Ok(p) => p,
            Err(e) => return Err(first_err.unwrap_or(e)),
        };
        // what the rebuild may leave off: modelled threads, small edge breaks
        let slack = (orig.volume * 5e-4).max(0.02) + plan.thread_volume * 1.5 + (plan.break_volume + recognise::g2_volume(&b, &plan)) * 1.5;
        let tol = (if plan.thread_volume > 0.0 { 0.5 } else { 0.01 } + plan.break_size).max(0.02);
        // (along a thread's own axis the part's length holds)
        let tight = (if plan.thread_volume > 0.0 { 0.05 } else { 0.01 } + plan.break_size).max(0.02);
        // (an edge break left sharp makes the rebuild bigger, never smaller: falling short,
        // only the thread's own allowance)
        let short_tol = (if plan.thread_volume > 0.0 { 0.5f64 } else { 0.01 }).max(0.02);
        let short_tight = (if plan.thread_volume > 0.0 { 0.05f64 } else { 0.01 }).max(0.02);
        let box_ok = |bb: &[f64; 6]| {
            (0..6).all(|i| {
                let short = if i < 3 { bb[i] - orig.bbox[i] } else { orig.bbox[i] - bb[i] };
                (bb[i] - orig.bbox[i]).abs() <= recognise::box_tol(&plan, i % 3, tol, tight) && short <= recognise::box_tol(&plan, i % 3, short_tol, short_tight)
            })
        };
        let diag = d3([orig.bbox[0], orig.bbox[1], orig.bbox[2]], [orig.bbox[3], orig.bbox[4], orig.bbox[5]]);
        // the centre of mass, as far as what the rebuild leaves off can move it
        let com_tol = 0.005 + diag * slack / orig.volume.max(1e-9);
        // the faces, where the rebuild leaves nothing off (no thread, no edge break)
        let g2 = recognise::g2_volume(&b, &plan);
        let exact = plan.thread_volume == 0.0 && plan.break_volume == 0.0 && g2 == 0.0 && plan.ignored_faces.is_empty();
        // constrained sketches dimensioned as a drawing would be, then by Auto Constrain
        // alone, then the plain way; each at the translator's levels in turn
        for (constrained, drawing) in [(true, true), (true, false), (false, false)] {
            recognise::DRAWING_DIMS.with(|d| d.set(drawing));
            let script = recognise::script_with(&plan, native_name, constrained);
            let cmds = script["commands"].as_array().cloned().unwrap_or_default();
            // (MI_DUMP=folder keeps each script tried, off the app)
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(d) = std::env::var_os("MI_DUMP") {
                let n = std::fs::read_dir(&d).map(|r| r.count()).unwrap_or(0);
                let _ = std::fs::write(std::path::Path::new(&d).join(format!("{n:03}-plan{k}-{constrained}-{drawing}.json")), serde_json::to_vec_pretty(&script).unwrap_or_default());
            }
            for level in Level::ALL {
                if cancelled() {
                    return Err("cancelled".into());
                }
                if ev.elapsed_ms() > BUDGET_MS {
                    return Err(first_err.unwrap_or_else(|| OUT_OF_TIME.into()));
                }
                let doc = match crate::translate::translate(&script, None, native_name, level) {
                    Ok(d) => d,
                    Err(e) => {
                        first_err.get_or_insert(format!("not translated: {e}"));
                        break;
                    }
                };
                let bytes = crate::container::design(&doc, &[])?;
                let got = match ev.measure(&bytes).and_then(|m| if m.get("error").is_some() { Err(m["error"].to_string()) } else { Ok(m) }) {
                    Ok(m) => bodies_of(&m),
                    Err(e) => {
                        first_err.get_or_insert(format!("SolidCraft could not build it: {e}"));
                        continue;
                    }
                };
                let why = match got.as_slice() {
                    [one] if (one.volume - orig.volume).abs() <= slack && box_ok(&one.bbox) => {
                        let com_off = match (one.com, orig.com) {
                            (Some(a), Some(b)) => d3(a, b),
                            _ => 0.0,
                        };
                        let faces = match (exact, orig_skin) {
                            (true, Some(o)) => match skin(ev, &one.name) {
                                Ok(n) if (n.area - o.area).abs() <= (o.area * 1e-3).max(0.05) && d3(n.centre, o.centre) <= 0.02 + 1e-4 * diag => Ok(()),
                                Ok(n) => Err(format!("its faces differ: area {:.3} mm2 against {:.3} mm2, centred {:.4} mm away", n.area, o.area, d3(n.centre, o.centre))),
                                Err(e) => Err(format!("its faces weren't read: {e}")),
                            },
                            _ => Ok(()),
                        };
                        match faces {
                            _ if com_off > com_tol => format!("the rebuild's centre of mass is {com_off:.4} mm off"),
                            Err(e) => format!("the rebuild didn't match: {e}"),
                            Ok(()) => return Ok(Rebuilt { cmds, level, pockets: plan.pockets.len(), holes: plan.holes.len(), slack, tol, replayed: None }),
                        }
                    }
                    [one] => format!("the rebuild didn't match: volume {:.3} mm3 against {:.3} mm3, box off by {:.3} mm", one.volume, orig.volume, bbox_gap(&one.bbox, &orig.bbox)),
                    [] => "the rebuild has no solid".to_string(),
                    more => format!("the rebuild came out as {} separate solids", more.len()),
                };
                first_err.get_or_insert(why);
            }
        }
    }
    Err(first_err.unwrap_or_else(|| "no plan".into()))
}

/// The replay's script, each text it writes measured by SolidCraft as it comes up.
fn script_measuring(timeline: &Value, native_name: &str, ev: &mut dyn Eval) -> Result<Vec<Value>, String> {
    if ev.elapsed_ms() > BUDGET_MS {
        return Err(OUT_OF_TIME.into());
    }
    crate::text::KNOWN.with(|k| k.borrow_mut().clear());
    for _ in 0..40 {
        crate::text::WANTED.with(|w| *w.borrow_mut() = None);
        let r = crate::replay::script(timeline, native_name);
        let Some(p) = crate::text::WANTED.with(|w| w.borrow_mut().take()) else { return r };
        if ev.elapsed_ms() > BUDGET_MS {
            return Err(OUT_OF_TIME.into());
        }
        let mut got = text_reach(&p, ev);
        // (a design naming a font that isn't installed opens in the built-in one, unsaid: the
        // letters then measure as that one's do)
        if let (Ok(r), true) = (&got, p["font"].is_string()) {
            let mut plain = p.clone();
            plain.as_object_mut().map(|o| (o.remove("font"), o.remove("bold")));
            if text_reach(&plain, ev).is_ok_and(|q| (0..4).all(|k| (q[k] - r[k]).abs() < 1e-6)) {
                got = Err(format!("SolidCraft has no font {}", p["font"].as_str().unwrap_or_default()));
            }
        }
        crate::text::KNOWN.with(|k| k.borrow_mut().push((p, got)));
    }
    Err("too many texts to measure".into())
}

/// How far a text's letters reach left, right, down and up of where it is written: measured on
/// a test build of it alone.
fn text_reach(params: &Value, ev: &mut dyn Eval) -> Result<[f64; 4], String> {
    let script = json!({"commands": [
        {"command": "sketch.create", "params": {"plane": "XY", "name": "T"}},
        {"command": "sketch.text", "params": params},
        {"command": "sketch.finish", "params": {}},
        {"command": "solid.extrude", "params": {"sketch": "T", "distance": 1.0, "operation": "new", "body_name": "T", "name": "T"}}
    ]});
    let doc = crate::translate::translate(&script, None, "T", Level::Off)?;
    let m = ev.measure(&crate::container::design(&doc, &[])?)?;
    let mut r = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for b in bodies_of(&m) {
        r = [r[0].min(b.bbox[0]), r[1].max(b.bbox[3]), r[2].min(b.bbox[1]), r[3].max(b.bbox[4])];
    }
    if !(r.iter().all(|v| v.is_finite()) && r[1] > r[0] && r[3] > r[2]) {
        return Err(format!("SolidCraft can't write it in {}", params["font"].as_str().unwrap_or("its built-in font")));
    }
    Ok(r)
}

/// The body as Fusion's timeline builds it (`cmds`, the replay's script), as the app replays it,
/// checked against the original (`orig`) by its volume, box, centre of mass
/// and faces: nothing is left off, so the check is a close one.
fn replayed(mut cmds: Vec<Value>, orig: &Body, orig_skin: Option<Skin>, native_name: &str, ev: &mut dyn Eval) -> Result<Rebuilt, String> {
    if ev.elapsed_ms() > BUDGET_MS {
        return Err(OUT_OF_TIME.into());
    }
    let threads = crate::replay::THREADS.with(|t| t.borrow().clone());
    let texts = crate::replay::TEXTS.with(|t| t.borrow().clone());
    // (a thread Fusion modelled is cut here too, at its class, so the part measures as Fusion's)
    let mut plain = cmds.clone();
    for c in cmds.iter_mut().filter(|c| c["command"] == "solid.thread") {
        if let Some(t) = threads.iter().find(|t| !t.cosmetic && c["params"]["name"] == t.name.as_str()) {
            c["params"]["modeled"] = json!(true);
            if let Some(cl) = &t.class {
                c["params"]["class"] = json!(cl);
            }
        }
    }
    // (a step naming no profile takes every one its sketch holds, as the app does)
    for c in cmds.iter_mut().chain(plain.iter_mut()) {
        if matches!(c["command"].as_str(), Some("solid.extrude" | "solid.revolve")) && c["params"]["profiles"].is_null() {
            c["params"]["profiles"] = json!("auto");
        }
    }
    // (a thread SolidCraft won't cut is left cosmetic, as the app leaves it, its grooves allowed
    // for: in the app's test builds a step that fails is left out, so the part only measures wrong)
    let uncut = threads.iter().any(|t| t.cosmetic);
    match replay_check(&cmds, &threads, &texts, uncut, orig, orig_skin, native_name, ev) {
        Err(_) if cmds != plain && ev.elapsed_ms() <= BUDGET_MS => replay_check(&plain, &threads, &texts, true, orig, orig_skin, native_name, ev),
        r => r,
    }
}

/// One replay script built and checked against the original; `uncut`: some thread Fusion cut is
/// cosmetic in it.
#[allow(clippy::too_many_arguments)]
fn replay_check(cmds: &[Value], threads: &[crate::replay::ThreadAllowance], texts: &[crate::text::Read], uncut: bool, orig: &Body, orig_skin: Option<Skin>, native_name: &str, ev: &mut dyn Eval) -> Result<Rebuilt, String> {
    let script = json!({"commands": cmds});
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(d) = std::env::var_os("MI_DUMP") {
        let _ = std::fs::write(std::path::Path::new(&d).join("replay.json"), serde_json::to_vec_pretty(&script).unwrap_or_default());
    }
    let doc = crate::translate::translate(&script, None, native_name, Level::Off).map_err(|e| format!("not translated: {e}"))?;
    let bytes = crate::container::design(&doc, &[])?;
    let m = ev.measure(&bytes).map_err(|e| format!("SolidCraft could not build it: {e}"))?;
    if m.get("error").is_some() {
        return Err(format!("SolidCraft could not build it: {}", m["error"]));
    }
    // (SolidCraft's grooves and letters are near Fusion's, not the same to the last digit)
    let grooves: f64 = threads.iter().map(|t| std::f64::consts::PI * (t.major.max(t.r).powi(2) - t.minor.powi(2)).max(0.0) * (t.t1 - t.t0)).sum();
    let letters: f64 = texts.iter().map(|t| t.volume).sum();
    let slack = (orig.volume * 5e-4).max(0.02) + if uncut { 1.0 } else { 0.1 } * grooves + 0.03 * letters;
    let tol = 0.02 + if uncut { threads.iter().map(|t| t.major - t.r).fold(0.0, f64::max) } else { 0.0 };
    // (their walls too)
    let walls = if uncut { 0.3 } else if grooves > 0.0 { 0.05 } else { 0.0 } * orig_skin.map_or(0.0, |o| o.area) + texts.iter().map(|t| if t.h.abs() > 0.0 { 0.05 * t.volume / t.h.abs() } else { 0.0 }).sum::<f64>();
    // (an original only cadmpeg could measure: a cut thread's flanks, meshed coarsely, can come
    // out as much again as the face they are cut in)
    let walls = walls + if orig.com.is_none() { threads.iter().map(|t| std::f64::consts::TAU * t.major.max(t.r) * (t.t1 - t.t0)).sum() } else { 0.0 };
    let diag = d3([orig.bbox[0], orig.bbox[1], orig.bbox[2]], [orig.bbox[3], orig.bbox[4], orig.bbox[5]]);
    match bodies_of(&m).as_slice() {
        [one] if (one.volume - orig.volume).abs() <= slack && bbox_gap(&one.bbox, &orig.bbox) <= tol => {
            if let (Some(a), Some(b)) = (one.com, orig.com) {
                if d3(a, b) > 0.005 + diag * slack / orig.volume.max(1e-9) {
                    return Err(format!("the replay's centre of mass is {:.4} mm off", d3(a, b)));
                }
            }
            if let Some(o) = orig_skin {
                let n = skin(ev, &one.name)?;
                if (n.area - o.area).abs() > (o.area * 1e-3).max(0.05) + walls || d3(n.centre, o.centre) > 0.02 + 1e-4 * diag + diag * walls / o.area.max(1e-9) {
                    return Err(format!("the replay's faces differ: area {:.3} mm2 against {:.3} mm2", n.area, o.area));
                }
            }
            let steps = cmds.iter().filter(|c| c["command"].as_str().is_some_and(|x| x.starts_with("solid."))).count();
            Ok(Rebuilt { cmds: cmds.to_vec(), level: Level::Off, pockets: 0, holes: 0, slack, tol, replayed: Some(steps) })
        }
        [one] => Err(format!("the replay didn't match: volume {:.3} mm3 against {:.3} mm3, box off by {:.3} mm", one.volume, orig.volume, bbox_gap(&one.bbox, &orig.bbox))),
        [] => Err("the replay has no solid".into()),
        more => Err(format!("the replay came out as {} separate solids", more.len())),
    }
}

/// A lone body as cadmpeg measures it: its volume, box and faces.
fn by_cadmpeg(doc: &Doc) -> Option<(f64, [f64; 6], Skin)> {
    let part = doc.step().and_then(crate::cadmem::load).ok()?;
    let volume = part.lone_volume()?;
    let (tsv, _) = part.face_table().ok()?;
    let b = brep::load_text(&part.geometry_json().ok()?, &tsv, Some(&part.face_samples())).ok()?;
    let mut bb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for f in &b.faces {
        // (a free-form face by points on it: its own box is its control points')
        let boxed = !matches!(f.surf, brep::Surf::Other(_)) && f.bbox.iter().all(|v| v.is_finite());
        let corners = [[f.bbox[0], f.bbox[1], f.bbox[2]], [f.bbox[3], f.bbox[4], f.bbox[5]]];
        let on: Vec<[f64; 3]> = if boxed { corners.to_vec() } else { f.verts.iter().copied().chain(f.mesh.iter().map(|m| m.0)).chain(f.tris.iter().flatten().copied()).collect() };
        for p in on {
            for k in 0..3 {
                bb[k] = bb[k].min(p[k]);
                bb[k + 3] = bb[k + 3].max(p[k]);
            }
        }
    }
    let (mut area, mut m) = (0.0, [0.0; 3]);
    for t in b.faces.iter().flat_map(|f| f.tris.iter()) {
        let (u, v) = ([0, 1, 2].map(|k| t[1][k] - t[0][k]), [0, 1, 2].map(|k| t[2][k] - t[0][k]));
        let a = ((u[1] * v[2] - u[2] * v[1]).powi(2) + (u[2] * v[0] - u[0] * v[2]).powi(2) + (u[0] * v[1] - u[1] * v[0]).powi(2)).sqrt() / 2.0;
        area += a;
        for k in 0..3 {
            m[k] += a * (t[0][k] + t[1][k] + t[2][k]) / 3.0;
        }
    }
    (area > 0.0 && b.faces.iter().all(|f| !f.tris.is_empty()) && bb.iter().all(|v| v.is_finite())).then(|| (volume, bb, Skin { area, centre: m.map(|v| v / area) }))
}

/// The largest STEP whose volumes are read a second time (`import_differs`).
const CHECKED_STEP: usize = 4 << 20;

/// Where SolidCraft's import isn't the shape cadmpeg reads in the file, said in a line, as the app
/// says it: each solid cadmpeg can measure must be among the imported ones, by its volume. It
/// doesn't say which is wrong. None where they agree or nothing can be compared, or where no more
/// are missing than the `open` ones, which have no volume.
fn import_differs(read: &[Option<f64>], import: &[Body], open: usize) -> Option<String> {
    let near = |v: f64| import.iter().map(|b| b.volume.abs()).min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs()));
    let odd: Vec<(f64, f64)> = read.iter().flatten().filter_map(|&v| Some((v, near(v)?))).filter(|(v, g)| (v - g).abs() > 0.005 * v.max(*g) + 1e-3).collect();
    let (v, g) = odd.first().filter(|_| odd.len() > open)?;
    Some(if import.len() == 1 {
        format!("{v:.3} mm3 as cadmpeg reads it, {g:.3} mm3 as SolidCraft does")
    } else {
        let more = if odd.len() > 1 { format!(", nor {} more", odd.len() - 1) } else { String::new() };
        format!("cadmpeg reads a body of {v:.3} mm3 that isn't among SolidCraft's{more}")
    })
}

/// What the rebuild made of the design.
pub struct Outcome {
    /// The design document with the native bodies in place of the imported ones, if any were.
    pub document: Option<Value>,
    /// Each solid: its name and how it came in ("native ..." or "imported (why)").
    pub lines: Vec<(String, Result<String, String>)>,
    /// The solid bodies the import holds (each placed copy one).
    pub bodies: usize,
    /// The import's bodies SolidCraft holds open (faces that didn't come through).
    pub open: usize,
    /// Where SolidCraft's import isn't the shape cadmpeg reads in the file, if it isn't.
    pub doubt: Option<String>,
}

/// The body name a body's script is written with, given each placed copy's own name after.
const PLACEHOLDER: &str = "\u{1}rebuilt body";

/// `v` with `from` made `to` wherever a string holds it ("<body> (2)" too).
fn renamed(v: &Value, from: &str, to: &str) -> Value {
    match v {
        Value::String(s) if s.contains(from) => json!(s.replace(from, to)),
        Value::Array(a) => Value::Array(a.iter().map(|x| renamed(x, from, to)).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), renamed(x, from, to))).collect()),
        _ => v.clone(),
    }
}

/// One placed copy of a rebuilt body: the imported body it replaces and where it goes.
struct Copy {
    name: String,
    at: Placement,
}

/// Every solid of `doc` (the design `base` imports; `blobs`, the files it holds) rebuilt where
/// it can be: each body where its component draws it, checked there, then a copy placed
/// wherever the design shows it (as the converter rebuilds an assembly part by part).
pub fn rebuild(doc: &Doc, base: &Value, blobs: &[(String, Vec<u8>)], ev: &mut dyn Eval, progress: &mut dyn FnMut(f32, &str), cancelled: &dyn Fn() -> bool) -> Result<Outcome, String> {
    let title = base["name"].as_str().unwrap_or("design").to_string();
    progress(0.25, "Measuring the imported bodies");
    let base_bytes = crate::container::design(base, blobs)?;
    let measured = ev.measure(&base_bytes).map_err(|e| format!("SolidCraft could not open the import: {e}"))?;
    let mut imported = bodies_of(&measured);
    let mut open = {
        let m = if measured.get("bodies").is_some() { &measured } else { &measured["measure"] };
        m["bodies"].as_array().into_iter().flatten().filter(|b| b["volume_mm3"].as_f64().is_none_or(|v| v.abs() <= 1e-9)).count()
    };
    let ids = doc.solid_ids();
    // (what follows is checked against this import, so the import is checked first. Not for a
    // large design: measuring that a second time could use up the import's time or memory)
    let small = blobs.iter().map(|(_, b)| b.len()).sum::<usize>() <= CHECKED_STEP;
    let doubt = blobs.first().filter(|_| small && ev.elapsed_ms() < BUDGET_MS / 4).and_then(|(_, step)| crate::cadmem::load(step.clone()).ok()?.volumes()).and_then(|v| import_differs(&v, &imported, open));
    // (a lone body SolidCraft holds open, as a modelled thread's faces can leave it: it can't be
    // measured there, so cadmpeg's own measurement stands for it, as in the app)
    let mut unmeasured = false;
    let mut mesh_skin = None;
    if imported.is_empty() && open == 1 && ids.len() == 1 {
        let m = if measured.get("bodies").is_some() { &measured } else { &measured["measure"] };
        if let (Some(name), Some((volume, bbox, skin))) = (m["bodies"][0]["name"].as_str(), by_cadmpeg(doc)) {
            mesh_skin = Some(skin);
            imported.push(Body { name: name.to_string(), volume, bbox, com: None });
            unmeasured = true;
        }
    }
    // (a lone body's faces read now, while the import is staged)
    let base_skin = match imported.as_slice() {
        [one] if ids.len() == 1 && !unmeasured => skin(ev, &one.name).ok(),
        _ => mesh_skin,
    };
    let places = doc.placements();
    let specs = doc.thread_specs();
    // (Fusion's timeline, replayed for a design of one body drawn where it is shown, as the app
    // replays it)
    // (and for the halves of a part split in two)
    let timeline = if ids.len() == imported.len() && places.iter().all(|(_, at)| *at == IDENTITY) && std::env::var_os("MI_NO_REPLAY").is_none() {
        // (with Fusion's own text records, which hold the words and font, and the finished
        // part's geometry, which a thread's step is placed on)
        doc.design_json().ok().map(|mut d| {
            if d["native"]["f3d"]["sketch_texts"].is_null() {
                // (and where Fusion placed each sketch: a flat one can come called spatial)
                let own = doc.native_json();
                for k in ["sketch_texts", "design_sketch_placements"] {
                    d["native"]["f3d"][k] = own["native"]["f3d"][k].clone();
                }
            }
            if let Some(g) = doc.geometry_json().ok().and_then(|g| serde_json::from_str::<Value>(&g).ok()) {
                d["geometry"] = g["geometry"].clone();
            }
            d
        })
    } else {
        None
    };
    let ways: Vec<Vec<(usize, String)>> = ids.iter().map(|id| timeline.as_ref().filter(|_| ids.len() > 1).map_or(Vec::new(), |t| crate::replay::split_candidates(t, id))).collect();
    let mut taken = vec![false; imported.len()];
    let mut lines = Vec::new();
    let mut rebuilt: Vec<(Rebuilt, Vec<Copy>)> = Vec::new();
    for (k, id) in ids.iter().enumerate() {
        if cancelled() {
            return Err("cancelled".into());
        }
        let label = format!("body {}", k + 1);
        if ev.elapsed_ms() > BUDGET_MS {
            lines.push((label, Err(OUT_OF_TIME.to_string())));
            continue;
        }
        progress(0.3 + 0.6 * k as f32 / ids.len().max(1) as f32, "Rebuilding the bodies");
        // the body on its own where its component draws it, as SolidCraft measures it
        let part = doc.only(id);
        // (a design of one body drawn where it is shown: the import's measurement is its own)
        let lone = ids.len() == 1 && imported.len() == 1 && places.iter().filter(|(b, _)| b == id).all(|(_, at)| *at == IDENTITY);
        let alone = if lone {
            Ok((imported[0].clone(), base_skin))
        } else {
            (|| -> Result<(Body, Option<Skin>), String> {
            let step = part.step()?;
            let step = crate::lemon::told(&step).unwrap_or(step);
            let blob = crate::container::step_blob(&step);
            let d = crate::container::design(&crate::import_design("part", &blob), &[(blob, step)])?;
            match bodies_of(&ev.measure(&d)?).as_slice() {
                [one] => Ok((one.clone(), skin(ev, &one.name).ok())),
                other => Err(format!("{} solids where one was asked for", other.len())),
            }
            })()
        };
        let (alone, alone_skin) = match alone {
            Ok(b) => b,
            Err(e) => {
                lines.push((label, Err(format!("not measured on its own: {e}"))));
                continue;
            }
        };
        // each place the design shows it: the imported body of the same volume whose centre
        // of mass is there
        // (and where its component draws it, which is where the STEP shows a body the product
        // structure doesn't place)
        let mut copies = Vec::new();
        let mut ats: Vec<Placement> = places.iter().filter(|(b, _)| b == id).map(|(_, at)| *at).collect();
        if !ats.contains(&IDENTITY) {
            ats.push(IDENTITY);
        }
        if unmeasured {
            copies.push(Copy { name: alone.name.clone(), at: IDENTITY });
        }
        for at in &ats {
            let Some(c) = alone.com else { break };
            let want = place(at, c);
            let found = imported.iter().enumerate().find(|(i, b)| {
                !taken[*i] && (b.volume - alone.volume).abs() <= 1e-4 * alone.volume.max(1.0) && b.com.map(|w| (0..3).all(|j| (w[j] - want[j]).abs() <= 0.02)).unwrap_or(false)
            });
            // (and, for a square-on turn, where the box lands: cadmpeg 0.7.4 can give a placement
            // whose turn its own STEP doesn't share, the centre of mass right and the part turned)
            let found = found.filter(|(_, b)| match placed_box(at, &alone.bbox) {
                Some(pb) => bbox_gap(&pb, &b.bbox) <= 0.05,
                None => true,
            });
            if let Some((i, b)) = found {
                taken[i] = true;
                copies.push(Copy { name: b.name.clone(), at: *at });
            }
        }
        if copies.is_empty() {
            if std::env::var_os("MI_DEBUG").is_some() {
                eprintln!("{label} {id}: alone {alone:?}");
                for (b, at) in places.iter().filter(|(b, _)| b == id) {
                    eprintln!("   at {b} {at:?} -> {:?}", alone.com.map(|c| place(at, c)));
                }
                for b in &imported {
                    eprintln!("   imported {} {:.4} {:?}", b.name, b.volume, b.com);
                }
            }
            lines.push((label, Err("not found in the import".to_string())));
            continue;
        }
        // its faces as the converter reads them: from the STEP cadmpeg writes of it, read back
        // (the round trip makes Fusion's own surface forms the plain ones a STEP holds)
        let read = part.step().and_then(crate::cadmem::load).and_then(|p| p.face_table().map(|(t, _)| (p, t)));
        let (part, tsv) = match read {
            Ok(x) => x,
            Err(e) => {
                for c in &copies {
                    lines.push((c.name.clone(), Err(format!("its faces weren't read: {e}"))));
                }
                continue;
            }
        };
        match one_body(&part, &tsv, &specs, &alone, alone_skin, PLACEHOLDER, timeline.as_ref().filter(|_| ids.len() == 1 || !ways[k].is_empty()), &ways[k], ev, cancelled) {
            Ok(r) => {
                for c in &copies {
                    let how = match r.replayed {
                        Some(n) => format!("native (Fusion's timeline replayed, {n} step(s))"),
                        None => format!("native ({} pocket(s), {} hole(s))", r.pockets, r.holes),
                    };
                    lines.push((c.name.clone(), Ok(how)));
                }
                rebuilt.push((r, copies));
            }
            Err(e) => {
                if e == "cancelled" {
                    return Err(e);
                }
                for c in &copies {
                    lines.push((c.name.clone(), Err(e.clone())));
                }
            }
        }
    }
    if unmeasured {
        // (rebuilt, the part is closed; not, it is the import, open as before)
        if rebuilt.is_empty() {
            imported.clear();
        } else {
            open = 0;
        }
    }
    if rebuilt.is_empty() {
        return Ok(Outcome { document: None, lines, bodies: imported.len(), open, doubt });
    }
    progress(0.92, "Putting the rebuilt bodies into the design");
    let removed: Vec<&str> = rebuilt.iter().flat_map(|(_, cs)| cs.iter().map(|c| c.name.as_str())).collect();
    // (every body rebuilt, and nothing else in the file: the design is its features alone, with no
    // import before them. SolidCraft would warn of an import it can't close, though it is replaced)
    let whole = removed.len() == imported.len() && open == 0 && doc.bodies() == ids.len();
    let base = if whole { None } else { Some(base) };
    let blobs = if whole { &[][..] } else { blobs };
    let title = title.as_str();
    let mut t = Translator::new(base, Level::Full);
    if !whole {
        t.command("solid.remove", &json!({"bodies": removed, "name": "Imported bodies rebuilt natively"}))?;
    }
    let mut prefixes: Vec<String> = Vec::new();
    for (r, copies) in &rebuilt {
        for c in copies {
            let mut prefix = c.name.clone();
            let mut n = 2;
            while prefixes.iter().any(|p| p.eq_ignore_ascii_case(&prefix)) {
                prefix = format!("{} #{n}", c.name);
                n += 1;
            }
            prefixes.push(prefix.clone());
            let native = c.name.clone();
            let cmds: Vec<Value> = r.cmds.iter().map(|x| renamed(x, PLACEHOLDER, &native)).collect();
            t.set_level(r.level);
            // (a lone body's features keep Fusion's own names)
            for x in if whole && removed.len() == 1 { cmds } else { prefixed(&cmds, &prefix) } {
                let cmd = x["command"].as_str().unwrap_or_default();
                t.command(cmd, &x["params"]).map_err(|e| format!("{cmd}: {e}"))?;
            }
            if c.at != IDENTITY {
                t.command("solid.move", &json!({"bodies": [native], "matrix": c.at, "name": format!("{prefix}: placed")}))?;
            }
        }
    }
    let document = t.document(base, title);
    // the whole design checked: the same solids as the import, each where it was
    progress(0.95, "Checking the design");
    let bytes = crate::container::design(&document, blobs)?;
    let got = bodies_of(&ev.measure(&bytes).map_err(|e| format!("SolidCraft could not open the rebuilt design: {e}"))?);
    if std::env::var_os("MI_DEBUG").is_some() {
        for b in &imported {
            eprintln!("imported {} {:.3} {:?}", b.name, b.volume, b.bbox.map(|v| (v * 1000.0).round() / 1000.0));
        }
        for b in &got {
            eprintln!("got      {} {:.3} {:?}", b.name, b.volume, b.bbox.map(|v| (v * 1000.0).round() / 1000.0));
        }
        for (r, cs) in &rebuilt {
            for c in cs {
                eprintln!("copy {} at {:?} ({} cmds)", c.name, c.at, r.cmds.len());
            }
        }
    }
    if got.len() != imported.len() {
        return Err(format!("the rebuilt design has {} solids, not {}", got.len(), imported.len()));
    }
    for (r, copies) in &rebuilt {
        for c in copies {
            let orig = imported.iter().find(|b| b.name == c.name).ok_or("a rebuilt body lost")?;
            let native = c.name.clone();
            let b = got.iter().find(|b| b.name == native).ok_or_else(|| format!("{native} isn't in the rebuilt design"))?;
            // (as its own check allowed, and a little for the placement's rounding)
            if (b.volume - orig.volume).abs() > r.slack * 1.01 + 1e-6 * orig.volume || bbox_gap(&b.bbox, &orig.bbox) > r.tol + 1e-3 {
                return Err(format!("{native} in the design doesn't measure as it did alone: volume {:.3} mm3 against {:.3}, box off by {:.3} mm", b.volume, orig.volume, bbox_gap(&b.bbox, &orig.bbox)));
            }
        }
    }
    Ok(Outcome { document: Some(document), lines, bodies: imported.len(), open, doubt })
}

/// A box placed by a turn that only swaps and flips axes (and a move): the placed box, or None
/// for any other turn.
fn placed_box(m: &Placement, bb: &[f64; 6]) -> Option<[f64; 6]> {
    if !(0..3).all(|i| (0..3).all(|j| m[i][j].abs() < 1e-6 || (m[i][j].abs() - 1.0).abs() < 1e-6)) {
        return None;
    }
    let mut out = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for k in 0..8 {
        let p = [bb[if k & 1 == 0 { 0 } else { 3 }], bb[if k & 2 == 0 { 1 } else { 4 }], bb[if k & 4 == 0 { 2 } else { 5 }]];
        let q = place(m, p);
        for j in 0..3 {
            out[j] = out[j].min(q[j]);
            out[j + 3] = out[j + 3].max(q[j]);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_that_lost_a_ball_is_noticed() {
        let got = |v: f64| Body { name: "Body".into(), volume: v, bbox: [0.0; 6], com: None };
        assert!(import_differs(&[Some(11779.26), None], &[got(8159.47)], 0).is_some());
        assert!(import_differs(&[Some(11779.26), None], &[got(11779.26)], 0).is_none());
        assert!(import_differs(&[Some(34.39), Some(500.0)], &[got(500.0), got(500.0)], 0).is_some());
        assert!(import_differs(&[Some(34.39), Some(500.0)], &[got(500.0)], 1).is_none());
        assert!(import_differs(&[Some(34.39)], &[], 0).is_none());
    }

    #[test]
    fn a_body_joined_in_takes_the_parts_name_too() {
        let v = json!({"body": PLACEHOLDER, "tools": [format!("{PLACEHOLDER} (2)")], "name": "Combine1"});
        assert_eq!(renamed(&v, PLACEHOLDER, "clip"), json!({"body": "clip", "tools": ["clip (2)"], "name": "Combine1"}));
    }
}
