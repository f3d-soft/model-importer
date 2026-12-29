//! Model Importer: a SolidCraft importer (File › Open, like Dutchman) for Fusion 360 designs.
//!
//! Stage 1: the design is read with cadmpeg (as the f3d2sc converter does) and opened as one
//! Import of its geometry, as SolidCraft opens a STEP file, with the bodies Fusion hides left
//! out. Later stages rebuild bodies as native features (the converter's recogniser), writing
//! them into the design directly: an importer runs no app commands.

pub mod cadmem;
pub mod container;
pub mod rebuild;
pub mod translate;

// The converter's recogniser, shared with the app.
#[path = "shared/alibre.rs"]
pub mod alibre;
#[path = "shared/bends.rs"]
mod bends;
#[path = "shared/brep.rs"]
#[allow(dead_code, clippy::all)]
pub mod brep;
#[path = "shared/hull.rs"]
#[allow(dead_code, clippy::all)]
mod hull;
#[path = "shared/lemon.rs"]
mod lemon;
#[path = "shared/recognise.rs"]
#[allow(dead_code, clippy::all)]
pub mod recognise;
// The converter's replay of Fusion's timeline, shared with the app.
#[path = "shared/replay.rs"]
#[allow(dead_code, clippy::all)]
pub mod replay;
// Fusion's text as SolidCraft's, shared with the app.
#[path = "shared/text.rs"]
#[allow(dead_code, clippy::all)]
pub mod text;
#[path = "shared/urn.rs"]
pub mod urn;

use serde_json::{json, Value};

/// The design format SolidCraft 0.60.1 writes (`document.json`'s `"format"`).
pub const FORMAT: &str = "solidcraft/86";

/// What the import made: the design file's bytes and the loss report for the app.
pub struct Imported {
    pub design: Vec<u8>,
    pub report: Value,
}

/// `name` without its extension, for the design and its component.
fn stem(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    match base.rsplit_once('.') {
        Some((s, _)) if !s.is_empty() => s.to_string(),
        _ => base.to_string(),
    }
}

/// A design holding the whole model as one Import in its own component.
pub fn import_design(name: &str, step_blob: &str) -> Value {
    let id = 1;
    let component = 2;
    let occurrence = 3;
    let feature = 4;
    let _ = id;
    let title = stem(name);
    json!({
        "format": FORMAT,
        "name": title,
        "units": "mm",
        "params": [],
        "next_id": feature + 1,
        "components": [{ "id": component, "name": title, "parent": 0 }],
        "occurrences": [{
            "id": occurrence,
            "name": format!("{title}:1"),
            "component": component,
            "parent": 0,
            "grounded": false,
            "transform": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        }],
        "features": [{
            "id": feature,
            "name": title,
            "type": "import",
            "suppressed": false,
            "component": component,
            "file": format!("{title}.step"),
            "step": "",
            "step_blob": step_blob,
        }],
    })
}

/// An .f3z's linked parts come out of cadmpeg named by their member file
/// (f3d:xref:product-definition#<guid>.f3d): their Fusion names, from its DesignDescription.json,
/// as (what cadmpeg calls it, the name).
fn f3z_names(archive: &[u8]) -> Vec<(String, String)> {
    let Some(text) = container::zip_member(archive, "DesignDescription.json") else { return Vec::new() };
    let Ok(d) = serde_json::from_slice::<Value>(&text) else { return Vec::new() };
    let mut out = Vec::new();
    for g in d["designDescription"]["designGraphs"].as_array().into_iter().flatten() {
        for o in g["designObjects"].as_array().into_iter().flatten() {
            let n = o["displayName"].as_str().or(o["friendlyName"].as_str());
            if let (Some(p), Some(n)) = (o["relativePath"].as_str(), n) {
                // (as a STEP string holds it: ASCII, no quote)
                let n: String = n.chars().map(|c| if c == '\'' { '`' } else if c.is_ascii() { c } else { '?' }).collect();
                out.push((format!("f3d:xref:product-definition#{p}"), n));
            }
        }
    }
    out
}

/// `n` as a STEP string holds it: ASCII, no quote.
fn step_text(n: &str) -> String {
    n.chars().map(|c| if c == '\'' { '`' } else if c.is_ascii() && !c.is_ascii_control() { c } else { '?' }).collect()
}

/// `step` with each linked part's member-file name made its Fusion name.
fn rename_parts(step: Vec<u8>, names: &[(String, String)]) -> Vec<u8> {
    if names.is_empty() {
        return step;
    }
    let mut s: String = step.iter().map(|&b| b as char).collect(); // latin-1
    for (key, n) in names {
        if s.contains(key.as_str()) {
            s = s.replace(key.as_str(), n);
        }
    }
    s.chars().map(|c| c as u32 as u8).collect()
}

/// The import itself, apart from the app: `name` is the file's name, `bytes` its contents; `ev`
/// SolidCraft's test builds, without which the bodies come in as geometry.
pub fn import(name: &str, bytes: Vec<u8>, ev: Option<&mut dyn rebuild::Eval>, progress: &mut dyn FnMut(f32, &str), cancelled: &dyn Fn() -> bool) -> Result<Imported, String> {
    progress(0.1, "Reading the Fusion design");
    let names = if name.to_ascii_lowercase().ends_with(".f3z") { f3z_names(&bytes) } else { Vec::new() };
    let mut doc = cadmem::load(bytes)?;
    doc.drop_hidden();
    let mut solids = doc.solids();
    // (an assembly whose parts are all linked designs: there is nothing here to open)
    if doc.bodies() == 0 {
        return Err("this file holds no bodies. If it is an assembly of linked designs, open those designs, or export the assembly from Fusion as an .f3z, which carries them".into());
    }
    progress(0.2, "Writing its geometry");
    let step = rename_parts(doc.step()?, &names);
    // (a dome on the inside of its torus, which SolidCraft would take for the outer skin)
    let step = lemon::told(&step).unwrap_or(step);
    // (a body cadmpeg could give no name takes the name Fusion shows for the design's
    // component, or the file's where Fusion keeps none, as the app names it)
    let step = match replay::design_name(&doc.native_json(), &stem(name)) {
        Some(n) => rename_parts(step, &[("'cadmpeg_model'".to_string(), format!("'{}'", step_text(&n)))]),
        None => step,
    };
    let blob = container::step_blob(&step);
    let base = import_design(name, &blob);
    let blobs = vec![(blob, step)];
    let subject = stem(name);
    let mut items = Vec::new();
    let mut native = 0;
    let mut document = base.clone();
    // (a part with faces cadmpeg couldn't read is never rebuilt: the check would compare the
    // rebuild against a part with faces missing)
    let unread = doc.count_unread();
    if unread > 0 {
        items.push(json!({
            "severity": "degraded", "title": "Part incomplete", "subject": subject,
            "message": if solids <= 1 {
                format!("{unread} face(s) couldn't be read (a kind of surface not read yet), so the part has holes and may come out the wrong size. It is imported as it is.")
            } else {
                format!("{unread} face(s) couldn't be read (a kind of surface not read yet), so the bodies with them have holes and may come out the wrong size. They are imported as they are.")
            },
            "code": "unread-faces",
        }));
    }
    // (a body with holes opens in SolidCraft as an open shell, which it can't measure, so in a
    // design of several bodies only the others are rebuilt)
    let ev = if unread > 0 && solids <= 1 { None } else { ev };
    match ev.map(|ev| rebuild::rebuild(&doc, &base, &blobs, ev, progress, cancelled)) {
        None if unread > 0 => {}
        None => items.push(json!({
            "severity": "degraded", "title": "Imported as geometry", "subject": subject,
            "message": "The design's bodies are imported as they are, without editable features.",
            "code": "imported",
        })),
        Some(Err(e)) if e == "cancelled" => return Err(e),
        Some(Err(e)) => items.push(json!({
            "severity": "degraded", "title": "Imported as geometry", "subject": subject,
            "message": format!("The bodies are imported as they are: the rebuilt design didn't check ({e})."),
            "code": "imported",
        })),
        Some(Ok(out)) => {
            // (the import's own count: a part placed twice is two bodies)
            solids = solids.max(out.bodies);
            if out.open > 0 {
                items.push(json!({
                    "severity": "degraded", "title": "Part incomplete", "subject": subject,
                    "message": format!("{} bod{} came in open: some faces didn't come through, so {} holes and may come out the wrong size.", out.open, if out.open == 1 { "y" } else { "ies" }, if out.open == 1 { "it has" } else { "they have" }),
                    "code": "open-import",
                }));
            }
            // (a rebuild is checked against the import, so it would share the import's mistake)
            if let Some(d) = &out.doubt {
                items.push(json!({
                    "severity": "degraded", "title": "Check this part", "subject": subject,
                    "message": format!("The original was read in two ways that differ ({d}), so its shape may be wrong. Compare it with the original."),
                    "code": "shape-in-doubt",
                }));
            }
            for (body, how) in &out.lines {
                match how {
                    Ok(_) => native += 1,
                    Err(why) => items.push(json!({
                        "severity": "degraded", "title": "Imported as geometry", "subject": body,
                        "message": format!("Not rebuilt as features: {why}."),
                        "code": "imported",
                    })),
                }
            }
            if let Some(d) = out.document {
                document = d;
            }
        }
    }
    progress(0.97, "Making the design");
    // (a design with no import left in it needs no file kept for one)
    let kept = document["features"].as_array().is_some_and(|f| f.iter().any(|f| f["type"] == "import"));
    let design = container::design(&document, if kept { &blobs } else { &[] })?;
    if doc.hidden_left_out > 0 {
        items.push(json!({
            "severity": "info",
            "title": "Hidden bodies left out",
            "subject": subject,
            "message": format!("{} hidden bod{} left out, as Fusion shows the design.", doc.hidden_left_out, if doc.hidden_left_out == 1 { "y" } else { "ies" }),
            "code": "hidden-left-out",
        }));
    }
    let plural = |n: usize| if n == 1 { "y" } else { "ies" };
    let summary = if native == solids {
        format!("{solids} solid bod{} rebuilt as editable features.", plural(solids))
    } else if native > 0 {
        format!("{native} of {solids} solid bodies rebuilt as editable features; the rest imported as geometry.")
    } else {
        format!("{solids} solid bod{} imported as geometry.", plural(solids))
    };
    let report = json!({
        "summary": summary,
        "items": items,
        "details": { "bodies": solids, "hidden_left_out": doc.hidden_left_out, "native": native },
    });
    Ok(Imported { design, report })
}

#[cfg(target_arch = "wasm32")]
mod host {
    wit_bindgen::generate!({ path: "wit", world: "importer-plugin" });

    use craft::plugin::types::PluginError;
    use craft::plugin::{clock, control, design, evaluate, source};
    use exports::craft::plugin::importer::Guest;

    struct Plugin;

    const CHUNK: u32 = 1 << 20;

    fn describe(e: &PluginError) -> String {
        match e {
            PluginError::PermissionDenied(s) | PluginError::LimitExceeded(s) | PluginError::Trap(s) | PluginError::Unsupported(s) => s.clone(),
            PluginError::CommandFailed(f) => format!("{}: {}", f.command, f.reason),
            PluginError::InvalidManifest(f) | PluginError::InvalidInput(f) => format!("{}: {}", f.field, f.reason),
            PluginError::Cancelled => "cancelled".into(),
        }
    }

    /// Test builds in the app's private session.
    struct HostEval {
        start: u64,
    }

    /// `clock::now` in milliseconds, whatever unit the host counts in (told apart by size: an
    /// epoch time in seconds, milliseconds, microseconds or nanoseconds).
    fn now_ms() -> u64 {
        let t = clock::now();
        match t {
            t if t > 100_000_000_000_000_000 => t / 1_000_000,
            t if t > 100_000_000_000_000 => t / 1_000,
            t if t > 100_000_000_000 => t,
            t => t.saturating_mul(1_000),
        }
    }

    impl super::rebuild::Eval for HostEval {
        fn stage(&mut self, d: &[u8]) -> Result<(), String> {
            evaluate::reset();
            for part in d.chunks(CHUNK as usize) {
                evaluate::stage(part).map_err(|e| describe(&e))?;
            }
            Ok(())
        }
        fn elapsed_ms(&self) -> u64 {
            now_ms().saturating_sub(self.start)
        }
        fn run(&mut self, command: &str, args: &serde_json::Value) -> Result<serde_json::Value, String> {
            let out = evaluate::run(command, &args.to_string()).map_err(|e| describe(&e))?;
            let v: serde_json::Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
            match v["error"].as_str() {
                Some(e) => Err(e.to_string()),
                None => Ok(v),
            }
        }
    }

    impl Guest for Plugin {
        fn import_file(entry: String, file: source::FileInfo, _options: String) -> Result<String, PluginError> {
            if entry != "open" {
                return Err(PluginError::Unsupported(format!("no importer entry named {entry}")));
            }
            let mut bytes = Vec::with_capacity(file.size.min(1 << 30) as usize);
            loop {
                if control::cancelled() {
                    return Err(PluginError::Cancelled);
                }
                let part = source::read("", bytes.len() as u64, CHUNK)?;
                if part.is_empty() {
                    break;
                }
                bytes.extend_from_slice(&part);
                if file.size > 0 {
                    control::progress(0.1 * bytes.len() as f32 / file.size as f32, "Reading the file");
                }
            }
            let mut ev = HostEval { start: now_ms() };
            let done = super::import(&file.name, bytes, Some(&mut ev), &mut |f, m| control::progress(f, m), &|| control::cancelled());
            evaluate::reset();
            let done = done.map_err(|e| if e == "cancelled" { PluginError::Cancelled } else { PluginError::Unsupported(e) })?;
            for part in done.design.chunks(CHUNK as usize) {
                design::write(part)?;
            }
            control::progress(1.0, "Done");
            Ok(done.report.to_string())
        }
    }

    export!(Plugin);
}

/// getrandom's source here (a dependency asks for it only to write encrypted archives, which
/// the importer never does): the plugin has no JavaScript and no WASI.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
unsafe extern "Rust" fn __getrandom_v03_custom(_dest: *mut u8, _len: usize) -> Result<(), getrandom::Error> {
    Err(getrandom::Error::UNSUPPORTED)
}
