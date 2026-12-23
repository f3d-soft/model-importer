//! cadmpeg in memory: the converter's cad.rs reading and writing, from and to bytes (a plugin
//! has no files of its own and no threads).

use std::io::Cursor;

use cadmpeg_core::decode::{DecodeArena, DecodeContext, DecodeDemand, DecodePolicy, ResourceLimits, View};
use cadmpeg_ir::codec::write::EncodeInput;
use cadmpeg_ir::codec::{ContentDigest, DecodeOptions};
use cadmpeg_ir::report::decode::DecodeReport;
use cadmpeg_ir::{CadIr, SourceFidelity};
use cadmpeg_registry::{build_encoder, Format, InputCatalog, ResolvedSource, DETECTION_PREFIX_LEN};

/// A rigid placement, rows of a 3x4 matrix.
pub type Placement = [[f64; 4]; 3];
pub const IDENTITY: Placement = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// `a` after `b`.
pub fn compose(a: &Placement, b: &Placement) -> Placement {
    let mut r = [[0.0; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum::<f64>() + if j == 3 { a[i][3] } else { 0.0 };
        }
    }
    r
}

/// A point placed.
pub fn place(m: &Placement, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3])
}

/// A decoded file.
#[derive(Clone)]
pub struct Doc {
    pub ir: CadIr,
    fidelity: SourceFidelity,
    report: DecodeReport,
    input_bytes: u64,
    /// Solid bodies `drop_hidden` left out.
    pub hidden_left_out: usize,
    /// For an Alibre part made from an imported file: millimetres per unit of its body, which
    /// cadmpeg read as centimetres (its STEP is given that unit).
    pub unit_scale: Option<f64>,
}

/// Read a Fusion file (or a STEP file) from its bytes, in full: the geometry a STEP writer needs
/// and the design layer (the timeline's threads).
pub fn load(bytes: Vec<u8>) -> Result<Doc, String> {
    // (an Alibre part made from an imported file: its body, as the ACIS it keeps it in)
    let unit_scale = crate::alibre::unit_scale(&bytes);
    let bytes = crate::alibre::imported_body(&bytes).unwrap_or(bytes);
    match read(&bytes, unit_scale) {
        // An assembly saved with a linked design named only by its version URN, which cadmpeg
        // refuses: read a copy with that name completed.
        Err(e) if e.contains("version-context asset GUID") => match crate::urn::bare_urn_copy(&bytes, unzstd) {
            Some(whole) => read(&whole, unit_scale).map_err(|e2| format!("{e} (and with the linked designs' names completed: {e2})")),
            None => Err(e),
        },
        r => r,
    }
}

fn unzstd(packed: &[u8]) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    ruzstd::decoding::StreamingDecoder::new(packed).ok()?.read_to_end(&mut out).ok()?;
    Some(out)
}

fn read(bytes: &[u8], unit_scale: Option<f64>) -> Result<Doc, String> {
    let demand = DecodeDemand::everything();
    let options = DecodeOptions { demand, policy: DecodePolicy { limits: ResourceLimits::desktop() }, strictness: Default::default() };
    let catalog = InputCatalog::with_builtins();
    let arena = DecodeArena::new();
    let ctx = DecodeContext::new(&arena, &options.policy, options.demand);
    let mut file = Cursor::new(bytes);
    let mut prefix = cadmpeg_container::compound::read_detection_prefix(&ctx, &mut file, DETECTION_PREFIX_LEN).map_err(|e| e.to_string())?;
    let resolved = catalog.resolve_seekable_source(&ctx, View::over_retained(&prefix), &mut file, None).map_err(|e| format!("{e}"))?;
    let ResolvedSource::Native { codec, .. } = resolved else {
        return Err("this is not a file Model Importer reads (an Alibre part from before Alibre stored its geometry as ACIS, say)".into());
    };
    ctx.complete_input(&mut file, &mut prefix).map_err(|e| e.to_string())?;
    let result = codec.decode_with_context(&ctx, View::over_retained(&prefix), &options.strictness, ContentDigest::Omit);
    ctx.finish_session().map_err(|e| e.to_string())?;
    let result = result.map_err(|f| format!("{f:?}").chars().take(400).collect::<String>())?;
    let (ir, report, fidelity) = result.into_parts();
    Ok(Doc { ir, fidelity, report, input_bytes: cadmpeg_core::decode::u64_from_index(prefix.len()), hidden_left_out: 0, unit_scale })
}

impl Doc {
    /// cadmpeg's decode report, one diagnostic a line (for the probes in examples/).
    pub fn report_lines(&self) -> Vec<String> {
        serde_json::to_value(&self.report)
            .ok()
            .and_then(|v| v["diagnostics"].as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|d| d.to_string().chars().take(300).collect())
            .collect()
    }

    /// The faces whose surface cadmpeg left unread (`unknown`): left out of the STEP, so the
    /// part opens with holes in it.
    pub fn count_unread(&self) -> usize {
        use cadmpeg_ir::geometry::{SolvedSurfaceGeometry, SurfaceGeometry};
        let unknown: std::collections::HashSet<_> = self.ir.geometry.surfaces.iter().filter(|s| matches!(s.geometry, SurfaceGeometry::Solved(SolvedSurfaceGeometry::Unknown { .. }))).map(|s| s.id.clone()).collect();
        self.ir.geometry.faces.iter().filter(|f| unknown.contains(&f.surface)).count()
    }

    /// The model as STEP, refusing a file with no geometry.
    pub fn step(&self) -> Result<Vec<u8>, String> {
        let strict = cadmpeg_ir::report::strictness::Strictness::default().with_code("export:output.empty");
        let plan = build_encoder(Format::Step)
            .plan(EncodeInput::new(&self.ir, Some(&self.fidelity)).with_limits(ResourceLimits::desktop()).with_strictness(&strict))
            .map_err(|e| format!("could not lay out the STEP: {e}"))?;
        let mut out = Vec::new();
        plan.write_to(&mut out).map_err(|e| format!("could not write the STEP: {e}"))?;
        Ok(match self.unit_scale {
            Some(k) => crate::alibre::rescale_step(&out, k),
            None => out,
        })
    }

    /// Leave out the bodies the file hides (`visible: false`), as Fusion shows the design: a
    /// Fusion design's stored frame (an earlier state kept with its history) and hidden
    /// construction bodies. Nothing is left out when no shown solid would remain.
    pub fn drop_hidden(&mut self) {
        use cadmpeg_ir::topology::BodyKind;
        let g = &self.ir.geometry;
        let hidden = g.bodies.iter().filter(|b| b.visible == Some(false)).count();
        let shown = g.bodies.iter().filter(|b| b.visible != Some(false) && b.kind == BodyKind::Solid).count();
        if hidden == 0 || shown == 0 {
            return;
        }
        self.hidden_left_out = g.bodies.iter().filter(|b| b.visible == Some(false) && b.kind == BodyKind::Solid).count();
        self.keep(|b| b.visible != Some(false));
    }

    /// Keep only the bodies `keep` picks (and what holds them).
    fn keep(&mut self, keep: impl Fn(&cadmpeg_ir::topology::Body) -> bool) {
        use std::collections::HashSet;
        let g = &mut self.ir.geometry;
        let gone: HashSet<_> = g.bodies.iter().filter(|b| !keep(b)).map(|b| b.id.clone()).collect();
        g.bodies.retain(|b| !gone.contains(&b.id));
        g.regions.retain(|r| !gone.contains(&r.body));
        let regions: HashSet<_> = g.regions.iter().map(|r| r.id.clone()).collect();
        g.shells.retain(|s| regions.contains(&s.region));
        let shells: HashSet<_> = g.shells.iter().map(|s| s.id.clone()).collect();
        g.faces.retain(|f| shells.contains(&f.shell));
        let m = &mut self.ir.model;
        let used: HashSet<_> = m.occurrences.iter().map(|o| o.prototype.clone()).collect();
        for p in m.product_definitions.iter_mut() {
            p.bodies.retain(|b| !gone.contains(b));
        }
        m.product_definitions.retain(|p| !p.bodies.is_empty() || used.contains(&p.id) || !p.occurrences.is_empty());
    }

    /// The threads Fusion's timeline names: each one's major diameter (mm) and size ("M10x1.5"),
    /// as the converter reads them, so a rebuilt thread is called what Fusion called it.
    pub fn thread_specs(&self) -> Vec<(f64, String)> {
        let Ok(ds) = serde_json::to_value(&self.ir.design) else { return Vec::new() };
        let mut out = Vec::new();
        for f in ds["features"].as_array().into_iter().flatten() {
            let op = &f["definition"]["operation"];
            if op["kind"] != "thread" {
                continue;
            }
            let size = op["value"]["spec"]["standard"]["size"]["value"].as_str().unwrap_or("");
            if let Some(d) = op["value"]["spec"]["major_diameter"]["value"].as_f64() {
                if !size.is_empty() && !out.iter().any(|(e, s): &(f64, String)| *e == d && s == size) {
                    out.push((d, size.to_string()));
                }
            }
        }
        out
    }

    /// The solid bodies' ids, in the file's order.
    pub fn solid_ids(&self) -> Vec<String> {
        use cadmpeg_ir::topology::BodyKind;
        self.ir.geometry.bodies.iter().filter(|b| b.kind == BodyKind::Solid).map(|b| b.id.to_string()).collect()
    }

    /// The design with one body only, where its component draws it (no placement).
    pub fn only(&self, id: &str) -> Doc {
        let mut d = self.clone();
        d.keep(|b| b.id.to_string() == id);
        let m = &mut d.ir.model;
        m.occurrences.clear();
        for p in m.product_definitions.iter_mut() {
            p.occurrences.clear();
        }
        m.product_definitions.retain(|p| !p.bodies.is_empty());
        d
    }

    /// Each body with the world transform of every place it is shown (rows of a 3x4 matrix):
    /// walked down the product structure from the definitions nothing places, as the app's
    /// viewer does.
    pub fn placements(&self) -> Vec<(String, Placement)> {
        use std::collections::{HashMap, HashSet};
        let ir = &self.ir;
        let defs: HashMap<_, _> = ir.model.product_definitions.iter().map(|d| (&d.id, d)).collect();
        let occs: HashMap<_, _> = ir.model.occurrences.iter().map(|o| (&o.id, o)).collect();
        let placed: HashSet<_> = ir.model.occurrences.iter().map(|o| &o.prototype).collect();
        let mut out = Vec::new();
        let mut stack: Vec<(&cadmpeg_ir::products::ProductDefinition, Placement, usize)> =
            ir.model.product_definitions.iter().filter(|d| !placed.contains(&d.id)).map(|d| (d, IDENTITY, 0)).collect();
        while let Some((d, t, depth)) = stack.pop() {
            if depth > 32 || out.len() > 20_000 {
                continue;
            }
            for b in &d.bodies {
                out.push((b.to_string(), t));
            }
            for oid in &d.occurrences {
                let Some(o) = occs.get(oid) else { continue };
                if o.suppressed == Some(true) || o.visible == Some(false) {
                    continue;
                }
                let Some(p) = defs.get(&o.prototype) else { continue };
                let ot = o.transform.map(|x| x.affine_rows()).unwrap_or(IDENTITY);
                stack.push((p, compose(&t, &ot), depth + 1));
            }
        }
        let owned: HashSet<_> = ir.model.product_definitions.iter().flat_map(|d| d.bodies.iter()).collect();
        for b in &ir.geometry.bodies {
            if !owned.contains(&b.id) {
                out.push((b.id.to_string(), IDENTITY));
            }
        }
        out
    }

    /// The file's own layer as cadmpeg reads it (CADIR JSON's "native": Fusion's component names).
    pub fn native_json(&self) -> serde_json::Value {
        serde_json::json!({ "native": serde_json::to_value(&self.ir.native).unwrap_or_default() })
    }

    /// The design layer, Fusion's timeline with it, as the replay reads it (CADIR JSON's "design").
    pub fn design_json(&self) -> Result<serde_json::Value, String> {
        Ok(serde_json::json!({ "design": serde_json::to_value(&self.ir.design).map_err(|e| e.to_string())? }))
    }

    /// The faces' geometry as the recogniser's loader reads it (CADIR JSON's "geometry").
    pub fn geometry_json(&self) -> Result<String, String> {
        Ok(serde_json::json!({ "geometry": serde_json::to_value(&self.ir.geometry).map_err(|e| e.to_string())? }).to_string())
    }

    /// The faces measured (`faces: true`), or the bodies: a face selection gives no body rows.
    fn measure(&self, faces: bool) -> Result<cadmpeg_measure::report::MeasureReport, String> {
        use cadmpeg_measure::{MeasureInput, MeasureOptions, Measurer, Selection, WorkProfile};
        let arena = DecodeArena::new();
        let policy = DecodePolicy { limits: ResourceLimits::desktop() };
        let ctx = DecodeContext::for_loaded_input(&arena, &policy, self.input_bytes).map_err(|e| e.to_string())?;
        let input = MeasureInput { ir: &self.ir, fidelity: Some(&self.fidelity), geometry_transferred: self.report.geometry_transferred() };
        let selection = Selection { all_faces: faces, ..Default::default() };
        // (the desktop allowance, counted in a usize, overflows 32 bits past 1023 faces and edges
        // in the plugin, and cadmpeg then refuses the measurement: the service one fits further)
        let items = self.ir.geometry.faces.len() + self.ir.geometry.edges.len();
        let work = if WorkProfile::Desktop.pass_allowance(items).is_some() { WorkProfile::Desktop } else { WorkProfile::Service };
        let measured = Measurer::new(input, MeasureOptions { work, density: None, strictness: Default::default() }).measure(&ctx, &selection);
        let _ = ctx.finish_session();
        measured.map_err(|e| format!("cadmpeg could not measure the faces: {e:?}").chars().take(300).collect::<String>())
    }

    /// The faces' measurements as the converter's face table, and the bodies' volume (mm3).
    pub fn face_table(&self) -> Result<(String, Option<f64>), String> {
        let report = self.measure(true)?;
        let mut out = String::from(
            "face\tspace\taxial_min_mm\taxial_max_mm\tangular_sweep_rad\tarea_mm2\tbbox_min_x_mm\tbbox_min_y_mm\tbbox_min_z_mm\tbbox_max_x_mm\tbbox_max_y_mm\tbbox_max_z_mm\n",
        );
        let num = |v: Option<f64>| v.filter(|x| x.is_finite()).map(|x| format!("{x}")).unwrap_or_default();
        for face in report.faces() {
            let m = face.measures();
            let (a0, a1) = match m.axial_range().as_ref().and_then(|q| q.measured()) {
                Some(r) => (Some(r.value().min.get()), Some(r.value().max.get())),
                None => (None, None),
            };
            let sweep = m.angular_sweep().as_ref().and_then(|q| q.measured()).map(|s| s.value().value.get());
            let area = m.area().measured().map(|a| a.value().value.get());
            let mut row = vec![face.face().to_string(), "model".to_string(), num(a0), num(a1), num(sweep), num(area)];
            match m.bbox().measured() {
                Some(b) => {
                    let (lo, hi) = (b.value().min.get(), b.value().max.get());
                    for v in [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z] {
                        row.push(num(Some(v)));
                    }
                }
                None => row.extend(std::iter::repeat_n(String::new(), 6)),
            }
            out.push_str(&row.join("\t"));
            out.push('\n');
        }
        let bodies = self.measure(false)?;
        let volume = bodies.bodies().iter().filter_map(|b| b.volume().as_ref().and_then(|q| q.measured()).map(|v| v.value().value.get())).map(f64::abs).reduce(|a, b| a + b);
        Ok((out, volume))
    }

    /// Each body's volume (mm3) as cadmpeg measures it, or, where it can't confirm which way some
    /// faces look, its reading by their senses when that by their loops agrees; None for a body
    /// with neither.
    pub fn volumes(&self) -> Option<Vec<Option<f64>>> {
        let v = serde_json::to_value(self.measure(false).ok()?).ok()?;
        let one = |b: &serde_json::Value| {
            let vol = &b["volume"];
            if let Some(x) = vol["value"].as_f64().filter(|_| vol["status"] == "measured") {
                return Some(x.abs());
            }
            let get = |r: &str| vol["candidates"].as_array()?.iter().find(|c| c["reading"] == r).and_then(|c| c["value"].as_f64());
            let (a, b) = (get("face_sense")?, get("loop_winding")?);
            ((a - b).abs() <= 1e-6 * a.abs().max(1.0) && a.abs() > 0.0).then_some(a.abs())
        };
        Some(v["bodies"].as_array()?.iter().map(one).collect())
    }

    /// The one body's volume, where there is one (`volumes`).
    pub fn lone_volume(&self) -> Option<f64> {
        match self.volumes()?.as_slice() {
            [v] => *v,
            _ => None,
        }
    }

    /// For each face cadmpeg can mesh: up to 120 points on it and the mesh's area (mm2).
    pub fn face_samples(&self) -> serde_json::Value {
        use cadmpeg_tessellate::{Options, Tessellator};
        let mut tess = Tessellator::new(&self.ir, Options { chord: 0.05, angle: 0.4, pcurve_tolerance: None, max_vertices: 4_000 });
        let mut out = serde_json::Map::new();
        for f in &self.ir.geometry.faces {
            let Ok(m) = tess.face(&f.id) else { continue };
            let n = m.positions.len();
            if n == 0 {
                continue;
            }
            let step = n.div_ceil(120).max(1);
            let pts: Vec<[f64; 3]> = m.positions.iter().step_by(step).map(|p| [p.x, p.y, p.z]).collect();
            let nrm: Vec<[f64; 3]> = m.normals.iter().step_by(step).map(|v| [v.x, v.y, v.z]).collect();
            let mut area = 0.0;
            for t in &m.triangles {
                let (a, b, c) = (&m.positions[t[0]], &m.positions[t[1]], &m.positions[t[2]]);
                let (u, v) = ([b.x - a.x, b.y - a.y, b.z - a.z], [c.x - a.x, c.y - a.y, c.z - a.z]);
                let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                area += 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            }
            // (and the whole mesh, a coarse one: what the part covers seen from a side)
            let tri_pts: Vec<[f64; 3]> = m.positions.iter().map(|p| [(p.x * 1e4).round() / 1e4, (p.y * 1e4).round() / 1e4, (p.z * 1e4).round() / 1e4]).collect();
            let tris: Vec<[usize; 3]> = m.triangles.iter().map(|t| [t[0], t[1], t[2]]).collect();
            out.insert(f.id.to_string(), serde_json::json!({"points": pts, "normals": nrm, "area": area, "tri_pts": tri_pts, "tris": tris}));
        }
        serde_json::Value::Object(out)
    }

    /// Every body, sheets and wires too.
    pub fn bodies(&self) -> usize {
        self.ir.geometry.bodies.len()
    }

    pub fn solids(&self) -> usize {
        use cadmpeg_ir::topology::BodyKind;
        self.ir.geometry.bodies.iter().filter(|b| b.kind == BodyKind::Solid).count()
    }
}
