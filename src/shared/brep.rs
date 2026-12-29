//! The faces of a solid, read from two files cadmpeg writes for a STEP file:
//! `cadmpeg dump part.step` (CADIR JSON: surfaces, face sense, loops, edges, vertices)
//! and `cadmpeg measure part.step --faces --tsv` (per face: tight bounding box, axial
//! extent and angular sweep of a cylinder, area). Faces are joined on their ids
//! (`step:data:face#N`), which both files share.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

pub type V3 = [f64; 3];

pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub fn mul(a: V3, k: f64) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
pub fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
pub fn unit(a: V3) -> V3 { let n = norm(a); if n > 0.0 { mul(a, 1.0 / n) } else { a } }
pub fn dist(a: V3, b: V3) -> f64 { norm(sub(a, b)) }

/// A direction with a fixed sign (largest component positive), so a line or an axis
/// has one key whichever way its surface points.
pub fn canon_dir(d: V3) -> V3 {
    let d = unit(d);
    // the sign of its largest component, the first of any that tie (a 45-degree face's two
    // are equal but for rounding, which would otherwise pick either)
    let m = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let i = (0..3).find(|&i| d[i].abs() > m - 1e-6).unwrap();
    if d[i] < 0.0 { mul(d, -1.0) } else { d }
}

/// The point of a line nearest the origin.
pub fn line_foot(o: V3, d: V3) -> V3 {
    let d = unit(d);
    sub(o, mul(d, dot(o, d)))
}

#[derive(Clone, Debug)]
pub enum Surf {
    Plane { o: V3, n: V3 },
    Cyl { o: V3, a: V3, r: f64 },
    /// Radius r at the origin, growing by tan(half) per unit along a.
    Cone { o: V3, a: V3, r: f64, half: f64 },
    Torus { c: V3, a: V3, major: f64, minor: f64 },
    Sphere { c: V3, r: f64 },
    /// An elliptic cylinder: centre o on its axis a, half-axes ra along u (the major) and rb.
    Ellip { o: V3, a: V3, u: V3, ra: f64, rb: f64 },
    Other(String),
}

#[derive(Clone, Debug)]
pub struct Face {
    pub id: String,
    pub surf: Surf,
    /// The face's normal is the surface's turned round: on a cylinder, a hole's wall.
    pub reversed: bool,
    pub bbox: [f64; 6],
    /// Along a cylinder's axis, from the surface origin.
    pub ax: (f64, f64),
    pub sweep: f64,
    pub area: f64,
    /// Vertex positions of the face's loops.
    pub verts: Vec<V3>,
    /// The face's edges as straight segments between their end points (a closed edge,
    /// with one end or none, is left out).
    pub segs: Vec<(V3, V3)>,
    pub neighbours: Vec<usize>,
    /// A free-form face taken as the plain surface its mesh lies on (see `refit`).
    pub refit: bool,
    /// A free-form face's mesh: points and their normals (empty for other faces).
    pub mesh: Vec<(V3, V3)>,
    /// A free-form edge round taken as a cylinder that it is close to, not on: Fusion's
    /// curvature-continuous round.
    pub g2: bool,
    /// The face's triangles, from cadmpeg's mesher (empty when it couldn't mesh the face, or
    /// for files written before the triangles were kept): for what the part covers seen
    /// along a direction (`recognise::silhouette`).
    pub tris: Vec<[V3; 3]>,
    /// A spline wall swept straight along one direction (a sketched spline extruded): its
    /// section curve, for an outline.
    pub extr: Option<Extr>,
}

/// A B-spline section curve (rational when its weights differ) swept along `dir` (a unit
/// vector): an extruded spline wall.
#[derive(Clone, Debug)]
pub struct Extr {
    pub pts: Vec<V3>,
    pub w: Vec<f64>,
    pub deg: usize,
    pub knots: Vec<f64>,
    pub dir: V3,
}

impl Face {
    /// The normal pointing out of the material (planes only).
    pub fn plane_normal(&self) -> Option<(V3, V3)> {
        match self.surf {
            Surf::Plane { o, n } => Some((o, if self.reversed { mul(n, -1.0) } else { n })),
            _ => None,
        }
    }
    /// The middle of its box (of its corners, where cadmpeg couldn't measure it).
    pub fn centre(&self) -> V3 {
        let b = self.bbox;
        if b.iter().all(|v| v.is_finite()) || self.verts.is_empty() {
            return [(b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0, (b[2] + b[5]) / 2.0];
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &self.verts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]
    }
    pub fn kind(&self) -> &str {
        match &self.surf {
            Surf::Plane { .. } => "plane",
            Surf::Cyl { .. } => "cylinder",
            Surf::Cone { .. } => "cone",
            Surf::Torus { .. } => "torus",
            Surf::Sphere { .. } => "sphere",
            Surf::Ellip { .. } => "elliptic cylinder",
            Surf::Other(k) => k,
        }
    }
}

pub struct Brep {
    pub faces: Vec<Face>,
    pub bbox: [f64; 6],
    pub bodies: usize,
}

fn v3(v: &Value) -> Option<V3> {
    Some([v.get("x")?.as_f64()?, v.get("y")?.as_f64()?, v.get("z")?.as_f64()?])
}

fn ids(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

pub fn load(cadir: &Path, tsv: &Path) -> Result<Brep, String> {
    let text = std::fs::read_to_string(cadir).map_err(|e| format!("can't read {}: {e}", cadir.display()))?;
    let tsv_text = std::fs::read_to_string(tsv).map_err(|e| format!("can't read {}: {e}", tsv.display()))?;
    let samples = std::fs::read(tsv.with_extension("samples.json")).ok().and_then(|t| serde_json::from_slice::<Value>(&t).ok());
    load_text(&text, &tsv_text, samples.as_ref())
}

/// `load` from the files' text (and the face samples, if any): the plugin's way in.
pub fn load_text(text: &str, tsv_text: &str, samples: Option<&Value>) -> Result<Brep, String> {
    let d: Value = serde_json::from_str(&text).map_err(|e| format!("bad CADIR JSON: {e}"))?;
    let g = d.get("geometry").ok_or("CADIR has no geometry")?;
    let arr = |k: &str| g.get(k).and_then(|v| v.as_array()).cloned().unwrap_or_default();

    // solids and sheets; wire bodies (the design's sketch curves, which Fusion's STEP carries
    // along) have no faces and are left out of the import, so they don't count
    let bodies = arr("bodies").iter().filter(|b| b["kind"].as_str() != Some("wire")).count();
    let mut surfaces: HashMap<String, Surf> = HashMap::new();
    // (the NURBS surfaces taken as a plain shape, and whether the shape's normal is the
    // spline's turned round)
    let mut exact: HashMap<String, bool> = HashMap::new();
    // (the NURBS surfaces that are a spline swept straight: their section curves)
    let mut extrs: HashMap<String, Extr> = HashMap::new();
    for s in arr("surfaces") {
        let id = s["id"].as_str().unwrap_or_default().to_string();
        let geo = &s["geometry"];
        let val = if geo["kind"] == "solved" { &geo["value"] } else { geo };
        let kind = val["kind"].as_str().unwrap_or("?");
        let surf = match kind {
            "plane" => match (v3(&val["origin"]), v3(&val["normal"])) {
                (Some(o), Some(n)) => Surf::Plane { o, n: unit(n) },
                _ => Surf::Other("plane?".into()),
            },
            "cylinder" => match (v3(&val["origin"]), v3(&val["axis"]), val["radius"].as_f64()) {
                (Some(o), Some(a), Some(r)) => Surf::Cyl { o, a: unit(a), r },
                _ => Surf::Other("cylinder?".into()),
            },
            "cone" => match (v3(&val["origin"]), v3(&val["axis"]), val["radius"].as_f64(), val["half_angle"].as_f64()) {
                // (an elliptic one, as cadmpeg reads Fusion's elliptic cylinder: `radius` along
                // `ref_direction`, `ratio` times that across it)
                (Some(o), Some(a), Some(r), Some(half)) if val["ratio"].as_f64().is_some_and(|k| (k - 1.0).abs() > 1e-9) => {
                    let k = val["ratio"].as_f64().unwrap_or(1.0);
                    let a = unit(a);
                    match v3(&val["ref_direction"]) {
                        Some(u) if half.abs() < 1e-12 && k > 0.0 => {
                            let u = unit(sub(u, mul(a, dot(u, a))));
                            if k <= 1.0 {
                                Surf::Ellip { o, a, u, ra: r, rb: r * k }
                            } else {
                                Surf::Ellip { o, a, u: cross(a, u), ra: r * k, rb: r }
                            }
                        }
                        _ => Surf::Other("elliptic cone".into()),
                    }
                }
                // (one so straight it is a cylinder, as SolidCraft writes some)
                (Some(o), Some(a), Some(r), Some(half)) if half.abs() < 1e-7 && norm(o) < 1e4 => Surf::Cyl { o, a: unit(a), r },
                (Some(o), Some(a), Some(r), Some(half)) => Surf::Cone { o, a: unit(a), r, half },
                _ => Surf::Other("cone".into()),
            },
            "torus" => match (v3(&val["center"]), v3(&val["axis"]), val["major_radius"].as_f64(), val["minor_radius"].as_f64()) {
                (Some(c), Some(a), Some(major), Some(minor)) => Surf::Torus { c, a: unit(a), major, minor },
                _ => Surf::Other("torus".into()),
            },
            "sphere" => match (v3(&val["center"]), val["radius"].as_f64()) {
                (Some(c), Some(r)) => Surf::Sphere { c, r },
                _ => Surf::Other("sphere".into()),
            },
            // (a B-spline patch that is exactly a plain shape: that shape)
            "nurbs" if std::env::var_os("F3DCONVERT_NO_EXACT").is_none() => match exact_nurbs(val) {
                Some((sf, flip)) => {
                    exact.insert(id.clone(), flip);
                    sf
                }
                None => Surf::Other("nurbs".into()),
            },
            k => Surf::Other(k.to_string()),
        };
        // (also when it was taken as a plain shape: a polynomial spline only comes close to a
        // round, and an outline needs it as it is)
        if kind == "nurbs" {
            if let Some(e) = extruded(val) {
                extrs.insert(id.clone(), e);
            }
        }
        surfaces.insert(id, surf);
    }
    let points: HashMap<String, V3> =
        arr("points").iter().filter_map(|p| Some((p["id"].as_str()?.to_string(), v3(&p["position"])?))).collect();
    let vertex_pos: HashMap<String, V3> = arr("vertices")
        .iter()
        .filter_map(|v| Some((v["id"].as_str()?.to_string(), *points.get(v["point"].as_str()?)?)))
        .collect();
    let edge_ends: HashMap<String, Vec<String>> = arr("edges")
        .iter()
        .filter_map(|e| {
            let id = e["id"].as_str()?.to_string();
            let mut v = Vec::new();
            for k in ["start", "end"] {
                if let Some(s) = e["ends"][k].as_str() {
                    v.push(s.to_string());
                }
            }
            Some((id, v))
        })
        .collect();
    let coedge_edge: HashMap<String, String> =
        arr("coedges").iter().filter_map(|c| Some((c["id"].as_str()?.to_string(), c["edge"].as_str()?.to_string()))).collect();
    let loop_coedges: HashMap<String, Vec<String>> =
        arr("loops").iter().filter_map(|l| Some((l["id"].as_str()?.to_string(), ids(&l["boundary"]["coedges"])))).collect();

    // The measured faces.
    let mut lines = tsv_text.lines();
    let head: Vec<&str> = lines.next().ok_or("empty face table")?.split('\t').collect();
    let col = |n: &str| head.iter().position(|h| *h == n);
    let (c_face, c_rmin, c_rmax, c_sweep, c_area) =
        (col("face"), col("axial_min_mm"), col("axial_max_mm"), col("angular_sweep_rad"), col("area_mm2"));
    let c_bb: Vec<Option<usize>> = ["bbox_min_x_mm", "bbox_min_y_mm", "bbox_min_z_mm", "bbox_max_x_mm", "bbox_max_y_mm", "bbox_max_z_mm"]
        .iter()
        .map(|n| col(n))
        .collect();
    let c_face = c_face.ok_or("face table has no face column")?;
    let mut measured: HashMap<String, ([f64; 6], (f64, f64), f64, f64)> = HashMap::new();
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        let num = |c: Option<usize>| c.and_then(|i| f.get(i)).and_then(|s| s.parse::<f64>().ok());
        let mut bb = [0.0; 6];
        for (i, c) in c_bb.iter().enumerate() {
            bb[i] = num(*c).unwrap_or(f64::NAN);
        }
        let ax = (num(c_rmin).unwrap_or(f64::NAN), num(c_rmax).unwrap_or(f64::NAN));
        if let Some(id) = f.get(c_face) {
            measured.insert(id.to_string(), (bb, ax, num(c_sweep).unwrap_or(0.0), num(c_area).unwrap_or(0.0)));
        }
    }

    let mut faces = Vec::new();
    let mut edge_faces: HashMap<String, Vec<usize>> = HashMap::new();
    for f in arr("faces") {
        let id = f["id"].as_str().unwrap_or_default().to_string();
        let sid = f["surface"].as_str().unwrap_or_default();
        let surf = surfaces.get(sid).cloned().unwrap_or(Surf::Other("missing".into()));
        let (bbox, mut ax, sweep, area) = measured.get(&id).cloned().ok_or_else(|| format!("face {id} not measured"))?;
        let flip = exact.get(sid).copied();
        // (cadmpeg measured a spline face with no axis: its span and sweep from the mesh)
        if flip.is_some() {
            ax = (f64::NAN, f64::NAN);
        }
        let idx = faces.len();
        let mut verts = Vec::new();
        let mut segs = Vec::new();
        let mut seg_edges: Vec<String> = Vec::new();
        let mut face_loops = ids(&f["loops"]["loops"]);
        if let Some(o) = f["loops"]["outer"].as_str() {
            face_loops.push(o.to_string());
        }
        face_loops.extend(ids(&f["loops"]["inner"]));
        for l in face_loops {
            for c in loop_coedges.get(&l).cloned().unwrap_or_default() {
                if let Some(e) = coedge_edge.get(&c) {
                    let list = edge_faces.entry(e.clone()).or_default();
                    if !list.contains(&idx) {
                        list.push(idx);
                    }
                    let ends: Vec<V3> = edge_ends.get(e).cloned().unwrap_or_default().iter().filter_map(|v| vertex_pos.get(v).copied()).collect();
                    if ends.len() == 2 {
                        segs.push((ends[0], ends[1]));
                        seg_edges.push(e.clone());
                    }
                    verts.extend(ends);
                }
            }
        }
        // (a seam, the join of a closed cylinder with itself, is in the loop twice and is no
        // boundary)
        let segs: Vec<(V3, V3)> = segs.into_iter().zip(&seg_edges).filter(|(_, e)| seg_edges.iter().filter(|x| x == e).count() == 1).map(|(s, _)| s).collect();
        faces.push(Face { id, surf, reversed: (f["sense"] == "reversed") != flip.unwrap_or(false), bbox, ax, sweep, area, verts, segs, neighbours: Vec::new(), refit: false, mesh: Vec::new(), g2: false, tris: Vec::new(), extr: extrs.get(sid).cloned() });
    }
    for list in edge_faces.values() {
        for &a in list {
            for &b in list {
                if a != b && !faces[a].neighbours.contains(&b) {
                    faces[a].neighbours.push(b);
                }
            }
        }
    }
    // free-form faces that are really rounds or plain shapes, from cadmpeg's mesh of them
    if let Some(samples) = samples {
        free_fit(&mut faces, samples);
        refit(&mut faces, samples);
        unmeasured_from_mesh(&mut faces, samples);
        // (the triangles: "tri_pts" the points, "tris" three indices into them each)
        for f in faces.iter_mut() {
            let Some(s) = samples.get(&f.id) else { continue };
            let (Some(pts), Some(tris)) = (s["tri_pts"].as_array(), s["tris"].as_array()) else { continue };
            let pts: Vec<V3> = pts.iter().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?])).collect();
            f.tris = tris
                .iter()
                .filter_map(|t| {
                    let i = |k: usize| t[k].as_u64().and_then(|x| pts.get(x as usize).copied());
                    Some([i(0)?, i(1)?, i(2)?])
                })
                .collect();
        }
    }
    unmeasured_from_corners(&mut faces);
    let mut bbox = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for f in &faces {
        for i in 0..3 {
            bbox[i] = bbox[i].min(f.bbox[i]);
            bbox[i + 3] = bbox[i + 3].max(f.bbox[i + 3]);
        }
    }
    Ok(Brep { faces, bbox, bodies })
}

/// A body all of free-form faces (a part that came through an IGES or a spline-only STEP, its
/// flat ends and round walls all B-splines) has no plain face to lend `refit` an axis: each of
/// its faces among free-form neighbours that is a plane or a cylinder within a hundredth of a
/// millimetre, by its mesh points and normals, becomes one.
fn free_fit(faces: &mut [Face], samples: &Value) {
    const TOL: f64 = 0.01;
    let v3s = |v: &Value| -> Vec<V3> {
        v.as_array().map(|a| a.iter().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?])).collect()).unwrap_or_default()
    };
    let free: Vec<bool> = faces.iter().map(|f| matches!(f.surf, Surf::Other(_))).collect();
    for fi in 0..faces.len() {
        // (only among free-form neighbours: a face beside plain ones is `refit`'s)
        if !free[fi] || faces[fi].neighbours.is_empty() || !faces[fi].neighbours.iter().all(|&j| free[j]) {
            continue;
        }
        let Some(s) = samples.get(&faces[fi].id) else { continue };
        let (pts, nrm) = (v3s(&s["points"]), v3s(&s["normals"]));
        if pts.len() < 6 || nrm.len() != pts.len() {
            continue;
        }
        let size = pts.iter().map(|p| dist(*p, pts[0])).fold(0.0, f64::max);
        let tol = TOL + 1e-4 * size;
        // a plane: one normal, and the points on it
        let mean = unit(nrm.iter().fold([0.0; 3], |a, n| add(a, *n)));
        if norm(mean) > 0.5 && nrm.iter().all(|n| dot(unit(*n), mean) > 1.0 - 1e-6) {
            let o = mul(pts.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / pts.len() as f64);
            if pts.iter().all(|p| dot(sub(*p, o), mean).abs() <= tol) {
                faces[fi].surf = Surf::Plane { o, n: mean };
                faces[fi].reversed = false;
                faces[fi].refit = true;
                continue;
            }
        }
        // a cylinder: every normal across one direction (the two most different normals give
        // it), the points on a circle about it, the normals radial
        let (mut best, mut a) = (0.0, [0.0; 3]);
        for i in 0..nrm.len() {
            for j in i + 1..nrm.len() {
                let c = cross(unit(nrm[i]), unit(nrm[j]));
                if norm(c) > best {
                    best = norm(c);
                    a = c;
                }
            }
        }
        if best < 0.2 {
            continue;
        }
        let a = canon_dir(unit(a));
        if !nrm.iter().all(|n| dot(unit(*n), a).abs() < 1e-3) {
            continue;
        }
        let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let u = unit(sub(h, mul(a, dot(h, a))));
        let w = cross(a, u);
        let flat: Vec<(f64, f64)> = pts.iter().map(|p| (dot(*p, u), dot(*p, w))).collect();
        let Some((c, r, worst)) = circle_fit(&flat) else { continue };
        if worst > tol || r <= 0.0 || r > 1e5 {
            continue;
        }
        let o = add(mul(u, c[0]), mul(w, c[1]));
        // facing out (a shaft) or in (a bore)
        let out: f64 = pts.iter().zip(&nrm).map(|(p, n)| {
            let v = sub(*p, o);
            dot(unit(sub(v, mul(a, dot(v, a)))), unit(*n))
        }).sum();
        if out.abs() < 0.9 * pts.len() as f64 {
            continue;
        }
        faces[fi].surf = Surf::Cyl { o, a, r };
        faces[fi].reversed = out < 0.0;
        faces[fi].refit = true;
        // (its span and sweep from the whole mesh, as for a face cadmpeg couldn't measure)
        faces[fi].ax = (f64::NAN, f64::NAN);
    }
}

/// A round face cadmpeg could neither measure nor mesh (a hole a modelled thread breaks into,
/// say): its span along its axis from its corners. The finished part is checked, so a corner
/// short of the face's end shows there.
fn unmeasured_from_corners(faces: &mut [Face]) {
    for f in faces.iter_mut() {
        let (Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. }) = f.surf else { continue };
        if f.ax.0.is_finite() && f.ax.1.is_finite() {
            continue;
        }
        let ts = || f.verts.iter().map(|p| dot(sub(*p, o), a));
        let (lo, hi) = (ts().fold(f64::INFINITY, f64::min), ts().fold(f64::NEG_INFINITY, f64::max));
        if hi - lo > 1e-6 {
            f.ax = (lo, hi);
        }
    }
}

/// Faces cadmpeg couldn't measure at all (every face of a body with a modelled thread, say, when
/// read from the Fusion file itself): a plain face's box and area, and a round one's span along
/// its axis and its sweep round it, from cadmpeg's mesh of it.
fn unmeasured_from_mesh(faces: &mut [Face], samples: &Value) {
    let v3s = |v: &Value| -> Vec<V3> {
        v.as_array().map(|a| a.iter().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?])).collect()).unwrap_or_default()
    };
    for f in faces.iter_mut() {
        let axis = match f.surf {
            Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. } | Surf::Ellip { o, a, .. } => Some((o, a)),
            _ => None,
        };
        let no_box = !f.bbox.iter().all(|x| x.is_finite()) || f.area <= 0.0;
        let no_ax = axis.is_some() && !(f.ax.0.is_finite() && f.ax.1.is_finite());
        if !no_box && !no_ax {
            continue;
        }
        let Some(s) = samples.get(&f.id) else { continue };
        let mut pts = v3s(&s["tri_pts"]);
        if pts.is_empty() {
            pts = v3s(&s["points"]);
        }
        if pts.len() < 3 {
            continue;
        }
        if no_box {
            let mut bb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for p in &pts {
                for k in 0..3 {
                    bb[k] = bb[k].min(p[k]);
                    bb[k + 3] = bb[k + 3].max(p[k]);
                }
            }
            f.bbox = bb;
            f.area = s["area"].as_f64().unwrap_or(0.0);
        }
        if let (true, Some((o, a))) = (no_ax, axis) {
            let ts: Vec<f64> = pts.iter().map(|p| dot(sub(*p, o), a)).collect();
            f.ax = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            // the way round: all but the widest gap between its points (the mesher steps at most
            // 0.4 rad round a face, so a gap no wider is no gap: the face goes all the way round)
            let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = unit(sub(h, mul(a, dot(h, a))));
            let w = cross(a, u);
            let mut ang: Vec<f64> = pts
                .iter()
                .filter_map(|p| {
                    let v = sub(*p, o);
                    let r = sub(v, mul(a, dot(v, a)));
                    (norm(r) > 1e-9).then(|| dot(r, w).atan2(dot(r, u)))
                })
                .collect();
            if ang.len() >= 2 {
                ang.sort_by(|x, y| x.total_cmp(y));
                let tau = 2.0 * std::f64::consts::PI;
                let mut gap = tau - (ang[ang.len() - 1] - ang[0]);
                for k in 1..ang.len() {
                    gap = gap.max(ang[k] - ang[k - 1]);
                }
                f.sweep = if gap <= 0.45 { tau } else { tau - gap };
            }
        }
    }
}

/// Fusion saves some rounds as NURBS patches. Each free-form face whose mesh points lie on a
/// round (a torus) about the axis of a face next to it becomes that round, facing the way the face does; a face cadmpeg
/// couldn't measure gets its box and area from the mesh.
fn refit(faces: &mut [Face], samples: &Value) {
    const FIT: f64 = 0.003;
    // (the axes of a face's neighbours only: a round shares the axis of the faces it blends,
    // and a patch of a thread's flank fits a torus about some far-off hole's axis by chance)
    let axis_of = |f: &Face| match f.surf {
        Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. } => Some((o, canon_dir(a))),
        Surf::Torus { c, a, .. } => Some((c, canon_dir(a))),
        _ => None,
    };
    let near_axes: Vec<Vec<(V3, V3)>> = faces
        .iter()
        .map(|f| {
            let mut v: Vec<(V3, V3)> = Vec::new();
            for &j in &f.neighbours {
                if let Some((o, a)) = axis_of(&faces[j]) {
                    if !v.iter().any(|(o2, a2)| norm(sub(a, *a2)) < 1e-6 && dist(line_foot(o, a), line_foot(*o2, *a2)) < 1e-4) {
                        v.push((o, a));
                    }
                }
            }
            v
        })
        .collect();
    // (a free-form face among other free-form faces may be a thread's; one among plain faces
    // only, such as a drafted corner a kernel stored as a spline, may be any plain shape)
    let lone: Vec<bool> = faces.iter().map(|f| f.neighbours.iter().all(|&j| !matches!(faces[j].surf, Surf::Other(_)))).collect();
    // (a lone face between flat faces only, such as a dished end in a turned cap, has no
    // neighbour's axis: it may be round any axis in the body)
    let body_axes: Vec<(V3, V3)> = {
        let mut v: Vec<(V3, V3)> = Vec::new();
        for f in faces.iter() {
            if let Some((o, a)) = axis_of(f) {
                if !v.iter().any(|(o2, a2)| norm(sub(a, *a2)) < 1e-6 && dist(line_foot(o, a), line_foot(*o2, *a2)) < 1e-4) {
                    v.push((o, a));
                }
            }
        }
        v
    };
    // (and one with free-form neighbours but none with an axis, a dome in two halves: any axis,
    // taken only as a round, below)
    let near_axes: Vec<Vec<(V3, V3)>> = near_axes.into_iter().map(|v| if v.is_empty() { body_axes.clone() } else { v }).collect();
    // (the normals of the flat faces next to each face)
    let near_planes: Vec<Vec<V3>> = faces
        .iter()
        .map(|f| {
            let mut v: Vec<V3> = Vec::new();
            for &j in &f.neighbours {
                if let Surf::Plane { n, .. } = faces[j].surf {
                    let n = canon_dir(n);
                    if !v.iter().any(|m| norm(sub(*m, n)) < 1e-6) {
                        v.push(n);
                    }
                }
            }
            v
        })
        .collect();
    // (the flat faces next to each face: outward normal and offset)
    let near_flats: Vec<Vec<(V3, f64)>> = faces
        .iter()
        .map(|f| f.neighbours.iter().filter_map(|&j| faces[j].plane_normal().map(|(po, n)| (n, dot(po, n)))).collect())
        .collect();
    let v3s = |v: &Value| -> Vec<V3> {
        v.as_array().map(|a| a.iter().filter_map(|p| Some([p[0].as_f64()?, p[1].as_f64()?, p[2].as_f64()?])).collect()).unwrap_or_default()
    };
    for (fi, f) in faces.iter_mut().enumerate() {
        if !matches!(f.surf, Surf::Other(_)) {
            continue;
        }
        let axes = &near_axes[fi];
        let Some(s) = samples.get(&f.id) else { continue };
        let pts = v3s(&s["points"]);
        let nrm = v3s(&s["normals"]);
        if pts.len() < 6 || nrm.len() != pts.len() {
            continue;
        }
        f.mesh = pts.iter().copied().zip(nrm.iter().copied()).collect();
        // a face cadmpeg couldn't measure: its box and area from the mesh
        if !f.bbox.iter().all(|x| x.is_finite()) || f.area <= 0.0 {
            let mut bb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for p in &pts {
                for k in 0..3 {
                    bb[k] = bb[k].min(p[k]);
                    bb[k + 3] = bb[k + 3].max(p[k]);
                }
            }
            f.bbox = bb;
            f.area = s["area"].as_f64().unwrap_or(0.0);
        }
        for &(o, a) in axes {
            let radial = |p: V3| {
                let v = sub(p, o);
                unit(sub(v, mul(a, dot(v, a))))
            };
            let ta: Vec<(f64, f64)> = pts
                .iter()
                .map(|p| {
                    let v = sub(*p, o);
                    let t = dot(v, a);
                    (t, norm(sub(v, mul(a, t))))
                })
                .collect();
            let (tmin, tmax) = ta.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (m.0.min(x.0), m.1.max(x.0)));
            let (rmin, rmax) = ta.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, x| (m.0.min(x.1), m.1.max(x.1)));
            // which way the face faces, against a surface's own outward normal at each point
            let facing = |nat: &dyn Fn(V3) -> V3| -> Option<bool> {
                let k: f64 = pts.iter().zip(&nrm).map(|(p, n)| dot(nat(*p), *n)).sum();
                if k.abs() < 0.5 * pts.len() as f64 {
                    None
                } else {
                    Some(k < 0.0)
                }
            };
            let mut new: Option<(Surf, bool)> = None;
            if rmax - rmin < FIT && rmin > FIT {
                new = facing(&radial).map(|rev| (Surf::Cyl { o, a, r: (rmin + rmax) / 2.0 }, rev));
            } else if tmax - tmin < FIT {
                new = facing(&|_| a).map(|rev| (Surf::Plane { o: add(o, mul(a, (tmin + tmax) / 2.0)), n: a }, rev));
            } else {
                // a circle through the profile, else (a small round Fusion made curvature-
                // continuous is close to, not on, a circular one) the round tangent to the
                // faces either side, its centre where the normals at its two ends cross,
                // taken as that round when within 0.05 mm
                let exact = circle_fit(&ta).filter(|x| x.2 < FIT);
                let fit = exact.or_else(|| {
                    let nt: Vec<(f64, f64)> = pts.iter().zip(&nrm).map(|(p, n)| (dot(*n, a), dot(*n, radial(*p)))).collect();
                    tangent_round(&ta, &nt).filter(|x| x.2 < 0.05 && x.1 < 3.0)
                });
                if let Some((c2, r2, worst)) = fit {
                    if worst < 0.05 && r2 < 1e3 {
                        let c = add(o, mul(a, c2[0]));
                        let major = c2[1];
                        let tube = |p: V3| {
                            let ring = add(c, mul(radial(p), major));
                            unit(sub(p, ring))
                        };
                        new = facing(&tube).map(|rev| (Surf::Torus { c, a, major, minor: r2 }, rev));
                    }
                }
                if new.is_none() {
                    if let Some((slope, r0, worst)) = cone_fit(&ta) {
                        if worst < FIT && slope.abs() > 1e-6 {
                            // radius r0 + slope t; the cone's own axis runs the way it widens
                            let (ad, sl) = if slope > 0.0 { (a, slope) } else { (mul(a, -1.0), -slope) };
                            let tm = (tmin + tmax) / 2.0;
                            let half = sl.atan();
                            let out = |p: V3| unit(sub(radial(p), mul(ad, sl)));
                            new = facing(&out).map(|rev| (Surf::Cone { o: add(o, mul(a, tm)), a: ad, r: r0 + slope * tm, half }, rev));
                        }
                    }
                }
            }
            // (rounds only: a thread's free-form end or flank patch can fit a plane, cylinder
            // or cone, and is the thread's)
            let Some((surf, rev)) = new.filter(|(sf, _)| lone[fi] || matches!(sf, Surf::Torus { .. })) else { continue };
            if let Surf::Cyl { o: co, a: ca, .. } = surf {
                let ts: Vec<f64> = pts.iter().map(|p| dot(sub(*p, co), ca)).collect();
                f.ax = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            }
            if !matches!(surf, Surf::Plane { .. }) {
                // the way round the face goes: all but the widest gap between its points
                let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                let u = unit(sub(h, mul(a, dot(h, a))));
                let w = cross(a, u);
                let mut ang: Vec<f64> = pts
                    .iter()
                    .map(|p| {
                        let r = radial(*p);
                        dot(r, w).atan2(dot(r, u))
                    })
                    .collect();
                ang.sort_by(|x, y| x.total_cmp(y));
                let tau = 2.0 * std::f64::consts::PI;
                let mut gap = tau - (ang[ang.len() - 1] - ang[0]);
                for k in 1..ang.len() {
                    gap = gap.max(ang[k] - ang[k - 1]);
                }
                f.sweep = tau - gap;
            }
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("free-form face {} is {:?} (reversed {rev})", f.id, surf);
            }
            f.refit = true;
            f.surf = surf;
            f.reversed = rev;
            break;
        }
        // a round along a straight edge between two flat faces square to each other (Fusion's
        // curvature-continuous edge round is close to, not on, a circle): reaching the same
        // distance r from the corner along both faces, and within 0.05 mm of the r round
        if matches!(f.surf, Surf::Other(_)) {
            let flats = &near_flats[fi];
            'pairs: for ia in 0..flats.len() {
                for ib in ia + 1..flats.len() {
                    let ((n1, h1), (n2, h2)) = (flats[ia], flats[ib]);
                    if dot(n1, n2).abs() > 1e-6 {
                        continue;
                    }
                    let d = unit(cross(n1, n2));
                    if nrm.iter().any(|n| dot(unit(*n), d).abs() > 1e-3) {
                        continue;
                    }
                    let r1 = pts.iter().map(|p| h1 - dot(*p, n1)).fold(f64::NEG_INFINITY, f64::max);
                    let r2 = pts.iter().map(|p| h2 - dot(*p, n2)).fold(f64::NEG_INFINITY, f64::max);
                    if r1 <= 1e-3 || (r1 - r2).abs() > 0.01 * r1.max(r2) + 1e-3 {
                        continue;
                    }
                    let r = (r1 + r2) / 2.0;
                    let c = add(add(mul(n1, h1 - r), mul(n2, h2 - r)), mul(d, dot(pts[0], d)));
                    let radial = |p: V3| {
                        let v = sub(p, c);
                        sub(v, mul(d, dot(v, d)))
                    };
                    let worst = pts.iter().map(|p| (norm(radial(*p)) - r).abs()).fold(0.0, f64::max);
                    if worst > 0.05 {
                        continue;
                    }
                    let k: f64 = pts.iter().zip(&nrm).map(|(p, n)| dot(unit(radial(*p)), unit(*n))).sum();
                    if k.abs() < 0.5 * pts.len() as f64 {
                        continue;
                    }
                    let ts: Vec<f64> = pts.iter().map(|p| dot(sub(*p, c), d)).collect();
                    f.ax = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    f.sweep = std::f64::consts::FRAC_PI_2;
                    f.surf = Surf::Cyl { o: c, a: d, r };
                    f.reversed = k < 0.0;
                    f.refit = true;
                    f.g2 = worst > FIT;
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("free-form face {} is an edge round r {r:.4} (worst {worst:.4})", f.id);
                    }
                    break 'pairs;
                }
            }
        }
        // a round in a straight wall (a small fillet where a lever's web meets its eye, saved as
        // NURBS): straight along the normal of a flat face next to it, its section a circle
        // about an axis of its own
        // (a lone face only: a modelled thread's crests and roots are exact cylinders too)
        if lone[fi] && matches!(f.surf, Surf::Other(_)) {
            for &d in &near_planes[fi] {
                if nrm.iter().any(|n| dot(unit(*n), d).abs() > 1e-3) {
                    continue;
                }
                let h = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                let u = unit(sub(h, mul(d, dot(h, d))));
                let w = cross(d, u);
                let q: Vec<(f64, f64)> = pts.iter().map(|p| (dot(*p, u), dot(*p, w))).collect();
                let Some((c2, r, worst)) = circle_fit(&q).filter(|x| x.2 < FIT && x.1 > FIT && x.1 < 1e3) else { continue };
                let ts: Vec<f64> = pts.iter().map(|p| dot(*p, d)).collect();
                let o = add(add(mul(u, c2[0]), mul(w, c2[1])), mul(d, ts[0]));
                let radial = |p: V3| {
                    let v = sub(p, o);
                    unit(sub(v, mul(d, dot(v, d))))
                };
                let k: f64 = pts.iter().zip(&nrm).map(|(p, n)| dot(radial(*p), *n)).sum();
                if k.abs() < 0.5 * pts.len() as f64 {
                    continue;
                }
                let mut ang: Vec<f64> = q.iter().map(|p| (p.1 - c2[1]).atan2(p.0 - c2[0])).collect();
                ang.sort_by(|x, y| x.total_cmp(y));
                let tau = 2.0 * std::f64::consts::PI;
                let mut gap = tau - (ang[ang.len() - 1] - ang[0]);
                for j in 1..ang.len() {
                    gap = gap.max(ang[j] - ang[j - 1]);
                }
                let surf = Surf::Cyl { o, a: d, r };
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("free-form face {} is {:?} (reversed {}, worst {worst:.6})", f.id, surf, k < 0.0);
                }
                f.ax = (ts.iter().copied().fold(f64::INFINITY, f64::min) - ts[0], ts.iter().copied().fold(f64::NEG_INFINITY, f64::max) - ts[0]);
                f.sweep = tau - gap;
                f.refit = true;
                f.surf = surf;
                f.reversed = k < 0.0;
                break;
            }
        }
        // an elliptic wall (an ellipse drawn and extruded): straight along the normal of a flat
        // face next to it, its section an ellipse
        if lone[fi] && matches!(f.surf, Surf::Other(_)) {
            if let Some((surf, rev)) = ellip_fit(&pts, &nrm, &near_planes[fi]) {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("free-form face {} is {:?} (reversed {rev})", f.id, surf);
                }
                f.refit = true;
                f.surf = surf;
                f.reversed = rev;
                f.sweep = 2.0 * std::f64::consts::PI;
            }
        }
    }
}

/// The elliptic cylinder through mesh points (with their normals), along one of the given
/// directions: the surface and whether the face is turned round (a hole's wall). A whole
/// ellipse only, its points all the way round it.
fn ellip_fit(pts: &[V3], nrm: &[V3], dirs: &[V3]) -> Option<(Surf, bool)> {
    for &a in dirs {
        if nrm.iter().any(|n| dot(*n, a).abs() > 1e-3) {
            continue;
        }
        let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let e1 = unit(sub(h, mul(a, dot(h, a))));
        let e2 = cross(a, e1);
        let n = pts.len() as f64;
        let mean = mul(pts.iter().fold([0.0; 3], |m, p| add(m, *p)), 1.0 / n);
        let xy: Vec<(f64, f64)> = pts.iter().map(|p| (dot(sub(*p, mean), e1), dot(sub(*p, mean), e2))).collect();
        // A x^2 + B xy + C y^2 + D x + E y = 1, least squares
        let mut m = [[0.0f64; 6]; 5];
        for &(x, y) in &xy {
            let r = [x * x, x * y, y * y, x, y];
            for i in 0..5 {
                for j in 0..5 {
                    m[i][j] += r[i] * r[j];
                }
                m[i][5] += r[i];
            }
        }
        for c in 0..5 {
            let p = (c..5).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
            m.swap(c, p);
            if m[c][c].abs() < 1e-12 {
                return None;
            }
            for r in 0..5 {
                if r != c {
                    let k = m[r][c] / m[c][c];
                    for j in c..6 {
                        m[r][j] -= k * m[c][j];
                    }
                }
            }
        }
        let q: Vec<f64> = (0..5).map(|i| m[i][5] / m[i][i]).collect();
        let (qa, qb, qc, qd, qe) = (q[0], q[1], q[2], q[3], q[4]);
        let det = 4.0 * qa * qc - qb * qb;
        if det <= 0.0 {
            continue;
        }
        let xc = (-2.0 * qc * qd + qb * qe) / det;
        let yc = (-2.0 * qa * qe + qb * qd) / det;
        let k = -(qa * xc * xc + qb * xc * yc + qc * yc * yc + qd * xc + qe * yc - 1.0);
        // the quadratic form's eigenvalues: the smaller one is the major axis
        let tr = qa + qc;
        let disc = ((qa - qc).powi(2) + qb * qb).sqrt();
        let (l1, l2) = ((tr - disc) / 2.0, (tr + disc) / 2.0);
        if l1 <= 0.0 || k <= 0.0 {
            continue;
        }
        let (ra, rb) = ((k / l1).sqrt(), (k / l2).sqrt());
        // (the major axis: the eigenvector of the smaller eigenvalue)
        let u2 = if qb.abs() > 1e-12 * tr.abs().max(1e-12) {
            let w = [qb / 2.0, l1 - qa];
            let l = w[0].hypot(w[1]);
            [w[0] / l, w[1] / l]
        } else if qa <= qc {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        };
        let v2 = [-u2[1], u2[0]];
        let worst = xy.iter().map(|&(x, y)| {
            let (dx, dy) = (x - xc, y - yc);
            let (s, t) = ((dx * u2[0] + dy * u2[1]) / ra, (dx * v2[0] + dy * v2[1]) / rb);
            (s * s + t * t - 1.0).abs()
        }).fold(0.0, f64::max);
        if worst > 1e-4 || ra - rb < 0.003 {
            continue;
        }
        // all the way round: no gap wider than a quarter turn between the points
        let mut ang: Vec<f64> = xy.iter().map(|&(x, y)| {
            let (dx, dy) = (x - xc, y - yc);
            ((dx * v2[0] + dy * v2[1]) / rb).atan2((dx * u2[0] + dy * u2[1]) / ra)
        }).collect();
        ang.sort_by(|x, y| x.total_cmp(y));
        let tau = 2.0 * std::f64::consts::PI;
        let mut gap = tau - (ang[ang.len() - 1] - ang[0]);
        for i in 1..ang.len() {
            gap = gap.max(ang[i] - ang[i - 1]);
        }
        if gap > tau / 4.0 {
            continue;
        }
        let o = add(mean, add(mul(e1, xc), mul(e2, yc)));
        let u = unit(add(mul(e1, u2[0]), mul(e2, u2[1])));
        let v = cross(a, u);
        // which way it faces: the ellipse's outward normal against the face's
        let kf: f64 = pts.iter().zip(nrm).map(|(p, nn)| {
            let d = sub(*p, o);
            let g = add(mul(u, dot(d, u) / (ra * ra)), mul(v, dot(d, v) / (rb * rb)));
            dot(unit(g), *nn)
        }).sum();
        if kf.abs() < 0.5 * n {
            continue;
        }
        return Some((Surf::Ellip { o, a, u, ra, rb }, kf < 0.0));
    }
    None
}

/// The circle through (t, r) points, least squares: centre, radius and the worst miss.
fn circle_fit(p: &[(f64, f64)]) -> Option<([f64; 2], f64, f64)> {
    let n = p.len() as f64;
    let (mx, my) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for q in p {
        let (u, v) = (q.0 - mx, q.1 - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-18 {
        return None;
    }
    let (b1, b2) = (0.5 * (suuu + suvv), 0.5 * (svvv + svuu));
    let uc = (b1 * svv - b2 * suv) / det;
    let vc = (suu * b2 - suv * b1) / det;
    let c = [uc + mx, vc + my];
    let r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    let worst = p.iter().map(|q| ((q.0 - c[0]).hypot(q.1 - c[1]) - r).abs()).fold(0.0, f64::max);
    Some((c, r, worst))
}

/// r = r0 + slope t through (t, r) points: slope, r0 and the worst miss.
fn cone_fit(p: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = p.len() as f64;
    let (mt, mr) = (p.iter().map(|q| q.0).sum::<f64>() / n, p.iter().map(|q| q.1).sum::<f64>() / n);
    let stt: f64 = p.iter().map(|q| (q.0 - mt).powi(2)).sum();
    if stt < 1e-12 {
        return None;
    }
    let slope = p.iter().map(|q| (q.0 - mt) * (q.1 - mr)).sum::<f64>() / stt;
    let r0 = mr - slope * mt;
    let worst = p.iter().map(|q| (q.1 - (r0 + slope * q.0)).abs()).fold(0.0, f64::max);
    Some((slope, r0, worst))
}

/// The round tangent at both ends of a profile of (t, r) points with their normals: the ends
/// are the two points furthest apart, the centre where the lines along their normals cross.
/// Centre, radius and the worst miss.
fn tangent_round(p: &[(f64, f64)], n: &[(f64, f64)]) -> Option<([f64; 2], f64, f64)> {
    let (mut ia, mut ib, mut far) = (0, 0, -1.0);
    for i in 0..p.len() {
        for j in i + 1..p.len() {
            let d = (p[i].0 - p[j].0).hypot(p[i].1 - p[j].1);
            if d > far {
                (ia, ib, far) = (i, j, d);
            }
        }
    }
    let (a, b, na, nb) = (p[ia], p[ib], n[ia], n[ib]);
    // a + s na = b + u nb
    let det = na.0 * (-nb.1) - na.1 * (-nb.0);
    if det.abs() < 1e-9 {
        return None;
    }
    let (rx, ry) = (b.0 - a.0, b.1 - a.1);
    let s = (rx * (-nb.1) - ry * (-nb.0)) / det;
    let c = [a.0 + na.0 * s, a.1 + na.1 * s];
    let (ra, rb) = ((c[0] - a.0).hypot(c[1] - a.1), (c[0] - b.0).hypot(c[1] - b.1));
    if (ra - rb).abs() > 0.01 {
        return None;
    }
    let r = (ra + rb) / 2.0;
    let worst = p.iter().map(|q| ((q.0 - c[0]).hypot(q.1 - c[1]) - r).abs()).fold(0.0, f64::max);
    Some((c, r, worst))
}

// ---------------------------------------------------------------------------------------------
// NURBS surfaces that are exactly a plain shape: CAD files brought through another program
// (most Alibre parts that began as an imported file, some Fusion ones) store flat faces, round
// walls, cones, balls and rounds as B-spline patches (a rational bicubic for a quarter round,
// say). Each is evaluated from its own definition, and taken as the plane, cylinder, cone,
// sphere or torus it lies on when every sample is within a few thousandths of a millimetre
// of it. A thread's flank or any truly free-form face never fits that closely.

/// A NURBS surface as cadmpeg gives it: control points (rows along u, each along v), their
/// weights, the two degrees and knot vectors.
struct Nurbs {
    pts: Vec<Vec<V3>>,
    w: Vec<Vec<f64>>,
    du: usize,
    dv: usize,
    ku: Vec<f64>,
    kv: Vec<f64>,
}

impl Nurbs {
    fn read(v: &Value) -> Option<Nurbs> {
        let poles = &v["poles"];
        let rational = poles["kind"].as_str() == Some("rational");
        let mut pts = Vec::new();
        let mut w = Vec::new();
        for row in poles["rows"].as_array()? {
            let (mut pr, mut wr) = (Vec::new(), Vec::new());
            for q in row.as_array()? {
                if rational {
                    pr.push(v3(&q["point"])?);
                    wr.push(q["weight"].as_f64()?);
                } else {
                    pr.push(v3(q)?);
                    wr.push(1.0);
                }
            }
            pts.push(pr);
            w.push(wr);
        }
        let nums = |k: &str| v[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<f64>>());
        let (ku, kv) = (nums("u_knots")?, nums("v_knots")?);
        let (du, dv) = (v["u_degree"].as_u64()? as usize, v["v_degree"].as_u64()? as usize);
        let (nu, nv) = (pts.len(), pts.first()?.len());
        if nu < 2 || nv < 2 || pts.iter().any(|r| r.len() != nv) || ku.len() != nu + du + 1 || kv.len() != nv + dv + 1 || w.iter().flatten().any(|x| *x <= 0.0) {
            return None;
        }
        Some(Nurbs { pts, w, du, dv, ku, kv })
    }
    fn basis(k: &[f64], p: usize, t: f64) -> Vec<f64> {
        let n = k.len() - p - 1;
        let last = k[k.len() - 1];
        let mut b: Vec<f64> = (0..k.len() - 1).map(|i| if (k[i] <= t && t < k[i + 1]) || (t >= last && k[i] < last && k[i + 1] >= last) { 1.0 } else { 0.0 }).collect();
        for d in 1..=p {
            let m = k.len() - 1 - d;
            let mut nb = vec![0.0; m];
            for i in 0..m {
                let mut s = 0.0;
                if k[i + d] > k[i] {
                    s += (t - k[i]) / (k[i + d] - k[i]) * b[i];
                }
                if k[i + d + 1] > k[i + 1] {
                    s += (k[i + d + 1] - t) / (k[i + d + 1] - k[i + 1]) * b[i + 1];
                }
                nb[i] = s;
            }
            b = nb;
        }
        b.truncate(n);
        b
    }
    fn at(&self, u: f64, v: f64) -> V3 {
        let (bu, bv) = (Self::basis(&self.ku, self.du, u), Self::basis(&self.kv, self.dv, v));
        let (mut p, mut s) = ([0.0; 3], 0.0);
        for (i, a) in bu.iter().enumerate() {
            if *a == 0.0 {
                continue;
            }
            for (j, b) in bv.iter().enumerate() {
                let k = a * b * self.w[i][j];
                if k != 0.0 {
                    p = add(p, mul(self.pts[i][j], k));
                    s += k;
                }
            }
        }
        mul(p, 1.0 / s)
    }
    /// Points and unit normals (du x dv) on a grid over the parameter range, each knot span
    /// sampled, the patch's edges kept off (a ball's pole has no normal).
    fn samples(&self) -> Vec<(V3, V3)> {
        let range = |k: &[f64], p: usize| (k[p], k[k.len() - p - 1]);
        let ((u0, u1), (v0, v1)) = (range(&self.ku, self.du), range(&self.kv, self.dv));
        if !(u1 > u0 && v1 > v0) {
            return Vec::new();
        }
        let spans = |k: &[f64], _p: usize| (k.windows(2).filter(|w| w[1] > w[0]).count()).clamp(1, 12);
        let (nu, nv) = (3 * spans(&self.ku, self.du) + 4, 3 * spans(&self.kv, self.dv) + 4);
        let (hu, hv) = ((u1 - u0) * 1e-6, (v1 - v0) * 1e-6);
        let mut out = Vec::new();
        for i in 0..nu {
            let u = u0 + (u1 - u0) * (0.02 + 0.96 * i as f64 / (nu - 1) as f64);
            for j in 0..nv {
                let v = v0 + (v1 - v0) * (0.02 + 0.96 * j as f64 / (nv - 1) as f64);
                let p = self.at(u, v);
                let tu = sub(self.at(u + hu, v), self.at(u - hu, v));
                let tv = sub(self.at(u, v + hv), self.at(u, v - hv));
                let n = cross(tu, tv);
                if norm(n) > 1e-30 && norm(tu) > 0.0 && norm(tv) > 0.0 && norm(n) > 1e-6 * norm(tu) * norm(tv) {
                    out.push((p, unit(n)));
                }
            }
        }
        out
    }
}

/// The eigenvectors of a symmetric 3x3 matrix, smallest eigenvalue first (Jacobi).
fn eigen3(m: [[f64; 3]; 3]) -> ([f64; 3], [V3; 3]) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        let (mut p, mut q, mut big) = (0, 1, 0.0);
        for i in 0..3 {
            for j in i + 1..3 {
                if a[i][j].abs() > big {
                    big = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if big < 1e-300 {
            break;
        }
        let th = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (c, s) = (th.cos(), th.sin());
        let mut b = a;
        for k in 0..3 {
            b[k][p] = c * a[k][p] - s * a[k][q];
            b[k][q] = s * a[k][p] + c * a[k][q];
        }
        a = b;
        for k in 0..3 {
            b[p][k] = c * a[p][k] - s * a[q][k];
            b[q][k] = s * a[p][k] + c * a[q][k];
        }
        a = b;
        for row in v.iter_mut() {
            let (x, y) = (row[p], row[q]);
            row[p] = c * x - s * y;
            row[q] = s * x + c * y;
        }
    }
    let mut idx = [0, 1, 2];
    idx.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let vec = |i: usize| [v[0][i], v[1][i], v[2][i]];
    ([a[idx[0]][idx[0]], a[idx[1]][idx[1]], a[idx[2]][idx[2]]], [vec(idx[0]), vec(idx[1]), vec(idx[2])])
}

/// The direction most nearly square to every vector of `ns` (least squares).
fn least_dir(ns: &[V3]) -> V3 {
    let mut m = [[0.0; 3]; 3];
    for n in ns {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += n[i] * n[j];
            }
        }
    }
    unit(eigen3(m).1[0])
}

/// A point and normal on the plain shape `s`, its own outward normal there.
fn natural_normal(s: &Surf, p: V3) -> Option<V3> {
    Some(match *s {
        Surf::Plane { n, .. } => n,
        Surf::Cyl { o, a, .. } => {
            let v = sub(p, o);
            unit(sub(v, mul(a, dot(v, a))))
        }
        Surf::Cone { o, a, r, half } => {
            let v = sub(p, o);
            let radial = unit(sub(v, mul(a, dot(v, a))));
            let _ = r;
            unit(sub(mul(radial, half.cos()), mul(a, half.sin())))
        }
        Surf::Sphere { c, .. } => unit(sub(p, c)),
        Surf::Torus { c, a, major, .. } => {
            let v = sub(p, c);
            let radial = unit(sub(v, mul(a, dot(v, a))));
            unit(sub(p, add(c, mul(radial, major))))
        }
        _ => return None,
    })
}

fn dist_to(s: &Surf, p: V3) -> f64 {
    match *s {
        Surf::Plane { o, n } => dot(sub(p, o), n).abs(),
        Surf::Cyl { o, a, r } => {
            let v = sub(p, o);
            (norm(sub(v, mul(a, dot(v, a)))) - r).abs()
        }
        Surf::Cone { o, a, r, half } => {
            let v = sub(p, o);
            let t = dot(v, a);
            ((norm(sub(v, mul(a, t))) - (r + t * half.tan())) * half.cos()).abs()
        }
        Surf::Sphere { c, r } => (dist(p, c) - r).abs(),
        Surf::Torus { c, a, major, minor } => {
            let v = sub(p, c);
            let t = dot(v, a);
            let rho = norm(sub(v, mul(a, t)));
            ((rho - major).hypot(t) - minor).abs()
        }
        _ => f64::INFINITY,
    }
}

/// The plain shape a NURBS surface lies on, and whether its normal (du x dv, turned round
/// when cadmpeg says so) points against that shape's own; none when it fits none of them.
fn exact_nurbs(v: &Value) -> Option<(Surf, bool)> {
    let nb = Nurbs::read(v)?;
    let mut s = nb.samples();
    if s.len() < 9 {
        return None;
    }
    if v["normal_reversed"].as_bool() == Some(true) {
        for (_, n) in s.iter_mut() {
            *n = mul(*n, -1.0);
        }
    }
    let pts: Vec<V3> = s.iter().map(|x| x.0).collect();
    let nrm: Vec<V3> = s.iter().map(|x| x.1).collect();
    let c = mul(pts.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / pts.len() as f64);
    let size = pts.iter().map(|p| dist(*p, c)).fold(0.0, f64::max);
    if size <= 0.0 {
        return None;
    }
    let tol = std::env::var("F3DCONVERT_EXACT_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(1e-4) + 1e-6 * size;
    let fits = |sf: &Surf| pts.iter().all(|p| dist_to(sf, *p) <= tol);
    let mut cands: Vec<Surf> = Vec::new();
    // a plane: the points' least direction
    {
        let n = least_dir(&pts.iter().map(|p| sub(*p, c)).collect::<Vec<_>>());
        cands.push(Surf::Plane { o: c, n });
    }
    // a cylinder: every normal square to one axis, the points on a circle about it
    let a = least_dir(&nrm);
    if nrm.iter().all(|n| dot(*n, a).abs() < 1e-4) {
        let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let u = unit(sub(h, mul(a, dot(h, a))));
        let w = cross(a, u);
        let flat: Vec<(f64, f64)> = pts.iter().map(|p| (dot(*p, u), dot(*p, w))).collect();
        if let Some((cc, r, _)) = circle_fit(&flat) {
            if r > 0.0 && r < 1e6 {
                let o0 = add(mul(u, cc[0]), mul(w, cc[1]));
                // (its origin on the axis level with the points' middle)
                let o = add(o0, mul(a, dot(c, a)));
                cands.push(Surf::Cyl { o, a, r });
            }
        }
    }
    // a cone: every normal at one angle to the axis (the normals' tips on a circle), the apex
    // the point every normal's plane goes through
    {
        let mn = mul(nrm.iter().fold([0.0; 3], |s, n| add(s, *n)), 1.0 / nrm.len() as f64);
        let ax = least_dir(&nrm.iter().map(|n| sub(*n, mn)).collect::<Vec<_>>());
        let k = dot(mn, ax);
        if k.abs() > 1e-4 && k.abs() < 1.0 - 1e-4 && nrm.iter().all(|n| (dot(*n, ax) - k).abs() < 1e-4) {
            // n . apex = n . p for every point: least squares
            let (mut m, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
            for (p, n) in pts.iter().zip(&nrm) {
                let e = dot(*n, *p);
                for i in 0..3 {
                    b[i] += n[i] * e;
                    for j in 0..3 {
                        m[i][j] += n[i] * n[j];
                    }
                }
            }
            if let Some(apex) = solve3(m, b) {
                // the axis pointing from the apex to the points, r at the points' middle
                let ax = if dot(sub(c, apex), ax) < 0.0 { mul(ax, -1.0) } else { ax };
                let o = add(apex, mul(ax, dot(sub(c, apex), ax)));
                let rv = sub(c, o);
                let r = norm(sub(rv, mul(ax, dot(rv, ax))));
                let mean_r: f64 = pts.iter().map(|p| { let v = sub(*p, apex); norm(sub(v, mul(ax, dot(v, ax)))) }).sum::<f64>() / pts.len() as f64;
                let mean_t: f64 = pts.iter().map(|p| dot(sub(*p, apex), ax)).sum::<f64>() / pts.len() as f64;
                if mean_t > 0.0 {
                    let half = (mean_r / mean_t).atan();
                    let r0 = dot(sub(o, apex), ax) * half.tan();
                    let _ = r;
                    cands.push(Surf::Cone { o, a: ax, r: r0, half });
                }
            }
        }
    }
    // a sphere: every normal's line through one centre
    {
        let (mut m, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
        for (p, n) in pts.iter().zip(&nrm) {
            // (I - n n^T) c = (I - n n^T) p
            for i in 0..3 {
                for j in 0..3 {
                    let q = if i == j { 1.0 } else { 0.0 } - n[i] * n[j];
                    m[i][j] += q;
                    b[i] += q * p[j];
                }
            }
        }
        if let Some(cs) = solve3(m, b) {
            let r = pts.iter().map(|p| dist(*p, cs)).sum::<f64>() / pts.len() as f64;
            if r > 0.0 && r < 1e6 {
                cands.push(Surf::Sphere { c: cs, r });
            }
        }
    }
    // a torus: the points a tube's radius in from the surface on one circle (the core)
    {
        let try_rho = |rho: f64| -> Option<(Surf, f64)> {
            let core: Vec<V3> = pts.iter().zip(&nrm).map(|(p, n)| sub(*p, mul(*n, rho))).collect();
            let cc = mul(core.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / core.len() as f64);
            let ax = least_dir(&core.iter().map(|p| sub(*p, cc)).collect::<Vec<_>>());
            let h = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = unit(sub(h, mul(ax, dot(h, ax))));
            let w = cross(ax, u);
            let flat: Vec<(f64, f64)> = core.iter().map(|p| (dot(*p, u), dot(*p, w))).collect();
            let (c2, major, _) = circle_fit(&flat)?;
            let ctr = add(add(mul(u, c2[0]), mul(w, c2[1])), mul(ax, dot(cc, ax)));
            let sf = Surf::Torus { c: ctr, a: ax, major, minor: rho.abs() };
            let worst = pts.iter().map(|p| dist_to(&sf, *p)).fold(0.0, f64::max);
            Some((sf, worst))
        };
        let mut best: Option<(Surf, f64)> = None;
        // (the tube's radius, either side of the surface: coarse, then finer round the best)
        let mut lo = -size * 2.0;
        let mut hi = size * 2.0;
        for _ in 0..4 {
            let steps = 60;
            let mut bt = (f64::INFINITY, 0.0);
            for k in 0..=steps {
                let rho = lo + (hi - lo) * k as f64 / steps as f64;
                if rho.abs() < 1e-9 {
                    continue;
                }
                if let Some((sf, wv)) = try_rho(rho) {
                    if wv < bt.0 {
                        bt = (wv, rho);
                        if best.as_ref().map_or(true, |b| wv < b.1) {
                            best = Some((sf, wv));
                        }
                    }
                }
            }
            let step = (hi - lo) / steps as f64;
            lo = bt.1 - step;
            hi = bt.1 + step;
        }
        if let Some((Surf::Torus { c, a, major, minor }, _)) = best {
            if major > 1e-6 && minor > 1e-6 {
                cands.push(Surf::Torus { c, a, major, minor });
            }
        }
    }
    let surf = cands.into_iter().find(|sf| fits(sf))?;
    // (the plain shape's own normal against the spline's: most samples decide)
    let agree = pts.iter().zip(&nrm).filter_map(|(p, n)| natural_normal(&surf, *p).map(|m| dot(m, *n))).filter(|d| d.abs() > 0.5).map(|d| if d > 0.0 { 1i64 } else { -1 }).sum::<i64>();
    Some((surf, agree < 0))
}

fn solve3(m: [[f64; 3]; 3], b: [f64; 3]) -> Option<V3> {
    let det = |m: [[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(m);
    let scale = m.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max).powi(3);
    if d.abs() <= 1e-12 * scale.max(1e-300) {
        return None;
    }
    let mut out = [0.0; 3];
    for k in 0..3 {
        let mut mk = m;
        for i in 0..3 {
            mk[i][k] = b[i];
        }
        out[k] = det(mk) / d;
    }
    Some(out)
}

/// A NURBS patch that is a spline swept straight (degree 1 one way, its two rows the same
/// curve moved by one vector): the curve and the direction.
fn extruded(v: &Value) -> Option<Extr> {
    let n = Nurbs::read(v)?;
    let (nu, nv) = (n.pts.len(), n.pts[0].len());
    let size = n.pts.iter().flatten().map(|p| norm(*p)).fold(1.0, f64::max);
    let tol = 1e-7 * size;
    let same = |a: V3, b: V3| norm(sub(a, b)) <= tol;
    if n.dv == 1 && nv == 2 {
        let dv = sub(n.pts[0][1], n.pts[0][0]);
        if norm(dv) > tol && (0..nu).all(|i| same(sub(n.pts[i][1], n.pts[i][0]), dv) && (n.w[i][1] - n.w[i][0]).abs() < 1e-9) {
            return Some(Extr { pts: n.pts.iter().map(|r| r[0]).collect(), w: n.w.iter().map(|r| r[0]).collect(), deg: n.du, knots: n.ku.clone(), dir: unit(dv) });
        }
    }
    if n.du == 1 && nu == 2 {
        let du = sub(n.pts[1][0], n.pts[0][0]);
        if norm(du) > tol && (0..nv).all(|j| same(sub(n.pts[1][j], n.pts[0][j]), du) && (n.w[1][j] - n.w[0][j]).abs() < 1e-9) {
            return Some(Extr { pts: n.pts[0].clone(), w: n.w[0].clone(), deg: n.dv, knots: n.kv.clone(), dir: unit(du) });
        }
    }
    None
}
