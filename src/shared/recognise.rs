//! Native rebuild: reads a solid's faces and works out SolidCraft features that make it
//! again, as a machinist would: the stock (a block, or a round bar), every hole as a
//! cylinder cut, and every straight-walled pocket, slot or boss as a sketch extruded
//! into the stock. Fusion's modelled threads (free-form flank faces round a hole) are
//! read as the thread on that hole: the hole is cut at its tap-drill size and named for
//! the thread.
//!
//! Anything it doesn't recognise is refused with the reason, and the file is imported
//! instead. What it does recognise is built and then checked against the original
//! (verify.rs), so a wrong guess also ends in the import, never in a wrong part.

use std::f64::consts::PI;

use serde_json::{json, Value};

use crate::brep::*;

const TOL: f64 = 1e-3;
const ANG: f64 = 1e-4;
/// The steepest draft a plate's sloped wall may have: sin 20 degrees (a countersink, or a
/// corner cut where three chamfers meet, is steeper).
const DRAFT: f64 = 0.342;
const DRAFT_ANG: f64 = PI / 9.0;

#[derive(Debug)]
pub enum Stock {
    /// A block with its edges along e[0], e[1], e[2]; min and max in those coordinates.
    Box { min: V3, max: V3, e: [V3; 3] },
    /// A turned part: a half-profile in (along the axis, radius), revolved about the axis
    /// through `f` along `d`; `u` is the sketch's y direction.
    /// `prisms`: flat-sided sections (a hex head, a square, flats), cut after the revolve.
    /// `outer_thread`: a modelled external thread's faces, the material its grooves take
    /// and its major radii.
    Turned { f: V3, d: V3, u: V3, ents: Vec<Ent>, prisms: Vec<Prism>, outer_thread: Option<(Vec<usize>, f64, Vec<f64>, Vec<CosThread>)> },
    /// A plate, lever or link: flat sections stacked along d, each from t0 to t1 (along d
    /// from the world's origin), its outline drawn in (u, d x u) at the layer's middle, and
    /// each piece of it with its wall's slope (sin of the draft: the wall's outward normal
    /// along d; 0 for a straight wall).
    /// `cuts`: rounded tops across d (a tab's rounded end), cut from the side after the layers.
    Plate { d: V3, u: V3, slabs: Vec<(f64, f64, Vec<Ent>, Vec<f64>)>, cuts: Vec<SideCut>, blocks: Vec<BlockCut> },
    /// A coil (a spring, Fusion's Coil): a round wire section of radius r, centred at `start`
    /// in the plane through the axis (o, a) spanned by a and `u` (from the axis out to it),
    /// swept round the axis and along a, `turns` turns of `pitch`; `clockwise` winds it
    /// left-handed, as SolidCraft's Coil reads it.
    Coil { start: V3, u: V3, o: V3, a: V3, r: f64, turns: f64, pitch: f64, clockwise: bool },
    /// A bent rod: a round section of radius r swept along a path of straights and bends in
    /// one plane (origin, x, y), the path drawn in that plane from the rod's start.
    Bent { origin: V3, x: V3, y: V3, path: Vec<Ent>, r: f64 },
    /// Two extrusions crossing: outline p1 (in u1, w1) extruded along d1 over s1, intersected
    /// with p2 (in u2, w2) along d2 over s2 (distances along each from the world's origin).
    TwoWay { d1: V3, u1: V3, w1: V3, p1: Vec<Ent>, s1: (f64, f64), d2: V3, u2: V3, w2: V3, p2: Vec<Ent>, s2: (f64, f64) },
    /// Outline p (in u, w) extruded along d over s, then each cut's outside taken away: a cut
    /// is flat faces (a point on each and its outward normal), what lies outside all of them
    /// removed. `mid` and `size`: the part's middle and the diagonal of its box.
    CutExtrusion { d: V3, u: V3, w: V3, p: Vec<Ent>, s: (f64, f64), cuts: Vec<Vec<(V3, V3)>>, mid: V3, size: f64 },
    /// Pieces each built as a body of its own (mirrored where one is another's mirror image),
    /// then joined.
    Compound { pieces: Vec<Piece> },
    /// A part made from several sides: each view's outline (in u, w) extruded along its d over
    /// its span, the first a new body and the others intersected with it (see `hull`).
    Hull { views: Vec<(V3, V3, V3, Vec<Ent>, (f64, f64))> },
}

/// A cut across a turned part's axis, from t0 to t1 along it: the outline (in the sketch
/// frame u, d x u) is the material taken away, round a hex or square or beyond a flat.
#[derive(Debug)]
pub struct Prism {
    pub t0: f64,
    pub t1: f64,
    pub ents: Vec<Ent>,
    pub name: String,
    /// A cut sketched on a plane of its own (origin, x_dir, y_dir), from t0 to t1 along
    /// x_dir x y_dir, rather than across the axis: a keyway from its floor outward.
    pub plane: Option<(V3, V3, V3)>,
}

#[derive(Debug)]
pub struct Hole {
    pub start: V3,
    pub dir: V3,
    pub r: f64,
    pub len: f64,
    pub thread: Option<String>,
    /// A drill point at the far end: how far its tip lies past `len` (0: a flat end).
    pub tip: f64,
    /// Countersinks: along `dir` from `start`, where the cone meets the face (its mouth), the
    /// mouth's radius, and where the cone narrows to the hole's radius.
    pub csk: Vec<(f64, f64, f64)>,
}

#[derive(Debug, Clone)]
pub enum Ent {
    Line([f64; 2], [f64; 2]),
    Arc { s: [f64; 2], e: [f64; 2], m: [f64; 2] },
    Circle { c: [f64; 2], r: f64 },
    /// A whole ellipse: centre, the major half-axis as a vector, the minor half-axis.
    Ellipse { c: [f64; 2], u: [f64; 2], rb: f64 },
    /// A B-spline: control points, weights (all alike unless a rational quadratic), degree and
    /// clamped knots; closed when its ends meet.
    Spline { p: Vec<[f64; 2]>, w: Vec<f64>, deg: usize, k: Vec<f64> },
}

#[derive(Debug)]
pub struct Pocket {
    pub origin: V3,
    pub x: V3,
    pub y: V3,
    pub ents: Vec<Ent>,
    pub depth: f64,
    pub boss: bool,
    /// A pad standing up from a face (joined, not cut): the sketch on its top, run down into the part.
    pub raise: bool,
}

#[derive(Debug)]
pub struct Plan {
    pub stock: Stock,
    pub pockets: Vec<Pocket>,
    pub holes: Vec<Hole>,
    /// How much more a modelled thread's grooves take out than its tap-drill hole.
    pub thread_volume: f64,
    /// Faces belonging to modelled threads, left out when the rebuild is compared.
    pub thread_faces: Vec<usize>,
    pub thread_radii: Vec<(V3, V3, f64)>,
    /// Small edge breaks left off (made sharp), left out when the rebuild is compared.
    pub ignored_faces: Vec<usize>,
    /// The material they took off, which the sharp rebuild keeps.
    pub break_volume: f64,
    /// How many there were.
    pub breaks: usize,
    /// The largest break left off (mm), 0 with none.
    pub break_size: f64,
    /// Corners cut flat where three chamfers meet: a point on each and its outward normal.
    pub corner_cuts: Vec<(V3, V3, f64)>,
    /// Round bosses standing out of a plate's side: where each starts (on the face it stands
    /// on), its axis (out of that face), radius and length. Joined after the plate's layers.
    pub bosses: Vec<(V3, V3, f64, f64)>,
    /// Bores cut again after the bosses (a branch joined across a pipe's bore): start, axis,
    /// radius, length.
    pub recut: Vec<(V3, V3, f64, f64)>,
    /// Curved hole floors joined back after the holes: a cylinder round the turned part's
    /// axis over each hole's width (start, axis, radius, length).
    pub floors: Vec<(V3, V3, f64, f64)>,
    /// Rounded outside edges, made sharp and then filleted.
    pub fillets: Vec<Fillet>,
    /// Flat-chamfered edges, made sharp and then chamfered.
    pub chamfers: Vec<Chamfer>,
    /// Modelled threads put back as cosmetic threads, with their SolidCraft designations.
    pub threads: Vec<(CosThread, String)>,
    /// A half split off a whole part on a flat face (a casting pattern's half): the whole part
    /// was recognised, and everything in front of this plane (a point, its normal out of the
    /// half) is cut away last; the whole part's size, for the cut.
    pub half: Option<(V3, V3, f64)>,
}

/// A cut by a block trimmed back to flat faces (`planes`: a point on each and its normal out
/// of the part; the block keeps what lies in front of all of them), around `mid`, `size` across.
#[derive(Debug, Clone)]
pub struct BlockCut {
    pub planes: Vec<(V3, V3)>,
    pub mid: V3,
    pub size: f64,
}

/// A cut from the side: outline `ents` drawn in (x, y) on the plane through `o`, extruded
/// `len` along x × y.
#[derive(Debug, Clone)]
pub struct SideCut {
    pub o: V3,
    pub x: V3,
    pub y: V3,
    pub len: f64,
    pub ents: Vec<Ent>,
}

/// Where a cosmetic thread goes: a point on the cylinder it is on (the crests outside, the
/// bore inside), a point at the end of that face it starts from, how far in from there it
/// starts, how long it runs, and its major diameter as measured.
#[derive(Debug, Clone)]
pub struct CosThread {
    pub face: V3,
    pub from: V3,
    pub offset: f64,
    pub length: f64,
    pub major: f64,
    /// The diameter of the cylinder it is on.
    pub on: f64,
    pub internal: bool,
}

/// A thread's size as SolidCraft writes it, from Fusion's (or the size tables'): TR26x8 is
/// Tr26x8, with its nominal diameter (mm). None for a size it wouldn't know.
/// The name of the body rebuilt from the imported body `base`: "<base> (native)". SolidCraft 0.61
/// takes a body name of at most 128 characters, and an assembly's imported bodies can carry
/// long instance paths, so a longer one keeps the start of `base` and a short code of the whole,
/// which keeps two long names apart.
pub fn native_body_name(base: &str) -> String {
    const MAX: usize = 128;
    let full = format!("{base} (native)");
    if full.chars().count() <= MAX {
        return full;
    }
    // FNV-1a of the whole name
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in base.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let tail = format!("~{:06x} (native)", h & 0xff_ffff);
    let keep: String = base.chars().take(MAX - tail.chars().count()).collect();
    format!("{}{tail}", keep.trim_end())
}

pub fn sc_size(name: &str) -> Option<(String, f64)> {
    let n = name.trim();
    let num = |t: &str| -> Option<f64> {
        let k = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
        t[..k].parse::<f64>().ok()
    };
    let (d, out) = if n.len() > 2 && n[..2].eq_ignore_ascii_case("tr") && n.as_bytes()[2].is_ascii_digit() {
        (num(&n[2..])?, format!("Tr{}", &n[2..]))
    } else if n.starts_with('M') && n.len() > 1 && n.as_bytes()[1].is_ascii_digit() {
        (num(&n[1..])?, n.to_string())
    } else if n.contains(" UNC") || n.contains(" UNF") || n.contains(" UNEF") || n.ends_with(" UN") || n.contains(" UN-") || n.contains(" UNS") {
        let size = n.split('-').next()?.trim();
        // (a number size as Fusion writes it, "5-40 UNC", without the "#": a whole number up to
        // 12 with a fine pitch, 20 or more threads an inch; the inch sizes from 1 in are coarser)
        let tpi = n.split('-').nth(1).and_then(|t| t.split_whitespace().next()).and_then(|t| t.parse::<f64>().ok());
        let gauge = !size.starts_with('#') && size.parse::<u32>().is_ok_and(|k| k <= 12) && tpi.is_some_and(|t| t >= 20.0);
        if gauge {
            let k = size.parse::<f64>().ok()?;
            return Some((format!("#{n}"), (0.060 + 0.013 * k) * 25.4));
        }
        let inch = if let Some(k) = size.strip_prefix('#') {
            0.060 + 0.013 * k.parse::<f64>().ok()?
        } else if let Some((a, b)) = size.split_once('/') {
            a.parse::<f64>().ok()? / b.parse::<f64>().ok()?
        } else {
            size.parse::<f64>().ok()?
        };
        (inch * 25.4, n.to_string())
    } else {
        return None;
    };
    Some((out, d))
}

/// The designation for a thread on a shaft (`internal` false: `d` its crests) or in a hole
/// (`d` the drill): None when the size doesn't fit it. SolidCraft refuses a thread on a shaft
/// thicker than the thread, and widens nothing only for a hole narrower than it.
pub fn sc_designation(name: &str, d: f64, internal: bool) -> Option<String> {
    let (n, nominal) = sc_size(name)?;
    let fits = if internal { d < nominal - 1e-6 && d > 0.6 * nominal } else { d < nominal + 1e-6 && d > 0.8 * nominal };
    fits.then_some(n)
}

/// A flat chamfer between two flat faces: how far it cuts back along each (`first` along
/// the face that faces up most, as SolidCraft's Chamfer reads it) and a point on the sharp
/// edge it replaces.
#[derive(Debug, Clone)]
pub struct Chamfer {
    pub first: f64,
    pub second: f64,
    pub at: V3,
    pub face: usize,
    /// The two faces it lies between.
    pub between: (usize, usize),
    /// Which pass it is cut in: after the chamfers whose faces it lies between, and with
    /// the chamfers of its size it runs into end to end (one chamfer round a top edge that
    /// turns chamfered corners is cut once the corners are).
    pub pass: usize,
}

/// The material Fusion's curvature-continuous rounds took off beyond the circular rounds
/// the rebuild makes of the same radius: 0.0368 r^2 per mm of edge (measured on a 1 mm round).
pub fn g2_volume(b: &Brep, plan: &Plan) -> f64 {
    plan.fillets.iter().filter(|f| f.g2).filter_map(|f| b.faces.get(f.face).map(|face| (f, face))).map(|(f, face)| {
        let len = if face.ax.0.is_finite() && face.ax.1.is_finite() { face.ax.1 - face.ax.0 } else { 0.0 };
        0.0368 * f.r * f.r * len
    }).sum()
}

/// Each chamfer's pass (see `Chamfer::pass`).
fn chamfer_passes(b: &Brep, ch: &mut [Chamfer]) {
    let of_face = |f: usize, ch: &[Chamfer]| ch.iter().position(|c| c.face == f);
    for _ in 0..ch.len() + 1 {
        let mut changed = false;
        for i in 0..ch.len() {
            let mut p = ch[i].pass;
            for f in [ch[i].between.0, ch[i].between.1] {
                if let Some(j) = of_face(f, ch) {
                    p = p.max(ch[j].pass + 1);
                }
            }
            for &nb in &b.faces[ch[i].face].neighbours {
                if let Some(j) = of_face(nb, ch) {
                    let (ci, cj) = (&ch[i], &ch[j]);
                    let same = (ci.first - cj.first).abs() < 1e-6 && (ci.second - cj.second).abs() < 1e-6;
                    let parent = ci.between.0 == cj.face || ci.between.1 == cj.face || cj.between.0 == ci.face || cj.between.1 == ci.face;
                    if same && !parent {
                        p = p.max(cj.pass);
                    }
                }
            }
            if p != ch[i].pass {
                ch[i].pass = p;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Flat faces lying between two neighbouring flat faces, their normal between those
/// faces' normals, cutting off the outside edge where the two would meet.
fn edge_chamfers(b: &Brep) -> Vec<Chamfer> {
    let mut out = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        let Some((_, nc)) = f.plane_normal() else { continue };
        if f.verts.len() < 3 {
            continue;
        }
        let nbs: Vec<(usize, V3, V3)> = f.neighbours.iter().filter_map(|&k| b.faces[k].plane_normal().map(|(o, n)| (k, o, n))).filter(|x| dot(x.2, nc).abs() < 1.0 - ANG).collect();
        let mut best: Option<(f64, Chamfer)> = None;
        for x in 0..nbs.len() {
            for y in x + 1..nbs.len() {
                let ((ka, oa, na), (kb, ob, nb)) = (nbs[x], nbs[y]);
                let c = dot(na, nb);
                // (nor a flat between faces that nearly face away from each other: the rim on
                // a thin wall whose sides lean together, not a chamfer of a knife edge)
                if c.abs() > 1.0 - ANG || c < -0.8 {
                    continue;
                }
                // nc = alpha na + beta nb, both positive
                let (pa, pb) = (dot(nc, na), dot(nc, nb));
                let det = 1.0 - c * c;
                let (alpha, beta) = ((pa - c * pb) / det, (pb - c * pa) / det);
                let res = norm(sub(nc, add(mul(na, alpha), mul(nb, beta))));
                if res > 1e-3 || alpha < 0.05 || beta < 0.05 {
                    continue;
                }
                // the sharp edge: both planes' line
                let dl = unit(cross(na, nb));
                let (ha, hb) = (dot(oa, na), dot(ob, nb));
                let k1 = (ha - hb * c) / det;
                let k2 = (hb - ha * c) / det;
                let lp = add(mul(na, k1), mul(nb, k2));
                let to_line = |p: V3| {
                    let v = sub(p, lp);
                    norm(sub(v, mul(dl, dot(v, dl))))
                };
                let on_a: Vec<f64> = f.verts.iter().filter(|p| (dot(**p, na) - ha).abs() < TOL).map(|p| to_line(*p)).collect();
                let on_b: Vec<f64> = f.verts.iter().filter(|p| (dot(**p, nb) - hb).abs() < TOL).map(|p| to_line(*p)).collect();
                if on_a.len() < 2 || on_b.len() < 2 {
                    continue;
                }
                let sa = on_a.iter().sum::<f64>() / on_a.len() as f64;
                let sb = on_b.iter().sum::<f64>() / on_b.len() as f64;
                // narrow beside the faces either side (a hexagon's flat lies between its
                // neighbours as a chamfer would, but is as wide as they are)
                let width = |k: usize| b.faces[k].verts.iter().map(|p| to_line(*p)).fold(0.0, f64::max);
                // (a regular hexagon's flat is exactly half: kept out with a margin)
                if sa > 0.45 * width(ka) || sb > 0.45 * width(kb) {
                    continue;
                }
                // a straight cut, its sharp edge outside the material, not too big
                if on_a.iter().chain(on_b.iter()).any(|d| (d - if on_a.contains(d) { sa } else { sb }).abs() > 0.01) || sa > 5.0 || sb > 5.0 || dot(sub(lp, f.verts[0]), nc) <= 0.0 {
                    continue;
                }
                let cen = mul(f.verts.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / f.verts.len() as f64);
                let at = add(lp, mul(dl, dot(sub(cen, lp), dl)));
                let (first, second) = if na[2] >= nb[2] { (sa, sb) } else { (sb, sa) };
                if best.as_ref().map(|bst| res < bst.0).unwrap_or(true) {
                    best = Some((res, Chamfer { first, second, at, face: i, between: (ka, kb), pass: 0 }));
                }
            }
        }
        if let Some((_, ch)) = best {
            out.push(ch);
        }
    }
    out
}

/// A rounded edge between two flat faces: its radius and a point on the sharp edge it
/// replaces.
#[derive(Debug, Clone)]
pub struct Fillet {
    pub r: f64,
    pub at: V3,
    pub face: usize,
    /// An inside corner (material added), as at a slot's floor.
    pub concave: bool,
    /// A rounded hole mouth: the hole's axis, where its cylinder ends and where the
    /// sharp hole meets the face (along the axis).
    pub hole_end: Option<(Line, f64, f64)>,
    /// Curvature-continuous (Fusion's G2 round), as SolidCraft's `type: curvature` makes it.
    pub g2: bool,
    /// 1: filleted after the others, its tangent chain with it (a pocket's floor fillet, once
    /// the corners it turns round are rounded).
    pub pass: u8,
}

/// A way out from a round's axis where the round is: square to the axis, and inside every flat
/// face next to it along the axis (flats that cut a ring round a boss short).
fn round_side(b: &Brep, f: &Face, line: &Line) -> V3 {
    let h = if line.d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit(sub(h, mul(line.d, dot(h, line.d))));
    let w = cross(line.d, u);
    let flats: Vec<(V3, V3)> = f.neighbours.iter().filter_map(|&j| b.faces[j].plane_normal().filter(|(_, n)| dot(*n, line.d).abs() < ANG)).collect();
    // (how far out the round reaches: its farthest corner)
    let reach = f.verts.iter().map(|p| line.dist(*p)).fold(0.0, f64::max).max(1e-3);
    let t = f.verts.first().map(|p| line.t(*p)).unwrap_or(0.0);
    for k in 0..32 {
        let a = k as f64 * PI / 16.0;
        let dir = add(mul(u, a.cos()), mul(w, a.sin()));
        let p = add(add(line.f, mul(line.d, t)), mul(dir, reach * 0.999));
        if flats.iter().all(|(o, n)| dot(sub(p, *o), *n) < -1e-6) {
            return dir;
        }
    }
    [0.0; 3]
}

/// The drafted wall beside a ring round (a cone round its axis, tangent to it) and the radius of the
/// sharp edge the round took, where the cone meets the flat face across the axis on its other side.
fn drafted_edge(b: &Brep, f: &Face, line: &Line, c: V3, major: f64, minor: f64) -> Option<(bool, f64)> {
    let tc = line.t(c);
    let tp = f.neighbours.iter().find_map(|&j| {
        let (po, n) = b.faces[j].plane_normal()?;
        (dot(n, line.d).abs() > 1.0 - ANG && ((line.t(po) - tc).abs() - minor).abs() < TOL).then(|| line.t(po))
    })?;
    f.neighbours.iter().find_map(|&j| {
        let g = &b.faces[j];
        let Surf::Cone { o, a, r, half } = g.surf else { return None };
        if half.abs() >= DRAFT_ANG || !Line::of(o, a).same(line) {
            return None;
        }
        let at = |t: f64| r + (t - line.t(o)) * dot(a, line.d) * half.tan();
        // (the tube's middle is the round's radius from the cone)
        let gap = (at(tc) - major) * half.cos();
        ((gap.abs() - minor).abs() < TOL * 2.0).then(|| (g.reversed, at(tp)))
    })
}

/// Outside cylinders tangent to two flat faces either side: rounded edges.
pub fn edge_fillets(b: &Brep) -> Vec<Fillet> {
    let mut out = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Cyl { o, a, r } = f.surf else { continue };
        if f.sweep > PI * 0.99 {
            continue;
        }
        // outside: the axis is r inside both faces; inside: r in front of them
        let side = if f.reversed { -1.0 } else { 1.0 };
        let mut sides: Vec<(V3, f64)> = Vec::new();
        for &nb in &f.neighbours {
            if let Some((po, n)) = b.faces[nb].plane_normal() {
                if dot(n, a).abs() < ANG && (dot(sub(o, po), n) + side * r).abs() < TOL && !sides.iter().any(|(m, _)| norm(sub(*m, n)) < ANG * 10.0) {
                    sides.push((n, dot(po, n)));
                }
            }
        }
        if sides.len() != 2 {
            continue;
        }
        let (n1, n2) = (sides[0].0, sides[1].0);
        let c = add(o, mul(a, (f.ax.0 + f.ax.1) / 2.0));
        let k = r / (1.0 + dot(n1, n2));
        out.push(Fillet { r, at: add(c, mul(add(n1, n2), side * k)), face: i, concave: f.reversed, hole_end: None, g2: f.g2, pass: 0 });
    }
    // A hole's mouth rounded over: a torus between the hole's cylinder and the flat face
    // across its axis. The hole is cut sharp to the face, then the edge is filleted.
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Torus { c, a, major, minor } = f.surf else { continue };
        if f.reversed {
            continue;
        }
        let line = Line::of(c, a);
        // (a hole's mouth: the hole's radius is the ring's less the round's; a round face
        // outside, such as a rounded end of a plate: the ring's and the round's)
        let side = |rev: bool| if rev { -1.0 } else { 1.0 };
        let wall = f.neighbours.iter().find_map(|&j| {
            let g = &b.faces[j];
            match g.surf {
                Surf::Cyl { o, a: a2, r } if (r - (major + side(g.reversed) * minor)).abs() < TOL && Line::of(o, a2).same(&line) => Some((g.reversed, r)),
                _ => None,
            }
        });
        // (a drafted boss's or recess's top edge, a cone round the same axis: the sharp edge is
        // where the cone meets the flat)
        let wall = wall.or_else(|| drafted_edge(b, f, &line, c, major, minor).map(|(rev, r)| (rev, r)));
        let Some((is_hole, rh)) = wall else { continue };
        let hole = true;
        let plane = f.neighbours.iter().find_map(|&j| {
            let (po, n) = b.faces[j].plane_normal()?;
            (dot(n, a).abs() > 1.0 - ANG && (line.t(po) - line.t(c)).abs() > minor - TOL && (line.t(po) - line.t(c)).abs() < minor + TOL).then(|| line.t(po))
        });
        let (true, Some(tp)) = (hole, plane) else { continue };
        // the edge: on the face at the hole's radius, towards the round's middle
        let ctr = f.centre();
        let foot = add(line.f, mul(line.d, line.t(ctr)));
        let mut radial = sub(ctr, foot);
        // (a round all the way round has its middle on the axis: then a way round it that no flat
        // next to it cuts off)
        if norm(radial) < 1e-9 {
            radial = round_side(b, f, &line);
        }
        if norm(radial) < 1e-9 {
            continue;
        }
        let at = add(add(line.f, mul(line.d, tp)), mul(unit(radial), rh));
        out.push(Fillet { r: minor, at, face: i, concave: false, hole_end: is_hole.then(|| (line, line.t(c), tp)), g2: false, pass: 0 });
    }
    // A pocket's floor fillet turning a rounded corner: an inside torus between the corner's
    // wall (an inside cylinder of the ring's radius plus the round's, on its axis) and the
    // floor (a flat across the axis, the round's radius from the ring). The sharp edge is
    // the corner's arc on the floor.
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Torus { c, a, major, minor } = f.surf else { continue };
        if !f.reversed {
            continue;
        }
        let line = Line::of(c, a);
        // (or the foot of a round boss or journal: an outside cylinder of the ring's radius less
        // the round's, the round between it and a face across it)
        let walls = f.neighbours.iter().find_map(|&j| {
            let g = &b.faces[j];
            match g.surf {
                Surf::Cyl { o, a: a2, r } if Line::of(o, a2).same(&line) && g.reversed && (r - (major + minor)).abs() < TOL => Some(r),
                Surf::Cyl { o, a: a2, r } if Line::of(o, a2).same(&line) && !g.reversed && (r - (major - minor)).abs() < TOL => Some(r),
                _ => None,
            }
        });
        let walls = walls.or_else(|| drafted_edge(b, f, &line, c, major, minor).map(|(_, r)| r));
        let wall = walls.is_some();
        let rw = walls.unwrap_or(major + minor);

        let floor = f.neighbours.iter().find_map(|&j| {
            let (po, n) = b.faces[j].plane_normal()?;
            (dot(n, a).abs() > 1.0 - ANG && ((line.t(po) - line.t(c)).abs() - minor).abs() < TOL).then(|| line.t(po))
        });
        let (true, Some(tp)) = (wall, floor) else { continue };
        let ctr = f.centre();
        let mut radial = sub(ctr, add(line.f, mul(line.d, line.t(ctr))));
        // (a round all the way round has its middle on the axis: then a way round it that no flat
        // next to it cuts off)
        if norm(radial) < 1e-9 {
            radial = round_side(b, f, &line);
        }
        if norm(radial) < 1e-9 {
            continue;
        }
        let at = add(add(line.f, mul(line.d, tp)), mul(unit(radial), rw));
        out.push(Fillet { r: minor, at, face: i, concave: true, hole_end: None, g2: false, pass: 0 });
    }
    // A pocket's floor fillet turning a corner rounded to its own radius: an inside sphere
    // between the floor fillet's runs (inside cylinders of its radius) and the corner's wall (an
    // inside cylinder of its radius on an axis through its centre). The sharp edge is the
    // corner's arc on the floor, the sphere's radius below its centre.
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Sphere { c, r } = f.surf else { continue };
        if !f.reversed {
            continue;
        }
        let wall = f.neighbours.iter().find_map(|&j| match b.faces[j].surf {
            Surf::Cyl { o, a, r: rw } if b.faces[j].reversed && (rw - r).abs() < TOL && Line::of(o, a).dist(c) < TOL => Some((j, Line::of(o, a))),
            _ => None,
        });
        let Some((wj, axis)) = wall else { continue };
        // (a corner wall that is itself a round, filleted with the rest, leaves no arc: the
        // fillets round the corner themselves; see fillet_corners)
        if out.iter().any(|fl| fl.face == wj) {
            continue;
        }
        let runs = f.neighbours.iter().filter(|&&j| matches!(b.faces[j].surf, Surf::Cyl { a, r: rr, .. } if b.faces[j].reversed && (rr - r).abs() < TOL && dot(a, axis.d).abs() < ANG)).count();
        if runs == 0 {
            continue;
        }
        // (the floor: the side of the centre the sphere face lies, along the wall's axis)
        let fc = f.centre();
        let down = if dot(sub(fc, c), axis.d) < 0.0 { mul(axis.d, -1.0) } else { axis.d };
        let out_h = sub(sub(fc, c), mul(axis.d, dot(sub(fc, c), axis.d)));
        if norm(out_h) < 1e-9 {
            continue;
        }
        let at = add(add(c, mul(down, r)), mul(unit(out_h), r));
        out.push(Fillet { r, at, face: i, concave: true, hole_end: None, g2: false, pass: 0 });
    }
    out
}

/// Ball corners where rounded edges of one radius meet: filleting the edges together makes them.
fn fillet_corners(b: &Brep, fillets: &[Fillet]) -> Vec<usize> {
    b.faces
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            matches!(f.surf, Surf::Sphere { r, .. } if f.neighbours.len() >= 2
                && f.neighbours.iter().all(|n| fillets.iter().any(|fl| fl.face == *n && fl.concave == f.reversed && (fl.r - r).abs() < TOL)))
            // (or a small free-form patch where rounds of one radius meet, a concave one at a
            // rounded corner's foot: the fillets make it, run round the corner together)
            || matches!(f.surf, Surf::Other(_)) && f.neighbours.len() >= 2 && {
                let rs: Vec<f64> = f.neighbours.iter().filter_map(|n| fillets.iter().find(|fl| fl.face == *n).map(|fl| fl.r)).collect();
                // (rounds running different ways meet at a corner; a thread's strips, all
                // round one axis, don't make one)
                let axes: Vec<V3> = f.neighbours.iter().filter_map(|&n| match b.faces[n].surf {
                    Surf::Cyl { a, .. } | Surf::Torus { a, .. } => Some(a),
                    _ => None,
                }).collect();
                let turns = axes.iter().any(|a| axes.iter().any(|c| dot(*a, *c).abs() < 0.9));
                turns && rs.len() == f.neighbours.len() && rs.iter().all(|r| (r - rs[0]).abs() < TOL) && f.area < 4.0 * PI * rs[0] * rs[0]
            }
        })
        .map(|(i, _)| i)
        .collect()
}

/// A rounded hole mouth's hole radius.
fn fl_hole_r(b: &Brep, fl: &Fillet) -> f64 {
    match b.faces[fl.face].surf {
        Surf::Torus { major, minor, .. } => major - minor,
        _ => 0.0,
    }
}

/// A hole's axis line: (unit direction with a fixed sign, foot point).
#[derive(Clone, Copy, Debug)]
struct Line {
    d: V3,
    f: V3,
}
impl Line {
    fn of(o: V3, a: V3) -> Line {
        let d = canon_dir(a);
        Line { d, f: line_foot(o, d) }
    }
    fn same(&self, o: &Line) -> bool {
        norm(sub(self.d, o.d)) < ANG * 10.0 && dist(self.f, o.f) < 5.0 * TOL
    }
    fn t(&self, p: V3) -> f64 {
        dot(sub(p, self.f), self.d)
    }
    fn dist(&self, p: V3) -> f64 {
        let v = sub(p, self.f);
        norm(sub(v, mul(self.d, dot(v, self.d))))
    }
}

#[derive(Debug)]
struct Group {
    line: Line,
    r: f64,
    t0: f64,
    t1: f64,
    sweep: f64,
    faces: Vec<usize>,
}

fn principal(n: V3) -> Option<(usize, f64)> {
    (0..3).find(|&i| (n[i].abs() - 1.0).abs() < ANG).map(|i| (i, n[i].signum()))
}

fn to_frame(e: &[V3; 3], p: V3) -> V3 {
    [dot(p, e[0]), dot(p, e[1]), dot(p, e[2])]
}
fn from_frame(e: &[V3; 3], q: V3) -> V3 {
    add(add(mul(e[0], q[0]), mul(e[1], q[1])), mul(e[2], q[2]))
}

fn find_box(b: &Brep, bb: [f64; 6]) -> Option<(Stock, Vec<usize>)> {
    // A block: flat faces on all six sides. Its edges run along the world axes, or along
    // its own largest flat face and one square to it (a part turned in an assembly).
    let mut frames: Vec<[V3; 3]> = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]];
    let mut planes: Vec<(f64, V3)> = b.faces.iter().filter_map(|f| f.plane_normal().map(|(_, n)| (f.area, canon_dir(n)))).collect();
    planes.sort_by(|a, b| b.0.total_cmp(&a.0));
    if let Some(&(_, n1)) = planes.first() {
        if let Some(&(_, n2)) = planes.iter().find(|(_, n)| dot(*n, n1).abs() < ANG) {
            frames.push([n1, n2, cross(n1, n2)]);
        }
    }
    for (fi, e) in frames.iter().enumerate() {
        let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        if fi == 0 {
            mn = [bb[0], bb[1], bb[2]];
            mx = [bb[3], bb[4], bb[5]];
        } else {
            for f in &b.faces {
                for p in &f.verts {
                    let q = to_frame(e, *p);
                    for k in 0..3 {
                        mn[k] = mn[k].min(q[k]);
                        mx[k] = mx[k].max(q[k]);
                    }
                }
            }
        }
        let mut on_side = vec![Vec::new(); 6];
        for (i, f) in b.faces.iter().enumerate() {
            if let Some((o, n)) = f.plane_normal() {
                if let Some(k) = (0..3).find(|&k| dot(n, e[k]).abs() > 1.0 - ANG) {
                    let h = dot(o, e[k]);
                    let side = if dot(n, e[k]) > 0.0 { k + 3 } else { k };
                    let want = if side >= 3 { mx[k] } else { mn[k] };
                    if (h - want).abs() < TOL {
                        on_side[side].push(i);
                    }
                }
            }
        }
        if on_side.iter().all(|v| !v.is_empty()) {
            return Some((Stock::Box { min: mn, max: mx, e: *e }, on_side.concat()));
        }
    }
    None

}

/// A sketch frame square to d: x and y directions in the plane (x × y = d).
fn frame_of(d: V3) -> (V3, V3) {
    let h = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit(sub(h, mul(d, dot(h, d))));
    (u, cross(d, u))
}

/// A face along d (a flat face whose normal is square to d, a cylinder along d) seen along d:
/// a line or an arc in the frame (u, w), or a whole circle.
fn face_along(b: &Brep, i: usize, d: V3, u: V3, w: V3) -> Option<Ent> {
    let f = &b.faces[i];
    let q2 = |p: V3| [dot(p, u), dot(p, w)];
    let pts: Vec<[f64; 2]> = f.verts.iter().map(|p| q2(*p)).collect();
    match f.surf {
        Surf::Plane { o, n } if dot(n, d).abs() < ANG => {
            let n2 = [dot(n, u), dot(n, w)];
            let l = n2[0].hypot(n2[1]);
            let n2 = [n2[0] / l, n2[1] / l];
            let hh = dot(o, n) / l;
            let tt = [-n2[1], n2[0]];
            let sv: Vec<f64> = pts.iter().map(|p| p[0] * tt[0] + p[1] * tt[1]).collect();
            let (s0, s1) = (sv.iter().copied().fold(f64::INFINITY, f64::min), sv.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            if !(s1 - s0 > 1e-6) {
                return None;
            }
            let at = |s: f64| [n2[0] * hh + tt[0] * s, n2[1] * hh + tt[1] * s];
            Some(Ent::Line(at(s0), at(s1)))
        }
        Surf::Cyl { o, a, r } if dot(a, d).abs() > 1.0 - ANG => {
            let c = q2(o);
            if f.sweep > 2.0 * PI - 0.05 {
                return Some(Ent::Circle { c, r });
            }
            // (its ends, and its middle: the side of the circle the face is on)
            let mut q = pts.clone();
            let fc = q2(f.centre());
            let v = [fc[0] - c[0], fc[1] - c[1]];
            let l = v[0].hypot(v[1]);
            if l > 1e-9 {
                q.push([c[0] + v[0] / l * r, c[1] + v[1] / l * r]);
            }
            covering_arc(c, r, &q)
        }
        _ => None,
    }
}

/// Whether a face lies along d (its section the same all along d).
fn along(b: &Brep, i: usize, d: V3) -> bool {
    match b.faces[i].surf {
        Surf::Plane { n, .. } => dot(n, d).abs() < ANG,
        Surf::Cyl { a, .. } => dot(a, d).abs() > 1.0 - ANG,
        _ => false,
    }
}

/// The outline of one of a two-way part's extrusions, seen along d: the faces along d only,
/// and of the faces along both directions, those that close its open ends (an end square to
/// both, where the outline turns; not the faces inside the outline).
fn two_way_outline(b: &Brep, own: &[usize], shared: &[usize], d: V3, u: V3, w: V3) -> Result<Vec<Ent>, String> {
    let mut ents: Vec<Ent> = own.iter().filter_map(|&i| face_along(b, i, d, u, w)).collect();
    if own.iter().any(|&i| face_along(b, i, d, u, w).is_none()) {
        return Err("a two-way outline with a face that can't be drawn".into());
    }
    let near = |a: [f64; 2], c: [f64; 2]| (a[0] - c[0]).hypot(a[1] - c[1]) < 0.01;
    let mut cand: Vec<Ent> = shared.iter().filter_map(|&i| face_along(b, i, d, u, w)).collect();
    loop {
        let ends: Vec<[f64; 2]> = ents.iter().filter_map(ends_of).flat_map(|(a, c)| [a, c]).collect();
        let open: Vec<[f64; 2]> = ends.iter().copied().filter(|p| ends.iter().filter(|q| near(*p, **q)).count() == 1).collect();
        if open.is_empty() {
            break;
        }
        let Some(k) = cand.iter().position(|e| ends_of(e).is_some_and(|(a, c)| open.iter().any(|p| near(*p, a)) && open.iter().any(|p| near(*p, c)))) else {
            // (two ends left where the other extrusion bounds the part, a face at a slight
            // slant to this one say: joined straight; the other's outline decides the shape there)
            // (pushed out past the whole part, so the other's outline, a rounded end bulging
            // past these corners say, isn't cut off by the join)
            if open.len() == 2 {
                let (pa, pb) = (open[0], open[1]);
                let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
                let l = dx.hypot(dy).max(1e-12);
                let mut nrm = [-dy / l, dx / l];
                // (outward: away from the rest of this outline)
                let rest: Vec<[f64; 2]> = ents.iter().filter_map(ends_of).flat_map(|(a, c)| [a, c]).collect();
                let cm = rest.iter().fold([0.0, 0.0], |m, p| [m[0] + p[0], m[1] + p[1]]);
                let cm = [cm[0] / rest.len().max(1) as f64, cm[1] / rest.len().max(1) as f64];
                if (cm[0] - pa[0]) * nrm[0] + (cm[1] - pa[1]) * nrm[1] > 0.0 {
                    nrm = [-nrm[0], -nrm[1]];
                }
                // (far enough: the part's whole extent, its faces' measured boxes)
                let mut far: f64 = 0.0;
                for f in &b.faces {
                    if f.bbox.iter().all(|x| x.is_finite()) {
                        for k in 0..8 {
                            let c = [f.bbox[if k & 1 == 0 { 0 } else { 3 }], f.bbox[if k & 2 == 0 { 1 } else { 4 }], f.bbox[if k & 4 == 0 { 2 } else { 5 }]];
                            let q = [dot(c, u), dot(c, w)];
                            far = far.max((q[0] - pa[0]) * nrm[0] + (q[1] - pa[1]) * nrm[1]);
                        }
                    }
                }
                if far > TOL {
                    let m = far + 1.0;
                    let (qa, qb) = ([pa[0] + nrm[0] * m, pa[1] + nrm[1] * m], [pb[0] + nrm[0] * m, pb[1] + nrm[1] * m]);
                    ents.push(Ent::Line(pa, qa));
                    ents.push(Ent::Line(qa, qb));
                    ents.push(Ent::Line(qb, pb));
                } else {
                    ents.push(Ent::Line(pa, pb));
                }
            }
            break;
        };
        ents.push(cand.remove(k));
    }
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("  two-way outline along {d:?}: {ents:?}");
    }
    close(ents, "a two-way outline")
}

/// A part made of two extrusions crossing, one outline extruded along d1 and another along d2
/// square to it (a bent bracket trimmed from the side, a clevis): every face along one of them.
/// The first extruded, the second intersected with it.
fn two_way(b: &Brep) -> Option<Stock> {
    let mut dirs: Vec<V3> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for d in plate_dirs(b) {
        let d = canon_dir(d);
        if !dirs.iter().any(|x| norm(sub(*x, d)) < 1e-6) {
            dirs.push(d);
        }
    }
    let n = b.faces.len();
    for i in 0..dirs.len() {
        for j in 0..dirs.len() {
            let (d1, d2) = (dirs[i], dirs[j]);
            if i == j || dot(d1, d2).abs() > ANG {
                continue;
            }
            let (a1, a2): (Vec<bool>, Vec<bool>) = (0..n).map(|k| (along(b, k, d1), along(b, k, d2))).unzip();
            if (0..n).any(|k| !a1[k] && !a2[k]) {
                continue;
            }
            let only1: Vec<usize> = (0..n).filter(|&k| a1[k] && !a2[k]).collect();
            let only2: Vec<usize> = (0..n).filter(|&k| a2[k] && !a1[k]).collect();
            let both: Vec<usize> = (0..n).filter(|&k| a1[k] && a2[k]).collect();
            if only1.is_empty() || only2.is_empty() {
                continue;
            }
            let (u1, w1) = frame_of(d1);
            let (u2, w2) = frame_of(d2);
            let p1 = two_way_outline(b, &only1, &both, d1, u1, w1);
            let p2 = two_way_outline(b, &only2, &both, d2, u2, w2);
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("two-way {d1:?} x {d2:?}: {:?} | {:?}", p1.as_ref().map(|e| e.len()), p2.as_ref().map(|e| e.len()));
            }
            let (Ok(p1), Ok(p2)) = (p1, p2) else { continue };
            let span = |d: V3| {
                let ts: Vec<f64> = b.faces.iter().flat_map(|f| f.verts.iter()).map(|p| dot(*p, d)).collect();
                (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            };
            return Some(Stock::TwoWay { d1, u1, w1, p1, s1: span(d1), d2, u2, w2, p2, s2: span(d2) });
        }
    }
    None
}

pub(crate) fn close_outline(ents: Vec<Ent>, what: &str) -> Result<Vec<Ent>, String> {
    close(ents, what)
}
pub(crate) fn face_along_pub(b: &Brep, i: usize, d: V3, u: V3, w: V3) -> Option<Ent> {
    face_along(b, i, d, u, w)
}
/// Flat letters standing on, or cut into, a face square to `d`: their outlines in the frame
/// (`o`, `u`, `w`), read from the walls round them. The letters are the small faces at one of
/// the `heights` above `o`.
pub(crate) fn letter_outlines(b: &Brep, o: V3, d: V3, u: V3, w: V3, heights: &[f64]) -> Result<Vec<Vec<Ent>>, String> {
    let size = |f: &Face| dist([f.bbox[0], f.bbox[1], f.bbox[2]], [f.bbox[3], f.bbox[4], f.bbox[5]]);
    let mut best: Vec<usize> = Vec::new();
    for h in heights {
        let at: Vec<usize> = (0..b.faces.len()).filter(|&i| b.faces[i].plane_normal().is_some_and(|(p, n)| dot(n, d).abs() > 0.999 && (dot(sub(p, o), d) - h).abs() < 1e-3)).collect();
        if at.len() > best.len() {
            best = at;
        }
    }
    let mut sizes: Vec<f64> = best.iter().map(|&i| size(&b.faces[i])).collect();
    sizes.sort_by(|a, c| a.total_cmp(c));
    let med = sizes.get(sizes.len() / 2).copied().ok_or("no letter faces at the extrude's distance")?;
    best.retain(|&i| size(&b.faces[i]) <= 6.0 * med + 1e-9);
    let q2 = |p: V3| [dot(sub(p, o), u), dot(sub(p, o), w)];
    let (o2, mv) = ([dot(o, u), dot(o, w)], |p: [f64; 2], c: [f64; 2]| [p[0] - c[0], p[1] - c[1]]);
    let mut out = Vec::new();
    for i in best {
        let mut ents = Vec::new();
        for &k in &b.faces[i].neighbours {
            let f = &b.faces[k];
            let e = match &f.extr {
                Some(e) if dot(e.dir, d).abs() > 1.0 - ANG => {
                    let p2: Vec<[f64; 2]> = e.pts.iter().map(|p| q2(*p)).collect();
                    let whole = Ent::Spline { p: p2.clone(), w: e.w.clone(), deg: e.deg, k: e.knots.clone() };
                    let (k0, k1) = (e.knots[0], e.knots[e.knots.len() - 1]);
                    let snap = |t: f64| e.knots.iter().copied().find(|x| (x - t).abs() < 1e-7 * (k1 - k0)).unwrap_or(t);
                    let ts: Vec<f64> = f.verts.iter().map(|q| snap(spl_near(&whole, q2(*q)).0)).collect();
                    let (t0, t1) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    let (t0, t1) = if t1 - t0 < 1e-9 * (k1 - k0) || !t0.is_finite() { (k0, k1) } else { (t0, t1) };
                    spl_piece(&p2, &e.w, e.deg, &e.knots, t0, t1)
                }
                _ => face_along(b, k, d, u, w).map(|e| match e {
                    Ent::Line(a, c) => Ent::Line(mv(a, o2), mv(c, o2)),
                    Ent::Arc { s, e, m } => Ent::Arc { s: mv(s, o2), e: mv(e, o2), m: mv(m, o2) },
                    Ent::Circle { c, r } => Ent::Circle { c: mv(c, o2), r },
                    e => e,
                }),
            };
            ents.push(e.ok_or("a letter with a wall that isn't straight")?);
        }
        out.push(close(ents, "a letter")?);
    }
    Ok(out)
}
pub(crate) fn frame_of_pub(d: V3) -> (V3, V3) {
    frame_of(d)
}
pub(crate) fn circle3_pub(s: [f64; 2], m: [f64; 2], e: [f64; 2]) -> Option<([f64; 2], f64)> {
    circle3(s, m, e)
}

/// Is a point inside a several-sided part's stock (inside every view's extrusion)?
fn hull_contains(views: &[(V3, V3, V3, Vec<Ent>, (f64, f64))], p: V3) -> bool {
    views.iter().all(|(d, u, w, ents, sp)| {
        let t = dot(p, *d);
        t >= sp.0 - 1e-6 && t <= sp.1 + 1e-6 && {
            let q = [dot(p, *u), dot(p, *w)];
            inside(ents, q) || near_outline(ents, q)
        }
    })
}

/// Where a line through a several-sided part's stock enters and leaves it, round `mid`.
fn hull_span(views: &[(V3, V3, V3, Vec<Ent>, (f64, f64))], l: &Line, mid: f64) -> Option<(f64, f64)> {
    let at = |t: f64| hull_contains(views, add(l.f, mul(l.d, t)));
    if !at(mid) {
        return None;
    }
    let far = views.iter().map(|v| v.4 .1 - v.4 .0).fold(0.0, f64::max) * 2.0 + 10.0;
    let edge = |sign: f64| -> f64 {
        let step = 0.25;
        let mut t_in = mid;
        let mut k = 1;
        loop {
            let t = mid + sign * step * k as f64;
            if !at(t) {
                let (mut a, mut b) = (t_in, t);
                for _ in 0..50 {
                    let m = 0.5 * (a + b);
                    if at(m) { a = m } else { b = m }
                }
                return 0.5 * (a + b);
            }
            t_in = t;
            if step * k as f64 > far {
                return t;
            }
            k += 1;
        }
    };
    Some((edge(-1.0), edge(1.0)))
}

/// A part made from several sides (see `hull`): the stock from its three views' outlines,
/// and the faces that stock makes (those lying along a view, on its outline); the rest is
/// left to `plan_on`. Views whose outline can't be found are left out (the stock is then
/// bigger, and more is left to cut).
fn hull_stock(b: &Brep, leave: &[usize]) -> Option<(Stock, Vec<usize>)> {
    let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
    let dirs = crate::hull::frame(b);
    let mut views = Vec::new();
    for d in dirs {
        let (u, w) = frame_of(d);
        match crate::hull::silhouette(b, d, u, w, leave) {
            Ok(ents) => {
                // (from the mesh: a rounded end reaches past the corners)
                let ts: Vec<f64> = b.faces.iter().flat_map(|f| f.verts.iter().copied().chain(f.tris.iter().flat_map(|t| t.iter().copied()))).map(|p| dot(p, d)).collect();
                let span = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                views.push((d, u, w, ents, span));
            }
            Err(e) => {
                if dbg {
                    eprintln!("hull view along {d:?}: {e}");
                }
            }
        }
    }
    if views.len() < 2 {
        return None;
    }
    // the faces on the stock: along a view, seen on its outline
    let mut on = Vec::new();
    for i in 0..b.faces.len() {
        if leave.contains(&i) {
            continue;
        }
        let on_view = views.iter().any(|(d, u, w, ents, _)| {
            let along = match b.faces[i].surf {
                Surf::Plane { n, .. } => dot(n, *d).abs() < ANG,
                Surf::Cyl { a, .. } => dot(a, *d).abs() > 1.0 - ANG,
                _ => false,
            };
            // (all along it: a face only partly on the outline, a round running on behind a lug
            // where no side shows it, leaves a hidden recess the stock fills)
            along && match face_along(b, i, *d, *u, *w) {
                Some(Ent::Line(a, c)) => (1..10).all(|k| {
                    let t = k as f64 / 10.0;
                    near_outline_tol(ents, [a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t], 0.01)
                }),
                Some(Ent::Arc { s: a0, e: a1, m }) => match circle3(a0, m, a1) {
                    Some((c, r)) => {
                        let (t0, tm, t1) = (angle(c, a0), angle(c, m), angle(c, a1));
                        let ccw = (tm - t0).rem_euclid(2.0 * PI) < (t1 - t0).rem_euclid(2.0 * PI);
                        let sw = if ccw { (t1 - t0).rem_euclid(2.0 * PI) } else { -(t0 - t1).rem_euclid(2.0 * PI) };
                        (1..10).all(|k| {
                            let t = t0 + sw * k as f64 / 10.0;
                            near_outline_tol(ents, [c[0] + r * t.cos(), c[1] + r * t.sin()], 0.01)
                        })
                    }
                    None => false,
                },
                Some(Ent::Circle { c, r }) => (0..8).all(|k| {
                    let t = k as f64 * PI / 4.0;
                    near_outline_tol(ents, [c[0] + r * t.cos(), c[1] + r * t.sin()], 0.01)
                }),
                _ => false,
            }
        });
        if on_view {
            on.push(i);
        }
    }
    if dbg {
        eprintln!("hull: {} views, {} of {} faces on the stock", views.len(), on.len(), b.faces.len());
    }
    Some((Stock::Hull { views }, on))
}

/// As `near_outline`, within `tol`.
fn near_outline_tol(ents: &[Ent], p: [f64; 2], tol: f64) -> bool {
    (0..8).any(|k| {
        let a = k as f64 * PI / 4.0;
        near_outline(ents, [p[0] + tol * a.cos(), p[1] + tol * a.sin()])
    }) || near_outline(ents, p) || {
        // (distance to each piece)
        ents.iter().any(|e| match e {
            Ent::Line(a, c) => {
                let (dx, dy) = (c[0] - a[0], c[1] - a[1]);
                let l2 = dx * dx + dy * dy;
                let k = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                (p[0] - a[0] - k * dx).hypot(p[1] - a[1] - k * dy) < tol
            }
            Ent::Circle { c, r } => ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() < tol,
            Ent::Arc { s, e, m } => match circle3(*s, *m, *e) {
                Some((c, r)) => ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() < tol && (p[0] - m[0]).hypot(p[1] - m[1]) <= (s[0] - m[0]).hypot(s[1] - m[1]).max((e[0] - m[0]).hypot(e[1] - m[1])) + tol,
                None => false,
            },
            Ent::Ellipse { .. } => false,
            sp @ Ent::Spline { .. } => spl_dist(sp, p) < tol,
        })
    }
}

/// Is a point inside a two-way part's stock (inside both extrusions)?
fn two_way_contains(stock: &Stock, p: V3) -> bool {
    let Stock::TwoWay { d1, u1, w1, p1, s1, d2, u2, w2, p2, s2 } = stock else { return false };
    let one = |d: &V3, u: &V3, w: &V3, ents: &[Ent], s: &(f64, f64)| {
        let t = dot(p, *d);
        t >= s.0 - 1e-6 && t <= s.1 + 1e-6 && {
            let q = [dot(p, *u), dot(p, *w)];
            inside(ents, q) || near_outline(ents, q)
        }
    };
    one(d1, u1, w1, p1, s1) && one(d2, u2, w2, p2, s2)
}

/// Where a line through a two-way part's stock enters and leaves it, about the point `mid`
/// along it (an L-shaped part's line may cross it twice: the stretch round `mid`).
fn two_way_span(stock: &Stock, l: &Line, mid: f64) -> Option<(f64, f64)> {
    let Stock::TwoWay { p1, s1, p2, s2, .. } = stock else { return None };
    let at = |t: f64| two_way_contains(stock, add(l.f, mul(l.d, t)));
    if !at(mid) {
        return None;
    }
    let ext = |ents: &[Ent]| {
        let pts: Vec<[f64; 2]> = ents.iter().flat_map(|e| match e {
            Ent::Line(a, b) => vec![*a, *b],
            Ent::Arc { s, e, m } => vec![*s, *e, *m],
            Ent::Circle { c, r } => vec![[c[0] - r, c[1] - r], [c[0] + r, c[1] + r]],
            Ent::Ellipse { c, u, rb } => {
                let k = u[0].hypot(u[1]).max(*rb);
                vec![[c[0] - k, c[1] - k], [c[0] + k, c[1] + k]]
            }
            Ent::Spline { p, .. } => p.clone(),
        }).collect();
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in pts {
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        (hi[0] - lo[0]).hypot(hi[1] - lo[1])
    };
    let far = (s1.1 - s1.0).hypot(ext(p1)).max((s2.1 - s2.0).hypot(ext(p2))) + 1.0;
    let edge = |sign: f64| -> f64 {
        let step = 0.25;
        let mut t_in = mid;
        let mut k = 1;
        loop {
            let t = mid + sign * step * k as f64;
            if !at(t) {
                // (between the last point inside and this one)
                let (mut a, mut b) = (t_in, t);
                for _ in 0..50 {
                    let m = 0.5 * (a + b);
                    if at(m) { a = m } else { b = m }
                }
                return 0.5 * (a + b);
            }
            t_in = t;
            if step * k as f64 > 2.0 * far {
                return t;
            }
            k += 1;
        }
    };
    Some((edge(-1.0), edge(1.0)))
}

/// A two-way part with holes, rounds and chamfers: the outside faces each along one of two
/// directions square to each other (the two extrusions, as `two_way`), and every other face
/// a hole's (an inside cylinder all round, its drill point or countersink, a flat floor or step
/// across it) or one of `free` (rounds, chamfers and edge breaks, cut after). The stock and
/// the faces it makes; the rest is left to `plan_on`.
fn two_way_with_features(b: &Brep, free: &[usize]) -> Vec<(Stock, Vec<usize>)> {
    let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
    let n = b.faces.len();
    // holes: inside cylinders by axis and radius, all the way round together
    let mut hole_cyl: Vec<(Line, f64, f64, Vec<usize>)> = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        if let Surf::Cyl { o, a, r } = f.surf {
            if f.reversed {
                let l = Line::of(o, a);
                match hole_cyl.iter_mut().find(|h| h.0.same(&l) && (h.1 - r).abs() < TOL) {
                    Some(h) => {
                        h.2 += f.sweep;
                        h.3.push(i);
                    }
                    None => hole_cyl.push((l, r, f.sweep, vec![i])),
                }
            }
        }
    }
    let round_holes: Vec<&(Line, f64, f64, Vec<usize>)> = hole_cyl.iter().filter(|h| h.2 > 2.0 * PI - 0.05).collect();
    let mut hole_face = vec![false; n];
    for h in &round_holes {
        for &i in &h.3 {
            hole_face[i] = true;
        }
    }
    for (i, f) in b.faces.iter().enumerate() {
        match f.surf {
            Surf::Cone { .. } if f.reversed => hole_face[i] = true,
            Surf::Plane { n: nn, .. } => {
                if round_holes.iter().any(|h| dot(nn, h.0.d).abs() > 1.0 - ANG && !f.verts.is_empty() && f.verts.iter().all(|p| h.0.dist(*p) < h.1 + 0.01)) {
                    hole_face[i] = true;
                }
            }
            _ => {}
        }
    }
    let mut dirs: Vec<V3> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for d in plate_dirs(b) {
        let d = canon_dir(d);
        if !dirs.iter().any(|x| norm(sub(*x, d)) < 1e-6) {
            dirs.push(d);
        }
    }
    let mut out = Vec::new();
    for i in 0..dirs.len() {
        for j in (i + 1)..dirs.len() {
            let (d1, d2) = (dirs[i], dirs[j]);
            if dot(d1, d2).abs() > ANG {
                continue;
            }
            // the outside: every face but the holes' and the free ones along one direction or
            // both (a round or chamfer along a direction is drawn in that outline)
            let (a1, a2): (Vec<bool>, Vec<bool>) = (0..n).map(|k| (along(b, k, d1), along(b, k, d2))).unzip();
            let outside: Vec<usize> = (0..n).filter(|&k| !hole_face[k] && (a1[k] || a2[k] || !free.contains(&k))).collect();
            if let Some(&k) = outside.iter().find(|&&k| !a1[k] && !a2[k]) {
                if dbg {
                    eprintln!("two-way {d1:?} x {d2:?} with features: face {k} ({}) along neither", b.faces[k].kind());
                }
                continue;
            }
            let only1: Vec<usize> = outside.iter().copied().filter(|&k| a1[k] && !a2[k]).collect();
            let only2: Vec<usize> = outside.iter().copied().filter(|&k| a2[k] && !a1[k]).collect();
            let both: Vec<usize> = outside.iter().copied().filter(|&k| a1[k] && a2[k]).collect();
            if only1.is_empty() || only2.is_empty() {
                continue;
            }
            let (u1, w1) = frame_of(d1);
            let (u2, w2) = frame_of(d2);
            let p1 = two_way_outline(b, &only1, &both, d1, u1, w1);
            let p2 = two_way_outline(b, &only2, &both, d2, u2, w2);
            if dbg {
                eprintln!("two-way {d1:?} x {d2:?} with features: {:?} | {:?}", p1.as_ref().map(|e| e.len()), p2.as_ref().map(|e| e.len()));
            }
            let (Ok(p1), Ok(p2)) = (p1, p2) else { continue };
            let span = |d: V3| {
                let ts: Vec<f64> = b.faces.iter().flat_map(|f| f.verts.iter()).map(|p| dot(*p, d)).collect();
                (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            };
            out.push((Stock::TwoWay { d1, u1, w1, p1, s1: span(d1), d2, u2, w2, p2, s2: span(d2) }, outside));
        }
    }
    out
}

/// A part extruded along d (its outline the faces along d) with extra cuts: groups of flat
/// faces in other directions, each group's outside (where its faces meet in valleys) cut away
/// as one convex piece, and round holes across d. A bracket trimmed by slanted cuts.
fn cut_extrusion(b: &Brep) -> Option<(Stock, Vec<Hole>)> {
    let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
    let mut dirs: Vec<V3> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for d in plate_dirs(b) {
        let d = canon_dir(d);
        if !dirs.iter().any(|x| norm(sub(*x, d)) < 1e-6) {
            dirs.push(d);
        }
    }
    let n = b.faces.len();
    let pts: Vec<V3> = b.faces.iter().flat_map(|f| f.verts.iter().copied().chain(f.mesh.iter().map(|(p, _)| *p))).collect();
    'dirs: for d in dirs {
        let ts: Vec<f64> = b.faces.iter().flat_map(|f| f.verts.iter()).map(|p| dot(*p, d)).collect();
        let (s0, s1) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let own: Vec<usize> = (0..n).filter(|&k| along(b, k, d)).collect();
        if own.len() < 3 {
            continue;
        }
        // the ends: flat faces square to d at the span's ends
        let end = |k: usize| matches!(b.faces[k].plane_normal(), Some((o, nn)) if dot(nn, d).abs() > 1.0 - ANG && ((dot(o, d) - s0).abs() < TOL || (dot(o, d) - s1).abs() < TOL));
        let rest: Vec<usize> = (0..n).filter(|&k| !along(b, k, d) && !end(k)).collect();
        if rest.is_empty() {
            continue;
        }
        let mut planes: Vec<usize> = Vec::new();
        let mut holes: Vec<Hole> = Vec::new();
        for &k in &rest {
            let f = &b.faces[k];
            match f.surf {
                Surf::Plane { .. } => planes.push(k),
                Surf::Cyl { o, a, r } if f.reversed => {
                    let a = canon_dir(a);
                    let tv: Vec<f64> = f.verts.iter().chain(f.mesh.iter().map(|(p, _)| p)).map(|p| dot(sub(*p, o), a)).collect();
                    let (t0, t1) = (tv.iter().copied().fold(f64::INFINITY, f64::min), tv.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    if !(t1 - t0 > TOL) {
                        continue 'dirs;
                    }
                    // (a little past each end, through the walls it opens in)
                    holes.push(Hole { start: add(o, mul(a, t0 - 0.5)), dir: a, r, len: t1 - t0 + 1.0, thread: None, tip: 0.0, csk: Vec::new() });
                }
                _ => continue 'dirs,
            }
        }
        // group the flat faces meeting in valleys (each one's centre in front of the other's plane)
        let valley = |i: usize, j: usize| {
            let (Some((oi, ni)), Some((oj, nj))) = (b.faces[i].plane_normal(), b.faces[j].plane_normal()) else { return false };
            dot(ni, sub(b.faces[j].centre(), oi)) > -TOL && dot(nj, sub(b.faces[i].centre(), oj)) > -TOL
        };
        let mut group: Vec<usize> = (0..planes.len()).collect();
        for x in 0..planes.len() {
            for y in 0..planes.len() {
                if x != y && b.faces[planes[x]].neighbours.contains(&planes[y]) && valley(planes[x], planes[y]) {
                    let (gx, gy) = (group[x], group[y]);
                    if gx != gy {
                        for g in group.iter_mut() {
                            if *g == gy {
                                *g = gx;
                            }
                        }
                    }
                }
            }
        }
        let mut cuts: Vec<Vec<(V3, V3)>> = Vec::new();
        let mut gs: Vec<usize> = group.clone();
        gs.sort();
        gs.dedup();
        for g in gs {
            let mut cut: Vec<(V3, V3)> = Vec::new();
            for x in 0..planes.len() {
                if group[x] != g {
                    continue;
                }
                let (o, nn) = b.faces[planes[x]].plane_normal()?;
                if !cut.iter().any(|(o2, n2)| norm(sub(*n2, nn)) < 1e-6 && dot(sub(o, *o2), nn).abs() < TOL) {
                    cut.push((o, nn));
                }
            }
            // what it cuts away holds none of the part
            if pts.iter().any(|p| cut.iter().all(|(o, nn)| dot(sub(*p, *o), *nn) > 0.01)) {
                if dbg {
                    eprintln!("cut extrusion along {d:?}: a cut of {} planes would take part of the part", cut.len());
                }
                continue 'dirs;
            }
            cuts.push(cut);
        }
        // the outline: the faces along d seen along d (a face split by the cuts seen once)
        let (u, w) = frame_of(d);
        let mut ents: Vec<Ent> = Vec::new();
        for &k in &own {
            let Some(e) = face_along(b, k, d, u, w) else { continue 'dirs };
            let near = |a: [f64; 2], c: [f64; 2]| (a[0] - c[0]).hypot(a[1] - c[1]) < 0.01;
            let same = ents.iter().any(|x| match (x, &e) {
                (Ent::Line(a, c), Ent::Line(p, q)) => near(*a, *p) && near(*c, *q) || near(*a, *q) && near(*c, *p),
                (Ent::Arc { s, e: ee, m }, Ent::Arc { s: s2, e: e2, m: m2 }) => (near(*s, *s2) && near(*ee, *e2) || near(*s, *e2) && near(*ee, *s2)) && near(*m, *m2),
                (Ent::Circle { c, r }, Ent::Circle { c: c2, r: r2 }) => near(*c, *c2) && (r - r2).abs() < 0.01,
                _ => false,
            });
            if !same {
                ents.push(e);
            }
        }
        let p = match close(ents, "a cut extrusion's outline") {
            Ok(p) => p,
            Err(e) => {
                if dbg {
                    eprintln!("cut extrusion along {d:?}: {e}");
                }
                continue;
            }
        };
        if dbg {
            eprintln!("cut extrusion along {d:?}: {} outline pieces, {} cuts, {} holes", p.len(), cuts.len(), holes.len());
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for q in &pts {
            for i in 0..3 {
                lo[i] = lo[i].min(q[i]);
                hi[i] = hi[i].max(q[i]);
            }
        }
        let size = norm(sub(hi, lo)).max(1.0);
        let mid = mul(add(lo, hi), 0.5);
        return Some((Stock::CutExtrusion { d, u, w, p, s: (s0, s1), cuts, mid, size }, holes));
    }
    None
}

/// One piece of a body built from several (see `compound`), and the plane (a point on it,
/// its normal) across which its mirror image is another piece, built as a Mirror of it.
#[derive(Debug)]
pub struct Piece {
    pub plan: Plan,
    pub mirror: Option<(V3, V3)>,
}

thread_local! {
    static IN_COMPOUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether constrained sketches are dimensioned as a drawing would be (intent_constraints,
    /// baseline_dims), or by Auto Constrain alone: the fallback for a sketch the first way
    /// can't build.
    pub static DRAWING_DIMS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// How Fusion's timeline made the part's first solid ("extrude", "revolve", ...), when
    /// the file is a Fusion design of one body: a guide to the recogniser to try first.
    pub static FUSION_FIRST: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// The body made of only some of a body's faces (their neighbours among them).
fn sub_brep(b: &Brep, keep: &[usize]) -> Brep {
    let mut at = vec![usize::MAX; b.faces.len()];
    for (k, &i) in keep.iter().enumerate() {
        at[i] = k;
    }
    let mut bbox = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let faces: Vec<Face> = keep
        .iter()
        .map(|&i| {
            let mut f = b.faces[i].clone();
            f.neighbours = f.neighbours.iter().filter(|&&n| at[n] != usize::MAX).map(|&n| at[n]).collect();
            for k in 0..3 {
                bbox[k] = bbox[k].min(f.bbox[k]);
                bbox[k + 3] = bbox[k + 3].max(f.bbox[k + 3]);
            }
            f
        })
        .collect();
    Brep { faces, bbox, bodies: 1 }
}

/// A body made of pieces each rebuilt on its own and joined: a rod (round faces on one axis)
/// through other parts, those parts the groups of faces left. A piece that is the mirror image
/// of another across a plane square to a main direction is built as a Mirror of it.
fn compound(b: &Brep, thread_specs: &[(f64, String)], breaks: f64) -> Option<Plan> {
    if IN_COMPOUND.with(|c| c.get()) {
        return None;
    }
    let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
    let n = b.faces.len();
    // the axes of round bars: outside cylinders all the way round
    let mut lines: Vec<Line> = Vec::new();
    for f in &b.faces {
        if let Surf::Cyl { o, a, .. } = f.surf {
            if !f.reversed && f.sweep > 2.0 * PI - 0.05 {
                let l = Line::of(o, a);
                if !lines.iter().any(|m| m.same(&l)) {
                    lines.push(l);
                }
            }
        }
    }
    for line in lines {
        let rmax = b.faces.iter().filter_map(|f| match f.surf {
            Surf::Cyl { o, a, r } if !f.reversed && Line::of(o, a).same(&line) => Some(r),
            _ => None,
        }).fold(0.0, f64::max);
        let on = |i: usize| {
            let f = &b.faces[i];
            match f.surf {
                Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. } => !f.reversed && Line::of(o, a).same(&line),
                Surf::Torus { c, a, .. } => Line::of(c, a).same(&line),
                Surf::Sphere { c, .. } => line.dist(c) < TOL,
                Surf::Plane { n: pn, .. } => dot(pn, line.d).abs() > 1.0 - ANG && f.verts.iter().all(|p| line.dist(*p) < rmax + TOL),
                _ => false,
            }
        };
        let rod: Vec<usize> = (0..n).filter(|&i| on(i)).collect();
        let rest: Vec<usize> = (0..n).filter(|&i| !on(i)).collect();
        if rod.len() < 2 || rest.is_empty() {
            continue;
        }
        // the rest's groups of faces joined to each other
        let mut seen = vec![false; n];
        let mut groups: Vec<Vec<usize>> = vec![rod.clone()];
        for &s in &rest {
            if seen[s] {
                continue;
            }
            let mut g = vec![s];
            seen[s] = true;
            let mut k = 0;
            while k < g.len() {
                for &m in &b.faces[g[k]].neighbours {
                    if !seen[m] && !on(m) {
                        seen[m] = true;
                        g.push(m);
                    }
                }
                k += 1;
            }
            g.sort();
            groups.push(g);
        }
        // mirror pairs: a group whose every face is another's mirrored across a plane square to x, y or z
        let bb = |g: &[usize]| {
            let mut r = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for &i in g {
                for k in 0..3 {
                    r[k] = r[k].min(b.faces[i].bbox[k]);
                    r[k + 3] = r[k + 3].max(b.faces[i].bbox[k + 3]);
                }
            }
            r
        };
        let mut mirror_of: Vec<Option<(usize, usize, f64, Vec<usize>)>> = vec![None; groups.len()];
        for gi in 1..groups.len() {
            for gj in gi + 1..groups.len() {
                if mirror_of[gi].is_some() || mirror_of[gj].is_some() || groups[gi].len() != groups[gj].len() {
                    continue;
                }
                let (bi, bj) = (bb(&groups[gi]), bb(&groups[gj]));
                for k in 0..3 {
                    let m = (bi[k] + bi[k + 3] + bj[k] + bj[k + 3]) / 4.0;
                    let flip = |p: V3| {
                        let mut q = p;
                        q[k] = 2.0 * m - p[k];
                        q
                    };
                    let boxes = (0..3).all(|x| if x == k { ((2.0 * m - bi[x + 3]) - bj[x]).abs() < 0.01 && ((2.0 * m - bi[x]) - bj[x + 3]).abs() < 0.01 } else { (bi[x] - bj[x]).abs() < 0.01 && (bi[x + 3] - bj[x + 3]).abs() < 0.01 });
                    if !boxes || (bi[k] + bi[k + 3]) / 2.0 - m < 0.5 && m - (bi[k] + bi[k + 3]) / 2.0 < 0.5 {
                        continue;
                    }
                    // each face's match among the other's: the same kind, its middle mirrored
                    let mut matched = Vec::new();
                    for &fi in &groups[gi] {
                        let c = flip(b.faces[fi].centre());
                        let hit = groups[gj].iter().copied().find(|&fj| b.faces[fj].kind() == b.faces[fi].kind() && dist(b.faces[fj].centre(), c) < 0.05 && (b.faces[fj].area - b.faces[fi].area).abs() < 0.01 * b.faces[fi].area.max(1.0));
                        match hit {
                            Some(h) => matched.push(h),
                            None => break,
                        }
                    }
                    if matched.len() == groups[gi].len() {
                        mirror_of[gj] = Some((gi, k, m, matched));
                        break;
                    }
                }
            }
        }
        // plan each piece (not the mirror copies)
        IN_COMPOUND.with(|c| c.set(true));
        let mut pieces: Vec<Piece> = Vec::new();
        let mut ok = true;
        let (mut thread_faces, mut ignored, mut thread_radii) = (Vec::new(), Vec::new(), Vec::new());
        let (mut thread_volume, mut break_volume, mut break_size) = (0.0, 0.0, 0.0f64);
        for (gi, g) in groups.iter().enumerate() {
            if mirror_of[gi].is_some() {
                continue;
            }
            let sb = sub_brep(b, g);
            // (a piece's own plan: the first, whatever plan the whole body is on)
            let saved = PLAN_SKIP.with(|c| c.replace(0));
            let piece_plan = plan(&sb, sb.bbox, thread_specs, breaks);
            PLAN_SKIP.with(|c| c.set(saved));
            match piece_plan {
                Ok(p) => {
                    let copies: Vec<(usize, usize, f64, Vec<usize>)> = mirror_of.iter().flatten().filter(|m| m.0 == gi).cloned().collect();
                    let times = 1.0 + copies.len() as f64;
                    thread_volume += p.thread_volume * times;
                    break_volume += (p.break_volume + g2_volume(&sb, &p)) * times;
                    break_size = break_size.max(p.break_size);
                    for &fi in p.thread_faces.iter() {
                        thread_faces.push(g[fi]);
                        for cp in &copies {
                            thread_faces.push(cp.3[fi]);
                        }
                    }
                    for &fi in p.ignored_faces.iter() {
                        ignored.push(g[fi]);
                        for cp in &copies {
                            ignored.push(cp.3[fi]);
                        }
                    }
                    for (d, f, r) in &p.thread_radii {
                        thread_radii.push((*d, *f, *r));
                        for cp in &copies {
                            let (mut d2, mut f2) = (*d, *f);
                            d2[cp.1] = -d2[cp.1];
                            f2[cp.1] = 2.0 * cp.2 - f2[cp.1];
                            thread_radii.push((d2, f2, *r));
                        }
                    }
                    let mirror = copies.first().map(|cp| {
                        let mut nn = [0.0; 3];
                        nn[cp.1] = 1.0;
                        (mul(nn, cp.2), nn)
                    });
                    pieces.push(Piece { plan: p, mirror });
                }
                Err(e) => {
                    if dbg {
                        eprintln!("compound on {:?}: piece {} of {} faces: {e}", line.d, gi + 1, g.len());
                    }
                    ok = false;
                    break;
                }
            }
        }
        IN_COMPOUND.with(|c| c.set(false));
        if !ok {
            continue;
        }
        if dbg {
            eprintln!("compound on {:?}: {} pieces, {} mirrored", line.d, pieces.len(), mirror_of.iter().flatten().count());
        }
        return Some(Plan { stock: Stock::Compound { pieces }, pockets: Vec::new(), holes: Vec::new(), thread_volume, thread_faces, thread_radii, fillets: Vec::new(), chamfers: Vec::new(),
            ignored_faces: ignored, break_volume, breaks: 0, break_size, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None });
    }
    None
}

/// The eigenvalues (ascending) and unit eigenvectors of a symmetric 6x6 matrix (Jacobi).
fn eigen6(mut m: [[f64; 6]; 6]) -> Vec<(f64, [f64; 6])> {
    let mut v = [[0.0; 6]; 6];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..6).flat_map(|i| (0..6).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| m[i][j] * m[i][j]).sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..6 {
            for q in p + 1..6 {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = if th == 0.0 { 1.0 } else { th.signum() / (th.abs() + (th * th + 1.0).sqrt()) };
                let (cs, sn) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for row in m.iter_mut() {
                    let (a, b) = (row[p], row[q]);
                    row[p] = cs * a - sn * b;
                    row[q] = sn * a + cs * b;
                }
                for k in 0..6 {
                    let (a, b) = (m[p][k], m[q][k]);
                    m[p][k] = cs * a - sn * b;
                    m[q][k] = sn * a + cs * b;
                }
                for row in v.iter_mut() {
                    let (a, b) = (row[p], row[q]);
                    row[p] = cs * a - sn * b;
                    row[q] = sn * a + cs * b;
                }
            }
        }
    }
    let mut out: Vec<(f64, [f64; 6])> = (0..6).map(|k| (m[k][k], std::array::from_fn(|i| v[i][k]))).collect();
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    out
}

/// The screw motion that carries a free-form face onto itself: turning about an axis (foot,
/// direction) while moving k along it per radian (k > 0: right-handed; the same whichever way
/// the axis is taken). At every point the motion's velocity a x (p - o) + k a lies in the
/// face, so a . (p x n) + n . (o x a + k a) = 0, linear in (a, o x a + k a). `fit`: how small
/// the least eigenvalue must be against the next (an exact sweep fits to 1e-9, SolidCraft's
/// NURBS copy of one to 1e-4, a face of any other shape nowhere near).
fn screw(wall: &Face, fit: f64) -> Option<(V3, V3, f64)> {
    let mut m = [[0.0; 6]; 6];
    for (p, n) in &wall.mesh {
        let n = unit(*n);
        let pn = cross(*p, n);
        let row = [pn[0], pn[1], pn[2], n[0], n[1], n[2]];
        for i in 0..6 {
            for j in 0..6 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    let ev = eigen6(m);
    let (l0, l1) = (ev[0].0, ev[1].0);
    let x = ev[0].1;
    let la = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    if l1 <= 0.0 || l0 > fit * l1 || la < 1e-3 {
        return None;
    }
    let a = [x[0] / la, x[1] / la, x[2] / la];
    let cv = [x[3] / la, x[4] / la, x[5] / la];
    let axis = Line::of(cross(a, cv), a);
    Some((axis.f, axis.d, dot(a, cv)))
}

/// The radius of a round (a rolling ball's) between a rod (radius r round `axis`) and a flat
/// face through po with outward normal n, from the round's mesh: each point's ball centre lies
/// that radius off the face and the rod's radius plus it from the axis. None unless nearly every
/// point agrees.
fn foot_round(mesh: &[(V3, V3)], po: V3, n: V3, axis: &Line, r: f64) -> Option<f64> {
    if mesh.len() < 12 {
        return None;
    }
    let mut best: Option<(f64, f64)> = None;
    for s in [1.0, -1.0] {
        let mut rs: Vec<f64> = mesh
            .iter()
            .filter_map(|(p, m)| {
                let m = unit(*m);
                let den = 1.0 - s * dot(m, n);
                (den.abs() > 0.05).then(|| dot(sub(*p, po), n) / den)
            })
            .filter(|x| *x > 0.0)
            .collect();
        if rs.len() < 6 {
            continue;
        }
        rs.sort_by(|x, y| x.total_cmp(y));
        let rf = rs[rs.len() / 2];
        if !(rf > 0.01 && rf < r) {
            continue;
        }
        let tol = 0.01 + 0.002 * rf;
        let good = mesh
            .iter()
            .filter(|(p, m)| {
                let c = add(*p, mul(unit(*m), s * rf));
                (dot(sub(c, po), n) - rf).abs() < tol && (axis.dist(c) - r - rf).abs() < tol
            })
            .count() as f64
            / mesh.len() as f64;
        if good >= 0.9 && best.is_none_or(|b| good > b.1) {
            best = Some(((rf * 1e4).round() / 1e4, good));
        }
    }
    best.map(|b| b.0)
}

/// How many bosses there are when they are all alike (radius, length, distance out from and
/// place along the axis through f along d) and spaced evenly round that axis, square to it:
/// copies of the first, turned by 360/n degrees.
fn circular_set(bosses: &[(V3, V3, f64, f64)], f: V3, d: V3) -> Option<usize> {
    let n = bosses.len();
    if n < 2 {
        return None;
    }
    let ax = Line::of(f, d);
    let (s0, d0, r0, l0) = bosses[0];
    let x = unit(sub(d0, mul(ax.d, dot(d0, ax.d))));
    let y = cross(ax.d, x);
    let mut angles = Vec::new();
    for &(s, dir, r, l) in bosses {
        if (r - r0).abs() > TOL || (l - l0).abs() > TOL || dot(dir, ax.d).abs() > ANG {
            return None;
        }
        if (ax.t(s) - ax.t(s0)).abs() > TOL || (ax.dist(s) - ax.dist(s0)).abs() > TOL {
            return None;
        }
        // (its start lies on its own line out from the axis)
        let out = sub(s, add(ax.f, mul(ax.d, ax.t(s))));
        if norm(out) > TOL && norm(cross(unit(out), dir)) > 1e-4 {
            return None;
        }
        angles.push(dot(dir, y).atan2(dot(dir, x)).rem_euclid(2.0 * PI));
    }
    angles.sort_by(|a, b| a.total_cmp(b));
    let step = 2.0 * PI / n as f64;
    if angles.iter().enumerate().all(|(k, a)| (a - k as f64 * step).abs() < 1e-4) { Some(n) } else { None }
}

/// A coil (Fusion's Coil feature): a free-form face swept round an axis while moving along
/// it, closed by two round ends lying in planes through the axis. None: not a coil at all;
/// an error: a coil that can't be rebuilt.
fn coil(b: &Brep) -> Result<Option<Stock>, String> {
    if b.faces.len() != 3 {
        return Ok(None);
    }
    let caps: Vec<&Face> = b.faces.iter().filter(|f| matches!(f.surf, Surf::Plane { .. })).collect();
    let Some(wall) = b.faces.iter().find(|f| matches!(f.surf, Surf::Other(_))) else { return Ok(None) };
    if caps.len() != 2 || wall.mesh.len() < 20 {
        return Ok(None);
    }
    let Some((o, a, k)) = screw(wall, 1e-6) else { return Ok(None) };
    let axis = Line::of(o, a);
    // each end: a round section of the wire in a plane through the axis
    let mut ends = Vec::new();
    for f in &caps {
        let (_, n) = f.plane_normal().unwrap();
        let c = f.centre();
        if dot(n, a).abs() > 1e-3 || dot(n, sub(c, o)).abs() > 0.01 {
            return Err("a coil whose ends aren't cut through its axis".into());
        }
        let r = (f.area / PI).sqrt();
        let half = (0..3).map(|i| f.bbox[i + 3] - f.bbox[i]).fold(0.0, f64::max) / 2.0;
        if (half - r).abs() > 0.01 {
            return Err("a coil whose wire isn't round".into());
        }
        ends.push((axis.t(c), c, r, axis.dist(c)));
    }
    ends.sort_by(|p, q| p.0.total_cmp(&q.0));
    let ((h0, c0, r, rad), (h1, c1, r1, rad1)) = (ends[0], ends[1]);
    if (r - r1).abs() > 0.01 || (rad - rad1).abs() > 0.01 || rad <= r {
        return Err("a coil whose wire or diameter changes".into());
    }
    if k.abs() < 1e-6 * rad {
        return Ok(None); // a ring, turned rather than coiled
    }
    let pitch = 2.0 * PI * k.abs();
    let turns = (h1 - h0) / pitch;
    if turns < 0.01 {
        return Err("a coil of no length".into());
    }
    // (the far end lies where the start ends up after those turns)
    let foot = add(o, mul(a, h0));
    let u = unit(sub(c0, foot));
    let ang = 2.0 * PI * turns * k.signum();
    // (the fit is good to about 1e-6 mm: a size in 0.0001 mm steps comes back exactly)
    let q4 = |v: f64| (v * 1e4).round() / 1e4;
    let (pitch, turns) = (q4(pitch), q4(turns));
    let w = cross(a, u);
    let to = add(add(foot, mul(a, h1 - h0)), mul(add(mul(u, ang.cos()), mul(w, ang.sin())), rad));
    if dist(to, c1) > 0.02 {
        return Err("a coil whose ends don't match its turns".into());
    }
    Ok(Some(Stock::Coil { start: c0, u, o, a, r, turns, pitch, clockwise: k < 0.0 }))
}

/// A coil's axis line (foot, direction), pitch and hand (true: left-handed), to check that a
/// rebuild winds the same way (a coil of whole turns wound the other way has the same faces,
/// volume and box).
pub fn coil_winding(b: &Brep) -> Option<(V3, V3, f64, bool)> {
    // (a rebuild's coil comes back as a NURBS copy, which fits the screw less closely: a thin
    // wire of 7 turns, sampled at 118 points, to 1.5e-3)
    let free: Vec<&Face> = b.faces.iter().filter(|f| matches!(f.surf, Surf::Other(_))).collect();
    if b.faces.len() != 3 || free.len() != 1 || free[0].mesh.len() < 20 {
        return None;
    }
    let (o, a, k) = screw(free[0], 1e-2)?;
    Some((o, a, 2.0 * PI * k.abs(), k < 0.0))
}

/// Where a line enters and leaves the stock, as parameters along it.
fn stock_span(stock: &Stock, l: &Line, mid: f64) -> Option<(f64, f64)> {
    let (min, max, e) = match stock {
        Stock::TwoWay { .. } => return two_way_span(stock, l, mid),
        Stock::Hull { views } => return hull_span(views, l, mid),
        Stock::Box { min, max, e } => (*min, *max, *e),
        Stock::Turned { f, d, ents, .. } => {
            // where it meets the part's largest diameter (a line along the axis: none)
            let big = ents
                .iter()
                .map(|e| match e {
                    Ent::Line(a, b) => a[1].max(b[1]),
                    Ent::Arc { s, e, m } => s[1].max(e[1]).max(m[1]),
                    Ent::Circle { c, r } => c[1] + r,
                    Ent::Ellipse { c, u, rb } => c[1] + u[0].hypot(u[1]).max(*rb),
                    Ent::Spline { p, .. } => p.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
                })
                .fold(0.0, f64::max);
            // (a hole square to the axis meets the outside where the profile is at its place
            // along the axis: a hub's, not the rim's beside it)
            let big = if dot(l.d, *d).abs() < ANG {
                let ta = dot(sub(l.f, *f), *d);
                let at = |p: [f64; 2], q: [f64; 2]| -> Option<f64> {
                    let (lo, hi) = (p[0].min(q[0]), p[0].max(q[0]));
                    if ta < lo - 1e-6 || ta > hi + 1e-6 || hi - lo < 1e-9 {
                        return None;
                    }
                    Some(p[1] + (q[1] - p[1]) * (ta - p[0]) / (q[0] - p[0]))
                };
                let local = ents
                    .iter()
                    .filter_map(|e| match e {
                        Ent::Line(a, b) => at(*a, *b),
                        // (an arc: its chord's, or its middle's where that is higher)
                        Ent::Arc { s, e, m } => at(*s, *e).map(|r| r.max(if (m[0] - ta).abs() < 1e-3 { m[1] } else { r })),
                        _ => None,
                    })
                    .fold(0.0, f64::max);
                if local > 0.0 { local } else { big }
            } else {
                big
            };
            let perp = |v: V3| sub(v, mul(*d, dot(v, *d)));
            let (a, bv) = (perp(sub(l.f, *f)), perp(l.d));
            let (qa, qb, qc) = (dot(bv, bv), 2.0 * dot(a, bv), dot(a, a) - big * big);
            if qa < 1e-9 {
                return None;
            }
            let disc = qb * qb - 4.0 * qa * qc;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            return Some(((-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)));
        }
        Stock::Plate { d, slabs, .. } => {
            let k = dot(l.d, *d);
            if k.abs() < 1.0 - ANG {
                return None;
            }
            let lo = slabs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
            let hi = slabs.iter().map(|s| s.1).fold(f64::NEG_INFINITY, f64::max);
            let (a, b2) = ((lo - dot(l.f, *d)) / k, (hi - dot(l.f, *d)) / k);
            return Some((a.min(b2), a.max(b2)));
        }
        Stock::Coil { .. } | Stock::Bent { .. } | Stock::CutExtrusion { .. } | Stock::Compound { .. } => return None,
    };
    let l = &Line { d: to_frame(&e, l.d), f: to_frame(&e, l.f) };
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..3 {
        if l.d[i].abs() < 1e-12 {
            if l.f[i] < min[i] - TOL || l.f[i] > max[i] + TOL {
                return None;
            }
        } else {
            let a = (min[i] - l.f[i]) / l.d[i];
            let b = (max[i] - l.f[i]) / l.d[i];
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
    }
    (lo <= hi).then_some((lo, hi))
}

pub fn thread_name(major_d: f64, specs: &[(f64, String)]) -> String {
    if let Some((_, n)) = specs.iter().find(|(d, _)| (d - major_d).abs() < 0.02) {
        return n.clone();
    }
    const INCH: [(f64, &str); 14] = [
        (0.060, "#0-80 UNF"), (0.073, "#1-64 UNC"), (0.086, "#2-56 UNC"), (0.099, "#3-48 UNC"), (0.112, "#4-40 UNC"),
        (0.125, "#5-40 UNC"), (0.138, "#6-32 UNC"), (0.164, "#8-32 UNC"), (0.190, "#10-24 UNC"), (0.216, "#12-24 UNC"),
        (0.25, "1/4-20 UNC"), (0.3125, "5/16-18 UNC"), (0.375, "3/8-16 UNC"), (0.5, "1/2-13 UNC"),
    ];
    for (d, n) in INCH {
        if (d * 25.4 - major_d).abs() < 0.02 {
            return n.to_string();
        }
    }
    for m in [1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0] {
        if (m - major_d).abs() < 0.02 {
            return format!("M{m}");
        }
    }
    format!("thread {major_d:.3} mm")
}

/// `thread_name` for an outside thread: a modelled one's crest sits a little under the size's
/// nominal diameter (12.598 mm for Fusion's 1/2-13 UNC, class 2A), so the nearest size whose
/// nominal is up to 3% above the crest (never as far as the next size down) is taken when
/// nothing matches exactly.
pub fn outer_thread_name(major_d: f64, specs: &[(f64, String)]) -> String {
    let exact = thread_name(major_d, specs);
    if !exact.starts_with("thread ") {
        return exact;
    }
    let fits = |d: f64| major_d <= d + 0.02 && major_d >= d * 0.97 - 0.02;
    let nearest = |cands: Vec<(f64, String)>| cands.into_iter().filter(|(d, _)| fits(*d)).min_by(|a, b| (a.0 - major_d).abs().total_cmp(&(b.0 - major_d).abs())).map(|(_, n)| n);
    // (Fusion's own thread sizes first, then the standard ones)
    if let Some(n) = nearest(specs.to_vec()) {
        return n;
    }
    let mut std: Vec<(f64, String)> = [0.060, 0.073, 0.086, 0.099, 0.112, 0.125, 0.138, 0.164, 0.190, 0.216, 0.25, 0.3125, 0.375, 0.5].iter().map(|d| (d * 25.4, thread_name(d * 25.4, &[]))).collect();
    std.extend([1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0].iter().map(|m| (*m, format!("M{m}"))));
    nearest(std).unwrap_or(exact)
}

/// Small edge breaks (deburring chamfers and rounds) to leave off: the faces, their
/// volume, and the hole-mouth chamfers as (axis line, from, to) along it.
#[derive(Default)]
struct Breaks {
    faces: Vec<usize>,
    volume: f64,
    cones: Vec<(Line, f64, f64, f64)>, // (and the bore's radius, NaN: any)
    /// Corners where three chamfers meet, cut flat after them.
    made: Vec<usize>,
    size: f64,
}

/// A rod bent in one plane: round faces of one radius (straights) and rings of that section
/// round a bend's centre (bends), joined end to end, square ends. The path through their
/// middles, from one end to the other.
fn bent_rod(b: &Brep) -> Option<Stock> {
    let mut cyls: Vec<(usize, f64, V3, V3)> = Vec::new(); // face, r, end 0, end 1
    let mut tori: Vec<(usize, V3, V3, f64, f64)> = Vec::new(); // face, centre, axis, major, minor
    let mut caps: Vec<(usize, V3, V3)> = Vec::new(); // face, a point on it, its normal
    for (i, f) in b.faces.iter().enumerate() {
        match f.surf {
            Surf::Cyl { o, a, r } if !f.reversed && f.ax.0.is_finite() && f.ax.1.is_finite() => cyls.push((i, r, add(o, mul(a, f.ax.0)), add(o, mul(a, f.ax.1)))),
            Surf::Torus { c, a, major, minor } if !f.reversed && major > minor => tori.push((i, c, a, major, minor)),
            Surf::Plane { o, n } => caps.push((i, o, n)),
            _ => return None,
        }
    }
    if cyls.is_empty() || tori.is_empty() || caps.len() != 2 {
        return None;
    }
    let r = cyls[0].1;
    if cyls.iter().any(|x| (x.1 - r).abs() > TOL) || tori.iter().any(|t| (t.4 - r).abs() > TOL) {
        return None;
    }
    // one plane: every bend's axis the same, every straight square to it
    let nrm = unit(tori[0].2);
    if tori.iter().any(|t| dot(unit(t.2), nrm).abs() < 1.0 - ANG) || cyls.iter().any(|x| dot(unit(sub(x.3, x.2)), nrm).abs() > ANG) {
        return None;
    }
    let base = cyls[0].2;
    if cyls.iter().any(|x| dot(sub(x.2, base), nrm).abs() > TOL || dot(sub(x.3, base), nrm).abs() > TOL) || tori.iter().any(|t| dot(sub(t.1, base), nrm).abs() > TOL) {
        return None;
    }
    let near = |a: V3, c: V3| norm(sub(a, c)) < 0.01;
    // the start: a straight's end on a cap
    let on_cap = |p: V3| caps.iter().any(|(i, o, n)| dot(sub(p, *o), *n).abs() < TOL && norm(sub(p, b.faces[*i].centre())) < TOL + 0.01);
    let (k0, flip) = cyls.iter().enumerate().find_map(|(k, x)| if on_cap(x.2) { Some((k, false)) } else if on_cap(x.3) { Some((k, true)) } else { None })?;
    let mut pts3: Vec<(V3, V3)> = Vec::new(); // the straights in order, start to end
    let mut bends: Vec<(V3, V3, f64, usize)> = Vec::new(); // centre, axis, major, face: between straight k and k+1
    let mut used_c = vec![false; cyls.len()];
    let mut used_t = vec![false; tori.len()];
    let (mut cur, mut fl) = (k0, flip);
    loop {
        used_c[cur] = true;
        let (a, z) = if fl { (cyls[cur].3, cyls[cur].2) } else { (cyls[cur].2, cyls[cur].3) };
        pts3.push((a, z));
        // the bend at z: a ring whose centre circle passes through z
        let Some(j) = (0..tori.len()).find(|&j| !used_t[j] && (norm(sub(z, tori[j].1)) - tori[j].3).abs() < 0.01) else { break };
        used_t[j] = true;
        // the next straight starting on that ring's centre circle
        let Some((k, f2)) = cyls.iter().enumerate().find_map(|(k, x)| {
            if used_c[k] {
                None
            } else if (norm(sub(x.2, tori[j].1)) - tori[j].3).abs() < 0.01 {
                Some((k, false))
            } else if (norm(sub(x.3, tori[j].1)) - tori[j].3).abs() < 0.01 {
                Some((k, true))
            } else {
                None
            }
        }) else {
            return None;
        };
        bends.push((tori[j].1, tori[j].2, tori[j].3, tori[j].0));
        cur = k;
        fl = f2;
    }
    if used_c.iter().any(|u| !u) || used_t.iter().any(|u| !u) || bends.len() + 1 != pts3.len() {
        return None;
    }
    let end = pts3.last()?.1;
    if !on_cap(end) {
        return None;
    }
    let origin = pts3[0].0;
    let x = unit(sub(pts3[0].1, pts3[0].0));
    let y = cross(nrm, x);
    let q = |p: V3| [r6(dot(sub(p, origin), x)), r6(dot(sub(p, origin), y))];
    let mut path: Vec<Ent> = Vec::new();
    for (k, (a, z)) in pts3.iter().enumerate() {
        if near(*a, *z) {
            return None;
        }
        path.push(Ent::Line(q(*a), q(*z)));
        if let Some((c, _, major, fi)) = bends.get(k) {
            let (s0, e0) = (*z, pts3[k + 1].0);
            // the arc's middle: the way its face lies from the centre
            let fc = b.faces[*fi].centre();
            let v = sub(fc, *c);
            let v = unit(sub(v, mul(nrm, dot(v, nrm))));
            let m = add(*c, mul(v, *major));
            path.push(Ent::Arc { s: q(s0), m: q(m), e: q(e0) });
        }
    }
    Some(Stock::Bent { origin, x, y, path, r })
}

thread_local! {
    /// How many plans `plan` passes over before it hands one back: the converter asks for the
    /// next when one won't build or doesn't check (a newer way of seeing a part found a plan
    /// SolidCraft can't build, where an older one's would).
    pub static PLAN_SKIP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A plan of nothing: what a rebuild made another way (Fusion's timeline replayed) is checked
/// against, with no threads, rounds or edge breaks allowed for.
pub fn empty_plan() -> Plan {
    Plan { stock: Stock::Compound { pieces: Vec::new() }, pockets: Vec::new(), holes: Vec::new(), thread_volume: 0.0, thread_faces: Vec::new(), thread_radii: Vec::new(), fillets: Vec::new(), chamfers: Vec::new(),
        ignored_faces: Vec::new(), break_volume: 0.0, breaks: 0, break_size: 0.0, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None }
}

thread_local! {
    /// Planning a whole part made from a half (see `mirrored_whole`).
    static IN_HALF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lines end to end and in line in a closed outline, joined into one.
fn join_in_line(mut ents: Vec<Ent>) -> Vec<Ent> {
    loop {
        let mut joined = false;
        'outer: for x in 0..ents.len() {
            let Ent::Line(a, b) = ents[x] else { continue };
            for y in 0..ents.len() {
                if x == y {
                    continue;
                }
                let Ent::Line(c, d) = ents[y] else { continue };
                // (sharing an end, the far ends and the shared one in line)
                for (p, q, r2, s2) in [(a, b, c, d), (a, b, d, c), (b, a, c, d), (b, a, d, c)] {
                    if (q[0] - r2[0]).hypot(q[1] - r2[1]) < 1e-9 {
                        let cr = (q[0] - p[0]) * (s2[1] - p[1]) - (q[1] - p[1]) * (s2[0] - p[0]);
                        let l = (s2[0] - p[0]).hypot(s2[1] - p[1]);
                        // (and nothing else ends at the shared point)
                        let others = ents.iter().enumerate().filter(|(z, _)| *z != x && *z != y).any(|(_, e)| ends_of(e).is_some_and(|(e0, e1)| [e0, e1].iter().any(|m| (m[0] - q[0]).hypot(m[1] - q[1]) < 1e-9)));
                        if l > 1e-9 && (cr / l).abs() < 1e-7 && !others {
                            let (hi, lo) = (x.max(y), x.min(y));
                            ents.remove(hi);
                            ents.remove(lo);
                            ents.push(Ent::Line(p, s2));
                            joined = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !joined {
            return ents;
        }
    }
}

thread_local! {
    /// The last plate planned was cut back by sloped faces.
    static SLOPES_CUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Hand a plan back from `plan`, unless `PLAN_SKIP` says to pass over it (then go on to the
/// next way of seeing the part).
macro_rules! offer {
    ($p:expr) => {{
        let p = $p;
        let pass = PLAN_SKIP.with(|s| {
            let v = s.get();
            if v > 0 {
                s.set(v - 1);
                true
            } else {
                false
            }
        });
        if !pass {
            return Ok(p);
        }
    }};
}

/// With `breaks` > 0: flat chamfers and rounds on outside edges, and chamfers round the
/// mouth of a hole (a short cone inside it), no bigger than `breaks` mm either way, are
/// left off. They have no bearing on the part; the rebuild has sharp edges there.
pub fn plan(b: &Brep, bbox: [f64; 6], thread_specs: &[(f64, String)], breaks: f64) -> Result<Plan, String> {
    let first = plan_one(b, bbox, thread_specs, breaks);
    let Err(e) = first else { return first };
    // (a half split off a whole part on a flat face, as a casting pattern is: the whole part,
    // the half mirrored onto itself, recognised; then cut back to the half)
    let Some((whole, map, o, n)) = mirrored_whole(b) else { return Err(e) };
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("half on the plane through {o:?} square to {n:?}: trying the whole part ({} faces)", whole.faces.len());
    }
    IN_HALF.with(|c| c.set(true));
    let planned = plan_one(&whole, whole.bbox, thread_specs, breaks);
    IN_HALF.with(|c| c.set(false));
    match planned {
        Ok(mut p) => {
            let back = |v: &Vec<usize>| -> Vec<usize> {
                let mut out: Vec<usize> = v.iter().filter_map(|&k| map.get(k).copied().flatten()).collect();
                out.sort();
                out.dedup();
                out
            };
            p.thread_faces = back(&p.thread_faces);
            // (each round's face, the half's)
            for fl in p.fillets.iter_mut() {
                fl.face = map.get(fl.face).copied().flatten().unwrap_or(usize::MAX);
            }

            p.ignored_faces = back(&p.ignored_faces);
            p.half = Some((o, n, (0..3).map(|kk| whole.bbox[kk + 3] - whole.bbox[kk]).fold(0.0, f64::max).max(1.0)));
            Ok(p)
        }
        Err(e2) => {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("half: the whole part: {e2}");
            }
            Err(e)
        }
    }
}

/// A half split off a whole part on a flat face: every face behind that plane, the face on it
/// the largest flat one, and some round face cut lengthwise by it (a half-round spoke, the
/// half of a rim turned round an axis lying in it). The whole part: the half and its mirror
/// image in the plane, without the faces on it; each face that met the plane meets its own
/// image there. With, for each face of the whole, the half's face it came from (`None`: none),
/// and the plane (a point on it, its normal out of the half).
#[allow(clippy::type_complexity)]
fn mirrored_whole(b: &Brep) -> Option<(Brep, Vec<Option<usize>>, V3, V3)> {
    let size = (0..3).map(|k| b.bbox[k + 3] - b.bbox[k]).fold(0.0, f64::max).max(1.0);
    let tol = TOL.max(1e-6 * size);
    // the plane: the flat face with the most area on it that has the whole part behind it
    let mut best: Option<(V3, V3, f64)> = None;
    for f in &b.faces {
        let Some((o, n)) = f.plane_normal() else { continue };
        if best.as_ref().is_some_and(|x| dot(sub(o, x.0), x.1).abs() < tol && dot(n, x.1) > 1.0 - ANG) {
            continue;
        }
        let behind = b.faces.iter().all(|g| g.verts.iter().chain(g.mesh.iter().map(|(p, _)| p)).all(|p| dot(sub(*p, o), n) < tol));
        if !behind {
            continue;
        }
        let area: f64 = b.faces.iter().filter(|g| g.plane_normal().is_some_and(|(o2, n2)| dot(n2, n) > 1.0 - ANG && dot(sub(o2, o), n).abs() < tol)).map(|g| g.area).sum();
        if best.as_ref().is_none_or(|x| area > x.2) {
            best = Some((o, n, area));
        }
    }
    let (o, n, _) = best?;
    let on: Vec<bool> = b.faces.iter().map(|g| g.plane_normal().is_some_and(|(o2, n2)| dot(n2, n) > 1.0 - ANG && dot(sub(o2, o), n).abs() < tol)).collect();
    // (a round face cut lengthwise by the plane: its axis in the plane's direction)
    let lengthwise = b.faces.iter().enumerate().any(|(i, g)| {
        !on[i] && g.neighbours.iter().any(|&j| on[j])
            && match g.surf {
                Surf::Cyl { a, .. } | Surf::Cone { a, .. } | Surf::Torus { a, .. } => dot(a, n).abs() < ANG,
                Surf::Sphere { c, .. } => dot(sub(c, o), n).abs() < tol,
                _ => false,
            }
    });
    if !lengthwise {
        return None;
    }
    let m = |p: V3| sub(p, mul(n, 2.0 * dot(sub(p, o), n)));
    let mv = |v: V3| sub(v, mul(n, 2.0 * dot(v, n)));
    let kept: Vec<usize> = (0..b.faces.len()).filter(|&i| !on[i]).collect();
    let k = kept.len();
    let mut idx: Vec<Option<usize>> = vec![None; b.faces.len()];
    for (x, &i) in kept.iter().enumerate() {
        idx[i] = Some(x);
    }
    let mut faces: Vec<Face> = Vec::with_capacity(2 * k);
    for &i in &kept {
        let mut f = b.faces[i].clone();
        f.neighbours = b.faces[i].neighbours.iter().filter_map(|&j| idx[j]).collect();
        if b.faces[i].neighbours.iter().any(|&j| on[j]) {
            f.neighbours.push(k + idx[i].unwrap());
        }
        faces.push(f);
    }
    for &i in &kept {
        let g = &b.faces[i];
        let mut f = g.clone();
        f.id = format!("{}~mirror", g.id);
        f.surf = match &g.surf {
            Surf::Plane { o: po, n: pn } => Surf::Plane { o: m(*po), n: mv(*pn) },
            Surf::Cyl { o: co, a, r } => Surf::Cyl { o: m(*co), a: mv(*a), r: *r },
            Surf::Cone { o: co, a, r, half } => Surf::Cone { o: m(*co), a: mv(*a), r: *r, half: *half },
            Surf::Torus { c, a, major, minor } => Surf::Torus { c: m(*c), a: mv(*a), major: *major, minor: *minor },
            Surf::Sphere { c, r } => Surf::Sphere { c: m(*c), r: *r },
            Surf::Ellip { o: eo, a, u, ra, rb } => Surf::Ellip { o: m(*eo), a: mv(*a), u: mv(*u), ra: *ra, rb: *rb },
            Surf::Other(t) => Surf::Other(t.clone()),
        };
        f.verts = g.verts.iter().map(|p| m(*p)).collect();
        f.segs = g.segs.iter().map(|(p, q)| (m(*p), m(*q))).collect();
        f.mesh = g.mesh.iter().map(|(p, v)| (m(*p), mv(*v))).collect();
        f.tris = g.tris.iter().map(|t| [m(t[0]), m(t[2]), m(t[1])]).collect();
        if let Some(e) = &mut f.extr {
            e.pts = e.pts.iter().map(|p| m(*p)).collect();
            e.dir = mv(e.dir);
        }
        let (c0, c1) = (m([g.bbox[0], g.bbox[1], g.bbox[2]]), m([g.bbox[3], g.bbox[4], g.bbox[5]]));
        f.bbox = [c0[0].min(c1[0]), c0[1].min(c1[1]), c0[2].min(c1[2]), c0[0].max(c1[0]), c0[1].max(c1[1]), c0[2].max(c1[2])];
        f.neighbours = g.neighbours.iter().filter_map(|&j| idx[j].map(|x| x + k)).collect();
        if g.neighbours.iter().any(|&j| on[j]) {
            f.neighbours.push(idx[i].unwrap());
        }
        faces.push(f);
    }
    // A round face cut lengthwise and its image are one face of the whole (a spoke all round):
    // merged, the image's edges on the plane left out.
    let on_plane = |p: V3| dot(sub(p, o), n).abs() < tol;
    let mut gone = vec![false; 2 * k];
    for x in 0..k {
        let g = &b.faces[kept[x]];
        let lengthwise = g.neighbours.iter().any(|&j| on[j])
            && match g.surf {
                Surf::Cyl { a, .. } | Surf::Cone { a, .. } | Surf::Torus { a, .. } => dot(a, n).abs() < ANG,
                Surf::Sphere { c, .. } => on_plane(c),
                _ => false,
            };
        if !lengthwise {
            continue;
        }
        let img = faces[x + k].clone();
        let f = &mut faces[x];
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  half: face {} {}{} sweep {:.3} merged with its image", kept[x], if f.reversed { "inside " } else { "" }, f.kind(), f.sweep);
        }
        f.sweep = (f.sweep * 2.0).min(2.0 * PI);
        f.area *= 2.0;
        f.verts.extend(img.verts.iter().copied());
        f.segs.retain(|(p, q)| !(on_plane(*p) && on_plane(*q)));
        f.segs.extend(img.segs.iter().copied().filter(|(p, q)| !(on_plane(*p) && on_plane(*q))));
        f.mesh.extend(img.mesh.iter().copied());
        f.tris.extend(img.tris.iter().copied());
        for kk in 0..3 {
            f.bbox[kk] = f.bbox[kk].min(img.bbox[kk]);
            f.bbox[kk + 3] = f.bbox[kk + 3].max(img.bbox[kk + 3]);
        }
        f.neighbours.extend(img.neighbours.iter().copied());
        gone[x + k] = true;
    }
    // (the image's place taken by the face it merged into)
    let alias = |j: usize| if gone[j] { j - k } else { j };
    let mut newi = vec![0usize; 2 * k];
    let mut c = 0;
    for j in 0..2 * k {
        newi[j] = c;
        if !gone[j] {
            c += 1;
        }
    }
    let mut out: Vec<Face> = Vec::with_capacity(c);
    let mut map: Vec<Option<usize>> = Vec::with_capacity(c);
    for (j, mut f) in faces.into_iter().enumerate() {
        if gone[j] {
            continue;
        }
        let me = newi[alias(j)];
        let mut nb: Vec<usize> = f.neighbours.iter().map(|&q| newi[alias(q)]).filter(|&q| q != me).collect();
        nb.sort();
        nb.dedup();
        f.neighbours = nb;
        out.push(f);
        map.push(Some(kept[j % k]));
    }
    let mut bb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for f in &out {
        for kk in 0..3 {
            bb[kk] = bb[kk].min(f.bbox[kk]);
            bb[kk + 3] = bb[kk + 3].max(f.bbox[kk + 3]);
        }
    }
    Some((Brep { faces: out, bbox: bb, bodies: b.bodies }, map, o, n))
}

fn plan_one(b: &Brep, bbox: [f64; 6], thread_specs: &[(f64, String)], breaks: f64) -> Result<Plan, String> {
    if b.bodies != 1 {
        return Err(format!("{} bodies (native rebuild takes one solid)", b.bodies));
    }
    // A ball: one sphere face all round, a half circle turned about an upright axis through it.
    if b.faces.len() == 1 {
        if let Surf::Sphere { c, r } = b.faces[0].surf {
            if !b.faces[0].reversed {
                let stock = Stock::Turned {
                    f: c,
                    d: [0.0, 0.0, 1.0],
                    u: [1.0, 0.0, 0.0],
                    ents: vec![Ent::Arc { s: [-r, 0.0], m: [0.0, r], e: [r, 0.0] }, Ent::Line([-r, 0.0], [r, 0.0])],
                    prisms: Vec::new(),
                    outer_thread: None,
                };
                return plan_on(b, (stock, vec![0]), thread_specs, &[], &[], &Breaks::default(), false);
            }
        }
    }
    if let Some(stock) = bent_rod(b) {
        offer!(Plan { stock, pockets: Vec::new(), holes: Vec::new(), thread_volume: 0.0, thread_faces: Vec::new(), thread_radii: Vec::new(), fillets: Vec::new(), chamfers: Vec::new(),
            ignored_faces: Vec::new(), break_volume: 0.0, breaks: 0, break_size: 0.0, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None });
    }
    if let Some(stock) = coil(b)? {
        offer!(Plan { stock, pockets: Vec::new(), holes: Vec::new(), thread_volume: 0.0, thread_faces: Vec::new(), thread_radii: Vec::new(), fillets: Vec::new(), chamfers: Vec::new(),
            ignored_faces: Vec::new(), break_volume: 0.0, breaks: 0, break_size: 0.0, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None });
    }
    // A block first; a part that isn't one as a block (a square nut with chamfered corners)
    // may still be one turned, with flats.
    let mut fillets = edge_fillets(b);
    // (a floor fillet's run between two corners it turns as spheres goes after the corners)
    // (a free-form patch's side flag isn't to be trusted: a mirrored copy's are turned over)
    let corners: Vec<usize> = fillet_corners(b, &fillets).into_iter().filter(|&i| b.faces[i].reversed || matches!(b.faces[i].surf, Surf::Other(_))).collect();
    for fl in fillets.iter_mut() {
        if fl.concave && b.faces[fl.face].neighbours.iter().filter(|n| corners.contains(n)).count() >= 2 {
            fl.pass = 1;
        }
    }
    let mut chamfers = edge_chamfers(b);
    let mut brk = Breaks::default();
    let known: Vec<usize> = fillets.iter().map(|f| f.face).collect();
    if breaks > 0.0 {
        let lim = breaks + 1e-4;
        chamfers.retain(|c| {
            if c.first <= lim && c.second <= lim {
                brk.size = lim;
                let len = b.faces[c.face].area / c.first.hypot(c.second).max(1e-9);
                brk.faces.push(c.face);
                brk.volume += 0.5 * c.first * c.second * len;
                false
            } else {
                true
            }
        });
        fillets.retain(|f| {
            if f.r <= lim && !f.concave {
                brk.size = lim;
                let len = b.faces[f.face].area / (0.5 * PI * f.r).max(1e-9);
                brk.faces.push(f.face);
                brk.volume += (1.0 - PI / 4.0) * f.r * f.r * len;
                false
            } else {
                true
            }
        });
        for (i, f) in b.faces.iter().enumerate() {
            if brk.faces.contains(&i) {
                continue;
            }
            let size = match f.surf {
                // a chamfer round a round edge: inside a hole's mouth, or on an outside edge
                Surf::Cone { o, a, half, .. } => {
                    let axial = (f.ax.1 - f.ax.0).abs();
                    let radial = axial * half.tan();
                    if axial > 0.0 && axial <= lim && radial <= lim {
                        if f.reversed {
                            let line = Line::of(o, a);
                            let (p0, p1) = (add(o, mul(a, f.ax.0)), add(o, mul(a, f.ax.1)));
                            let (t0, t1) = (line.t(p0), line.t(p1));
                            brk.cones.push((line, t0.min(t1), t0.max(t1), f64::NAN));
                        }
                        Some(axial.min(radial))
                    } else {
                        None
                    }
                }
                // a small round on a round edge, where rounds meet at a corner, or along any edge
                Surf::Torus { minor, .. } if minor <= lim => Some(minor),
                Surf::Sphere { r, .. } if r <= lim => Some(r),
                Surf::Cyl { r, .. } if r <= lim && f.sweep < 2.0 * PI - 0.05 && !known.contains(&i) => Some(r),
                // a flat break beside a round face: a thin strip
                Surf::Plane { .. } if f.neighbours.len() >= 2 && {
                    let bb = f.bbox;
                    let diag = ((bb[3] - bb[0]).powi(2) + (bb[4] - bb[1]).powi(2) + (bb[5] - bb[2]).powi(2)).sqrt();
                    diag.is_finite() && diag > 0.0 && f.area / diag <= 0.75 * lim
                } => Some(lim),
                _ => None,
            };
            if let Some(sz) = size {
                brk.faces.push(i);
                brk.volume += f.area * sz * 0.5;
                brk.size = lim;
            }
        }
        // free-form patches where small rounds meet, among the breaks
        for (i, f) in b.faces.iter().enumerate() {
            if let Surf::Other(_) = f.surf {
                let bb = f.bbox;
                let big = (0..3).map(|k| bb[k + 3] - bb[k]).fold(0.0, f64::max);
                if big.is_finite() && big <= 2.0 * lim && f.neighbours.iter().any(|n| brk.faces.contains(n)) {
                    brk.faces.push(i);
                    brk.volume += f.area * lim * 0.5;
                }
            }
        }
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("edge breaks left off: {} faces, {:.3} mm3: {:?}", brk.faces.len(), brk.volume, brk.faces.iter().map(|&i| &b.faces[i].id).collect::<Vec<_>>());
        }
    }
    // A 45-degree chamfer where a bore steps out to a wider one (an inside cone between the
    // narrow bore and the step's flat): the bore is cut on to the step, sharp, then chamfered.
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Cone { o, a, .. } = f.surf else { continue };
        if !f.reversed || brk.faces.contains(&i) || chamfers.iter().any(|c| c.face == i) {
            continue;
        }
        let line = Line::of(o, a);
        let bore = f.neighbours.iter().find_map(|&k| match b.faces[k].surf {
            Surf::Cyl { o: oc, a: ac, r } if b.faces[k].reversed && Line::of(oc, ac).same(&line) => Some((k, r)),
            _ => None,
        });
        let step = f.neighbours.iter().find_map(|&k| match b.faces[k].plane_normal() {
            Some((po, n)) if dot(n, line.d).abs() > 1.0 - ANG => Some((k, line.t(po))),
            _ => None,
        });
        let (Some((kc, rc)), Some((kp, tp))) = (bore, step) else { continue };
        let rad = |p: V3| sub(p, add(line.f, mul(line.d, line.t(p))));
        let wide: Vec<V3> = f.verts.iter().copied().filter(|p| (line.t(*p) - tp).abs() < TOL).collect();
        let narrow: Vec<f64> = f.verts.iter().filter(|p| (norm(rad(**p)) - rc).abs() < TOL).map(|p| line.t(*p)).collect();
        let (Some(&pw), Some(&tn)) = (wide.first(), narrow.first()) else { continue };
        let (radial, axial) = (norm(rad(pw)) - rc, (tp - tn).abs());
        if radial < 0.01 || radial > 20.0 || (radial - axial).abs() > 1e-3 {
            continue;
        }
        let at = add(add(line.f, mul(line.d, tp)), mul(unit(rad(pw)), rc));
        brk.cones.push((line, tn.min(tp), tn.max(tp), rc));
        chamfers.push(Chamfer { first: radial, second: radial, at, face: i, between: (kp, kc), pass: 0 });
    }
    chamfer_passes(b, &mut chamfers);
    for (i, f) in b.faces.iter().enumerate() {
        if f.plane_normal().is_some() && f.neighbours.len() == 3 && !brk.faces.contains(&i) && !chamfers.iter().any(|c| c.face == i)
            && f.neighbours.iter().all(|n| b.faces[*n].area > f.area)
            && f.neighbours.iter().all(|n| chamfers.iter().any(|c| c.face == *n) || brk.faces.contains(n))
        {
            brk.made.push(i);
        }
    }
    let brk = &brk;
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        for c in &chamfers {
            eprintln!("chamfer face {} ({}, {}) at {:?}", c.face, c.first, c.second, c.at);
        }
    }
    // (and the edge breaks left off: a small round on a head's corners moves its end face in from the flats)
    let slack = fillets.iter().map(|f| f.r).chain(chamfers.iter().map(|c| c.first.max(c.second))).fold(brk.size, f64::max);
    let mut first: Option<String> = None;
    if let Some(st) = find_box(b, bbox) {
        match plan_on(b, st, thread_specs, &fillets, &chamfers, brk, false) {
            Ok(p) => offer!(p),
            Err(e) => {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("block: {e}");
                }
                first = Some(e)
            }
        }
        // Inside rounds that aren't a pocket's corners (along a pocket's floor): the pocket
        // is cut sharp, then those edges are filleted.
        if fillets.iter().any(|f| f.concave) {
            // (a pocket's rounded corners stay its own: inside rounds along the axis of the
            // floor fillet's turns round them)
            let turns: Vec<V3> = fillets.iter().filter_map(|f| match b.faces[f.face].surf {
                Surf::Torus { a, .. } if f.concave => Some(a),
                _ => None,
            }).collect();
            let floor_rounds: Vec<Fillet> = fillets
                .iter()
                .filter(|f| !(f.concave && matches!(b.faces[f.face].surf, Surf::Cyl { a, .. } if turns.iter().any(|t| dot(*t, a).abs() > 1.0 - ANG))))
                .cloned()
                .collect();
            if let Some(st) = find_box(b, bbox) {
                match plan_on(b, st, thread_specs, &floor_rounds, &chamfers, brk, true) {
                    Ok(p) => offer!(p),
                    Err(e) => {
                        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                            eprintln!("block with inside rounds filleted: {e}");
                        }
                    }
                }
            }
        }
    }
    // each axis a turned part could have, the likeliest first, until one plans
    let mut tfirst: Option<String> = None;
    let try_turned = |tfirst: &mut Option<String>| -> Option<Plan> {
        // (no round face at all: no axis, on to the plate)
        for axis in turned_axes(b).unwrap_or_default() {
            let (tb, recut, blends) = turned_bosses(b, &axis);
            let apart: Vec<usize> = tb.iter().flat_map(|x| x.4.iter().copied()).collect();
            match turned_on(b, axis, slack, &apart).and_then(|st| plan_on(b, st, thread_specs, &fillets, &chamfers, brk, false)) {
                Ok(mut p) => {
                    p.bosses = tb.iter().map(|x| (x.0, x.1, x.2, x.3)).collect();
                    p.recut = recut;
                    p.fillets.extend(blends);
                    return Some(p);
                }
                Err(e) => {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("axis {:?} {:?}: {e}", axis.d, axis.f);
                    }
                    if tfirst.is_none() {
                        *tfirst = Some(e);
                    }
                }
            }
        }
        None
    };
    // a plate, lever or link: flat sections stacked along one direction
    let mut pfirst: Option<String> = None;
    let skip: Vec<usize> = fillets.iter().map(|f| f.face).chain(fillet_corners(b, &fillets)).chain(chamfers.iter().map(|c| c.face)).chain(brk.faces.iter().copied()).collect();
    // (a plate cut back by sloped faces is a newer way of seeing it: the first direction that
    // plans without them comes after it, as before, should SolidCraft not build it)
    let try_plate = |pfirst: &mut Option<String>| -> Vec<Plan> {
        let mut found: Vec<Plan> = Vec::new();
        for d in plate_dirs(b) {
            SLOPES_CUT.with(|c| c.set(false));
            let (bosses, blends) = cross_bosses(b, d);
            let apart: Vec<usize> = bosses.iter().flat_map(|x| x.4.iter().copied()).collect();
            // (and again with inside rounds as fillets: a pad's rounded base on a plate's face)
            let attempt = plate_on(b, d, &skip, &apart)
                .and_then(|st| plan_on(b, st, thread_specs, &fillets, &chamfers, brk, false))
                .or_else(|e| {
                    plate_on(b, d, &skip, &apart).and_then(|st| plan_on(b, st, thread_specs, &fillets, &chamfers, brk, true)).map_err(|e2| {
                        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                            eprintln!("plate along {d:?} with inside rounds: {e2}");
                        }
                        e
                    })
                });
            match attempt {
                Ok(mut p) => {
                    p.bosses = bosses.iter().map(|x| (x.0, x.1, x.2, x.3)).collect();
                    p.fillets.extend(blends);
                    let sloped = SLOPES_CUT.with(|c| c.get());
                    if !sloped || found.len() > 0 {
                        if sloped {
                            continue;
                        }
                        found.push(p);
                        return found;
                    }
                    found.push(p);
                }
                Err(e) => {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("plate along {:?}: {e}", d);
                    }
                    if pfirst.is_none() {
                        *pfirst = Some(e);
                    }
                }
            }
        }
        found
    };
    // (Fusion's timeline as a guide: a part Fusion extruded is tried as a plate first, and
    // the plate's reason is the one given when nothing fits)
    let extruded = FUSION_FIRST.with(|g| g.borrow().as_str() == "extrude");
    if extruded {
        for p in try_plate(&mut pfirst) {
            offer!(p);
        }
        if let Some(p) = try_turned(&mut tfirst) {
            offer!(p);
        }
    } else {
        if let Some(p) = try_turned(&mut tfirst) {
            offer!(p);
        }
        for p in try_plate(&mut pfirst) {
            offer!(p);
        }
    }
    // (when no axis looked turned, flat faces along it at the wrong places, the plate's
    // reason says more)
    let not_turned = |e: &String| e.starts_with("flats at two depths") || e.starts_with("a flat-sided recess round the axis");
    let tfirst = match (tfirst, pfirst) {
        (Some(_), Some(p)) if extruded => Some(p),
        (Some(t), Some(p)) if not_turned(&t) => Some(p),
        (t, p) => t.or(p),
    };
    // made from several sides: the outlines it shows from three directions, intersected, then
    // its pockets, holes and rounds
    // (and again with the inside rounds left out of the outlines and rounded together after,
    // so rounds that meet at a corner are made as one, as the original's were)
    let inside_rounds: Vec<usize> = fillets.iter().filter(|f| f.concave).map(|f| f.face).collect();
    let leaves: Vec<Vec<usize>> = if inside_rounds.is_empty() { vec![Vec::new()] } else { vec![Vec::new(), inside_rounds] };
    for leave in &leaves {
        if let Some(st) = hull_stock(b, leave) {
            match plan_on(b, st, thread_specs, &fillets, &chamfers, brk, true) {
                Ok(p) => offer!(p),
                Err(e) => {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("several sides{}: {e}", if leave.is_empty() { "" } else { ", inside rounds after" });
                    }
                }
            }
        }
    }
    // two extrusions crossing, with holes, rounds and chamfers (a clevis block, an angle
    // bracket with a lug)
    for st in two_way_with_features(b, &skip) {
        match plan_on(b, st, thread_specs, &fillets, &chamfers, brk, true) {
            Ok(p) => offer!(p),
            Err(e) => {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("two-way with features: {e}");
                }
            }
        }
    }
    // two extrusions crossing (a bracket bent in one view and trimmed in another)
    if let Some(stock) = two_way(b) {
        offer!(Plan { stock, pockets: Vec::new(), holes: Vec::new(), thread_volume: 0.0, thread_faces: Vec::new(), thread_radii: Vec::new(), fillets: Vec::new(), chamfers: Vec::new(),
            ignored_faces: Vec::new(), break_volume: 0.0, breaks: 0, break_size: 0.0, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None });
    }
    // one extrusion with slanted cuts and cross holes
    if let Some((stock, holes)) = cut_extrusion(b) {
        offer!(Plan { stock, pockets: Vec::new(), holes, thread_volume: 0.0, thread_faces: Vec::new(), thread_radii: Vec::new(), fillets: Vec::new(), chamfers: Vec::new(),
            ignored_faces: Vec::new(), break_volume: 0.0, breaks: 0, break_size: 0.0, bosses: Vec::new(), recut: Vec::new(), floors: Vec::new(), corner_cuts: Vec::new(), threads: Vec::new(), half: None });
    }
    // pieces joined: a rod through parts, some the mirror of others
    if let Some(p) = compound(b, thread_specs, breaks) {
        offer!(p);
    }
    Err(first.or(tfirst).unwrap_or_else(|| "not machined from a block or turned on a lathe (no stock found)".into()))
}

fn plan_on(b: &Brep, st: (Stock, Vec<usize>), thread_specs: &[(f64, String)], fillets: &[Fillet], chamfers: &[Chamfer], brk: &Breaks, inside_rounds: bool) -> Result<Plan, String> {
    let (stock, stock_faces) = st;
    let n = b.faces.len();
    let mut used = vec![false; n];
    for &i in &stock_faces {
        used[i] = true;
    }
    // (corners cut flat where three chamfers meet: on a block only)
    let made: Vec<usize> = if matches!(stock, Stock::Box { .. }) { brk.made.clone() } else { Vec::new() };
    for &i in brk.faces.iter().chain(made.iter()) {
        used[i] = true;
    }
    // (inside corners of a block's pockets are the pockets' own)
    let turned_stock = matches!(stock, Stock::Turned { .. });
    let all_fillets = fillets;
    let fillets: Vec<Fillet> = fillets.iter().filter(|f| !used[f.face] && (turned_stock || inside_rounds || !f.concave)).cloned().collect();
    for f in &fillets {
        used[f.face] = true;
    }
    // (a corner patch counts the rounds the stock's outline already has: a plate's rounded corners)
    let corner_of: Vec<Fillet> = all_fillets.iter().filter(|f| fillets.iter().any(|g| g.face == f.face) || used[f.face]).cloned().collect();
    // (a free-form corner patch the fillets make is the kernel's own blend: not compared)
    let mut patches: Vec<usize> = Vec::new();
    for i in fillet_corners(b, &corner_of) {
        used[i] = true;
        if matches!(b.faces[i].surf, Surf::Other(_)) {
            patches.push(i);
        }
    }
    let chamfers: Vec<Chamfer> = chamfers.iter().filter(|c| !used[c.face]).cloned().collect();
    for c in &chamfers {
        used[c.face] = true;
    }

    // Inside cylinders, grouped by axis line and radius.
    // (Two holes on one line, such as blind holes from opposite faces, stay apart: faces
    // join a group only where their lengths meet.)
    // (a pad's or shallow recess's curved walls on a turned part are the pockets', not holes)
    let pads: Vec<usize> = match &stock {
        Stock::Turned { f, d, .. } => pad_faces(b, Line::of(*f, *d)),
        _ => Vec::new(),
    };
    // (a curved floor is its hole's: cut deeper, then joined back)
    let curved: Vec<(usize, usize, f64)> = match &stock {
        Stock::Turned { f, d, .. } => curved_floors(b, Line::of(*f, *d)),
        _ => Vec::new(),
    };
    for c in &curved {
        used[c.0] = true;
    }
    let mut floors: Vec<(V3, V3, f64, f64)> = Vec::new();
    let mut pieces: Vec<Group> = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        if used[i] || pads.contains(&i) {
            continue;
        }
        if let Surf::Cyl { o, a, r } = f.surf {
            if !f.reversed {
                continue; // an outside cylinder: a wall of a boss (pockets below)
            }
            let line = Line::of(o, a);
            let p0 = add(o, mul(a, f.ax.0));
            let p1 = add(o, mul(a, f.ax.1));
            let (t0, t1) = (line.t(p0).min(line.t(p1)), line.t(p0).max(line.t(p1)));
            pieces.push(Group { line, r, t0, t1, sweep: f.sweep, faces: vec![i] });
        }
    }
    pieces.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    let mut groups: Vec<Group> = Vec::new();
    for p in pieces {
        match groups.iter_mut().find(|g| (g.r - p.r).abs() < TOL && g.line.same(&p.line) && p.t0 <= g.t1 + 0.01 && p.t1 >= g.t0 - 0.01) {
            Some(g) => {
                g.t0 = g.t0.min(p.t0);
                g.t1 = g.t1.max(p.t1);
                g.sweep += p.sweep;
                g.faces.extend(p.faces);
            }
            None => groups.push(p),
        }
    }
    // (a narrow strip of an inside cylinder isn't a drilled hole: the clipped edge of a passage
    // cut from a sketch, such as a drilled hole trimmed by an arc round the part's axis. It, and
    // the part-round holes it meets, are the pockets')
    // (only round a turned part's own axis: elsewhere a narrow strip may be a hole's sliver
    // between edge breaks, which the holes take)
    let stock_axis = match &stock {
        Stock::Turned { f, d, .. } => Some(Line::of(*f, *d)),
        _ => None,
    };
    let is_strip = |g: &Group| g.sweep > 0.0 && g.sweep < 0.5 && stock_axis.is_some_and(|ax| g.line.same(&ax));
    let strips: Vec<usize> = groups.iter().filter(|g| is_strip(g)).flat_map(|g| g.faces.iter().copied()).collect();
    if !strips.is_empty() {
        groups.retain(|g| {
            let strip = is_strip(g);
            let clipped = g.sweep < 2.0 * PI - 0.05 && g.faces.iter().any(|&i| b.faces[i].neighbours.iter().any(|n| strips.contains(n)));
            !(strip || clipped)
        });
    }

    // A hole whose mouth chamfer is left off runs on to where the chamfer met the face.
    for (line, c0, c1, cr) in &brk.cones {
        for g in groups.iter_mut().filter(|g| g.line.same(line) && (cr.is_nan() || (g.r - cr).abs() < TOL)) {
            let (a0, a1) = (g.line.t(add(line.f, mul(line.d, *c0))), g.line.t(add(line.f, mul(line.d, *c1))));
            let (a0, a1) = (a0.min(a1), a0.max(a1));
            if (a1 - g.t0).abs() < 0.01 {
                g.t0 = a0;
            }
            if (a0 - g.t1).abs() < 0.01 {
                g.t1 = a1;
            }
        }
    }

    // A hole whose mouth is rounded over runs on to the face (the fillet rounds it after).
    for fl in &fillets {
        if let Some((line, tc, tp)) = &fl.hole_end {
            for g in groups.iter_mut().filter(|g| g.line.same(line) && (g.r - (fl_hole_r(b, fl))).abs() < TOL) {
                let (a0, a1) = (g.line.t(add(line.f, mul(line.d, *tc))), g.line.t(add(line.f, mul(line.d, *tp))));
                if (a0 - g.t0).abs() < 0.01 && a1 < g.t0 {
                    g.t0 = a1;
                }
                if (a0 - g.t1).abs() < 0.01 && a1 > g.t1 {
                    g.t1 = a1;
                }
            }
        }
    }

    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        for g in &groups {
            eprintln!("group r {:.4} d {:?} f {:?} t {:.4}..{:.4} sweep {:.3} faces {}", g.r, g.line.d, g.line.f, g.t0, g.t1, g.sweep, g.faces.len());
        }
    }

    // Drill points: an inside cone on a hole's axis, as wide as the hole where it meets the
    // hole's end, narrowing away from it. (tip length past the start end, past the far end)
    let mut tips: Vec<(f64, f64)> = vec![(0.0, 0.0); groups.len()];
    // (countersinks at the start end and at the far end: mouth along the line, mouth radius,
    // where the cone meets the hole)
    let mut csks: Vec<[Option<(f64, f64, f64)>; 2]> = vec![[None, None]; groups.len()];
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Cone { o, a, r, half } = f.surf else { continue };
        if used[i] || !f.reversed || half.tan().abs() < 1e-6 {
            continue;
        }
        let line = Line::of(o, a);
        let tan = half.tan();
        for (k, g) in groups.iter().enumerate() {
            if !g.line.same(&line) {
                continue;
            }
            let (tw, ta) = (g.line.t(add(o, mul(a, (g.r - r) / tan))), g.line.t(add(o, mul(a, -r / tan))));
            if (tw - g.t1).abs() < 0.01 && ta > tw + TOL && tips[k].1 == 0.0 {
                tips[k].1 = ta - tw;
            } else if (tw - g.t0).abs() < 0.01 && ta < tw - TOL && tips[k].0 == 0.0 {
                tips[k].0 = tw - ta;
            } else if ((tw - g.t0).abs() < 0.01 && ta > tw + TOL && csks[k][0].is_none()) || ((tw - g.t1).abs() < 0.01 && ta < tw - TOL && csks[k][1].is_none()) {
                // a countersink: the cone widening out from the hole's end to the face
                let at_start = (tw - g.t0).abs() < 0.01 && ta > tw + TOL;
                let ts: Vec<f64> = f.verts.iter().chain(f.tris.iter().flat_map(|t| t.iter())).map(|p| g.line.t(*p)).collect();
                if ts.is_empty() {
                    continue;
                }
                let tm = if at_start { ts.iter().copied().fold(f64::INFINITY, f64::min) } else { ts.iter().copied().fold(f64::NEG_INFINITY, f64::max) };
                if (tm - tw).abs() < TOL {
                    continue;
                }
                let rm = g.r + (tm - tw).abs() * tan.abs();
                csks[k][if at_start { 0 } else { 1 }] = Some((tm, rm, tw));
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("countersink face {i} on hole r {:.4}: mouth at {tm:.4} r {rm:.4}, meets the hole at {tw:.4}", g.r);
                }
            } else {
                continue;
            }
            used[i] = true;
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("drill point face {i} on hole r {:.4}: {:?}", g.r, tips[k]);
            }
            break;
        }
    }

    // Modelled threads: free-form faces round a hole's axis.
    let mut thread_faces = Vec::new();
    let mut thread_axes: Vec<Line> = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        if used[i] || !matches!(f.surf, Surf::Other(_)) {
            continue;
        }
        let c = f.centre();
        let g = groups
            .iter()
            .filter(|g| {
                let t = g.line.t(c);
                g.line.dist(c) < g.r * 1.6 + TOL && t > g.t0 - 2.0 * g.r && t < g.t1 + 2.0 * g.r
            })
            .min_by(|a, b| a.line.dist(c).total_cmp(&b.line.dist(c)));
        match g {
            Some(g) => {
                thread_faces.push(i);
                used[i] = true;
                if !thread_axes.iter().any(|l| l.same(&g.line)) {
                    thread_axes.push(g.line);
                }
            }
            None => return Err(format!("a {} face that isn't part of a thread (free-form shape)", f.kind())),
        }
    }

    // On a thread's axis the widest partial cylinder is the thread's crest (not cut); the
    // next one in, over the same length, is the tap drill.
    let mut skip = vec![false; groups.len()];
    let mut thread_of: Vec<Option<String>> = vec![None; groups.len()];
    let mut thread_volume = 0.0;
    let mut thread_radii = Vec::new();
    let mut threads: Vec<(CosThread, String)> = Vec::new();
    if let Stock::Turned { outer_thread: Some((tf, v, radii, cos)), f, d, .. } = &stock {
        for ct in cos {
            let name = if ct.internal { thread_name(ct.major, thread_specs) } else { outer_thread_name(ct.major, thread_specs) };
            if let Some(n) = sc_designation(&name, ct.on, ct.internal) {
                threads.push((ct.clone(), n));
            }
        }
        thread_faces.extend(tf.iter().copied());
        thread_volume += v;
        for r in radii {
            thread_radii.push((canon_dir(*d), line_foot(*f, canon_dir(*d)), *r));
        }
    }
    for l in &thread_axes {
        let mut on: Vec<usize> = (0..groups.len()).filter(|&k| groups[k].line.same(l)).collect();
        on.sort_by(|&a, &b| groups[b].r.total_cmp(&groups[a].r));
        for (pos, &k) in on.iter().enumerate() {
            if skip[k] {
                continue;
            }
            let drill = on[pos + 1..]
                .iter()
                .copied()
                .find(|&m| groups[m].t0 < groups[k].t1 - TOL && groups[m].t1 > groups[k].t0 + TOL);
            if let Some(m) = drill {
                skip[k] = true;
                for &fi in &groups[k].faces {
                    thread_faces.push(fi);
                }
                let (rr, r) = (groups[k].r, groups[m].r);
                let len = groups[k].t1.min(groups[m].t1) - groups[k].t0.max(groups[m].t0);
                thread_volume += PI * (rr * rr - r * r) * len * 0.5;
                thread_of[m] = Some(thread_name(2.0 * rr, thread_specs));
                thread_radii.push((groups[k].line.d, groups[k].line.f, rr));
            }
        }
    }

    // Partial cylinders that round off a pocket's corner (tangent to its walls) belong to
    // the pocket; every other inside cylinder is a hole.
    let corner: Vec<bool> = groups
        .iter()
        .enumerate()
        .map(|(k, g)| {
            !skip[k]
                && g.sweep < 2.0 * PI - 0.05
                && g.faces.iter().any(|&fi| {
                    b.faces[fi].neighbours.iter().any(|&nb| match b.faces[nb].plane_normal() {
                        Some((o, nn)) => dot(nn, g.line.d).abs() < ANG && (dot(sub(g.line.f, o), nn).abs() - g.r).abs() < TOL,
                        None => false,
                    })
                })
        })
        .collect();
    // Is a point in another hole's space, or outside the stock?
    let in_void = |p: V3, me: usize| -> bool {
        let outside = match &stock {
            Stock::Box { min, max, e } => {
                let q = to_frame(e, p);
                (0..3).any(|i| q[i] < min[i] - 1e-6 || q[i] > max[i] + 1e-6)
            }
            Stock::Turned { f, d, ents, .. } => {
                let v = sub(p, *f);
                let t = dot(v, *d);
                let r = norm(sub(v, mul(*d, t)));
                !inside(ents, [t, r]) && !near_outline(ents, [t, r])
            }
            Stock::Plate { d, u, slabs, .. } => {
                let t = dot(p, *d);
                let w = cross(*d, *u);
                let q = [dot(p, *u), dot(p, w)];
                match slabs.iter().find(|s| t >= s.0 - 1e-6 && t <= s.1 + 1e-6) {
                    Some(s) => !inside(&s.2, q) && !near_outline(&s.2, q),
                    None => true,
                }
            }
            Stock::TwoWay { .. } => !two_way_contains(&stock, p),
            Stock::Hull { views } => !hull_contains(views, p),
            Stock::Coil { .. } | Stock::Bent { .. } | Stock::CutExtrusion { .. } | Stock::Compound { .. } => false,
        };
        // (inside a round boss joined on after the stock, a plate's shank, is material)
        let in_boss = matches!(stock, Stock::Plate { .. })
            && b.faces.iter().any(|f| match f.surf {
                Surf::Cyl { o, a, r } if !f.reversed && f.ax.0.is_finite() && f.ax.1.is_finite() => {
                    let l = Line::of(o, a);
                    let (t0, t1) = (l.t(add(o, mul(a, f.ax.0))), l.t(add(o, mul(a, f.ax.1))));
                    let t = l.t(p);
                    l.dist(p) < r - 1e-4 && t > t0.min(t1) + 1e-4 && t < t0.max(t1) - 1e-4
                }
                _ => false,
            });
        (outside && !in_boss)
            || groups.iter().enumerate().any(|(m, g)| {
                m != me && !skip[m] && !corner[m] && {
                    let t = g.line.t(p);
                    g.line.dist(p) < g.r - 1e-4 && t > g.t0 - 1e-4 && t < g.t1 + 1e-4
                }
            })
    };
    let mut holes = Vec::new();
    for (k, g) in groups.iter().enumerate() {
        if skip[k] {
            for &fi in &g.faces {
                used[fi] = true;
            }
            continue;
        }
        if corner[k] {
            continue;
        }
        for &fi in &g.faces {
            used[fi] = true;
        }
        let (mut t0, mut t1) = (g.t0, g.t1);
        let (tip0, tip1) = tips[k];
        // (a countersunk end runs on to the countersink's mouth, then past the face as any end)
        if let Some((tm, _, _)) = csks[k][0] {
            t0 = t0.min(tm);
        }
        if let Some((tm, _, _)) = csks[k][1] {
            t1 = t1.max(tm);
        }
        // An end that opens onto the outside of the stock runs on past it, so the cut has
        // no face lying on the stock's; an end on a pocket floor runs on a little.
        let span = if tip0 > 0.0 && tip1 > 0.0 { None } else { stock_span(&stock, &g.line, 0.5 * (g.t0 + g.t1)) };
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("hole r {:.4} t {:.4}..{:.4} tips {tip0:.4} {tip1:.4} stock span {span:?}", g.r, g.t0, g.t1);
        }
        let opens = |t: f64, outward: f64| -> bool {
            g.faces.iter().any(|&fi| {
                b.faces[fi].neighbours.iter().any(|&nb| match b.faces[nb].plane_normal() {
                    Some((o, nn)) => {
                        dot(nn, g.line.d).abs() > 1.0 - ANG
                            && (g.line.t(o) - t).abs() < 0.01
                            && dot(nn, g.line.d) * outward > 0.0
                    }
                    None => false,
                })
            })
        };
        if let Some((lo, hi)) = span {
            // (a cross hole meets a turned part's round outside at depths up to its own
            // radius apart round its rim)
            let near = if turned_stock { g.r + 0.01 } else { 0.01 };
            if (t0 - lo).abs() < near {
                t0 -= 1.0;
            } else if opens(t0, -1.0) {
                t0 -= 0.25;
            }
            if (t1 - hi).abs() < near {
                t1 += 1.0;
            } else if opens(t1, 1.0) {
                t1 += 0.25;
            }
        }
        // (a several-sided part's hole whose middle the stock's own through-hole already took (a
        // counterbore round it): an end that opens onto a face runs on a little)
        if span.is_none() && matches!(stock, Stock::Hull { .. }) {
            if opens(t0, -1.0) {
                t0 -= 0.25;
            }
            if opens(t1, 1.0) {
                t1 += 0.25;
            }
        }
        // An end inside another hole (a drilling that breaks into a bore) runs on into it as
        // far as that space reaches, so its flat end doesn't show.
        let (u, v) = {
            let h = if g.line.d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = unit(cross(g.line.d, h));
            (u, cross(g.line.d, u))
        };
        let ring_free = |t: f64| -> bool {
            let c = add(g.line.f, mul(g.line.d, t));
            in_void(c, k)
                && (0..24).all(|i| {
                    let a = 2.0 * PI * i as f64 / 24.0;
                    in_void(add(c, add(mul(u, g.r * a.cos()), mul(v, g.r * a.sin()))), k)
                })
        };
        let reach = |t: f64, sign: f64| -> f64 {
            let step = (g.r * 0.1).max(0.01);
            let mut ok = 0.0;
            for i in 1..=40 {
                let dlt = step * i as f64;
                if ring_free(t + sign * dlt) {
                    ok = dlt;
                } else {
                    break;
                }
            }
            ok
        };
        // A tap drill runs the whole length of its thread.
        if thread_of[k].is_some() {
            for (m, h) in groups.iter().enumerate() {
                if skip[m] && h.line.same(&g.line) && h.t0 < g.t1 && h.t1 > g.t0 {
                    if h.t0 < t0 && t0 == g.t0 {
                        t0 = h.t0;
                    }
                    if h.t1 > t1 && t1 == g.t1 {
                        t1 = h.t1;
                    }
                }
            }
        }
        if (t0 - g.t0).abs() < 1e-9 || thread_of[k].is_some() && t0 < g.t0 {
            t0 -= reach(t0, -1.0);
        }
        if (t1 - g.t1).abs() < 1e-9 || thread_of[k].is_some() && t1 > g.t1 {
            t1 += reach(t1, 1.0);
        }
        // (a drill point's end stays where the point starts)
        if tip0 > 0.0 {
            t0 = g.t0;
        }
        if tip1 > 0.0 {
            t1 = g.t1;
        }
        // (an end on a curved floor goes on in below the floor's lowest point; the floor's
        // cylinder is joined back after)
        if let (Some(c), Stock::Turned { f, d, .. }) = (curved.iter().find(|c| g.faces.contains(&c.1)), &stock) {
            let main = Line::of(*f, *d);
            let tm = g.line.t(add(main.f, mul(main.d, main.t(g.line.f))));
            let low = (c.2 * c.2 - g.r * g.r).max(0.0).sqrt();
            let deep = (low - 0.25f64.min(0.5 * low)).max(0.0);
            if (t1 - tm).abs() < (t0 - tm).abs() {
                t1 = if t1 > tm { tm + deep } else { tm - deep };
            } else {
                t0 = if t0 > tm { tm + deep } else { tm - deep };
            }
            let (lo, hi) = (t0.min(t1), t0.max(t1));
            t0 = lo;
            t1 = hi;
            let tc = main.t(g.line.f);
            floors.push((add(main.f, mul(main.d, tc - g.r - 0.5)), main.d, c.2, 2.0 * g.r + 1.0));
        }
        if tip0 > 0.0 && tip1 == 0.0 {
            // drilled from the other end: the hole runs back towards its point
            let csk: Vec<(f64, f64, f64)> = csks[k].iter().flatten().map(|&(tm, rm, tw)| (t1 - tm, rm, t1 - tw)).collect();
            holes.push(Hole { start: add(g.line.f, mul(g.line.d, t1)), dir: mul(g.line.d, -1.0), r: g.r, len: t1 - t0, thread: thread_of[k].clone(), tip: tip0, csk });
        } else {
            let csk: Vec<(f64, f64, f64)> = csks[k].iter().flatten().map(|&(tm, rm, tw)| (tm - t0, rm, tw - t0)).collect();
            holes.push(Hole { start: add(g.line.f, mul(g.line.d, t0)), dir: g.line.d, r: g.r, len: t1 - t0, thread: thread_of[k].clone(), tip: tip1, csk });
        }
    }

    // Flat faces across a hole's axis and inside its widest radius: its floor, a
    // counterbore's step, the shoulder of a thread.
    let hole_lines: Vec<(Line, f64)> = {
        let mut v: Vec<(Line, f64)> = Vec::new();
        for g in &groups {
            match v.iter_mut().find(|(l, _)| l.same(&g.line)) {
                Some(e) => e.1 = e.1.max(g.r),
                None => v.push((g.line, g.r)),
            }
        }
        v
    };
    for i in 0..n {
        if used[i] {
            continue;
        }
        if let Some((_, nn)) = b.faces[i].plane_normal() {
            let f = &b.faces[i];
            if let Some((l, _)) = hole_lines.iter().find(|(l, r)| dot(nn, l.d).abs() > 1.0 - ANG && !f.verts.is_empty() && f.verts.iter().all(|p| l.dist(*p) < r + 0.01)) {
                used[i] = true;
                if thread_axes.iter().any(|t| t.same(l)) {
                    thread_faces.push(i); // a thread's end or shoulder: the rebuild may not have it
                }
            }
        }
    }

    // What's left: pockets, slots and bosses, one per connected set of faces.
    let mut pockets = Vec::new();
    let mut seen = used.clone();
    // (a pocket's floor joins its walls across the inside rounds filleted after it)
    let bridge: Vec<usize> = if turned_stock { Vec::new() } else { fillets.iter().filter(|f| f.concave).map(|f| f.face).collect() };
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut comp = vec![start];
        seen[start] = true;
        let mut k = 0;
        while k < comp.len() {
            for &nb in &b.faces[comp[k]].neighbours {
                let across: Vec<usize> = if bridge.contains(&nb) { b.faces[nb].neighbours.clone() } else { vec![nb] };
                for nb in across {
                    if !seen[nb] {
                        seen[nb] = true;
                        comp.push(nb);
                    }
                }
            }
            k += 1;
        }
        // (walls that run on up into a chamfer or round along the top: their foot alone)
        let pk = pocket(b, &stock, &comp, false, false).or_else(|e| if e.ends_with("whose outline doesn't close") { pocket(b, &stock, &comp, true, false).map_err(|_| e) } else { Err(e) });
        // (in a several-sided part, one recess with floors facing opposite ways, the wedges
        // either side of a gusset narrower than its bracket: a pocket for each floor, from the
        // same walls)
        if pk.is_err() && matches!(stock, Stock::Hull { .. }) {
            let planes: Vec<(usize, V3)> = comp.iter().filter_map(|&i| b.faces[i].plane_normal().map(|(_, n)| (i, n))).collect();
            let mut split: Option<Vec<Pocket>> = None;
            for &(i, ni) in &planes {
                let facing: Vec<usize> = planes.iter().filter(|(_, n)| dot(*n, ni).abs() > 1.0 - ANG).map(|(k, _)| *k).collect();
                if facing.len() < 2 || !planes.iter().any(|(k, n)| facing.contains(k) && dot(*n, ni) < 0.0) {
                    continue;
                }
                let mut ps = Vec::new();
                for &f in &facing {
                    let sub: Vec<usize> = comp.iter().copied().filter(|k| *k == f || !facing.contains(k)).collect();
                    match pocket(b, &stock, &sub, false, false) {
                        Ok(p) => ps.push(p),
                        Err(e) => {
                            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                                eprintln!("  split recess, floor {f}: {e}");
                            }
                            ps.clear();
                            break;
                        }
                    }
                }
                if ps.len() == facing.len() {
                    split = Some(ps);
                    break;
                }
                let _ = i;
            }
            if let Some(ps) = split {
                pockets.extend(ps);
                continue;
            }
        }
        // (floors at several depths: a pocket for each, from the walls that end on it)
        if let Err(e) = &pk {
            if e.ends_with("with floors at two depths") {
                match stepped(b, &stock, &comp) {
                    Ok(ps) => {
                        pockets.extend(ps);
                        continue;
                    }
                    Err(e2) => {
                        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                            eprintln!("  stepped recess: {e2}");
                        }
                    }
                }
            }
        }
        if pk.is_err() && std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            for &i in &comp {
                let f = &b.faces[i];
                eprintln!("  recess face {} {}{} area {:.4} centre {:?} {:?}", i, if f.reversed { "inside " } else { "" }, f.kind(), f.area, f.centre().map(|c| (c * 1000.0).round() / 1000.0), f.surf);
            }
        }
        pockets.push(pk?);
    }

    Ok(Plan { stock, pockets, holes, thread_volume, thread_faces, thread_radii, fillets, chamfers, threads, ignored_faces: brk.faces.iter().copied().chain(patches).collect(), break_volume: brk.volume, breaks: brk.faces.len(), break_size: brk.size, bosses: Vec::new(), recut: Vec::new(), floors,
        corner_cuts: made.iter().filter_map(|&i| {
            let f = &b.faces[i];
            let (o, n) = f.plane_normal()?;
            // (the middle of its box, on its plane)
            let c = f.centre();
            let c = sub(c, mul(n, dot(sub(c, o), n)));
            let bb = f.bbox;
            let diag = ((bb[3] - bb[0]).powi(2) + (bb[4] - bb[1]).powi(2) + (bb[5] - bb[2]).powi(2)).sqrt();
            Some((c, n, diag.max(0.1)))
        }).collect(), half: None })
}

/// A recess with floors at several depths (a slot 2 deep into a passage 17.5 deep): a pocket
/// for each floor, its outline from the walls that end on that floor (faces of one surface
/// are one wall), left open where it meets the deeper pocket or a bore and closed across.
fn stepped(b: &Brep, stock: &Stock, comp: &[usize]) -> Result<Vec<Pocket>, String> {
    let what = || format!("a stepped recess of {} faces", comp.len());
    // the floors, by height along their normal (all one way: towards the opening)
    let floors: Vec<(usize, V3, f64)> = comp.iter().filter_map(|&i| b.faces[i].plane_normal().map(|(o, n)| (i, n, dot(o, n)))).collect();
    let n0 = floors.iter().map(|x| x.1).find(|n| {
        // (a floor is a plane every wall runs along)
        comp.iter().all(|&i| match b.faces[i].surf {
            Surf::Plane { n: m, .. } => dot(m, *n).abs() < ANG || dot(m, *n).abs() > 1.0 - ANG,
            Surf::Cyl { a, .. } => dot(a, *n).abs() > 1.0 - ANG,
            _ => false,
        })
    }).ok_or_else(|| format!("{} that isn't straight-walled", what()))?;
    let floors: Vec<(usize, f64)> = floors.iter().filter(|x| dot(x.1, n0) > 1.0 - ANG).map(|x| (x.0, x.2)).collect();
    if comp.iter().any(|&i| matches!(b.faces[i].plane_normal(), Some((_, n)) if dot(n, n0) < -1.0 + ANG)) {
        return Err(format!("{} with an overhang", what()));
    }
    let mut levels: Vec<f64> = Vec::new();
    for &(_, h) in &floors {
        if !levels.iter().any(|l| (l - h).abs() < TOL) {
            levels.push(h);
        }
    }
    if levels.len() < 2 {
        return Err(format!("{} with one floor", what()));
    }
    // the walls, one per surface, and the depth each comes down to
    let mut walls: Vec<(Vec<usize>, f64)> = Vec::new();
    let same_surf = |i: usize, j: usize| match (b.faces[i].surf.clone(), b.faces[j].surf.clone()) {
        (Surf::Plane { n: a, o: oa }, Surf::Plane { n: c, .. }) => dot(a, c) > 1.0 - ANG && b.faces[j].verts.first().is_some_and(|p| dot(sub(*p, oa), a).abs() < TOL),
        (Surf::Cyl { o: oa, a, r }, Surf::Cyl { o: oc, a: c, r: rc }) => (r - rc).abs() < TOL && Line::of(oa, a).same(&Line::of(oc, c)),
        _ => false,
    };
    for &i in comp {
        if floors.iter().any(|x| x.0 == i) {
            continue;
        }
        let low = b.faces[i].verts.iter().map(|p| dot(*p, n0)).fold(f64::INFINITY, f64::min);
        match walls.iter_mut().find(|w| same_surf(w.0[0], i)) {
            Some(w) => {
                w.0.push(i);
                w.1 = w.1.min(low);
            }
            None => walls.push((vec![i], low)),
        }
    }
    let mut out = Vec::new();
    for &lv in &levels {
        let mut sub_comp: Vec<usize> = floors.iter().filter(|x| (x.1 - lv).abs() < TOL).map(|x| x.0).collect();
        for w in &walls {
            if (w.1 - lv).abs() < TOL {
                sub_comp.extend(w.0.iter().copied());
            }
        }
        if sub_comp.len() == floors.iter().filter(|x| (x.1 - lv).abs() < TOL).count() {
            return Err(format!("{}: no walls end on the floor at {lv:.3}", what()));
        }
        out.push(pocket(b, stock, &sub_comp, false, true)?);
    }
    // (every wall ends on some floor)
    if walls.iter().any(|w| !levels.iter().any(|l| (l - w.1).abs() < TOL)) {
        return Err(format!("{} with a wall that ends on no floor", what()));
    }
    Ok(out)
}

fn angle(c: [f64; 2], p: [f64; 2]) -> f64 {
    (p[1] - c[1]).atan2(p[0] - c[0])
}

/// `chords`: an outline left open (where the recess opens into a bore, or into a deeper
/// pocket of a stepped recess) is closed with straight lines between its free ends.
fn pocket(b: &Brep, stock: &Stock, comp: &[usize], foot: bool, chords: bool) -> Result<Pocket, String> {
    let what = || format!("a recess of {} faces", comp.len());
    // The direction the walls run in: one every face is square to or along.
    let mut cands: Vec<V3> = Vec::new();
    for &i in comp {
        let d = match b.faces[i].surf {
            Surf::Plane { n, .. } => canon_dir(n),
            Surf::Cyl { a, .. } => canon_dir(a),
            Surf::Other(ref k) => return Err(format!("{} has a {k} face", what())),
            ref other => return Err(format!("{} has a {} face", what(), match other { Surf::Cone { .. } => "cone", Surf::Torus { .. } => "torus", _ => "sphere" })),
        };
        if !cands.iter().any(|c| norm(sub(*c, d)) < ANG) {
            cands.push(d);
        }
    }
    let fits = |d: V3| {
        comp.iter().all(|&i| match b.faces[i].surf {
            Surf::Plane { n, .. } => dot(n, d).abs() < ANG || dot(n, d).abs() > 1.0 - ANG,
            Surf::Cyl { a, .. } => dot(a, d).abs() > 1.0 - ANG,
            _ => false,
        })
    };
    let ok: Vec<V3> = cands.into_iter().filter(|&d| fits(d) && comp.iter().any(|&i| !matches!(b.faces[i].surf, Surf::Plane { n, .. } if dot(n, d).abs() > 1.0 - ANG))).collect();
    // (a square recess's walls fit across too: the direction its walls open out along, first)
    let opens = |d: V3| -> bool {
        let Stock::Box { min, max, e } = stock else { return true };
        let Some(k) = (0..3).find(|&k| dot(d, e[k]).abs() > 1.0 - ANG) else { return false };
        let (s0, s1, d) = (min[k], max[k], e[k]);
        let (mut h0, mut h1) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in comp {
            let f = &b.faces[i];
            if !matches!(f.surf, Surf::Plane { n, .. } if dot(n, d).abs() > 1.0 - ANG) {
                for p in &f.verts {
                    h0 = h0.min(dot(*p, d));
                    h1 = h1.max(dot(*p, d));
                }
            }
        }
        (h1 - s1).abs() < TOL || (h0 - s0).abs() < TOL
    };
    // (in a several-sided part, the direction whose floors all face one way: two walls facing
    // each other across a slot are walls, not floors)
    let one_way = |d: V3| -> bool {
        let signs: Vec<f64> = comp.iter().filter_map(|&i| b.faces[i].plane_normal()).filter(|(_, nn)| dot(*nn, d).abs() > 1.0 - ANG).map(|(_, nn)| dot(nn, d).signum()).collect();
        signs.windows(2).all(|w| w[0] == w[1])
    };
    let hull = matches!(stock, Stock::Hull { .. });
    let d = ok.iter().copied().find(|&d| (!hull || one_way(d)) && opens(d)).or(ok.first().copied()).ok_or_else(|| format!("{} that isn't straight-walled", what()))?;
    let (s0, s1, d) = match stock {
        Stock::Box { min, max, e } => {
            let k = (0..3).find(|&k| dot(d, e[k]).abs() > 1.0 - ANG).ok_or_else(|| format!("{} at an angle to the stock", what()))?;
            (min[k], max[k], e[k])
        }
        // milled into a turned part's side: square to its axis, from its largest diameter
        // cut along a turned part's axis, into an end face: between its ends
        Stock::Turned { d: ta, .. } if dot(d, *ta).abs() > 1.0 - ANG => {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for f in &b.faces {
                for p in &f.verts {
                    lo = lo.min(dot(*p, d));
                    hi = hi.max(dot(*p, d));
                }
            }
            (lo, hi, d)
        }
        Stock::Turned { f: tf, d: ta, ents: tents, .. } => {
            if dot(d, *ta).abs() > ANG {
                return Err(format!("{} in a turned part", what()));
            }
            let big = tents
                .iter()
                .map(|e| match e {
                    Ent::Line(a, b) => a[1].max(b[1]),
                    Ent::Arc { s, e, m } => s[1].max(e[1]).max(m[1]),
                    Ent::Circle { c, r } => c[1] + r,
                    Ent::Ellipse { c, u, rb } => c[1] + u[0].hypot(u[1]).max(*rb),
                    Ent::Spline { p, .. } => p.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
                })
                .fold(0.0, f64::max);
            let c = dot(*tf, d);
            (c - big, c + big, d)
        }
        // (a several-sided part's: the stock's extent along d through the recess's middle)
        Stock::Hull { views } => {
            let pts: Vec<V3> = comp.iter().flat_map(|&i| b.faces[i].verts.iter().copied()).collect();
            if pts.is_empty() {
                return Err(format!("{} without corners", what()));
            }
            let c = mul(pts.iter().fold([0.0; 3], |m, p| add(m, *p)), 1.0 / pts.len() as f64);
            let l = Line::of(c, d);
            let span = hull_span(views, &l, l.t(c));
            // (the line's parameter is along l.d, which may point either way along d)
            let (mut a0, mut a1) = match span {
                Some(sp) => {
                    let (x0, x1) = (dot(add(l.f, mul(l.d, sp.0)), d), dot(add(l.f, mul(l.d, sp.1)), d));
                    (x0.min(x1), x0.max(x1))
                }
                // (the middle in the open, a recess's walls round empty space: the part's own extent)
                None => {
                    let bb = b.bbox;
                    let ts: Vec<f64> = (0..8).map(|k| dot([bb[if k & 1 == 0 { 0 } else { 3 }], bb[if k & 2 == 0 { 1 } else { 4 }], bb[if k & 4 == 0 { 2 } else { 5 }]], d)).collect();
                    (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                }
            };
            // (the walls' end where just past it is outside the stock: the side it opens on,
            // as a block's pocket opens at the block's face)
            let (mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in comp {
                let f = &b.faces[i];
                if !matches!(f.surf, Surf::Plane { n, .. } if dot(n, d).abs() > 1.0 - ANG) {
                    for p in f.verts.iter().chain(f.tris.iter().flat_map(|t| t.iter())) {
                        w0 = w0.min(dot(*p, d));
                        w1 = w1.max(dot(*p, d));
                    }
                }
            }
            // (a recess with a floor opens the way the floor faces)
            let floor_up = comp.iter().filter_map(|&i| b.faces[i].plane_normal()).find(|(_, nn)| dot(*nn, d).abs() > 1.0 - ANG).map(|(_, nn)| dot(nn, d).signum());
            if let (Some(up), true) = (floor_up, w0.is_finite()) {
                if up > 0.0 {
                    a1 = w1;
                    a0 = a0.min(w0 - 1.0);
                } else {
                    a0 = w0;
                    a1 = a1.max(w1 + 1.0);
                }
            } else if w0.is_finite() {
                let at = |h: f64| add(c, mul(d, h - dot(c, d)));
                if !hull_contains(views, at(w1 + 0.05)) {
                    a1 = w1;
                }
                if !hull_contains(views, at(w0 - 0.05)) {
                    a0 = w0;
                }
            }
            if !(a0.is_finite() && a1.is_finite()) {
                return Err(format!("{} outside the stock", what()));
            }
            (a0, a1, d)
        }
        Stock::Plate { .. } => return Err(format!("{} in a plate", what())),
        Stock::Coil { .. } | Stock::Bent { .. } => return Err(format!("{} in a coil or bent rod", what())),
        Stock::TwoWay { .. } | Stock::CutExtrusion { .. } | Stock::Compound { .. } => return Err(format!("{} in a two-way part", what())),
    };
    // (one cut along the axis opens at an end face, as into a block's)
    let turned_axis = match stock {
        Stock::Turned { f: tf, d: ta, .. } if dot(d, *ta).abs() <= 1.0 - ANG => Some(Line::of(*tf, *ta)),
        _ => None,
    };

    // Height range of the walls, to find the open side.
    let (mut h0, mut h1) = (f64::INFINITY, f64::NEG_INFINITY);
    for &i in comp {
        let f = &b.faces[i];
        let is_floor = matches!(f.surf, Surf::Plane { n, .. } if dot(n, d).abs() > 1.0 - ANG);
        if !is_floor {
            for p in &f.verts {
                h0 = h0.min(dot(*p, d));
                h1 = h1.max(dot(*p, d));
            }
        }
    }
    // (in a turned part: the side its corners on the outside diameter lie on)
    let side = turned_axis.map(|axis| {
        let on_out = |p: V3| b.faces.iter().any(|g| matches!(g.surf, Surf::Cyl { o, a, r } if !g.reversed && Line::of(o, a).same(&axis) && (axis.dist(p) - r).abs() < TOL));
        let s: Vec<f64> = comp.iter().flat_map(|&i| b.faces[i].verts.iter()).filter(|p| on_out(**p)).map(|p| dot(sub(*p, axis.f), d)).collect();
        if !s.is_empty() && s.iter().all(|x| *x > TOL) {
            1.0
        } else if !s.is_empty() && s.iter().all(|x| *x < -TOL) {
            -1.0
        } else {
            0.0
        }
    });
    // (a pad standing on a face across a turned part's axis, opening onto neither end: its top
    // the one flat, its walls running down to the face it stands on. Joined, not cut)
    let pad: Option<(f64, f64)> = match stock {
        Stock::Turned { .. } if turned_axis.is_none() && (h1 - s1).abs() >= TOL && (h0 - s0).abs() >= TOL => {
            let tops: Vec<(V3, V3)> = comp.iter().filter_map(|&i| b.faces[i].plane_normal()).filter(|(_, nn)| dot(*nn, d).abs() > 1.0 - ANG).collect();
            match tops.as_slice() {
                [(o, nn)] => {
                    let tp = dot(*o, d);
                    let tq = if (tp - h0).abs() < TOL { h1 } else if (tp - h1).abs() < TOL { h0 } else { f64::NAN };
                    let up = dot(*nn, d).signum();
                    (tq.is_finite() && up * (tp - tq) > TOL).then_some((up, tq))
                }
                _ => None,
            }
        }
        _ => None,
    };
    let up = if let Some(sd) = side {
        if sd == 0.0 {
            return Err(format!("{} that doesn't open onto the outside", what()));
        }
        sd
    } else if (h1 - s1).abs() < TOL {
        1.0
    } else if (h0 - s0).abs() < TOL {
        -1.0
    } else if let Some((u, _)) = pad {
        u
    } else {
        return Err(format!("{} that doesn't open onto the outside", what()));
    };
    let nrm = mul(d, up);
    let top = if up > 0.0 { s1 } else { -s0 }; // along nrm
    let bottom = if up > 0.0 { s0 } else { -s1 };

    // Floors: all at one height, facing the opening.
    let mut floor: Option<f64> = None;
    for &i in comp {
        if let Some((o, nn)) = b.faces[i].plane_normal() {
            if dot(nn, d).abs() > 1.0 - ANG {
                if dot(nn, nrm) < 0.0 {
                    return Err(format!("{} with an overhang", what()));
                }
                let h = dot(o, nrm);
                match floor {
                    Some(f) if (f - h).abs() > TOL => return Err(format!("{} with floors at two depths", what())),
                    _ => floor = Some(h),
                }
            }
        }
    }
    // (none: through; in a turned part only on to where its walls end, as through one wall of a tube)
    let floor_h = floor.unwrap_or(if turned_axis.is_some() { (if up > 0.0 { h0 } else { -h1 }) - 0.2 } else { bottom - 1.0 });

    // A 2D frame on the opening, normal nrm: x, y = nrm x x.
    let helper = if nrm[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let x = unit(cross(helper, nrm));
    let y = cross(nrm, x);
    let p2 = |p: V3| [dot(p, x), dot(p, y)];

    let mut ents: Vec<Ent> = Vec::new();
    let mut wall_normals: Vec<([f64; 2], [f64; 2])> = Vec::new(); // a point on a wall, its 2D normal into the recess
    for &i in comp {
        let f = &b.faces[i];
        match f.surf {
            Surf::Plane { n, .. } if dot(n, d).abs() < ANG => {
                let (_, nn) = f.plane_normal().unwrap();
                let t = cross(nrm, nn);
                let t2 = p2(add(t, [0.0; 3]));
                // (foot: only its corners deepest in the recess)
                let deep = f.verts.iter().map(|p| dot(*p, nrm)).fold(f64::INFINITY, f64::min);
                let pts: Vec<[f64; 2]> = f.verts.iter().filter(|p| !foot || dot(**p, nrm) < deep + TOL).map(|p| p2(*p)).collect();
                if pts.is_empty() {
                    return Err(format!("{}: a wall without corners", what()));
                }
                let s = |q: [f64; 2]| q[0] * t2[0] + q[1] * t2[1];
                let a = pts.iter().copied().min_by(|p, q| s(*p).total_cmp(&s(*q))).unwrap();
                let bq = pts.iter().copied().max_by(|p, q| s(*p).total_cmp(&s(*q))).unwrap();
                // project both ends onto the wall's line
                let o2 = pts[0];
                let n2 = p2(nn);
                let on_line = |q: [f64; 2]| {
                    let k = (q[0] - o2[0]) * n2[0] + (q[1] - o2[1]) * n2[1];
                    [q[0] - k * n2[0], q[1] - k * n2[1]]
                };
                let (a, bq) = (on_line(a), on_line(bq));
                if (s(bq) - s(a)).abs() < TOL {
                    return Err(format!("{}: a wall of no length", what()));
                }
                ents.push(Ent::Line(a, bq));
                wall_normals.push(([(a[0] + bq[0]) / 2.0, (a[1] + bq[1]) / 2.0], n2));
            }
            Surf::Plane { .. } => {}
            Surf::Cyl { o, r, .. } => {
                let c = p2(o);
                let mut angs: Vec<f64> = f.verts.iter().map(|p| angle(c, p2(*p))).collect();
                if f.sweep > 2.0 * PI - 0.05 || angs.len() < 2 {
                    ents.push(Ent::Circle { c, r });
                    continue;
                }
                angs.sort_by(|a, b| a.total_cmp(b));
                angs.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
                // the arc covers every corner: it leaves out the widest gap between them, or
                // the one as wide as the face's measured sweep leaves (a hole met by slots
                // has wide gaps between its corners on the face's own side too)
                let gaps: Vec<(f64, usize)> = std::iter::once((angs[0] + 2.0 * PI - angs[angs.len() - 1], angs.len() - 1)).chain((0..angs.len() - 1).map(|w| (angs[w + 1] - angs[w], w))).collect();
                let mut gap = gaps.iter().copied().fold((f64::NEG_INFINITY, 0), |m, g| if g.0 > m.0 { g } else { m });
                if f.sweep > 0.0 && f.sweep < 2.0 * PI - 0.05 {
                    let want = 2.0 * PI - f.sweep;
                    let fits: Vec<(f64, usize)> = gaps.iter().copied().filter(|g| (g.0 - want).abs() < 0.05).collect();
                    if fits.len() == 1 {
                        gap = fits[0];
                    } else if f.sweep > PI + 0.1 {
                        // (several gaps that wide: the arc's middle lies the way its face's
                        // centre is from the axis)
                        let fc = p2(f.centre());
                        let (vx, vy) = (fc[0] - c[0], fc[1] - c[1]);
                        let mid_of = |g: &(f64, usize)| {
                            let st = angs[(g.1 + 1) % angs.len()];
                            st + (2.0 * PI - g.0) / 2.0
                        };
                        if let Some(g) = gaps.iter().filter(|g| g.0 >= want - 0.05).max_by(|x, y| {
                            let (mx, my) = (mid_of(x), mid_of(y));
                            (mx.cos() * vx + mx.sin() * vy).total_cmp(&(my.cos() * vx + my.sin() * vy))
                        }) {
                            gap = *g;
                        }
                    }
                }
                let start = angs[(gap.1 + 1) % angs.len()];
                let end = angs[gap.1];
                let span = (end - start).rem_euclid(2.0 * PI);
                let mut mid = start + span / 2.0;
                let pt = |a: f64| [c[0] + r * a.cos(), c[1] + r * a.sin()];
                // (a half round's two ends leave equal gaps either way: it lies on the side of
                // its own middle)
                if (span - PI).abs() < 0.05 {
                    let fc = p2(f.centre());
                    let m = pt(mid);
                    if (fc[0] - c[0]) * (m[0] - c[0]) + (fc[1] - c[1]) * (m[1] - c[1]) < 0.0 {
                        mid += PI;
                    }
                }
                ents.push(Ent::Arc { s: pt(start), e: pt(end), m: pt(mid) });
                // an inside corner's wall faces its centre
                let mid_p = pt(mid);
                let inward = if b.faces[i].reversed { [c[0] - mid_p[0], c[1] - mid_p[1]] } else { [mid_p[0] - c[0], mid_p[1] - c[1]] };
                let l = (inward[0].hypot(inward[1])).max(1e-12);
                wall_normals.push((mid_p, [inward[0] / l, inward[1] / l]));
            }
            _ => {}
        }
    }

    // (pieces of one cylinder wall, split where a hole crosses it: an arc lying within
    // another on the same circle is left out)
    {
        let on_arc = |c: [f64; 2], st: f64, span: f64, p: [f64; 2]| ((p[1] - c[1]).atan2(p[0] - c[0]) - st).rem_euclid(2.0 * PI) <= span + 1e-4;
        let arc_of = |e: &Ent| -> Option<([f64; 2], f64, f64, f64)> {
            let Ent::Arc { s, e, m } = e else { return None };
            let (c, r) = circle3(*s, *m, *e)?;
            let a0 = angle(c, *s);
            let (am, a1) = (angle(c, *m), angle(c, *e));
            // counterclockwise from s to e through m, or the other way
            let ccw = (am - a0).rem_euclid(2.0 * PI) < (a1 - a0).rem_euclid(2.0 * PI);
            Some(if ccw { (c, r, a0, (a1 - a0).rem_euclid(2.0 * PI)) } else { (c, r, a1, (a0 - a1).rem_euclid(2.0 * PI)) })
        };
        let arcs: Vec<Option<([f64; 2], f64, f64, f64)>> = ents.iter().map(arc_of).collect();
        let mut drop = vec![false; ents.len()];
        for i in 0..ents.len() {
            let Some((ci, ri, si, spi)) = arcs[i] else { continue };
            for j in 0..ents.len() {
                let Some((cj, rj, sj, spj)) = arcs[j] else { continue };
                if i == j || drop[j] || (ci[0] - cj[0]).hypot(ci[1] - cj[1]) > TOL || (ri - rj).abs() > TOL || spj < spi {
                    continue;
                }
                let ends = [[ci[0] + ri * si.cos(), ci[1] + ri * si.sin()], [ci[0] + ri * (si + spi).cos(), ci[1] + ri * (si + spi).sin()]];
                if spj > spi + 1e-6 && ends.iter().all(|p| on_arc(cj, sj, spj, *p)) {
                    drop[i] = true;
                    break;
                }
            }
        }
        let mut k = 0;
        ents.retain(|_| {
            k += 1;
            !drop[k - 1]
        });
    }

    // A recess open at the side (a rebate or step along an edge): its walls end on the
    // stock's sides. The outline runs on round outside the stock, on the recess's side.
    {
        let mut free: Vec<[f64; 2]> = Vec::new();
        let all: Vec<[f64; 2]> = ents.iter().filter_map(ends_of).flat_map(|(a, b)| [a, b]).collect();
        for (i, p) in all.iter().enumerate() {
            if !all.iter().enumerate().any(|(j, q)| j != i && (p[0] - q[0]).hypot(p[1] - q[1]) < 0.002) {
                free.push(*p);
            }
        }
        if let (2, Stock::Box { min, max, e }) = (free.len(), stock) {
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for k in 0..8 {
                let q = [if k & 1 == 0 { min[0] } else { max[0] }, if k & 2 == 0 { min[1] } else { max[1] }, if k & 4 == 0 { min[2] } else { max[2] }];
                let p = p2(from_frame(e, q));
                for m in 0..2 {
                    lo[m] = lo[m].min(p[m]);
                    hi[m] = hi[m].max(p[m]);
                }
            }
            let mg = 1.0;
            // a free end on a side of the stock: out past it, square to that side
            let out = |p: [f64; 2]| -> Option<[f64; 2]> {
                if (p[0] - lo[0]).abs() < TOL { Some([lo[0] - mg, p[1]]) }
                else if (p[0] - hi[0]).abs() < TOL { Some([hi[0] + mg, p[1]]) }
                else if (p[1] - lo[1]).abs() < TOL { Some([p[0], lo[1] - mg]) }
                else if (p[1] - hi[1]).abs() < TOL { Some([p[0], hi[1] + mg]) }
                else { None }
            };
            if let (Some(a), Some(z)) = (out(free[0]), out(free[1])) {
                // the corners of the grown box in order round it, and where along that loop a point lies
                let cs = [[lo[0] - mg, lo[1] - mg], [hi[0] + mg, lo[1] - mg], [hi[0] + mg, hi[1] + mg], [lo[0] - mg, hi[1] + mg]];
                let (w, h) = (hi[0] - lo[0] + 2.0 * mg, hi[1] - lo[1] + 2.0 * mg);
                let pos = |p: [f64; 2]| -> f64 {
                    if (p[1] - cs[0][1]).abs() < 1e-9 { p[0] - cs[0][0] }
                    else if (p[0] - cs[1][0]).abs() < 1e-9 { w + p[1] - cs[1][1] }
                    else if (p[1] - cs[2][1]).abs() < 1e-9 { w + h + cs[2][0] - p[0] }
                    else { 2.0 * w + h + cs[3][1] - p[1] }
                };
                let path = |from: [f64; 2], to: [f64; 2], fwd: bool| -> Vec<[f64; 2]> {
                    let per = 2.0 * (w + h);
                    let (s, t) = (pos(from), pos(to));
                    let span = if fwd { (t - s).rem_euclid(per) } else { (s - t).rem_euclid(per) };
                    let cpos = [0.0, w, w + h, 2.0 * w + h];
                    let mut mid: Vec<(f64, usize)> = (0..4).map(|k| (if fwd { (cpos[k] - s).rem_euclid(per) } else { (s - cpos[k]).rem_euclid(per) }, k)).filter(|x| x.0 > 1e-9 && x.0 < span - 1e-9).collect();
                    mid.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut v = vec![from];
                    v.extend(mid.iter().map(|x| cs[x.1]));
                    v.push(to);
                    v
                };
                // the recess side: a little way off a wall, into the recess
                let probe = wall_normals.first().map(|(p, n)| [p[0] + n[0] * 1e-3, p[1] + n[1] * 1e-3]);
                let mut best: Option<Vec<Ent>> = None;
                for fwd in [true, false] {
                    let mut extra = vec![Ent::Line(free[0], a)];
                    let pts = path(a, z, fwd);
                    for k in 0..pts.len() - 1 {
                        extra.push(Ent::Line(pts[k], pts[k + 1]));
                    }
                    extra.push(Ent::Line(z, free[1]));
                    let mut trial = ents.clone();
                    trial.extend(extra.iter().cloned());
                    if probe.is_some_and(|q| inside(&trial, q)) {
                        best = Some(extra);
                        break;
                    }
                }
                if let Some(extra) = best {
                    ents.extend(extra);
                }
            }
        }
    }

    // (an outline left open where it meets a bore or a deeper pocket: each free end joined
    // to the nearest free end of another wall)
    if chords {
        let mut free: Vec<([f64; 2], usize)> = Vec::new();
        for (k, e) in ents.iter().enumerate() {
            if let Some((a, z)) = ends_of(e) {
                for p in [a, z] {
                    let met = ents.iter().enumerate().any(|(j, f)| j != k && ends_of(f).is_some_and(|(c, d)| [c, d].iter().any(|q| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.002)));
                    if !met {
                        free.push((p, k));
                    }
                }
            }
        }
        let mut joined = vec![false; free.len()];
        for i in 0..free.len() {
            if joined[i] {
                continue;
            }
            let near = (0..free.len())
                .filter(|&j| j != i && !joined[j] && free[j].1 != free[i].1)
                .min_by(|&a, &c| {
                    let da = (free[a].0[0] - free[i].0[0]).hypot(free[a].0[1] - free[i].0[1]);
                    let dc = (free[c].0[0] - free[i].0[0]).hypot(free[c].0[1] - free[i].0[1]);
                    da.total_cmp(&dc)
                });
            if let Some(j) = near {
                joined[i] = true;
                joined[j] = true;
                ents.push(Ent::Line(free[i].0, free[j].0));
            }
        }
    }
    // (walls stopping short of each other where a round is left off to fillet afterwards, a
    // pocket's corners: carried on to the corner they meet at)
    if let Ok(c) = close(ents.clone(), "a recess") {
        ents = c;
    }
    // (a step in a several-sided part, open on its other sides (a notch in an inside corner):
    // its two free ends run on out past the part the way its walls face, and across)
    if let Stock::Hull { .. } = stock {
        // (walls stopping short of each other at a rounded inside corner, filleted afterwards:
        // carried on to the corner they meet at)
        loop {
            let ends: Vec<(usize, usize, [f64; 2])> = ents.iter().enumerate().filter_map(|(k, e)| ends_of(e).map(|(a, c)| (k, a, c))).flat_map(|(k, a, c)| [(k, 0, a), (k, 1, c)]).collect();
            let is_free = |p: [f64; 2]| ends.iter().filter(|q| (p[0] - q.2[0]).hypot(p[1] - q.2[1]) < 0.002).count() == 1;
            let free: Vec<(usize, usize, [f64; 2])> = ends.iter().copied().filter(|e| is_free(e.2)).collect();
            let mut joined = false;
            'pairs: for x in 0..free.len() {
                for y in (x + 1)..free.len() {
                    let (a, b2) = (free[x], free[y]);
                    let gap = (a.2[0] - b2.2[0]).hypot(a.2[1] - b2.2[1]);
                    if a.0 == b2.0 || gap > 5.0 {
                        continue;
                    }
                    let mid = [(a.2[0] + b2.2[0]) / 2.0, (a.2[1] + b2.2[1]) / 2.0];
                    if let Some(p) = meet(&ents[a.0], &ents[b2.0], mid) {
                        if (p[0] - mid[0]).hypot(p[1] - mid[1]) < gap.max(1.0) * 2.0 {
                            for (k, side) in [(a.0, a.1), (b2.0, b2.1)] {
                                match &mut ents[k] {
                                    Ent::Line(s0, s1) => {
                                        if side == 0 { *s0 = p } else { *s1 = p }
                                    }
                                    Ent::Arc { s: s0, e: s1, .. } => {
                                        if side == 0 { *s0 = p } else { *s1 = p }
                                    }
                                    _ => {}
                                }
                            }
                            joined = true;
                            break 'pairs;
                        }
                    }
                }
            }
            if !joined {
                break;
            }
        }
        let ends: Vec<[f64; 2]> = ents.iter().filter_map(ends_of).flat_map(|(a, c)| [a, c]).collect();
        let free: Vec<[f64; 2]> = ends.iter().copied().filter(|p| ends.iter().filter(|q| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.002).count() == 1).collect();
        if free.len() == 2 && !wall_normals.is_empty() {
            let sum = wall_normals.iter().fold([0.0, 0.0], |m, (_, n)| [m[0] + n[0], m[1] + n[1]]);
            let l = sum[0].hypot(sum[1]);
            if l > 1e-6 {
                let nv = [sum[0] / l, sum[1] / l];
                let bb = b.bbox;
                let far = ((bb[3] - bb[0]).powi(2) + (bb[4] - bb[1]).powi(2) + (bb[5] - bb[2]).powi(2)).sqrt() * 2.0 + 10.0;
                let (pa, pb) = (free[0], free[1]);
                let (qa, qb) = ([pa[0] + nv[0] * far, pa[1] + nv[1] * far], [pb[0] + nv[0] * far, pb[1] + nv[1] * far]);
                ents.push(Ent::Line(pa, qa));
                ents.push(Ent::Line(qa, qb));
                ents.push(Ent::Line(qb, pb));
            }
        } else if free.len() == 4 && ents.len() == 2 && ents.iter().all(|e| matches!(e, Ent::Line(..))) {
            // (a slot open at both ends: its two walls run on out past the part both ways, and
            // are closed across there)
            let bb = b.bbox;
            let far = ((bb[3] - bb[0]).powi(2) + (bb[4] - bb[1]).powi(2) + (bb[5] - bb[2]).powi(2)).sqrt() * 2.0 + 10.0;
            if let (Ent::Line(a0, a1), Ent::Line(b0, b1)) = (ents[0].clone(), ents[1].clone()) {
                let dir = |p: [f64; 2], q: [f64; 2]| {
                    let l = (q[0] - p[0]).hypot(q[1] - p[1]).max(1e-12);
                    [(q[0] - p[0]) / l, (q[1] - p[1]) / l]
                };
                let (da, db) = (dir(a0, a1), dir(b0, b1));
                if (da[0] * db[1] - da[1] * db[0]).abs() < 1e-6 {
                    // both along da: each from far back to far on
                    let ext = |p: [f64; 2], q: [f64; 2]| {
                        let s = |x: [f64; 2]| x[0] * da[0] + x[1] * da[1];
                        let (lo, hi) = if s(p) < s(q) { (p, q) } else { (q, p) };
                        ([lo[0] - da[0] * far, lo[1] - da[1] * far], [hi[0] + da[0] * far, hi[1] + da[1] * far])
                    };
                    let (pa, qa) = ext(a0, a1);
                    let (pb, qb) = ext(b0, b1);
                    ents = vec![Ent::Line(pa, qa), Ent::Line(qa, qb), Ent::Line(qb, pb), Ent::Line(pb, pa)];
                }
            }
        }
    }
    // (a several-sided part's recess whose flat walls run on past each other, a wedge beside a
    // gusset bounded by the legs' faces and the slope: what lies on the inside of every wall,
    // clipped from a square bigger than the part)
    if let Stock::Hull { .. } = stock {
        let ends: Vec<[f64; 2]> = ents.iter().filter_map(ends_of).flat_map(|(a, c)| [a, c]).collect();
        let open = ends.iter().any(|p| ends.iter().filter(|q| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.002).count() != 2);
        let flat = ents.iter().all(|e| matches!(e, Ent::Line(..))) && wall_normals.len() == ents.len() && ents.len() >= 2;
        if open && flat {
            let bb = b.bbox;
            let far = ((bb[3] - bb[0]).powi(2) + (bb[4] - bb[1]).powi(2) + (bb[5] - bb[2]).powi(2)).sqrt() * 2.0 + 10.0;
            let c0 = wall_normals.iter().fold([0.0, 0.0], |m, (p, _)| [m[0] + p[0], m[1] + p[1]]);
            let c0 = [c0[0] / wall_normals.len() as f64, c0[1] / wall_normals.len() as f64];
            let mut poly: Vec<[f64; 2]> = vec![[c0[0] - far, c0[1] - far], [c0[0] + far, c0[1] - far], [c0[0] + far, c0[1] + far], [c0[0] - far, c0[1] + far]];
            for (p, n) in &wall_normals {
                // keep what lies on the wall's inside: (q - p) . n >= 0
                let side = |q: [f64; 2]| (q[0] - p[0]) * n[0] + (q[1] - p[1]) * n[1];
                let mut out: Vec<[f64; 2]> = Vec::new();
                for k in 0..poly.len() {
                    let (a, c) = (poly[k], poly[(k + 1) % poly.len()]);
                    let (sa, sc) = (side(a), side(c));
                    if sa >= 0.0 {
                        out.push(a);
                    }
                    if (sa >= 0.0) != (sc >= 0.0) {
                        let t = sa / (sa - sc);
                        out.push([a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t]);
                    }
                }
                poly = out;
                if poly.len() < 3 {
                    break;
                }
            }
            if poly.len() >= 3 {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  recess outline from its walls' insides: {} corners", poly.len());
                }
                ents = (0..poly.len()).map(|k| Ent::Line(poly[k], poly[(k + 1) % poly.len()])).collect();
            }
        }
    }
    // Close the outline: snap ends that meet, and every end must meet exactly one other.
    let mut ends: Vec<[f64; 2]> = Vec::new();
    for e in &ents {
        match e {
            Ent::Line(a, b) => {
                ends.push(*a);
                ends.push(*b);
            }
            Ent::Arc { s, e, .. } => {
                ends.push(*s);
                ends.push(*e);
            }
            Ent::Circle { .. } | Ent::Ellipse { .. } | Ent::Spline { .. } => {}
        }
    }
    let mut snapped = ends.clone();
    for i in 0..ends.len() {
        let near: Vec<usize> = (0..ends.len()).filter(|&j| j != i && (ends[i][0] - ends[j][0]).hypot(ends[i][1] - ends[j][1]) < 0.002).collect();
        if near.len() != 1 {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  open outline at {:?}: {:?}", ends[i], ents);
            }
            return Err(format!("{} whose outline doesn't close", what()));
        }
        let j = near[0];
        snapped[i] = [(ends[i][0] + ends[j][0]) / 2.0, (ends[i][1] + ends[j][1]) / 2.0];
    }
    let mut k = 0;
    for e in ents.iter_mut() {
        match e {
            Ent::Line(a, b) => {
                *a = snapped[k];
                *b = snapped[k + 1];
                k += 2;
            }
            Ent::Arc { s, e, .. } => {
                *s = snapped[k];
                *e = snapped[k + 1];
                k += 2;
            }
            Ent::Circle { .. } | Ent::Ellipse { .. } | Ent::Spline { .. } => {}
        }
    }

    // Recess (walls face into the outline) or boss (walls face out of it)?
    let poly: Vec<[f64; 2]> = {
        let mut p = Vec::new();
        for e in &ents {
            match e {
                Ent::Line(a, b) => {
                    p.push(*a);
                    p.push(*b);
                }
                Ent::Arc { s, e, m } => {
                    p.push(*s);
                    p.push(*m);
                    p.push(*e);
                }
                Ent::Circle { .. } | Ent::Ellipse { .. } | Ent::Spline { .. } => {}
            }
        }
        p
    };
    if let Some((_, tq)) = pad {
        // the sketch on the pad's top, run down past the face it stands on into the part
        let height = floor_h - dot(mul(d, tq), nrm);
        let into = (0.5 * height).min(0.5);
        return Ok(Pocket { origin: mul(nrm, floor_h), x, y, ents, depth: height + into, boss: false, raise: true });
    }
    let boss = match wall_normals.first() {
        Some((p, nv)) if poly.len() >= 3 => !inside(&ents, [p[0] + nv[0] * 0.01, p[1] + nv[1] * 0.01]),
        Some(_) => !matches!(ents.first(), Some(Ent::Circle { .. })) || comp.iter().any(|&i| !b.faces[i].reversed && matches!(b.faces[i].surf, Surf::Cyl { .. })),
        None => return Err(format!("{} with no walls", what())),
    };
    if boss {
        // the material removed round a boss runs out to the stock's edge, past it
        // (a several-sided part's: the part's own box)
        let (bmin, bmax, be): (V3, V3, [V3; 3]) = match stock {
            Stock::Box { min, max, e } => (*min, *max, *e),
            Stock::Hull { .. } => ([b.bbox[0], b.bbox[1], b.bbox[2]], [b.bbox[3], b.bbox[4], b.bbox[5]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            _ => return Err(format!("{}: a boss on a round bar", what())),
        };
        let corners = [bmin, bmax];
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for cx in 0..2 {
            for cy in 0..2 {
                for cz in 0..2 {
                    let q = p2(from_frame(&be, [corners[cx][0], corners[cy][1], corners[cz][2]]));
                    for t in 0..2 {
                        lo[t] = lo[t].min(q[t]);
                        hi[t] = hi[t].max(q[t]);
                    }
                }
            }
        }
        let (lo, hi) = ([lo[0] - 1.0, lo[1] - 1.0], [hi[0] + 1.0, hi[1] + 1.0]);
        ents.push(Ent::Line(lo, [hi[0], lo[1]]));
        ents.push(Ent::Line([hi[0], lo[1]], hi));
        ents.push(Ent::Line(hi, [lo[0], hi[1]]));
        ents.push(Ent::Line([lo[0], hi[1]], lo));
    }

    // The sketch lies 1 mm outside the stock; the cut runs down to the floor.
    let origin = mul(nrm, top + 1.0);
    Ok(Pocket { origin, x, y, ents, depth: top + 1.0 - floor_h, boss, raise: false })
}

/// Is a point inside the closed outline (lines and arcs)? Even-odd on a polygon that
/// follows the arcs closely.
/// An outline's closed loops: the indices of each loop's pieces, and whether it bounds
/// material from outside (not a hole in another loop).
fn loops_of(ents: &[Ent]) -> Vec<(Vec<usize>, bool)> {
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4;
    let mut l: Vec<usize> = (0..ents.len()).collect();
    fn find(l: &[usize], mut i: usize) -> usize {
        while l[i] != i {
            i = l[i];
        }
        i
    }
    for i in 0..ents.len() {
        for j in i + 1..ents.len() {
            if let (Some((a, b)), Some((c, e))) = (ends_of(&ents[i]), ends_of(&ents[j])) {
                if near(a, c) || near(a, e) || near(b, c) || near(b, e) {
                    let (x, y) = (find(&l, i), find(&l, j));
                    l[x] = y;
                }
            }
        }
    }
    let mut roots: Vec<usize> = (0..ents.len()).map(|i| find(&l, i)).collect();
    roots.sort();
    roots.dedup();
    roots
        .iter()
        .map(|&r| {
            let mine: Vec<usize> = (0..ents.len()).filter(|&i| find(&l, i) == r).collect();
            let others: Vec<Ent> = (0..ents.len()).filter(|&j| find(&l, j) != r).map(|j| ents[j].clone()).collect();
            // (a few points round the loop, each nudged by an odd amount, so that no ray runs
            // along another loop's edge or through its corner: the most of them decide)
            let pts: Vec<[f64; 2]> = mine
                .iter()
                .take(3)
                .map(|&i| match &ents[i] {
                    Ent::Line(a, b) => [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0],
                    Ent::Arc { m, .. } => *m,
                    Ent::Circle { c, r } => [c[0] + r * 0.6, c[1] + r * 0.8],
                    Ent::Ellipse { c, u, rb } => {
                        let l = u[0].hypot(u[1]);
                        [c[0] + u[0] * 0.6 - u[1] / l * rb * 0.8, c[1] + u[1] * 0.6 + u[0] / l * rb * 0.8]
                    }
                    sp @ Ent::Spline { .. } => {
                        let q = spl_poly(sp);
                        q[q.len() / 2]
                    }
                })
                .map(|p| [p[0] + 1.37e-6, p[1] + 2.91e-6])
                .collect();
            let ins = pts.iter().filter(|p| inside(&others, **p)).count();
            let outer = 2 * ins < pts.len();
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  loop of {} pieces at {:?}: {} of {} points inside the others", mine.len(), pts.first(), ins, pts.len());
            }
            (mine, outer)
        })
        .collect()
}

/// How many separate pieces an outline makes: its closed loops that aren't holes in another.
fn pieces(ents: &[Ent]) -> usize {
    loops_of(ents).iter().filter(|l| l.1).count()
}

/// The draft of each loop of a sloped layer, in degrees as SolidCraft's taper reads it for
/// that loop's own region (positive: larger at the far end along d): the outer loops'
/// material, the holes' cut.
fn loop_tapers(ents: &[Ent], nd: &[f64]) -> Result<Vec<(Vec<usize>, bool, f64)>, String> {
    let mut out = Vec::new();
    for (idx, outer) in loops_of(ents) {
        let v = nd[idx[0]];
        if idx.iter().any(|&i| (nd[i] - v).abs() > 1e-4) {
            return Err("a plate layer whose walls slope at different angles".into());
        }
        let sgn = if outer { -1.0 } else { 1.0 };
        out.push((idx, outer, (sgn * v).clamp(-1.0, 1.0).asin().to_degrees()));
    }
    Ok(out)
}

fn inside(ents: &[Ent], p: [f64; 2]) -> bool {
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for e in ents {
        match e {
            Ent::Line(a, b) => segs.push((*a, *b)),
            Ent::Arc { s, e, m } => {
                // circle through s, m, e
                let (ax, ay, bx, by, cx, cy) = (s[0], s[1], m[0], m[1], e[0], e[1]);
                let dd = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
                if dd.abs() < 1e-12 {
                    segs.push((*s, *e));
                    continue;
                }
                let ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / dd;
                let uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / dd;
                let c = [ux, uy];
                let r = (ax - ux).hypot(ay - uy);
                let a0 = angle(c, *s);
                let am = angle(c, *m);
                let a1 = angle(c, *e);
                let ccw = (am - a0).rem_euclid(2.0 * PI) < (a1 - a0).rem_euclid(2.0 * PI);
                let span = if ccw { (a1 - a0).rem_euclid(2.0 * PI) } else { -(a0 - a1).rem_euclid(2.0 * PI) };
                let steps = 64;
                let mut prev = *s;
                for k in 1..=steps {
                    let a = a0 + span * k as f64 / steps as f64;
                    let q = [ux + r * a.cos(), uy + r * a.sin()];
                    segs.push((prev, q));
                    prev = q;
                }
            }
            Ent::Ellipse { c, u, rb } => {
                let l = u[0].hypot(u[1]);
                let v = [-u[1] / l * rb, u[0] / l * rb];
                let at = |t: f64| [c[0] + u[0] * t.cos() + v[0] * t.sin(), c[1] + u[1] * t.cos() + v[1] * t.sin()];
                let steps = 64;
                for k in 0..steps {
                    segs.push((at(2.0 * PI * k as f64 / steps as f64), at(2.0 * PI * (k + 1) as f64 / steps as f64)));
                }
            }
            sp @ Ent::Spline { .. } => {
                for q in spl_poly(sp).windows(2) {
                    segs.push((q[0], q[1]));
                }
            }
            Ent::Circle { c, r } => {
                let steps = 32;
                for k in 0..steps {
                    let a = 2.0 * PI * k as f64 / steps as f64;
                    let b2 = 2.0 * PI * (k + 1) as f64 / steps as f64;
                    segs.push(([c[0] + r * a.cos(), c[1] + r * a.sin()], [c[0] + r * b2.cos(), c[1] + r * b2.sin()]));
                }
            }
        }
    }
    let mut inside = false;
    for (a, b) in segs {
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if x > p[0] {
                inside = !inside;
            }
        }
    }
    inside
}

/// A sketch dimension's value: to 0.0001 mm, so an inch design's sizes read as they were
/// drawn (Fusion keeps 1 in as 2.5400000810 cm).
pub(crate) fn r4(v: f64) -> f64 {
    // (only float noise: a value 0.000002 mm or less from 0.0001 mm steps. Rounding further moves
    // a feature off the line it was on, and a hole 0.00001 to 0.00002 mm off the plane through a tube's axis
    // and seam is a cut SolidCraft's kernel refuses, as a flywheel's set-screw hole showed)
    let q = (v * 1e4).round() / 1e4;
    if (v - q).abs() <= 2e-6 { q } else { r6(v) }
}
pub(crate) fn r6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}
pub(crate) fn p3(v: V3) -> Value {
    json!([r6(v[0]), r6(v[1]), r6(v[2])])
}
pub(crate) fn p2j(v: [f64; 2]) -> Value {
    json!([r6(v[0]), r6(v[1])])
}

/// Round bosses through a plate's layers, as columns. A circle that is a whole loop in some
/// layers (a ring) and part of a bigger outline in the layers between (a rod's rounded end)
/// would be built as cylinder faces of one radius from separate extrudes, stacked, which
/// SolidCraft's kernel merges badly where edges come near a seam (a connecting rod's rings
/// failed so). Instead: the boss and its bore are one extrude over all those layers; the rings
/// leave their layers; in the outlines between, the stretch along the boss runs inside it (at a
/// radius between the bore and the boss) and the bore is drawn wider, so nothing those layers
/// make lies on the column's faces. The layers' outlines that come back, and the columns
/// (start, end, centre, radius, bore radii).
fn plate_columns(slabs: &[(f64, f64, Vec<Ent>, Vec<f64>)]) -> (Vec<(f64, f64, Vec<Ent>, Vec<f64>)>, Vec<(f64, f64, [f64; 2], f64, Vec<f64>)>) {
    let mut out: Vec<(f64, f64, Vec<Ent>, Vec<f64>)> = slabs.to_vec();
    let mut cols = Vec::new();
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4;
    // candidates: circles that are a whole outer loop in some layer
    let mut cands: Vec<([f64; 2], f64)> = Vec::new();
    for sl in slabs {
        for (idx, outer) in loops_of(&sl.2) {
            if let (true, [i]) = (outer, idx.as_slice()) {
                if let Ent::Circle { c, r } = sl.2[*i] {
                    if !cands.iter().any(|(c2, r2)| near(c, *c2) && (r - r2).abs() < 1e-4) {
                        cands.push((c, r));
                    }
                }
            }
        }
    }
    let on_c = |e: &Ent, c: [f64; 2], r: f64| match e {
        Ent::Arc { s, e, m } => circle3(*s, *m, *e).map(|(cc, rr)| near(cc, c) && (rr - r).abs() < 1e-4).unwrap_or(false),
        _ => false,
    };
    for (c, r) in cands {
        // each layer: 1 the circle whole, 2 arcs of it in a bigger outline, 0 neither
        let kind = |ents: &Vec<Ent>| -> u8 {
            if ents.iter().any(|e| matches!(e, Ent::Circle { c: c2, r: r2 } if near(*c2, c) && (r2 - r).abs() < 1e-4)) {
                1
            } else if ents.iter().any(|e| on_c(e, c, r))
                // (and an outline that reaches outside it, as a rod's neck does: a round with a
                // flat on it lies all within the circle and is a layer as it is)
                && ents.iter().any(|e| {
                    let far = |p: [f64; 2]| (p[0] - c[0]).hypot(p[1] - c[1]) > r + 1e-3;
                    match e {
                        Ent::Line(a, b) => far(*a) || far(*b),
                        Ent::Arc { s, e, m } => far(*s) || far(*e) || far(*m),
                        Ent::Circle { c: c2, r: r2 } => (c2[0] - c[0]).hypot(c2[1] - c[1]) + r2 > r + 1e-3,
                        Ent::Ellipse { .. } | Ent::Spline { .. } => true,
                    }
                })
            {
                2
            } else {
                0
            }
        };
        let kinds: Vec<u8> = out.iter().map(|s| kind(&s.2)).collect();
        // the bores: concentric circles inside it
        let bores = |ents: &Vec<Ent>| -> Vec<f64> {
            let mut v: Vec<f64> = ents.iter().filter_map(|e| match e {
                Ent::Circle { c: c2, r: r2 } if near(*c2, c) && *r2 < r - 1e-4 => Some(*r2),
                _ => None,
            }).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            v
        };
        // runs of adjacent layers holding it, with both kinds in them
        let mut k = 0;
        while k < out.len() {
            if kinds[k] == 0 {
                k += 1;
                continue;
            }
            let mut j = k;
            while j + 1 < out.len() && kinds[j + 1] != 0 && (out[j].1 - out[j + 1].0).abs() < 1e-6 {
                j += 1;
            }
            let run = k..=j;
            k = j + 1;
            if !run.clone().any(|i| kinds[i] == 1) || !run.clone().any(|i| kinds[i] == 2) {
                continue;
            }
            // (one bore at most, the same in every layer)
            let b0 = bores(&out[*run.start()].2);
            if b0.len() > 1 || run.clone().any(|i| bores(&out[i].2).len() != b0.len() || bores(&out[i].2).iter().zip(&b0).any(|(a, b)| (a - b).abs() > 1e-4)) {
                continue;
            }
            let rh = b0.first().copied().unwrap_or(0.0);
            let rin = (r + rh) / 2.0;
            let rh2 = if b0.is_empty() { 0.0 } else { (rh + rin) / 2.0 };
            let at = |p: [f64; 2], rad: f64| -> [f64; 2] {
                let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
                let l = dx.hypot(dy);
                [c[0] + dx / l * rad, c[1] + dy / l * rad]
            };
            for i in run.clone() {
                let ents = std::mem::take(&mut out[i].2);
                // A stretch along the boss that goes more than half way round is cut short by
                // the chord between its ends, when that stays clear of the bore: the layer then
                // keeps away from the bore altogether, and a chord is fixed by its two ends.
                // Otherwise it runs round inside the boss at a radius between the two, and the
                // bore is drawn wider.
                let sweep = |s: [f64; 2], m: [f64; 2], e: [f64; 2]| {
                    let (a0, am, a1) = (angle(c, s), angle(c, m), angle(c, e));
                    let ccw = (am - a0).rem_euclid(2.0 * PI) < (a1 - a0).rem_euclid(2.0 * PI);
                    if ccw { (a1 - a0).rem_euclid(2.0 * PI) } else { (a0 - a1).rem_euclid(2.0 * PI) }
                };
                let chord = kinds[i] == 2
                    && ents.iter().filter(|e| on_c(e, c, r)).all(|e| match e {
                        Ent::Arc { s, e, m } => {
                            let sw = sweep(*s, *m, *e);
                            sw > PI + 0.05 && -r * (sw / 2.0).cos() > rh + 0.1 * (r - rh)
                        }
                        _ => false,
                    });
                let mut new: Vec<Ent> = Vec::new();
                for e in ents {
                    let concentric = matches!(&e, Ent::Circle { c: c2, .. } if near(*c2, c));
                    if kinds[i] == 1 && concentric {
                        continue; // the ring and its bore: the column's
                    }
                    if kinds[i] == 2 {
                        if let Ent::Circle { c: c2, r: r2 } = &e {
                            if near(*c2, c) && *r2 < r - 1e-4 {
                                if !chord {
                                    new.push(Ent::Circle { c: *c2, r: rh2 }); // the bore, wider
                                }
                                continue;
                            }
                        }
                        if on_c(&e, c, r) {
                            if let Ent::Arc { s, e: en, m } = e {
                                if chord {
                                    new.push(Ent::Line(s, en));
                                    continue;
                                }
                                let (si, ei) = (at(s, rin), at(en, rin));
                                new.push(Ent::Line(s, si));
                                new.push(Ent::Arc { s: si, e: ei, m: at(m, rin) });
                                new.push(Ent::Line(ei, en));
                                continue;
                            }
                        }
                    }
                    new.push(e);
                }
                out[i].3 = vec![0.0; new.len()];
                out[i].2 = new;
            }
            cols.push((out[*run.start()].0, out[*run.end()].1, c, r, b0));
        }
    }
    (out, cols)
}

/// Ends a sketch drawn from plain geometry: SolidCraft works out its constraints (points that
/// meet, tangent arcs, horizontal and vertical lines and so on) and dimensions it until nothing
/// is left free, so the sketch is fully constrained and editable by its dimensions.
/// Auto Constrain takes time growing as the square of a sketch's size (a gear's 900 pieces:
/// minutes): a sketch bigger than this is left unconstrained.
const CONSTRAIN_MAX: usize = 250;

/// The constraints a drawing would give a sketch before it is dimensioned, so Auto Constrain
/// only dimensions what is left: lines of one length made equal, circles of one radius
/// equal, a circle placed like the first of its size (mirrored about an axis or the
/// origin, or level or plumb with it), and points that lie on the sketch's axes held there (no
/// 0 mm dimension). One size is then one dimension: a turned part's two ends alike, a row of
/// holes, change together. None when the sketch holds something these ids can't be counted
/// for (SolidCraft names curves l1, a1, c1, e1... in the order they are drawn).
fn intent_constraints(cmds: &[Value]) -> Option<Vec<Value>> {
    let (mut nl, mut na, mut nc) = (0usize, 0usize, 0usize);
    let mut lines: Vec<(String, [f64; 2], [f64; 2])> = Vec::new();
    let mut arcs: Vec<(String, f64)> = Vec::new();
    let mut circles: Vec<(String, [f64; 2], f64)> = Vec::new();
    let pt = |v: &Value| -> Option<[f64; 2]> { Some([v[0].as_f64()?, v[1].as_f64()?]) };
    for v in cmds {
        let p = &v["params"];
        match v["command"].as_str()? {
            "sketch.line" => {
                let ps: Vec<[f64; 2]> = p["points"].as_array()?.iter().map(pt).collect::<Option<_>>()?;
                let mut segs: Vec<([f64; 2], [f64; 2])> = ps.windows(2).map(|w| (w[0], w[1])).collect();
                if p["closed"].as_bool().unwrap_or(false) && ps.len() > 2 {
                    segs.push((ps[ps.len() - 1], ps[0]));
                }
                for (a, b) in segs {
                    nl += 1;
                    lines.push((format!("l{nl}"), a, b));
                }
            }
            "sketch.arc.three_point" => {
                na += 1;
                let (_, r) = circle3(pt(&p["start"])?, pt(&p["through"])?, pt(&p["end"])?)?;
                arcs.push((format!("a{na}"), r));
            }
            "sketch.arc.center_point" => {
                na += 1;
                let (cc, s) = (pt(&p["center"])?, pt(&p["start"])?);
                arcs.push((format!("a{na}"), (s[0] - cc[0]).hypot(s[1] - cc[1])));
            }
            "sketch.circle.center" => {
                nc += 1;
                circles.push((format!("c{nc}"), pt(&p["center"])?, p["radius"].as_f64()?));
            }
            // (an ellipse drawn with its axes adds them as two lines)
            "sketch.ellipse" => {
                if p["axes"].as_bool().unwrap_or(false) {
                    nl += 2;
                }
            }
            "sketch.draw.dimensioned" => match p["command"].as_str()? {
                "sketch.circle.center" => {
                    nc += 1;
                    circles.push((format!("c{nc}"), pt(&p["params"]["center"])?, p["params"]["radius"].as_f64()?));
                }
                "sketch.rectangle.two_point" => nl += 4,
                _ => return None,
            },
            _ => return None,
        }
    }
    let same = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let mut out = Vec::new();
    // equal lengths and radii, each group to its first
    let groups = |vals: &[f64]| -> Vec<Vec<usize>> {
        let mut done = vec![false; vals.len()];
        let mut gs = Vec::new();
        for i in 0..vals.len() {
            if done[i] {
                continue;
            }
            let g: Vec<usize> = (i..vals.len()).filter(|&k| !done[k] && same(vals[k], vals[i])).collect();
            for &k in &g {
                done[k] = true;
            }
            if g.len() > 1 && vals[i] > 1e-6 {
                gs.push(g);
            }
        }
        gs
    };
    let lens: Vec<f64> = lines.iter().map(|(_, a, b)| (b[0] - a[0]).hypot(b[1] - a[1])).collect();
    for g in groups(&lens) {
        out.push(json!({"command": "sketch.constraint.equal", "params": {"curves": g.iter().map(|&k| lines[k].0.clone()).collect::<Vec<_>>()}}));
    }
    // (arcs are left alone: mostly rounds given by three points, whose radii agree only to the
    // rounding of those points, so tying them moves the outline enough to spoil a later join)
    let _ = &arcs;
    let radii: Vec<f64> = circles.iter().map(|c| c.2).collect();
    for g in groups(&radii) {
        out.push(json!({"command": "sketch.constraint.equal", "params": {"curves": g.iter().map(|&k| circles[k].0.clone()).collect::<Vec<_>>()}}));
        // each placed from the first of its size
        let c0 = circles[g[0]].1;
        let a = format!("{}.center", circles[g[0]].0);
        let off = |v: f64| v.abs() > 1e-6;
        for &k in &g[1..] {
            let ck = circles[k].1;
            let b = format!("{}.center", circles[k].0);
            out.push(if same(ck[0], -c0[0]) && same(ck[1], c0[1]) && off(c0[0]) {
                json!({"command": "sketch.constraint.symmetry", "params": {"a": a, "b": b, "line": "y"}})
            } else if same(ck[1], -c0[1]) && same(ck[0], c0[0]) && off(c0[1]) {
                json!({"command": "sketch.constraint.symmetry", "params": {"a": a, "b": b, "line": "x"}})
            } else if same(ck[0], -c0[0]) && same(ck[1], -c0[1]) && (off(c0[0]) || off(c0[1])) {
                json!({"command": "sketch.constraint.symmetry", "params": {"a": a, "b": b, "point": "origin"}})
            } else if same(ck[1], c0[1]) {
                json!({"command": "sketch.constraint.horizontal", "params": {"points": [a, b]}})
            } else if same(ck[0], c0[0]) {
                json!({"command": "sketch.constraint.vertical", "params": {"points": [a, b]}})
            } else {
                continue;
            });
        }
    }
    // line ends on the sketch's axes (each point once: later lines' ends there are merged into it)
    let mut seen: Vec<[f64; 2]> = Vec::new();
    for (id, a, b) in &lines {
        for (end, p) in [("start", a), ("end", b)] {
            if seen.iter().any(|q| same(q[0], p[0]) && same(q[1], p[1])) {
                continue;
            }
            seen.push(*p);
            let axis = match (p[0].abs() < 1e-9, p[1].abs() < 1e-9) {
                (true, false) => "y",
                (false, true) => "x",
                _ => continue,
            };
            out.push(json!({"command": "sketch.constraint.coincident", "params": {"a": format!("{id}.{end}"), "b": axis}}));
        }
    }
    Some(out)
}

/// A turned profile of straight lines (shoulders, faces, chamfers) dimensioned as a lathe
/// drawing is: every position along the axis from the sketch's origin (the part's end face)
/// and every radius from the axis, each once. A surface at a radius already given is held
/// level with it, a face at a position already given plumb with it. Unlike a chain of lengths
/// (which closes on itself round the profile, so no one size can change alone), each size
/// here changes alone: a bore deeper, a shoulder longer, the part longer. None when the
/// profile holds anything but lines.
fn baseline_dims(cmds: &[Value]) -> Option<Vec<Value>> {
    let pt = |v: &Value| -> Option<[f64; 2]> { Some([v[0].as_f64()?, v[1].as_f64()?]) };
    let mut nl = 0usize;
    let mut lines: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut refs: Vec<([f64; 2], String)> = Vec::new();
    let same = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let find = |refs: &Vec<([f64; 2], String)>, p: [f64; 2]| refs.iter().position(|(q, _)| same(q[0], p[0]) && same(q[1], p[1]));
    for v in cmds {
        if v["command"] != "sketch.line" {
            return None;
        }
        let p = &v["params"];
        let ps: Vec<[f64; 2]> = p["points"].as_array()?.iter().map(pt).collect::<Option<_>>()?;
        let mut segs: Vec<([f64; 2], [f64; 2])> = ps.windows(2).map(|w| (w[0], w[1])).collect();
        if p["closed"].as_bool().unwrap_or(false) && ps.len() > 2 {
            segs.push((ps[ps.len() - 1], ps[0]));
        }
        for (a, b) in segs {
            nl += 1;
            for (end, q) in [("start", a), ("end", b)] {
                if find(&refs, q).is_none() {
                    refs.push((q, format!("l{nl}.{end}")));
                }
            }
            lines.push((a, b));
        }
    }
    if lines.is_empty() {
        return None;
    }
    // points joined by a vertical line share their position, by a horizontal one their radius
    let n = refs.len();
    let mut gx: Vec<usize> = (0..n).collect();
    let mut gy: Vec<usize> = (0..n).collect();
    fn root(g: &mut Vec<usize>, i: usize) -> usize {
        let mut i = i;
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    // (level or plumb as Auto Constrain will make it: within its 0.01 degrees)
    let tilt = |d: f64, along: f64| d.abs() <= 1e-6f64.max(along.abs() * 1.75e-4);
    for (a, b) in &lines {
        let (i, j) = (find(&refs, *a)?, find(&refs, *b)?);
        if tilt(a[0] - b[0], a[1] - b[1]) {
            let (ri, rj) = (root(&mut gx, i), root(&mut gx, j));
            gx[ri] = rj;
        }
        if tilt(a[1] - b[1], a[0] - b[0]) {
            let (ri, rj) = (root(&mut gy, i), root(&mut gy, j));
            gy[ri] = rj;
        }
    }
    let mut out = vec![json!({"command": "sketch.auto_constrain", "params": {"tolerance": 0.0001, "angle_tolerance": 0.01, "dimensions": false}})];
    for (axis, g, k, dim, level) in [("y", &mut gx, 0usize, "distance_x", "vertical"), ("x", &mut gy, 1usize, "distance_y", "horizontal")] {
        // each group once, in order along the axis (or out from it)
        let mut groups: Vec<usize> = Vec::new();
        for i in 0..n {
            let r = root(g, i);
            if !groups.contains(&r) {
                groups.push(r);
            }
        }
        let rep = |g: &mut Vec<usize>, r: usize| (0..n).find(|&i| root(g, i) == r).unwrap();
        let mut reps: Vec<usize> = groups.iter().map(|&r| rep(g, r)).collect();
        reps.sort_by(|&a, &b| refs[a].0[k].partial_cmp(&refs[b].0[k]).unwrap());
        let mut given: Vec<usize> = Vec::new();
        let size = |g: &mut Vec<usize>, i: usize| {
            let r = root(g, i);
            (0..n).filter(|&j| root(g, j) == r).count()
        };
        // the far end face: the last position along the axis held by a face (a vertical line)
        let far = if k == 0 { reps.iter().rev().find(|&&i| size(g, i) > 1).copied() } else { None };
        for i in reps {
            let at = refs[i].0[k];
            // a chamfer's end, alone at its position: its size from the face or surface at its
            // other end, so it stays a chamfer when the part changes
            if size(g, i) == 1 {
                let other = lines.iter().find_map(|(a, b)| {
                    let diag = !tilt(a[0] - b[0], a[1] - b[1]) && !tilt(a[1] - b[1], a[0] - b[0]);
                    let p = refs[i].0;
                    let q = if same(a[0], p[0]) && same(a[1], p[1]) { *b } else if same(b[0], p[0]) && same(b[1], p[1]) { *a } else { return None };
                    let j = find(&refs, q)?;
                    (diag && (size(g, j) > 1 || q[k].abs() < 1e-9)).then_some(j)
                });
                if let Some(j) = other {
                    out.push(json!({"command": "sketch.dimension", "params": {"entities": [refs[j].1, refs[i].1], "type": dim}}));
                    continue;
                }
            }
            if at.abs() < 1e-9 {
                // on the other axis: held there (the origin itself is already)
                if refs[i].0[1 - k].abs() > 1e-9 {
                    out.push(json!({"command": "sketch.constraint.coincident", "params": {"a": refs[i].1, "b": axis}}));
                }
                continue;
            }
            match given.iter().find(|&&j| same(refs[j].0[k], at)) {
                Some(&j) => out.push(json!({"command": format!("sketch.constraint.{level}"), "params": {"points": [refs[j].1, refs[i].1]}})),
                None => {
                    // along the axis, what lies in the far half from the far end face (a hole
                    // drilled from that end keeps its depth when the part gets longer)
                    let from = match far {
                        Some(f) if k == 0 && f != i && at > refs[f].0[0] / 2.0 => json!(refs[f].1),
                        _ => json!("origin"),
                    };
                    out.push(json!({"command": "sketch.dimension", "params": {"entities": [from, refs[i].1], "type": dim}}));
                    given.push(i);
                }
            }
        }
    }
    Some(out)
}

fn finish_sketch(c: &mut Vec<Value>, constrained: bool) {
    let start = c.iter().rposition(|v| v["command"] == "sketch.create").map_or(0, |i| i + 1);
    let size = c[start..].iter().filter(|v| v["command"].as_str().is_some_and(|s| s.starts_with("sketch."))).count();
    if constrained && size <= CONSTRAIN_MAX {
        let drawing = DRAWING_DIMS.with(|d| d.get());
        let turned = start > 0 && c[start - 1]["params"]["name"].as_str().is_some_and(|s| s.starts_with("Turned"));
        let extra = if turned { baseline_dims(&c[start..]) } else { None };
        if let Some(extra) = extra.or_else(|| intent_constraints(&c[start..])).filter(|_| drawing) {
            c.extend(extra);
        }
        // (only what holds exactly: SolidCraft's default 0.01 mm and 1 degree would pull a round
        // that nearly meets a line onto it, and the part off the original)
        c.push(json!({"command": "sketch.auto_constrain", "params": {"tolerance": 0.0001, "angle_tolerance": 0.01}}));
    }
    c.push(json!({"command": "sketch.finish", "params": {}}));
}

pub(crate) fn push_ents(c: &mut Vec<Value>, ents: &[Ent]) {
    for e in ents {
        c.push(match e {
            Ent::Line(a, b) => json!({"command": "sketch.line", "params": {"points": [p2j(*a), p2j(*b)]}}),
            Ent::Arc { s, e, m } => {
                // An arc that hardly bows (a sliver of a round wall) loses its curve to the
                // rounding of three points: given by its centre, worked out here, instead.
                let chord = (e[0] - s[0]).hypot(e[1] - s[1]);
                // An arc ending on the sketch's x axis, its centre on it too (a ball or dome turned
                // about that axis): given by its centre, put exactly on the axis, as three points
                // can leave the end a hair below it and the revolve refuses the profile.
                let on_axis = circle3(*s, *m, *e).filter(|(cc, _)| cc[1].abs() < 1e-5 && (s[1].abs() < 1e-9 || e[1].abs() < 1e-9));
                if let Some((cc, _)) = on_axis {
                    let turn = (m[0] - s[0]) * (e[1] - m[1]) - (m[1] - s[1]) * (e[0] - m[0]);
                    json!({"command": "sketch.arc.center_point", "params": {"center": [cc[0], 0.0], "start": p2j(*s), "end": p2j(*e), "clockwise": turn < 0.0}})
                } else {
                match circle3(*s, *m, *e) {
                    // (a gear's tooth tip, 0.9 mm of a 21 mm radius, bows 0.005 mm: its points'
                    // rounding puts its radius 0.002 mm out)
                    Some((cc, r)) if chord < r && r - (r * r - chord * chord / 4.0).max(0.0).sqrt() < (1e-3f64).max(0.01 * r) => {
                        let turn = (m[0] - s[0]) * (e[1] - m[1]) - (m[1] - s[1]) * (e[0] - m[0]);
                        json!({"command": "sketch.arc.center_point", "params": {"center": [cc[0], cc[1]], "start": p2j(*s), "end": p2j(*e), "clockwise": turn < 0.0}})
                    }
                    _ => json!({"command": "sketch.arc.three_point", "params": {"start": p2j(*s), "end": p2j(*e), "through": p2j(*m)}}),
                }
                }
            }
            Ent::Circle { c, r } => json!({"command": "sketch.circle.center", "params": {"center": p2j(*c), "radius": r6(*r)}}),
            Ent::Ellipse { c, u, rb } => json!({"command": "sketch.ellipse", "params": {"center": p2j(*c), "major": p2j([c[0] + u[0], c[1] + u[1]]), "minor_radius": r6(*rb), "axes": true}}),
            Ent::Spline { p, w, deg, k } => {
                let mut prm = json!({"points": p.iter().map(|q| p2j(*q)).collect::<Vec<_>>(), "degree": deg, "knots": k});
                if w.iter().any(|x| (x - w[0]).abs() > 1e-12) {
                    prm["weights"] = json!(w);
                }
                json!({"command": "sketch.spline.control_knots", "params": prm})
            }
        });
    }
}

/// The plan as a solidcraft-cli script.
pub fn script(plan: &Plan, body: &str) -> Value {
    script_with(plan, body, true)
}

/// The plan as a script: `constrained`, every sketch fully constrained (dimensioned shapes, or
/// SolidCraft's auto-constrain), the block and the holes as sketches extruded; otherwise the
/// plain way (a box, cylinder cuts, sketches of bare geometry), for a part whose constrained
/// script SolidCraft's kernel can't build.
pub fn script_with(plan: &Plan, body: &str, constrained: bool) -> Value {
    let mut c: Vec<Value> = Vec::new();
    if let Stock::Compound { pieces } = &plan.stock {
        // each piece a body of its own (the first the part's), its features named for it;
        // its mirror image joined to it; then all joined
        let mut others: Vec<String> = Vec::new();
        for (k, p) in pieces.iter().enumerate() {
            let name = if k == 0 { body.to_string() } else { format!("{body} piece {}", k + 1) };
            let s = script_with(&p.plan, &name, constrained);
            for mut cmd in s["commands"].as_array().cloned().unwrap_or_default() {
                if let Some(nm) = cmd["params"]["name"].as_str().map(|x| x.to_string()) {
                    cmd["params"]["name"] = json!(format!("Piece {} {}", k + 1, nm));
                }
                c.push(cmd);
            }
            if let Some((o, nn)) = p.mirror {
                // (a body of its own, joined with the rest: a copy that doesn't touch its
                // original would stay apart from it)
                let copy = format!("{body} piece {} mirrored", k + 1);
                c.push(json!({"command": "solid.mirror", "params": {"bodies": [name.clone()], "plane": {"origin": p3(o), "normal": p3(nn)}, "body_name": copy.clone(), "name": format!("Piece {} mirrored", k + 1)}}));
                others.push(copy);
            }
            if k > 0 {
                others.push(name);
            }
        }
        if !others.is_empty() {
            c.push(json!({"command": "solid.combine", "params": {"target": body, "tools": others, "operation": "join", "name": "Pieces joined"}}));
        }
        return json!({ "commands": c });
    }
    // (a turned profile of separate pieces joined by spokes: the rest, revolved after them)
    let mut late_turned: Option<(V3, V3, V3, Vec<Ent>)> = None;
    match &plan.stock {
        Stock::Box { min, max, e } if !constrained => {
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(from_frame(e, *min)), "x_dir": p3(e[0]), "y_dir": p3(e[1])}, "name": "Stock outline"}}));
            c.push(json!({"command": "sketch.rectangle.two_point", "params": {"p0": [0.0, 0.0], "p1": [r6(max[0]-min[0]), r6(max[1]-min[1])]}}));
            c.push(json!({"command": "sketch.finish", "params": {}}));
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(max[2]-min[2]), "operation": "new", "name": "Stock", "body_name": body}}));
        }
        Stock::Box { min, max, e } => {
            // the block's end drawn on its bottom face (a plane along its edges, through the
            // point under the world's origin), sized and placed by dimensions, and extruded
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(e[2], min[2])), "x_dir": p3(e[0]), "y_dir": p3(e[1])}, "name": "Stock outline"}}));
            c.push(json!({"command": "sketch.draw.dimensioned", "params": {"command": "sketch.rectangle.two_point",
                "params": {"p0": [r4(min[0]), r4(min[1])], "p1": [r4(max[0]), r4(max[1])]}, "as_drawn": true, "locate": true}}));
            c.push(json!({"command": "sketch.finish", "params": {}}));
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(max[2]-min[2]), "operation": "new", "name": "Stock", "body_name": body}}));
        }
        Stock::Turned { f, d, u, ents, prisms, .. } => {
            // A profile of separate pieces (a hub and a rim) that spokes join: the piece
            // nearest the axis first, with its flats; the others once the spokes reach them,
            // so every step joins one body.
            let loops = loops_of(ents);
            let first: Vec<Ent> = if !plan.bosses.is_empty() && loops.len() > 1 {
                let low = |l: &Vec<usize>| l.iter().filter_map(|&i| ends_of(&ents[i])).map(|(a, b)| a[1].min(b[1])).fold(f64::INFINITY, f64::min);
                let k0 = (0..loops.len()).min_by(|&x, &y| low(&loops[x].0).total_cmp(&low(&loops[y].0))).unwrap();
                let rest: Vec<Ent> = loops.iter().enumerate().filter(|(k, _)| *k != k0).flat_map(|(_, l)| l.0.iter().map(|&i| ents[i].clone())).collect();
                late_turned = Some((*f, *d, *u, rest));
                loops[k0].0.iter().map(|&i| ents[i].clone()).collect()
            } else {
                ents.clone()
            };
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*f), "x_dir": p3(*d), "y_dir": p3(*u)}, "name": "Turned profile"}}));
            push_ents(&mut c, &first);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.revolve", "params": {"axis": {"origin": p3(*f), "dir": p3(*d)}, "operation": "new",
                "name": "Turned stock", "body_name": body}}));
            let w = cross(*d, *u);
            for p in prisms {
                let (po, px, py) = match p.plane {
                    Some((o, x, y)) => (add(o, mul(cross(x, y), p.t0)), x, y),
                    None => (add(*f, mul(*d, p.t0)), *u, w),
                };
                c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(po), "x_dir": p3(px), "y_dir": p3(py)}, "name": format!("{} outline", p.name)}}));
                push_ents(&mut c, &p.ents);
                finish_sketch(&mut c, constrained);
                c.push(json!({"command": "solid.extrude", "params": {"distance": r6(p.t1 - p.t0), "operation": "cut", "targets": [body], "name": p.name}}));
            }
        }
        Stock::Plate { .. } | Stock::Compound { .. } => {} // below (a compound: above)
        Stock::CutExtrusion { d, u, w, p, s, cuts, mid, size } => {
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d, s.0)), "x_dir": p3(*u), "y_dir": p3(*w)}, "name": "Outline"}}));
            push_ents(&mut c, p);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(s.1 - s.0), "operation": "new", "name": "Extrusion", "body_name": body}}));
            let m = 2.0 * size;
            for (k, cut) in cuts.iter().enumerate() {
                // a block over the part, trimmed back to the cut's faces, taken from the part
                let tool = format!("Cut {} tool", k + 1);
                c.push(json!({"command": "solid.box", "params": {"length": r6(2.0 * m), "width": r6(2.0 * m), "height": r6(2.0 * m), "center": p3(*mid), "operation": "new", "name": format!("Cut {} block", k + 1), "body_name": tool}}));
                for (j, (o, nn)) in cut.iter().enumerate() {
                    // a slab on the part's side of the face, cut from the block
                    let inward = mul(*nn, -1.0);
                    let (x, y) = frame_of(inward);
                    let at = sub(*mid, mul(*nn, dot(sub(*mid, *o), *nn)));
                    c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(at), "x_dir": p3(x), "y_dir": p3(y)}, "name": format!("Cut {} face {} outline", k + 1, j + 1)}}));
                    c.push(json!({"command": "sketch.rectangle.two_point", "params": {"p0": [r6(-2.0 * m), r6(-2.0 * m)], "p1": [r6(2.0 * m), r6(2.0 * m)]}}));
                    finish_sketch(&mut c, constrained);
                    c.push(json!({"command": "solid.extrude", "params": {"distance": r6(3.0 * m), "operation": "cut", "targets": [tool], "name": format!("Cut {} face {}", k + 1, j + 1)}}));
                }
                c.push(json!({"command": "solid.combine", "params": {"target": body, "tools": [tool], "operation": "cut", "name": format!("Cut {}", k + 1)}}));
            }
        }
        Stock::TwoWay { d1, u1, w1, p1, s1, d2, u2, w2, p2, s2 } => {
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d1, s1.0)), "x_dir": p3(*u1), "y_dir": p3(*w1)}, "name": "First outline"}}));
            push_ents(&mut c, p1);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(s1.1 - s1.0), "operation": "new", "name": "First extrusion", "body_name": body}}));
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d2, s2.0)), "x_dir": p3(*u2), "y_dir": p3(*w2)}, "name": "Second outline"}}));
            push_ents(&mut c, p2);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(s2.1 - s2.0), "operation": "intersect", "targets": [body], "name": "Second extrusion"}}));
        }
        Stock::Hull { views } => {
            for (k, (d, u, w, ents, sp)) in views.iter().enumerate() {
                c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d, sp.0)), "x_dir": p3(*u), "y_dir": p3(*w)}, "name": format!("View {}", k + 1)}}));
                push_ents(&mut c, ents);
                finish_sketch(&mut c, constrained);
                if k == 0 {
                    c.push(json!({"command": "solid.extrude", "params": {"distance": r6(sp.1 - sp.0), "operation": "new", "name": "View 1 extrusion", "body_name": body}}));
                } else {
                    c.push(json!({"command": "solid.extrude", "params": {"distance": r6(sp.1 - sp.0), "operation": "intersect", "targets": [body], "name": format!("View {} extrusion", k + 1)}}));
                }
            }
        }
        Stock::Bent { origin, x, y, path, r } => {
            // the path in its plane, from the rod's start; the section square to it there
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*origin), "x_dir": p3(*x), "y_dir": p3(*y)}, "name": "Rod path"}}));
            let mut ids: Vec<String> = Vec::new();
            let (mut nl, mut na) = (0, 0);
            for e in path {
                match e {
                    Ent::Line(a, b) => {
                        nl += 1;
                        ids.push(format!("l{nl}"));
                        c.push(json!({"command": "sketch.line", "params": {"points": [[r6(a[0]), r6(a[1])], [r6(b[0]), r6(b[1])]]}}));
                    }
                    Ent::Arc { s: a, e: b, m } => {
                        na += 1;
                        ids.push(format!("a{na}"));
                        c.push(json!({"command": "sketch.arc.three_point", "params": {"start": [r6(a[0]), r6(a[1])], "through": [r6(m[0]), r6(m[1])], "end": [r6(b[0]), r6(b[1])]}}));
                    }
                    _ => {}
                }
            }
            c.push(json!({"command": "sketch.finish", "params": {}}));
            // (the section's plane: square to the path's first piece, x across the path's plane)
            let t0 = match path.first() {
                Some(Ent::Line(a, b)) => unit(add(mul(*x, b[0] - a[0]), mul(*y, b[1] - a[1]))),
                _ => *x,
            };
            let nrm = cross(*x, *y);
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*origin), "x_dir": p3(nrm), "y_dir": p3(cross(t0, nrm))}, "name": "Rod section"}}));
            push_ents(&mut c, &[Ent::Circle { c: [0.0, 0.0], r: *r }]);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.sweep", "params": {"sketch": "Rod section", "path_sketch": "Rod path", "path": ids, "operation": "new", "name": "Rod", "body_name": body}}));
        }
        Stock::Coil { start, u, o, a, r, turns, pitch, clockwise } => {
            // the wire's section drawn where the coil starts, in its plane through the axis,
            // and swept: the sketch's place sets the coil's diameter and where it starts round
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*start), "x_dir": p3(*a), "y_dir": p3(*u)}, "name": "Coil section"}}));
            push_ents(&mut c, &[Ent::Circle { c: [0.0, 0.0], r: *r }]);
            finish_sketch(&mut c, constrained);
            let base = add(*o, mul(*a, dot(sub(*start, *o), *a))).map(|v| (v * 1e4).round() / 1e4);
            c.push(json!({"command": "solid.coil", "params": {"sketch": "Coil section", "axis": p3(*a), "base": p3(base), "revolutions": r6(*turns), "pitch": r6(*pitch),
                "clockwise": clockwise, "operation": "new", "name": "Coil", "body_name": body}}));
        }
    }
    let bosses_first = matches!(&plan.stock, Stock::Plate { slabs, .. } if !plan.bosses.is_empty() && slabs.iter().filter(|s| !s.2.is_empty()).all(|s| pieces(&s.2) != 1));
    // Round bosses across a plate. (They come first, the first making the body, when no
    // layer of the plate is in one piece: a rod joining two eyes holds the plate together.)
    let boss_cmds = |k: usize, start: &V3, dir: &V3, r: &f64, len: &f64, new: bool| -> Vec<Value> {
        let mut out = Vec::new();
        let name = format!("Boss {} \u{2300}{:.3}", k + 1, 2.0 * r);
        let op = |mut p: Value| {
            if new {
                p["operation"] = json!("new");
                p["body_name"] = json!(body);
            } else {
                p["operation"] = json!("join");
                p["targets"] = json!([body]);
            }
            p
        };
        if constrained {
            let hh = if dir[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let x = unit(sub(hh, mul(*dir, dot(hh, *dir))));
            let y = cross(*dir, x);
            let o = mul(*dir, dot(*start, *dir));
            let q = sub(*start, o);
            out.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(o), "x_dir": p3(x), "y_dir": p3(y)}, "name": format!("{name} sketch")}}));
            out.push(json!({"command": "sketch.draw.dimensioned", "params": {"command": "sketch.circle.center",
                "params": {"center": [r4(dot(q, x)), r4(dot(q, y))], "radius": r4(*r)}, "as_drawn": true, "locate": true}}));
            out.push(json!({"command": "sketch.finish", "params": {}}));
            out.push(json!({"command": "solid.extrude", "params": op(json!({"distance": r6(*len), "name": name}))}));
        } else {
            out.push(json!({"command": "solid.cylinder", "params": op(json!({"radius": r6(*r), "height": r6(*len), "base": p3(*start), "axis": p3(*dir), "name": name}))}));
        }
        out
    };
    if let Stock::Plate { d, u, slabs: plate_slabs, .. } = &plan.stock {
        if bosses_first {
            for (k, (start, dir, r, len)) in plan.bosses.iter().enumerate() {
                c.extend(boss_cmds(k, start, dir, r, len, k == 0));
            }
        }
        let w = cross(*d, *u);
        // (round bosses that run through several layers, a whole circle in some and part of a
        // bigger outline in others, are built as columns: see plate_columns)
        let straight = plate_slabs.iter().all(|s| s.3.iter().all(|v| v.abs() < 1e-9));
        let (work, columns) = if straight { plate_columns(plate_slabs) } else { (plate_slabs.clone(), Vec::new()) };
        let slabs = &work;
        // (the body starts from a layer in one piece: a layer of separate pieces, which only
        // the layers next to it join, would make a body of each)
        let live: Vec<usize> = (0..slabs.len()).filter(|&k| !slabs[k].2.is_empty()).collect();
        let first = live.iter().copied().find(|&k| pieces(&slabs[k].2) == 1).or(live.first().copied());
        let mut order: Vec<usize> = first.into_iter().collect();
        order.extend(live.iter().copied().filter(|&k| Some(k) != first));
        let mut made = !order.is_empty() || bosses_first;
        for (n, &k) in order.iter().enumerate() {
            let (t0, t1, ents, nd) = &slabs[k];
            if nd.iter().any(|v| v.abs() > 1e-9) {
                let name = if slabs.len() == 1 { "Plate".to_string() } else { format!("Layer {}", k + 1) };
                let m = (t0 + t1) / 2.0;
                let loops = loop_tapers(ents, nd).unwrap_or_default();
                // the material first (each slope its own extrude), then the holes
                let mut first_new = n == 0 && !bosses_first;
                for want_outer in [true, false] {
                    let mut tapers: Vec<f64> = Vec::new();
                    for l in loops.iter().filter(|l| l.1 == want_outer) {
                        if !tapers.iter().any(|t| (t - l.2).abs() < 1e-6) {
                            tapers.push(l.2);
                        }
                    }
                    for (j, tp) in tapers.iter().enumerate() {
                        let part = if want_outer { "" } else { " recess" };
                        let nm = if tapers.len() > 1 { format!("{name}{part} {}", j + 1) } else { format!("{name}{part}") };
                        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d, m)), "x_dir": p3(*u), "y_dir": p3(w)}, "name": format!("{nm} outline")}}));
                        let mine: Vec<Ent> = loops.iter().filter(|l| l.1 == want_outer && (l.2 - tp).abs() < 1e-6).flat_map(|l| l.0.iter().map(|&i| ents[i].clone())).collect();
                        push_ents(&mut c, &mine);
                        finish_sketch(&mut c, constrained);
                        let mut p = json!({"distance": r6(t1 - m), "distance2": r6(m - t0), "name": nm});
                        if tp.abs() > 1e-9 {
                            p["taper"] = json!(r6(*tp));
                            p["taper2"] = json!(r6(-*tp));
                            // (each wall goes on as itself: a line's plane, an arc's cone)
                            p["corner"] = json!("preserve_curvature");
                        }
                        if !want_outer {
                            p["operation"] = json!("cut");
                            p["targets"] = json!([body]);
                        } else if first_new {
                            p["operation"] = json!("new");
                            p["body_name"] = json!(body);
                            first_new = false;
                        } else {
                            p["operation"] = json!("join");
                            p["targets"] = json!([body]);
                        }
                        c.push(json!({"command": "solid.extrude", "params": p}));
                    }
                }
                continue;
            }
            let name = if slabs.len() == 1 { "Plate".to_string() } else { format!("Layer {}", k + 1) };
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d, *t0)), "x_dir": p3(*u), "y_dir": p3(w)}, "name": format!("{name} outline")}}));
            push_ents(&mut c, ents);
            finish_sketch(&mut c, constrained);
            let mut p = json!({"distance": r6(t1 - t0), "name": name});
            if n == 0 && !bosses_first {
                p["operation"] = json!("new");
                p["body_name"] = json!(body);
            } else {
                p["operation"] = json!("join");
                p["targets"] = json!([body]);
            }
            c.push(json!({"command": "solid.extrude", "params": p}));
        }
        for (k, (t0, t1, cc, rr, holes)) in columns.iter().enumerate() {
            let name = format!("Column {} \u{2300}{:.3}", k + 1, 2.0 * rr);
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(mul(*d, *t0)), "x_dir": p3(*u), "y_dir": p3(w)}, "name": format!("{name} sketch")}}));
            let mut ents = vec![Ent::Circle { c: *cc, r: *rr }];
            ents.extend(holes.iter().map(|&r| Ent::Circle { c: *cc, r }));
            push_ents(&mut c, &ents);
            finish_sketch(&mut c, constrained);
            let mut p = json!({"distance": r6(t1 - t0), "name": name});
            if made {
                p["operation"] = json!("join");
                p["targets"] = json!([body]);
            } else {
                p["operation"] = json!("new");
                p["body_name"] = json!(body);
                made = true;
            }
            c.push(json!({"command": "solid.extrude", "params": p}));
        }
    }
    if let Stock::Plate { cuts, blocks, .. } = &plan.stock {
        for (k, bc) in blocks.iter().enumerate() {
            let m = 2.0 * bc.size;
            let tool = format!("Slope cut {} tool", k + 1);
            c.push(json!({"command": "solid.box", "params": {"length": r6(2.0 * m), "width": r6(2.0 * m), "height": r6(2.0 * m), "center": p3(bc.mid), "operation": "new", "name": format!("Slope cut {} block", k + 1), "body_name": tool}}));
            for (j, (o, nn)) in bc.planes.iter().enumerate() {
                // a slab on the part's side of the face, cut from the block
                let (x, y) = frame_of(mul(*nn, -1.0));
                let at = sub(bc.mid, mul(*nn, dot(sub(bc.mid, *o), *nn)));
                c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(at), "x_dir": p3(x), "y_dir": p3(y)}, "name": format!("Slope cut {} face {} outline", k + 1, j + 1)}}));
                c.push(json!({"command": "sketch.rectangle.two_point", "params": {"p0": [r6(-2.0 * m), r6(-2.0 * m)], "p1": [r6(2.0 * m), r6(2.0 * m)]}}));
                finish_sketch(&mut c, constrained);
                c.push(json!({"command": "solid.extrude", "params": {"distance": r6(3.0 * m), "operation": "cut", "targets": [tool], "name": format!("Slope cut {} face {}", k + 1, j + 1)}}));
            }
            c.push(json!({"command": "solid.combine", "params": {"target": body, "tools": [tool], "operation": "cut", "name": format!("Slope cut {}", k + 1)}}));
        }
        for (k, sc) in cuts.iter().enumerate() {
            let name = format!("Side cut {}", k + 1);
            c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(sc.o), "x_dir": p3(sc.x), "y_dir": p3(sc.y)}, "name": format!("{name} outline")}}));
            push_ents(&mut c, &sc.ents);
            finish_sketch(&mut c, constrained);
            c.push(json!({"command": "solid.extrude", "params": {"distance": r6(sc.len), "operation": "cut", "targets": [body], "name": name}}));
        }
    }
    if !bosses_first {
        // (spokes alike and evenly round a turned part's axis: one, and a circular pattern of it)
        let ring = match &plan.stock {
            Stock::Turned { f, d, .. } => circular_set(&plan.bosses, *f, *d).map(|n| (*f, *d, n)),
            _ => None,
        };
        if let Some((f, d, n)) = ring {
            let (start, dir, r, len) = &plan.bosses[0];
            c.extend(boss_cmds(0, start, dir, r, len, false));
            let name = format!("Boss 1 \u{2300}{:.3}", 2.0 * r);
            c.push(json!({"command": "solid.pattern.circular", "params": {"features": [name.clone()], "axis": {"origin": p3(f), "dir": p3(d)}, "count": n,
                "name": format!("{name} pattern")}}));
        } else {
            for (k, (start, dir, r, len)) in plan.bosses.iter().enumerate() {
                c.extend(boss_cmds(k, start, dir, r, len, false));
            }
        }
    }
    if let Some((f, d, u, rest)) = &late_turned {
        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*f), "x_dir": p3(*d), "y_dir": p3(*u)}, "name": "Turned rim profile"}}));
        push_ents(&mut c, rest);
        finish_sketch(&mut c, constrained);
        c.push(json!({"command": "solid.revolve", "params": {"axis": {"origin": p3(*f), "dir": p3(*d)}, "operation": "join", "targets": [body], "name": "Turned rim"}}));
    }
    // the bores the bosses filled across, cut again
    for (k, (start, dir, r, len)) in plan.recut.iter().enumerate() {
        c.push(json!({"command": "solid.cylinder", "params": {"radius": r6(*r), "height": r6(*len), "base": p3(*start), "axis": p3(*dir),
            "operation": "cut", "targets": [body], "name": format!("Bore {} \u{2300}{:.3}", k + 1, 2.0 * r)}}));
    }
    for (k, p) in plan.pockets.iter().enumerate() {
        let name = format!("{} {}", if p.raise { "Pad" } else if p.boss { "Boss cut" } else { "Pocket" }, k + 1);
        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(p.origin), "x_dir": p3(p.x), "y_dir": p3(p.y)}, "name": name}}));
        push_ents(&mut c, &p.ents);
        finish_sketch(&mut c, constrained);
        c.push(json!({"command": "solid.extrude", "params": {"distance": r6(p.depth), "direction": "negative", "operation": if p.raise { "join" } else { "cut" },
            "targets": [body], "name": name}}));
    }
    // Holes alike (size, thread, direction, the plane they start on, depth) are drawn as circles
    // on one sketch, each sized and placed by dimensions, and cut together.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, h) in plan.holes.iter().enumerate() {
        let alike = |g: &Vec<usize>| {
            let o = &plan.holes[g[0]];
            (o.r - h.r).abs() < 1e-6 && o.thread == h.thread && norm(sub(o.dir, h.dir)) < 1e-9
                && (dot(o.start, o.dir) - dot(h.start, h.dir)).abs() < 1e-6 && (o.len - h.len).abs() < 1e-6 && (o.tip - h.tip).abs() < 1e-6
        };
        match groups.iter_mut().find(|g| alike(g)) {
            Some(g) => g.push(k),
            None => groups.push(vec![k]),
        }
    }
    if !constrained {
        groups = (0..plan.holes.len()).map(|k| vec![k]).collect();
    }
    // A drill point: a cone turned about the hole's axis from its end (starting a little way
    // back inside the hole, so no face lies on the hole's end), cut after the hole.
    // A countersink: its cone, from a little outside the face in to where it meets the hole,
    // turned about the hole's axis and cut.
    let csk_cmds = |h: &Hole, name: &str, constrained: bool| -> Vec<Value> {
        let mut v = Vec::new();
        let hh = if h.dir[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let y = unit(sub(hh, mul(h.dir, dot(hh, h.dir))));
        for (j, &(dm, rm, dn)) in h.csk.iter().enumerate() {
            let run = (dm - dn).abs();
            if run < 1e-6 || rm <= h.r {
                continue;
            }
            // (on out past the mouth along the cone, so no face is left on the part's)
            let out = (dm - dn).signum();
            let (dout, rout) = (dm + out * 0.5, rm + 0.5 * (rm - h.r) / run);
            let nm = if h.csk.len() > 1 { format!("{name} countersink {}", j + 1) } else { format!("{name} countersink") };
            v.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(h.start), "x_dir": p3(h.dir), "y_dir": p3(y)}, "name": format!("{nm} sketch")}}));
            push_ents(&mut v, &[
                Ent::Line([dout, 0.0], [dout, rout]),
                Ent::Line([dout, rout], [dn, h.r]),
                Ent::Line([dn, h.r], [dn, 0.0]),
                Ent::Line([dn, 0.0], [dout, 0.0]),
            ]);
            finish_sketch(&mut v, constrained);
            v.push(json!({"command": "solid.revolve", "params": {"axis": {"origin": p3(h.start), "dir": p3(h.dir)}, "operation": "cut", "targets": [body], "name": nm}}));
        }
        v
    };
    let tip_cmds = |h: &Hole, name: &str, constrained: bool| -> Vec<Value> {
        let mut v = Vec::new();
        if h.tip <= 0.0 {
            return v;
        }
        let end = add(h.start, mul(h.dir, h.len));
        let hh = if h.dir[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let y = unit(sub(hh, mul(h.dir, dot(hh, h.dir))));
        let back = (0.1f64).min(h.len * 0.5);
        v.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(end), "x_dir": p3(h.dir), "y_dir": p3(y)}, "name": format!("{name} point sketch")}}));
        push_ents(&mut v, &[
            Ent::Line([-back, 0.0], [-back, h.r]),
            Ent::Line([-back, h.r], [0.0, h.r]),
            Ent::Line([0.0, h.r], [h.tip, 0.0]),
            Ent::Line([h.tip, 0.0], [-back, 0.0]),
        ]);
        finish_sketch(&mut v, constrained);
        v.push(json!({"command": "solid.revolve", "params": {"axis": {"origin": p3(end), "dir": p3(h.dir)}, "operation": "cut", "targets": [body], "name": format!("{name} point")}}));
        v
    };
    let mut n = 0;
    for g in &groups {
        if !constrained {
            let h = &plan.holes[g[0]];
            let mut name = format!("Hole {} \u{2300}{:.3}", n + 1, 2.0 * h.r);
            if let Some(t) = &h.thread {
                name.push_str(&format!(" ({t} tap drill)"));
            }
            n += 1;
            c.push(json!({"command": "solid.cylinder", "params": {"radius": r6(h.r), "height": r6(h.len), "base": p3(h.start), "axis": p3(h.dir),
                "operation": "cut", "targets": [body], "name": name}}));
            c.extend(tip_cmds(h, &name, false));
            c.extend(csk_cmds(h, &name, false));
            continue;
        }
        let h = &plan.holes[g[0]];
        let label = if g.len() == 1 { format!("Hole {}", n + 1) } else { format!("Holes {}-{}", n + 1, n + g.len()) };
        n += g.len();
        let mut name = format!("{label} \u{2300}{:.3}", 2.0 * h.r);
        if let Some(t) = &h.thread {
            name.push_str(&format!(" ({t} tap drill)"));
        }
        // the sketch faces along the holes, through the point of their start plane nearest the origin
        let d = h.dir;
        let hh = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let x = unit(sub(hh, mul(d, dot(hh, d))));
        let y = cross(d, x);
        let o = mul(d, dot(h.start, d));
        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(o), "x_dir": p3(x), "y_dir": p3(y)}, "name": format!("{name} sketch")}}));
        // (the first dimensioned and placed; the others equal to it and placed from it, then
        // Auto Constrain gives the spacing still free)
        for (j, &k) in g.iter().enumerate() {
            let q = sub(plan.holes[k].start, o);
            let circle = json!({"center": [r4(dot(q, x)), r4(dot(q, y))], "radius": r4(h.r)});
            if j == 0 || !DRAWING_DIMS.with(|d| d.get()) {
                c.push(json!({"command": "sketch.draw.dimensioned", "params": {"command": "sketch.circle.center", "params": circle, "as_drawn": true, "locate": true}}));
            } else {
                c.push(json!({"command": "sketch.circle.center", "params": circle}));
            }
        }
        if g.len() > 1 && DRAWING_DIMS.with(|d| d.get()) {
            finish_sketch(&mut c, true);
        } else {
            c.push(json!({"command": "sketch.finish", "params": {}}));
        }
        c.push(json!({"command": "solid.extrude", "params": {"distance": r6(h.len), "operation": "cut", "targets": [body], "name": name}}));
        for (j, &k) in g.iter().enumerate() {
            let nm = if g.len() == 1 { name.clone() } else { format!("Hole {} \u{2300}{:.3}", n - g.len() + j + 1, 2.0 * h.r) };
            c.extend(tip_cmds(&plan.holes[k], &nm, true));
            c.extend(csk_cmds(&plan.holes[k], &nm, true));
        }
    }
    // curved hole floors, joined back
    for (k, (start, dir, r, len)) in plan.floors.iter().enumerate() {
        c.push(json!({"command": "solid.cylinder", "params": {"radius": r6(*r), "height": r6(*len), "base": p3(*start), "axis": p3(*dir),
            "operation": "join", "targets": [body], "name": format!("Hole floor {} \u{2300}{:.3}", k + 1, 2.0 * r)}}));
    }
    // (each radius and kind together: constant rounds, curvature-continuous ones; pass by pass)
    let mut radii: Vec<(f64, bool, u8)> = Vec::new();
    for f in &plan.fillets {
        if !radii.iter().any(|(r, g, ps)| (r - f.r).abs() < 1e-6 && *g == f.g2 && *ps == f.pass) {
            radii.push((f.r, f.g2, f.pass));
        }
    }
    radii.sort_by_key(|x| x.2);
    for (k, (r, g2, pass)) in radii.iter().enumerate() {
        let edges: Vec<Value> = plan.fillets.iter().filter(|f| (f.r - r).abs() < 1e-6 && f.g2 == *g2 && f.pass == *pass).map(|f| p3(f.at)).collect();
        let p = json!({"edges": edges, "radius": r6(*r), "tangent_chain": *pass > 0, "body": body, "name": format!("Fillet {} r{:.3}", k + 1, r)});
        // (a curvature-continuous round is made circular: SolidCraft's curvature fillet takes off
        // what a circular one of its radius does and doesn't build round a corner, so the check
        // allows for what Fusion's took off beyond that; see `g2_volume`)
        let _ = g2;
        c.push(json!({"command": "solid.fillet", "params": p}));
    }
    let mut sizes: Vec<(f64, f64)> = Vec::new();
    for ch in &plan.chamfers {
        if !sizes.iter().any(|s| (s.0 - ch.first).abs() < 1e-6 && (s.1 - ch.second).abs() < 1e-6) {
            sizes.push((ch.first, ch.second));
        }
    }
    // pass by pass (an edge a chamfer makes is chamfered after it), each size together
    let mut k = 0;
    let passes = plan.chamfers.iter().map(|c| c.pass).max().map(|m| m + 1).unwrap_or(0);
    for pass in 0..passes {
    for (a, b2) in sizes.iter() {
        let same = |ch: &&Chamfer| (ch.first - a).abs() < 1e-6 && (ch.second - b2).abs() < 1e-6;
        {
            let edges: Vec<Value> = plan.chamfers.iter().filter(same).filter(|ch| ch.pass == pass).map(|ch| p3(ch.at)).collect();
            if edges.is_empty() {
                continue;
            }
            k += 1;
            let mut p = json!({"edges": edges, "distance": r6(*a), "tangent_chain": false, "body": body, "name": format!("Chamfer {} {:.3}", k, a)});
            if (a - b2).abs() > 1e-4 {
                p["distance2"] = json!(r6(*b2));
            }
            c.push(json!({"command": "solid.chamfer", "params": p}));
        }
    }
    }
    for (k, (at, n, sz)) in plan.corner_cuts.iter().enumerate() {
        // a square on the corner's plane, cut outward: only the corner lies beyond it
        let h = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let x = unit(cross(h, *n));
        let y = cross(*n, x);
        let m = sz * 3.0;
        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*at), "x_dir": p3(x), "y_dir": p3(y)}, "name": format!("Corner {} outline", k + 1)}}));
        c.push(json!({"command": "sketch.rectangle.two_point", "params": {"p0": [r6(-m), r6(-m)], "p1": [r6(m), r6(m)]}}));
        finish_sketch(&mut c, constrained);
        c.push(json!({"command": "solid.extrude", "params": {"distance": r6(m), "operation": "cut", "targets": [body], "name": format!("Corner {}", k + 1)}}));
    }
    // a half of a whole part: the whole cut back to the plane it was split on
    if let Some((o, n, sz)) = &plan.half {
        let h = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let x = unit(cross(h, *n));
        let y = cross(*n, x);
        let m = sz * 3.0;
        c.push(json!({"command": "sketch.create", "params": {"plane": {"origin": p3(*o), "x_dir": p3(x), "y_dir": p3(y)}, "name": "Split outline"}}));
        c.push(json!({"command": "sketch.rectangle.two_point", "params": {"p0": [r6(-m), r6(-m)], "p1": [r6(m), r6(m)]}}));
        finish_sketch(&mut c, constrained);
        c.push(json!({"command": "solid.extrude", "params": {"distance": r6(m), "operation": "cut", "targets": [body], "name": "Split"}}));
    }
    for (ct, n) in &plan.threads {
        let mut p = json!({"face": p3(ct.face), "from": p3(ct.from), "designation": n, "modeled": false, "length": r6(ct.length), "name": format!("Thread {n}")});
        if ct.offset > 1e-6 {
            p["offset"] = json!(r6(ct.offset));
        }
        c.push(json!({"command": "solid.thread", "params": p}));
    }
    // tapped holes: the thread over the whole drilled face
    for h in &plan.holes {
        let Some(t) = &h.thread else { continue };
        let Some(n) = sc_designation(t, 2.0 * h.r, true) else { continue };
        let (pu, _) = frame_of(h.dir);
        let face = add(add(h.start, mul(h.dir, h.len / 2.0)), mul(pu, h.r));
        c.push(json!({"command": "solid.thread", "params": {"face": p3(face), "designation": n, "modeled": false, "name": format!("Thread {n}")}}));
    }
    json!({ "commands": c })
}

/// Is a point on the outline (within 1e-4 mm)?
fn near_outline(ents: &[Ent], p: [f64; 2]) -> bool {
    let seg = |a: [f64; 2], b: [f64; 2]| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let k = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        (p[0] - a[0] - k * dx).hypot(p[1] - a[1] - k * dy)
    };
    ents.iter().any(|e| match e {
        Ent::Line(a, b) => seg(*a, *b) < 1e-4,
        Ent::Circle { c, r } => ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() < 1e-4,
        Ent::Ellipse { c, u, rb } => {
            let l = u[0].hypot(u[1]);
            let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
            let (s, t) = ((dx * u[0] + dy * u[1]) / (l * l), (-dx * u[1] + dy * u[0]) / (l * rb));
            (s * s + t * t - 1.0).abs() < 1e-4
        }
        sp @ Ent::Spline { .. } => spl_dist(sp, p) < 1e-4,
        Ent::Arc { s, e, m } => match circle3(*s, *m, *e) {
            Some((c, r)) => {
                ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() < 1e-4
                    && (p[0] - m[0]).hypot(p[1] - m[1]) <= (s[0] - m[0]).hypot(s[1] - m[1]).max((e[0] - m[0]).hypot(e[1] - m[1])) + 1e-4
            }
            None => seg(*s, *e) < 1e-4,
        },
    })
}

fn circle3(s: [f64; 2], m: [f64; 2], e: [f64; 2]) -> Option<([f64; 2], f64)> {
    let (ax, ay, bx, by, cx, cy) = (s[0], s[1], m[0], m[1], e[0], e[1]);
    let dd = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if dd.abs() < 1e-12 {
        return None;
    }
    let ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / dd;
    let uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / dd;
    Some(([ux, uy], (ax - ux).hypot(ay - uy)))
}

/// Snap ends that meet (within 0.002 mm); every end must meet exactly one other.
/// Where two outline pieces, carried on past their ends (a line along itself, an arc round
/// its circle), cross: the crossing nearest `near`.
fn meet(a: &Ent, b: &Ent, near: [f64; 2]) -> Option<[f64; 2]> {
    enum G {
        L([f64; 2], [f64; 2]),
        C([f64; 2], f64),
    }
    let g = |e: &Ent| match e {
        Ent::Line(p, q) => {
            let l = (q[0] - p[0]).hypot(q[1] - p[1]);
            (l > 1e-12).then(|| G::L(*p, [(q[0] - p[0]) / l, (q[1] - p[1]) / l]))
        }
        Ent::Arc { s, e, m } => circle3(*s, *m, *e).map(|(c, r)| G::C(c, r)),
        _ => None,
    };
    let line_circle = |p: [f64; 2], d: [f64; 2], c: [f64; 2], r: f64| -> Vec<[f64; 2]> {
        let f = [p[0] - c[0], p[1] - c[1]];
        let bq = f[0] * d[0] + f[1] * d[1];
        let disc = bq * bq - (f[0] * f[0] + f[1] * f[1] - r * r);
        if disc < 0.0 {
            return Vec::new();
        }
        let sq = disc.sqrt();
        [-bq - sq, -bq + sq].iter().map(|t| [p[0] + d[0] * t, p[1] + d[1] * t]).collect()
    };
    let pts: Vec<[f64; 2]> = match (g(a)?, g(b)?) {
        (G::L(p, d), G::L(q, e)) => {
            let den = d[0] * e[1] - d[1] * e[0];
            if den.abs() < 1e-9 {
                return None;
            }
            let t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den;
            vec![[p[0] + d[0] * t, p[1] + d[1] * t]]
        }
        (G::L(p, d), G::C(c, r)) | (G::C(c, r), G::L(p, d)) => line_circle(p, d, c, r),
        (G::C(c1, r1), G::C(c2, r2)) => {
            let dx = [c2[0] - c1[0], c2[1] - c1[1]];
            let dl = dx[0].hypot(dx[1]);
            if dl < 1e-12 {
                return None;
            }
            let x = (dl * dl + r1 * r1 - r2 * r2) / (2.0 * dl);
            let h2 = r1 * r1 - x * x;
            if h2 < 0.0 {
                return None;
            }
            let (ux, h) = ([dx[0] / dl, dx[1] / dl], h2.sqrt());
            let base = [c1[0] + ux[0] * x, c1[1] + ux[1] * x];
            vec![[base[0] - ux[1] * h, base[1] + ux[0] * h], [base[0] + ux[1] * h, base[1] - ux[0] * h]]
        }
    };
    pts.into_iter().min_by(|p, q| (p[0] - near[0]).hypot(p[1] - near[1]).total_cmp(&(q[0] - near[0]).hypot(q[1] - near[1])))
}

fn close(mut ents: Vec<Ent>, what: &str) -> Result<Vec<Ent>, String> {
    let mut ends: Vec<[f64; 2]> = Vec::new();
    for e in &ents {
        if let Some((a, b)) = ends_of(e) {
            ends.extend([a, b]);
        }
    }
    // each end meets its nearest other end (not its own entity's), and that one it
    let dd = |i: usize, j: usize| (ends[i][0] - ends[j][0]).hypot(ends[i][1] - ends[j][1]);
    let nearest = |i: usize| (0..ends.len()).filter(|&j| j != i && j != (i ^ 1)).min_by(|&a, &b| dd(i, a).total_cmp(&dd(i, b)));
    // (the pieces with ends, in order: ends 2k and 2k+1 are piece k's)
    let open: Vec<&Ent> = ents.iter().filter(|e| ends_of(e).is_some()).collect();
    let mut snapped = ends.clone();
    for i in 0..ends.len() {
        let Some(j) = nearest(i) else { return Err(format!("{what} whose outline doesn't close")) };
        if nearest(j) != Some(i) {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("outline gap: end {:?} has no mutual nearest end (gap {:.3})", ends[i], dd(i, j));
            }
            return Err(format!("{what} whose outline doesn't close"));
        }
        // (a spline's end moves to the line or arc it meets, which stays exact: Fusion's
        // spline walls meet their neighbours only to its edge tolerance)
        let spl = |k: usize| matches!(open[k / 2], Ent::Spline { .. });
        if spl(i) != spl(j) && dd(i, j) < 0.01 {
            snapped[i] = if spl(i) { ends[j] } else { ends[i] };
            continue;
        }
        if dd(i, j) < if spl(i) { 0.01 } else { 0.002 } {
            snapped[i] = [(ends[i][0] + ends[j][0]) / 2.0, (ends[i][1] + ends[j][1]) / 2.0];
            continue;
        }
        // A gap where a small round was left off (an edge break made sharp): the two pieces
        // carried on, each its own way, to the corner where they meet.
        let mid = [(ends[i][0] + ends[j][0]) / 2.0, (ends[i][1] + ends[j][1]) / 2.0];
        // (a round of up to a few mm left off: a pocket's corner rounds filleted afterwards)
        match (dd(i, j) < 5.0).then(|| meet(open[i / 2], open[j / 2], mid)).flatten() {
            Some(p) if (p[0] - mid[0]).hypot(p[1] - mid[1]) < dd(i, j).max(1.0) => snapped[i] = p,
            _ => {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("outline gap: ends {:?} and {:?} too far apart to meet (gap {:.3})", ends[i], ends[j], dd(i, j));
                }
                return Err(format!("{what} whose outline doesn't close"));
            }
        }
    }
    let mut k = 0;
    for e in ents.iter_mut() {
        if ends_of(e).is_none() {
            continue;
        }
        match e {
            Ent::Line(a, b) => {
                *a = snapped[k];
                *b = snapped[k + 1];
            }
            Ent::Arc { s, e, .. } => {
                *s = snapped[k];
                *e = snapped[k + 1];
            }
            Ent::Spline { p, .. } => {
                let n = p.len() - 1;
                p[0] = snapped[k];
                p[n] = snapped[k + 1];
            }
            _ => {}
        }
        k += 2;
    }
    Ok(ents)
}

/// The arc of a circle (centre c, radius r, in the profile plane) that covers every
/// point: it leaves out the widest gap between them.
fn covering_arc(c: [f64; 2], r: f64, pts: &[[f64; 2]]) -> Option<Ent> {
    let mut angs: Vec<f64> = pts.iter().map(|p| angle(c, *p)).collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    angs.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if angs.len() < 2 {
        return None;
    }
    let mut gap = (angs[0] + 2.0 * PI - angs[angs.len() - 1], angs.len() - 1);
    for w in 0..angs.len() - 1 {
        let g = angs[w + 1] - angs[w];
        if g > gap.0 {
            gap = (g, w);
        }
    }
    let start = angs[(gap.1 + 1) % angs.len()];
    let end = angs[gap.1];
    let span = (end - start).rem_euclid(2.0 * PI);
    let pt = |a: f64| [c[0] + r * a.cos(), c[1] + r * a.sin()];
    Some(Ent::Arc { s: pt(start), e: pt(end), m: pt(start + span / 2.0) })
}

fn ends_of(e: &Ent) -> Option<([f64; 2], [f64; 2])> {
    match e {
        Ent::Line(a, b) => Some((*a, *b)),
        Ent::Arc { s, e, .. } => Some((*s, *e)),
        // (a closed spline, a whole loop, has no ends)
        Ent::Spline { p, .. } => {
            let (a, b) = (p[0], p[p.len() - 1]);
            ((a[0] - b[0]).hypot(a[1] - b[1]) > 1e-6).then_some((a, b))
        }
        Ent::Circle { .. } | Ent::Ellipse { .. } => None,
    }
}

/// A turned part: every face round one axis gives a piece of the half-profile; the
/// profile, closed along the axis, is revolved. Flat faces along the axis (a hex nut or
/// bolt head, a square, a flat on a shaft) are cut afterwards. The axis tried first is
/// the widest outside cylinder's, then every other one, the most faces first.
fn turned_axes(b: &Brep) -> Result<Vec<Line>, String> {
    let none = || "not machined from a block or turned on a lathe (no stock found)".to_string();
    let mut axes: Vec<(Line, usize, f64)> = Vec::new(); // line, faces on it, widest outside cylinder
    for f in &b.faces {
        let (l, outside_r) = match f.surf {
            Surf::Cyl { o, a, r } => (Line::of(o, a), if f.reversed { 0.0 } else { r }),
            Surf::Cone { o, a, .. } => (Line::of(o, a), 0.0),
            Surf::Torus { c, a, .. } => (Line::of(c, a), 0.0),
            _ => continue,
        };
        match axes.iter_mut().find(|x| x.0.same(&l)) {
            Some(x) => {
                x.1 += 1;
                x.2 = x.2.max(outside_r);
            }
            None => axes.push((l, 1, outside_r)),
        }
    }
    // (a domed end, a sphere centred on an axis, is that axis's too: an acorn nut's dome and
    // its bore)
    for f in &b.faces {
        if let Surf::Sphere { c, r } = f.surf {
            for x in axes.iter_mut() {
                if x.0.dist(c) < TOL {
                    x.1 += 1;
                    if !f.reversed {
                        x.2 = x.2.max(r);
                    }
                }
            }
        }
    }
    // A modelled thread: a helical face, whose screw motion's axis is the thread's (a pin with
    // no round face but its thread, whose end face's corners all lie on one side)
    for f in &b.faces {
        if !matches!(f.surf, Surf::Other(_)) || f.mesh.len() < 20 {
            continue;
        }
        if let Some((o, a, k)) = screw(f, 1e-3) {
            let l = Line::of(o, a);
            if k.abs() > 1e-4 {
                // (tried first: a thread's own axis is exact)
                match axes.iter_mut().find(|x| x.0.same(&l)) {
                    Some(x) => x.2 = f64::MAX,
                    None => axes.push((l, 2, f64::MAX)),
                }
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("thread axis {:?} {:?} (pitch {:.4})", l.f, l.d, 2.0 * PI * k.abs());
                }
            }
        }
    }
    // A threaded rod or a bolt with no round face: the axis through the middle of its end
    // faces (a disc's or a hexagon's box is centred on it).
    if b.faces.iter().any(|f| matches!(f.surf, Surf::Other(_))) {
        for f in &b.faces {
            if let Some((_, n)) = f.plane_normal() {
                // (the corners' average: a hexagon's is its centre exactly; a disc has one corner)
                let mut cs: Vec<V3> = Vec::new();
                for p in &f.verts {
                    if !cs.iter().any(|q| dist(*q, *p) < 1e-6) {
                        cs.push(*p);
                    }
                }
                let c = if cs.len() >= 3 { mul(cs.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / cs.len() as f64) } else { f.centre() };
                let l = Line::of(c, n);
                if !f.verts.is_empty() && !axes.iter().any(|x| x.0.same(&l)) && b.faces.iter().filter(|g| matches!(g.plane_normal(), Some((_, m)) if dot(m, n).abs() > 1.0 - ANG)).count() >= 2 {
                    axes.push((l, 0, 0.0));
                }
            }
        }
    }
    if axes.is_empty() {
        return Err(none());
    }
    let widest = (0..axes.len()).max_by(|&i, &j| axes[i].2.total_cmp(&axes[j].2)).unwrap();
    let mut order: Vec<usize> = (0..axes.len()).filter(|&i| i != widest).collect();
    order.sort_by(|&i, &j| axes[j].1.cmp(&axes[i].1));
    order.insert(0, widest);
    Ok(order.into_iter().filter(|&i| !(axes[i].1 == 1 && axes[i].2 == 0.0)).take(10).map(|i| axes[i].0).collect())
}

/// A flat face along the axis, as a line in the cross-section: n2 . p = h, n2 pointing
/// out of the material.
struct Flat {
    n2: [f64; 2],
    h: f64,
    faces: Vec<usize>,
}

/// A shallow pad or recess on a face across the axis (a raised mark on a flywheel's web): a
/// flat across the axis, clear of it, whose walls all run from it to one other face across
/// the axis and no further. Not the turned shape's: its faces stay out of the flats and the
/// profile, and the pockets (a boss when it stands up) take them.
fn pad_faces(b: &Brep, main: Line) -> Vec<usize> {
    let (d, f) = (main.d, main.f);
    let (mut tlo, mut thi) = (f64::INFINITY, f64::NEG_INFINITY);
    for fc in &b.faces {
        for p in &fc.verts {
            tlo = tlo.min(main.t(*p));
            thi = thi.max(main.t(*p));
        }
    }
    let mut pad_faces: Vec<usize> = Vec::new();
    for (pi, pf) in b.faces.iter().enumerate() {
        let Surf::Plane { n, o } = pf.surf else { continue };
        let tp = main.t(o);
        if dot(n, d).abs() < 1.0 - ANG || tp < tlo + TOL || tp > thi - TOL || pf.verts.is_empty() || !pf.bbox.iter().all(|v| v.is_finite()) {
            continue;
        }
        let p0 = add(f, mul(d, tp));
        if !(0..3).filter(|&k| d[k].abs() < 0.5).any(|k| p0[k] < pf.bbox[k] - TOL || p0[k] > pf.bbox[k + 3] + TOL) {
            continue;
        }
        let walls: Vec<usize> = pf.neighbours.clone();
        let wall_ok = |j: usize| -> bool {
            let g = &b.faces[j];
            match g.surf {
                Surf::Plane { n: nj, .. } => dot(nj, d).abs() < ANG,
                Surf::Cyl { a, .. } => dot(a, d).abs() > 1.0 - ANG && g.sweep < PI,
                _ => false,
            }
        };
        if walls.len() < 3 || !walls.iter().all(|&j| wall_ok(j)) {
            continue;
        }
        // the walls' far end: one t, short of the part's ends on the pad's side
        let ts: Vec<f64> = walls.iter().flat_map(|&j| b.faces[j].verts.iter().map(|p| main.t(*p))).collect();
        let (w0, w1) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let tq = if (w0 - tp).abs() < TOL { w1 } else if (w1 - tp).abs() < TOL { w0 } else { continue };
        if (tq - tp).abs() < TOL || (tq - tp).abs() > 0.25 * (thi - tlo) {
            continue;
        }
        // (each wall meets a face across the axis at that far end: the face the pad stands on)
        let base = |j: usize| {
            b.faces[j].neighbours.iter().any(|&k| k != pi && matches!(b.faces[k].surf, Surf::Plane { n: nk, o: ok } if dot(nk, d).abs() > 1.0 - ANG && (main.t(ok) - tq).abs() < TOL))
        };
        if !walls.iter().all(|&j| base(j)) {
            continue;
        }
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  pad or recess on face {pi} at t {tp:.4} (walls {walls:?} to t {tq:.4}): left to the pockets");
        }
        pad_faces.push(pi);
        pad_faces.extend(walls);
    }
    pad_faces
}

/// A blind hole drilled in across a turned part's axis whose floor is a strip of a cylinder
/// round that axis (it stops on a turned diameter, as a setscrew hole drilled to a hub's
/// former size). (floor face, hole face, the floor's radius) for each. The hole is cut
/// deeper and the floor's cylinder joined back over the hole's width; see `Plan::floors`.
fn curved_floors(b: &Brep, main: Line) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for (i, fc) in b.faces.iter().enumerate() {
        let Surf::Cyl { o, a, r: rf } = fc.surf else { continue };
        if fc.reversed || !Line::of(o, a).same(&main) || fc.sweep > 0.5 * PI || fc.neighbours.is_empty() {
            continue;
        }
        // (one wall round it: an inside cylinder across the axis, aimed at it, narrower than the floor)
        let hole = fc.neighbours.iter().copied().find(|&j| {
            matches!(b.faces[j].surf, Surf::Cyl { o: oh, a: ah, r: rh } if b.faces[j].reversed && dot(ah, main.d).abs() < ANG
                && line_gap(Line::of(oh, ah), main) < 0.25 * rh && rh < rf)
        });
        let Some(j) = hole else { continue };
        if fc.neighbours.iter().any(|&k| k != j) {
            continue;
        }
        let Surf::Cyl { o: oh, a: ah, r: rh } = b.faces[j].surf else { continue };
        let hl = Line::of(oh, ah);
        // (all the floor inside the hole's circle)
        if !fc.verts.iter().all(|p| hl.dist(*p) < rh + 0.01) {
            continue;
        }
        // (the floor's cylinder, a little wider than the hole, lies in material: no other face reaches into it)
        let tc = main.t(oh);
        let (s0, s1) = (tc - rh - 0.5, tc + rh + 0.5);
        let clear = b.faces.iter().enumerate().all(|(k, g)| {
            k == i || k == j || g.verts.iter().chain(std::iter::once(&g.centre())).all(|p| {
                let t = main.t(*p);
                t < s0 - TOL || t > s1 + TOL || main.dist(*p) > rf + TOL
            })
        });
        if !clear {
            continue;
        }
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  curved floor: face {i} (r {rf:.4}) ends hole face {j} (r {rh:.4})");
        }
        out.push((i, j, rf));
    }
    out
}

/// The shortest distance between two lines (parallel ones: between them).
fn line_gap(l: Line, m: Line) -> f64 {
    let c = cross(l.d, m.d);
    let n = norm(c);
    if n < 1e-9 {
        return m.dist(l.f);
    }
    dot(sub(m.f, l.f), mul(c, 1.0 / n)).abs()
}

fn turned_on(b: &Brep, main: Line, slack: f64, apart: &[usize]) -> Result<(Stock, Vec<usize>), String> {
    let none = || "not machined from a block or turned on a lathe (no stock found)".to_string();
    let (d, f) = (main.d, main.f);
    let h = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit(sub(h, mul(d, dot(h, d))));
    let w = cross(d, u);
    let tr = |p: V3| [main.t(p), main.dist(p)];
    let q2 = |p: V3| {
        let v = sub(p, f);
        [dot(v, u), dot(v, w)]
    };
    let on_axis = |c: V3| main.dist(c) < TOL;
    if b.faces.iter().any(|f| matches!(f.surf, Surf::Ellip { .. })) {
        return Err("an elliptic face (not turned)".into());
    }

    let (mut tlo, mut thi) = (f64::INFINITY, f64::NEG_INFINITY);
    for fc in &b.faces {
        for p in &fc.verts {
            tlo = tlo.min(main.t(*p));
            thi = thi.max(main.t(*p));
        }
    }
    // Keyways: a flat floor facing out, with a wall either side of it facing the other
    // across it. Each is sketched on its floor and cut outward; each end runs off the
    // part, stops square, or is rounded (an end mill's).
    let mut keyways: Vec<Prism> = Vec::new();
    // (a branch's faces are the bosses': left out, as a keyway's are)
    let mut keyway_faces: Vec<usize> = apart.to_vec();
    let rmax_kw = b.faces.iter().flat_map(|fc| fc.verts.iter()).map(|p| main.dist(*p)).fold(0.0, f64::max) + 1.0;
    for (fi, fc) in b.faces.iter().enumerate() {
        let Some((o, n3)) = fc.plane_normal() else { continue };
        let hf = dot(sub(o, f), n3);
        if dot(n3, d).abs() > ANG || hf < TOL || keyway_faces.contains(&fi) {
            continue;
        }
        // its walls: planes along the axis, square to it, facing into the keyway
        let walls: Vec<(usize, V3, f64)> = fc
            .neighbours
            .iter()
            .filter_map(|&j| {
                let (oj, nj) = b.faces[j].plane_normal()?;
                (dot(nj, d).abs() < ANG && dot(nj, n3).abs() < ANG).then(|| (j, nj, dot(sub(oj, f), nj)))
            })
            .collect();
        if walls.len() != 2 || dot(walls[0].1, walls[1].1) > -1.0 + ANG || walls.iter().any(|x| x.2 > -TOL) {
            continue;
        }
        let y3 = cross(n3, d); // the sketch's y: d x y3 = n3
        let wy = |k: usize| walls[k].2 * dot(walls[k].1, y3).signum(); // the wall's place along y3
        let (ya, yb) = (wy(0).min(wy(1)), wy(0).max(wy(1)));
        let yof = |p: V3| dot(sub(p, f), y3);
        if !fc.verts.iter().all(|p| yof(*p) > ya - TOL && yof(*p) < yb + TOL) {
            continue;
        }
        let half = (yb - ya) / 2.0;
        let ym = (ya + yb) / 2.0;
        let mut faces = vec![fi, walls[0].0, walls[1].0];
        let (mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in &faces {
            for p in &b.faces[i].verts {
                w0 = w0.min(main.t(*p));
                w1 = w1.max(main.t(*p));
            }
        }
        // the faces round it: the ends
        let near: Vec<usize> = faces.iter().flat_map(|&i| b.faces[i].neighbours.iter().copied()).filter(|j| !faces.contains(j)).collect();
        let mut end = |we: f64, out: f64| -> Option<(f64, bool)> {
            // rounded: inside cylinders along the floor's normal, half the width, centred
            let rounds: Vec<(usize, f64)> = near
                .iter()
                .filter_map(|&j| match b.faces[j].surf {
                    Surf::Cyl { o, a, r } if b.faces[j].reversed && dot(a, n3).abs() > 1.0 - ANG && (r - half).abs() < TOL && (yof(o) - ym).abs() < TOL => Some((j, main.t(o))),
                    _ => None,
                })
                .filter(|x| (x.1 - we).abs() < TOL + slack || ((x.1 - we).abs() - half).abs() < TOL) // (the floor may run on to the round's tip)
                .collect();
            if let Some(&(_, tc)) = rounds.first() {
                faces.extend(rounds.iter().map(|x| x.0));
                // (a round end may be in two halves: take both)
                for &j in &near {
                    if let Surf::Cyl { o, a, r } = b.faces[j].surf {
                        if b.faces[j].reversed && dot(a, n3).abs() > 1.0 - ANG && (r - half).abs() < TOL && (main.t(o) - tc).abs() < TOL && !faces.contains(&j) {
                            faces.push(j);
                        }
                    }
                }
                return Some((tc, true));
            }
            if (we - out).abs() < TOL + slack {
                return Some((if out > we { out + 1.0 } else { out - 1.0 }, false));
            }
            // square: a flat across the axis between the walls
            for &j in &near {
                if let Some((po, n)) = b.faces[j].plane_normal() {
                    if dot(n, d).abs() > 1.0 - ANG && (main.t(po) - we).abs() < TOL + slack && b.faces[j].verts.iter().all(|p| yof(*p) > ya - TOL && yof(*p) < yb + TOL) {
                        faces.push(j);
                        return Some((main.t(po), false));
                    }
                }
            }
            None
        };
        let dbg = std::env::var_os("F3DCONVERT_DEBUG").is_some();
        let Some((ea, ra)) = end(w0, tlo) else {
            if dbg {
                eprintln!("  keyway on face {fi}: no end at t {w0:.4}");
            }
            continue;
        };
        let Some((eb, rb)) = end(w1, thi) else {
            if dbg {
                eprintln!("  keyway on face {fi}: no end at t {w1:.4}");
            }
            continue;
        };
        if dbg {
            eprintln!("  keyway on face {fi}: t {ea:.4}{} .. {eb:.4}{}, y {ya:.4}..{yb:.4}", if ra { " round" } else { "" }, if rb { " round" } else { "" });
        }
        let mut e = vec![Ent::Line([ea, ya], [eb, ya]), Ent::Line([eb, yb], [ea, yb])];
        e.push(if rb { Ent::Arc { s: [eb, ya], m: [eb + half, ym], e: [eb, yb] } } else { Ent::Line([eb, ya], [eb, yb]) });
        e.push(if ra { Ent::Arc { s: [ea, yb], m: [ea - half, ym], e: [ea, ya] } } else { Ent::Line([ea, yb], [ea, ya]) });
        // (the sketch's origin: the floor's foot on the axis)
        let origin = add(f, mul(n3, hf));
        keyways.push(Prism { t0: 0.0, t1: rmax_kw - hf, ents: e, name: format!("Keyway {}", keyways.len() + 1), plane: Some((origin, d, y3)) });
        keyway_faces.extend(faces);
    }
    let pad_faces: Vec<usize> = pad_faces(b, main).into_iter().chain(curved_floors(b, main).into_iter().map(|c| c.0)).collect();
    // Flat faces along the axis: the sides of a prism, or flats. Flats facing one way at
    // different depths are steps (a flat milled deeper along part of its length): their
    // stretches along the axis must not overlap.
    let tspan = |fs: &[usize]| -> (f64, f64) {
        let ts: Vec<f64> = fs.iter().flat_map(|&j| b.faces[j].verts.iter().map(|p| main.t(*p))).collect();
        (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let mut flats: Vec<Flat> = Vec::new();
    let mut inward: Vec<Flat> = Vec::new(); // a slot's walls, facing the axis
    // (the flat floor of a hole drilled in from the side, all inside the hole's circle, is
    // the hole's)
    let hole_floor = |fc: &Face, n: V3| -> bool {
        !fc.verts.is_empty()
            && b.faces.iter().any(|h| matches!(h.surf, Surf::Cyl { o, a, r } if h.reversed && dot(a, n).abs() > 1.0 - ANG
                && !Line::of(o, a).same(&main) && fc.verts.iter().all(|p| Line::of(o, a).dist(*p) < r + 0.01)))
    };
    for (i, fc) in b.faces.iter().enumerate() {
        if keyway_faces.contains(&i) || pad_faces.contains(&i) || fc.plane_normal().is_some_and(|(_, n)| dot(n, d).abs() < ANG && hole_floor(fc, n)) {
            continue;
        }
        if let Some((o, n)) = fc.plane_normal() {
            if dot(n, d).abs() < ANG {
                let n2 = [dot(n, u), dot(n, w)];
                let l = n2[0].hypot(n2[1]);
                let n2 = [n2[0] / l, n2[1] / l];
                let hh = dot(sub(o, f), n);
                let is_in = hh < TOL;
                let flats = if is_in { &mut inward } else { &mut flats };
                let same = |x: &Flat| (x.n2[0] - n2[0]).hypot(x.n2[1] - n2[1]) < ANG * 10.0;
                if let Some(x) = flats.iter_mut().find(|x| same(x) && (x.h - hh).abs() < TOL) {
                    x.faces.push(i);
                } else if !flats.iter().any(|x| same(x)) || !is_in {
                    flats.push(Flat { n2, h: hh, faces: vec![i] });
                } else {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("  two inward depths: face {i} n2 {n2:?} h {hh:.4} area {:.2}; others {:?}", fc.area, flats.iter().filter(|x| same(x)).map(|x| (x.h, x.faces.clone())).collect::<Vec<_>>());
                    }
                    return Err("flats at two depths on one side".into());
                }
            }
        }
    }
    // (steps: each depth on its own stretch of the axis)
    for k in 0..flats.len() {
        for j in k + 1..flats.len() {
            let (a, c) = (&flats[k], &flats[j]);
            if (a.n2[0] - c.n2[0]).hypot(a.n2[1] - c.n2[1]) < ANG * 10.0 {
                let ((a0, a1), (c0, c1)) = (tspan(&a.faces), tspan(&c.faces));
                let apart = a0.is_finite() && c0.is_finite() && a1 - a0 > TOL && c1 - c0 > TOL && (a1 <= c0 + TOL || c1 <= a0 + TOL);
                if !apart {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("  two depths: n2 {:?} h {:.4} t {:.4}..{:.4} | h {:.4} t {:.4}..{:.4}", a.n2, a.h, a0, a1, c.h, c0, c1);
                    }
                    return Err("flats at two depths on one side".into());
                }
            }
        }
    }
    // A part turned and then split in half on its axis (a split bush): one flat face through
    // the axis, all the material on one side of it.
    let mut split: Option<Flat> = None;
    if inward.len() == 1 && inward[0].h.abs() < TOL {
        let n2 = inward[0].n2;
        if b.faces.iter().all(|fc| {
            fc.verts.iter().all(|p| {
                let q = q2(*p);
                n2[0] * q[0] + n2[1] * q[1] < TOL
            })
        }) {
            split = inward.pop();
        }
    }
    flats.sort_by(|a, b| a.n2[1].atan2(a.n2[0]).total_cmp(&b.n2[1].atan2(b.n2[0])));
    let k = flats.len();
    // A screwdriver slot: two walls facing each other across the axis, open at one end of
    // the part, with a floor across the axis at the other end of the walls.
    let slot: Option<(f64, f64, f64, [f64; 2], f64, f64)> = match inward.len() {
        0 => None,
        2 if inward[0].n2[0] * inward[1].n2[0] + inward[0].n2[1] * inward[1].n2[1] < -1.0 + ANG * 10.0 => {
            let (mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY);
            for s in &inward {
                for &i in &s.faces {
                    for p in &b.faces[i].verts {
                        w0 = w0.min(main.t(*p));
                        w1 = w1.max(main.t(*p));
                    }
                }
            }
            // (t0, t1 of the cut, the floor's t, the walls' normal, the slot from h_a to h_b along it)
            if (thi - w1).abs() > TOL + slack && (w0 - tlo).abs() > TOL + slack {
                None // open at neither end: a slot milled into the side, the pockets' (below)
            } else if (thi - w1).abs() <= TOL + slack && (w0 - tlo).abs() <= TOL + slack {
                None // walls at both ends: slots milled into each end face in line, the pockets'
            } else if (thi - w1).abs() <= (w0 - tlo).abs() {
                Some((w0, thi + 1.0, w0, inward[0].n2, inward[0].h, -inward[1].h))
            } else {
                Some((tlo - 1.0, w1, w1, inward[0].n2, inward[0].h, -inward[1].h))
            }
        }
        _ => None,
    };
    // A socket (hex, square): walls facing the axis all the way round it, open at one end
    // of the part. (t of its inner end, t of the open end, the walls sorted by angle)
    let mut socket: Option<(f64, f64, Vec<usize>)> = None;
    // (a pair of walls facing each other that opens at neither end: left to the pockets)
    if slot.is_none() && inward.len() == 2 && inward[0].n2[0] * inward[1].n2[0] + inward[0].n2[1] * inward[1].n2[1] < -1.0 + ANG * 10.0 {
        inward.clear();
    }
    if slot.is_none() && !inward.is_empty() {
        let mut ord: Vec<usize> = (0..inward.len()).collect();
        ord.sort_by(|&a, &c| inward[a].n2[1].atan2(inward[a].n2[0]).total_cmp(&inward[c].n2[1].atan2(inward[c].n2[0])));
        let k2 = ord.len();
        let ring = k2 >= 3
            && inward.iter().all(|s| s.h < -TOL)
            && (0..k2).all(|i| {
                let (x, y) = (&inward[ord[i]], &inward[ord[(i + 1) % k2]]);
                let gap = (y.n2[1].atan2(y.n2[0]) - x.n2[1].atan2(x.n2[0])).rem_euclid(2.0 * PI);
                gap > 1e-3 && gap < PI - 1e-3
            });
        if !ring {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  inward flats: {:?}", inward.iter().map(|x| (x.n2, x.h, x.faces.clone(), x.faces.iter().map(|&j| b.faces[j].area).sum::<f64>())).collect::<Vec<_>>());
            }
            return Err("a flat-sided recess round the axis".into());
        }
        let (mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in &inward {
            for &i in &s.faces {
                for p in &b.faces[i].verts {
                    w0 = w0.min(main.t(*p));
                    w1 = w1.max(main.t(*p));
                }
            }
        }
        if (thi - w1).abs() < TOL {
            socket = Some((w0, w1, ord));
        } else if (w0 - tlo).abs() < TOL {
            socket = Some((w1, w0, ord));
        } else {
            return Err("a flat-sided recess that doesn't open at an end".into());
        }
    }
    let sock_t: Option<(f64, f64)> = socket.as_ref().map(|s| (s.0, s.1));
    let on_socket_wall = |p: V3| -> bool {
        sock_t.is_some() && {
            let q = q2(p);
            inward.iter().any(|s| (s.n2[0] * q[0] + s.n2[1] * q[1] - s.h).abs() < TOL + slack)
        }
    };
    // (the socket's walls are seen from the axis at no more than this radius)
    let sock_in = inward.iter().map(|s| -s.h).fold(f64::INFINITY, f64::min);
    let mut sock_floor: Option<f64> = None;
    let mut sock_cone: Option<(f64, f64)> = None; // the drill point's top: t, r
    let on_slot_wall = |p: V3| -> bool {
        let q = q2(p);
        inward.iter().any(|s| (s.n2[0] * q[0] + s.n2[1] * q[1] - s.h).abs() < TOL + slack)
    };
    let closed = k >= 3
        && (0..k).all(|i| {
            let a0 = flats[i].n2[1].atan2(flats[i].n2[0]);
            let a1 = flats[(i + 1) % k].n2[1].atan2(flats[(i + 1) % k].n2[0]);
            let gap = (a1 - a0).rem_euclid(2.0 * PI);
            gap > 1e-3 && gap < PI - 1e-3
        });
    // Rounded corners of a prism: outside cylinders along the axis, tangent to two sides.
    let mut corner_round: Vec<(usize, [f64; 2], f64, usize)> = Vec::new(); // side, centre, r, face
    if closed {
        for (i, fc) in b.faces.iter().enumerate() {
            if let Surf::Cyl { o, a, r } = fc.surf {
                if !fc.reversed && dot(a, d).abs() > 1.0 - ANG && !Line::of(o, a).same(&main) {
                    let c = q2(o);
                    let tangent = |s: &Flat| (s.h - (s.n2[0] * c[0] + s.n2[1] * c[1]) - r).abs() < TOL;
                    if let Some(s) = (0..k).find(|&s| tangent(&flats[s]) && tangent(&flats[(s + 1) % k])) {
                        corner_round.push((s, c, r, i));
                    } else {
                        return Err("a rounded edge along the axis that isn't a corner of the flats".into());
                    }
                }
            }
        }
    }
    // (only where the flats are along the axis: a round further along at the corners' radius
    // isn't on them)
    let (flo, fhi) = flats.iter().flat_map(|s| s.faces.iter()).flat_map(|&i| b.faces[i].verts.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| (m.0.min(main.t(*p)), m.1.max(main.t(*p))));
    // (a head's end face lies past the flats' own ends by the chamfer on its corners: up to
    // the corners' radius)
    let reach = TOL + slack.max(flats.iter().flat_map(|s| s.faces.iter()).flat_map(|&i| b.faces[i].verts.iter()).map(|p| main.dist(*p)).fold(0.0, f64::max));
    let on_flats = |p: V3| -> bool {
        let q = q2(p);
        let t = main.t(p);
        if flo.is_finite() && (t < flo - reach || t > fhi + reach) {
            return false;
        }
        // (a rounded edge moves a face's corner in from the flat by up to its radius)
        flats.iter().any(|s| (s.n2[0] * q[0] + s.n2[1] * q[1] - s.h).abs() < TOL + slack)
            || corner_round.iter().any(|(_, c, r, _)| ((q[0] - c[0]).hypot(q[1] - c[1]) - r).abs() < TOL)
    };

    // The prism's outline, and a radius clear of its corners.
    let mut outline: Vec<Ent> = Vec::new();
    let mut big = 0.0f64;
    if closed {
        let meet = |a: &Flat, b: &Flat| -> [f64; 2] {
            let det = a.n2[0] * b.n2[1] - a.n2[1] * b.n2[0];
            [(a.h * b.n2[1] - b.h * a.n2[1]) / det, (a.n2[0] * b.h - b.n2[0] * a.h) / det]
        };
        // each corner: (end on side s, start on side s+1)
        let mut ends: Vec<([f64; 2], [f64; 2])> = Vec::new();
        for s in 0..k {
            let (a, bb) = (&flats[s], &flats[(s + 1) % k]);
            let p = meet(a, bb);
            big = big.max(p[0].hypot(p[1]));
            match corner_round.iter().find(|x| x.0 == s) {
                Some((_, c, r, _)) => {
                    let pa = [c[0] + a.n2[0] * r, c[1] + a.n2[1] * r];
                    let pb = [c[0] + bb.n2[0] * r, c[1] + bb.n2[1] * r];
                    let m = [a.n2[0] + bb.n2[0], a.n2[1] + bb.n2[1]];
                    let ml = m[0].hypot(m[1]);
                    outline.push(Ent::Arc { s: pa, e: pb, m: [c[0] + m[0] / ml * r, c[1] + m[1] / ml * r] });
                    ends.push((pa, pb));
                }
                None => ends.push((p, p)),
            }
        }
        for s in 0..k {
            outline.push(Ent::Line(ends[(s + k - 1) % k].1, ends[s].0));
        }
        big = big * 1.05 + 0.1;
    }

    let mut ents: Vec<Ent> = Vec::new();
    let mut used: Vec<usize> = flats.iter().chain(inward.iter()).chain(split.iter()).flat_map(|s| s.faces.iter().copied()).collect();
    used.extend(corner_round.iter().map(|x| x.3));
    used.extend(keyway_faces.iter().copied());
    let mut planes: Vec<(f64, f64)> = Vec::new(); // t, outer r
    let mut ring_from: Vec<Option<f64>> = Vec::new(); // a ring round a prism: its inner r
    let mut plane_faces: Vec<usize> = Vec::new(); // the face of each
    let mut env: Vec<f64> = Vec::new(); // where the profile meets the prism's corners' radius
    let mut floor_at: Option<f64> = None;
    let flat_in = flats.iter().map(|s| s.h).fold(f64::INFINITY, f64::min);
    // A turned part whose own diameter meets the flats needs no envelope for them.
    let on_flats_exact = |p: V3| -> bool {
        let q = q2(p);
        flats.iter().any(|s| (s.n2[0] * q[0] + s.n2[1] * q[1] - s.h).abs() < TOL)
    };
    // (where the flats run along the axis: a diameter elsewhere, as wide as the corners, doesn't meet them)
    let (flo, fhi) = {
        let ts: Vec<f64> = flats.iter().flat_map(|s| s.faces.iter()).flat_map(|&j| b.faces[j].verts.iter().map(|p| main.t(*p))).collect();
        (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let envelope = closed
        && !b.faces.iter().any(|fc| matches!(fc.surf, Surf::Cyl { o, a, .. } if !fc.reversed && Line::of(o, a).same(&main)) && fc.verts.iter().any(|p| on_flats_exact(*p) && main.t(*p) > flo - TOL && main.t(*p) < fhi + TOL));
    for (i, fc) in b.faces.iter().enumerate() {
        if keyway_faces.contains(&i) || pad_faces.contains(&i) {
            continue;
        }
        let pts: Vec<[f64; 2]> = fc.verts.iter().map(|p| tr(*p)).collect();
        // (a face whose edge only touches the flats, as a chamfer's circle may, stops short of the corners)
        let far_on_flats = || -> bool {
            fc.verts.iter().copied().max_by(|p, q| main.dist(*p).total_cmp(&main.dist(*q))).map(|p| on_flats(p) && main.dist(p) > flat_in + TOL).unwrap_or(false)
        };
        match fc.surf {
            Surf::Plane { n, o } if dot(n, d).abs() > 1.0 - ANG && slot.map(|s| (main.t(o) - s.2).abs() < TOL + slack).unwrap_or(false) && fc.verts.iter().any(|p| on_slot_wall(*p)) => {
                used.push(i); // the slot's floor
                floor_at = Some(main.t(o));
            }
            Surf::Plane { n, o } if dot(n, d).abs() > 1.0 - ANG && sock_t.map(|s| (main.t(o) - s.0).abs() < TOL + slack).unwrap_or(false) && fc.verts.iter().any(|p| on_socket_wall(*p)) => {
                used.push(i); // the socket's floor
                sock_floor = Some(main.t(o));
            }
            // (a floor off to one side of the axis, its box clear of the axis, inside the part: a
            // blind hole's bottom or the floor of a slot milled into an end face, not a shoulder.
            // The holes and pockets take it)
            Surf::Plane { n, o }
                if dot(n, d).abs() > 1.0 - ANG
                    && main.t(o) > tlo + TOL
                    && main.t(o) < thi - TOL
                    && fc.bbox.iter().all(|v| v.is_finite())
                    && {
                        let p0 = add(f, mul(d, main.t(o)));
                        let m = TOL + slack;
                        (0..3).any(|k| p0[k] < fc.bbox[k] - m || p0[k] > fc.bbox[k + 3] + m)
                    }
                    // (and touching nothing on the part's outside: a shoulder split into pieces by
                    // a hex's corners meets the flats and the diameter beside it)
                    && !fc.neighbours.iter().any(|&j| {
                        let g = &b.faces[j];
                        flats.iter().any(|s| s.faces.contains(&j))
                            || !g.reversed
                                && match g.surf {
                                    Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. } => Line::of(o, a).same(&main),
                                    Surf::Torus { c, a, .. } => Line::of(c, a).same(&main),
                                    Surf::Sphere { c, .. } => main.dist(c) < TOL,
                                    _ => false,
                                }
                    })
                    // (nor the floor of a bore on the axis, split in two by a cross hole)
                    // (its other half at the same depth on that bore too: one face alone is off to one side)
                    && !fc.neighbours.iter().any(|&j| {
                        b.faces[j].reversed
                            && matches!(b.faces[j].surf, Surf::Cyl { o, a, .. } if Line::of(o, a).same(&main))
                            && b.faces[j].neighbours.iter().any(|&k| k != i && matches!(b.faces[k].surf, Surf::Plane { n: n2, o: o2 } if dot(n2, d).abs() > 1.0 - ANG && (main.t(o2) - main.t(o)).abs() < TOL))
                    }) => {}
            Surf::Plane { n, o } if dot(n, d).abs() > 1.0 - ANG => {
                let mut rmax = pts.iter().map(|p| p[1]).fold(0.0, f64::max);
                if rmax > TOL {
                    // (or one whose inner edge is the prism's corners: a square smaller than the
                    // diameter it steps down from, the ring between them)
                    let corners_on = fc.verts.iter().any(|p| on_flats_exact(*p) && main.dist(*p) > flat_in + TOL);
                    // (a ring whose inner edge alone is the prism's corners, its outer edge a
                    // diameter wider than the envelope (a flange behind a hex): it runs from the
                    // envelope out to that diameter; inside the envelope at its place is the
                    // prism's material, no face)
                    let ring = envelope && corners_on && !far_on_flats() && rmax > big + TOL;
                    ring_from.push(if ring { Some(big) } else { None });
                    if envelope && (far_on_flats() || corners_on) {
                        if !ring {
                            rmax = big;
                        }
                        env.push(main.t(o));
                    }
                    planes.push((main.t(o), rmax));
                    plane_faces.push(i);
                    used.push(i);
                }
            }
            // (a narrow strip of a bore-like wall round the axis, clear of it: the outer wall of a
            // passage drilled along the part beside the bore, not a diameter. The pockets take it)
            Surf::Cyl { o, a, .. }
                if Line::of(o, a).same(&main)
                    && fc.reversed
                    && fc.sweep > 0.0
                    && fc.sweep < 0.5
                    && fc.bbox.iter().all(|v| v.is_finite())
                    && fc.verts.iter().all(|p| main.t(*p) > tlo - TOL && main.t(*p) < thi + TOL)
                    && {
                        let tm = fc.verts.iter().map(|p| main.t(*p)).sum::<f64>() / fc.verts.len().max(1) as f64;
                        let p0 = add(f, mul(d, tm));
                        let m = TOL + slack;
                        // (the axis's own coordinate along it is always inside the box: only the
                        // two across it tell)
                        (0..3).filter(|&k| d[k].abs() < 0.5).any(|k| p0[k] < fc.bbox[k] - m || p0[k] > fc.bbox[k + 3] + m)
                    } => {}
            Surf::Cyl { o, a, r } if Line::of(o, a).same(&main) => {
                let (t0, t1) = if fc.ax.0.is_finite() && fc.ax.1.is_finite() {
                    (main.t(add(o, mul(a, fc.ax.0))), main.t(add(o, mul(a, fc.ax.1))))
                } else {
                    // not measured: its corners' extent
                    let ts: Vec<f64> = fc.verts.iter().map(|p| main.t(*p)).collect();
                    (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                };
                if !(t0.is_finite() && t1.is_finite()) {
                    return Err("a round face that can't be measured".into());
                }
                ents.push(Ent::Line([t0.min(t1), r], [t0.max(t1), r]));
                used.push(i);
            }
            Surf::Cone { o, a, r, half } if Line::of(o, a).same(&main) => {
                let tan = half.tan();
                let mut ss: Vec<f64> = fc.verts.iter().map(|p| dot(sub(*p, o), a)).collect();
                ss.sort_by(|x, y| x.total_cmp(y));
                let (mut s0, mut s1) = (ss.first().copied().ok_or_else(none)?, ss.last().copied().ok_or_else(none)?);
                if s1 - s0 < TOL {
                    s0 = -r / tan; // a point: it runs to the apex
                }
                if envelope && far_on_flats() && tan.abs() > 1e-9 {
                    // a chamfer on the prism's corners: on out to the envelope
                    let se = (big - r) / tan;
                    if (r + s1 * tan) >= (r + s0 * tan) {
                        s1 = se;
                    } else {
                        s0 = se;
                    }
                    env.push(main.t(add(o, mul(a, se))));
                    if s0 > s1 {
                        std::mem::swap(&mut s0, &mut s1);
                    }
                }
                let at = |s: f64| [main.t(add(o, mul(a, s))), (r + s * tan).max(0.0)];
                if let Some(sk) = sock_t {
                    // a drill point under the socket, coming to a point on the axis
                    let (p0, p1) = (at(s0), at(s1));
                    let (lo, hi) = if p0[1] < p1[1] { (p0, p1) } else { (p1, p0) };
                    if fc.reversed && lo[1] < TOL && (hi[0] - sk.0).abs() < (lo[0] - sk.0).abs() && fc.verts.iter().all(|p| main.dist(*p) < TOL || on_socket_wall(*p) || (main.t(*p) - sk.0).abs() < TOL + slack) {
                        if hi[1] > sock_in + TOL {
                            return Err("a socket whose drill point runs into its corners".into());
                        }
                        sock_cone = Some((hi[0], hi[1]));
                    }
                }
                ents.push(Ent::Line(at(s0), at(s1)));
                used.push(i);
            }
            Surf::Torus { c, a, major, minor } if on_axis(c) && dot(a, d).abs() > 1.0 - ANG => {
                // (a spindle torus, its tube wider than its ring: a dome is the lemon inside it,
                // turned by the circle across the axis, not the apple outside)
                // (a dome whose edges are whole circles, no corners: where it reaches the axis,
                // and where it meets a round beside it, the two circles' crossing)
                let mut pts = pts.clone();
                pts.dedup_by(|p, q| (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-6);
                let found = pts.len() < 2 && fc.bbox.iter().all(|v| v.is_finite());
                if found {
                    let tc = main.t(c);
                    let in_box = |g: &Face, p: V3| (0..3).all(|k| p[k] > g.bbox[k] - 0.01 && p[k] < g.bbox[k + 3] + 0.01);
                    let t_span = |g: &Face| {
                        let ts: Vec<f64> = (0..8).map(|m| main.t([g.bbox[if m & 1 == 0 { 0 } else { 3 }], g.bbox[if m & 2 == 0 { 1 } else { 4 }], g.bbox[if m & 4 == 0 { 2 } else { 5 }]])).collect();
                        (ts.iter().copied().fold(f64::INFINITY, f64::min) - 0.01, ts.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 0.01)
                    };
                    if minor > major.abs() {
                        let h = (minor * minor - major * major).sqrt();
                        for t in [tc - h, tc + h] {
                            if in_box(fc, add(main.f, mul(main.d, t))) && !pts.iter().any(|p| (p[0] - t).abs() < 1e-6 && p[1].abs() < 1e-6) {
                                pts.push([t, 0.0]);
                            }
                        }
                    }
                    let (s0, s1) = t_span(fc);
                    for &j in &fc.neighbours {
                        let g = &b.faces[j];
                        let Surf::Torus { c: c2, a: a2, major: m2, minor: n2 } = g.surf else { continue };
                        if !on_axis(c2) || dot(a2, d).abs() < 1.0 - ANG || !g.bbox.iter().all(|v| v.is_finite()) {
                            continue;
                        }
                        let (g0, g1) = t_span(g);
                        let t2 = main.t(c2);
                        for m1 in [major, -major] {
                            for mm in [m2, -m2] {
                                for q in circle_cross([tc, m1], minor, [t2, mm], n2) {
                                    if q[1] > 1e-6 && q[0] > s0.max(g0) && q[0] < s1.min(g1) && !pts.iter().any(|p| (p[0] - q[0]).hypot(p[1] - q[1]) < 1e-4) {
                                        pts.push(q);
                                    }
                                }
                            }
                        }
                    }
                }
                // (a refitted spline may give the ring across the axis already: major below 0)
                let lemon = major > 0.0 && minor > major && !pts.is_empty() && {
                    let off = |m: f64| pts.iter().map(|p| ((p[0] - main.t(c)).hypot(p[1] - m) - minor).abs()).fold(0.0, f64::max);
                    off(-major) < 0.01 && off(major) > 0.01
                };
                let major = if lemon { -major } else { major };
                let pc = [main.t(c), major];
                // (only the crossings on this face's own circle)
                if found {
                    pts.retain(|p| ((p[0] - pc[0]).hypot(p[1] - pc[1]) - minor).abs() < 0.01);
                    // (both poles on the axis may seem to be the face's, its box loose: the one
                    // whose arc from the rim, turned, gives the face's area)
                    let poles: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[1].abs() < 1e-9).collect();
                    let rims: Vec<[f64; 2]> = pts.iter().copied().filter(|p| p[1].abs() >= 1e-9).collect();
                    if poles.len() == 2 && rims.len() == 1 && fc.area > 0.0 {
                        let area = |q: [f64; 2]| -> f64 {
                            let (a0, a1) = (angle(pc, rims[0]), angle(pc, q));
                            // (the way round that stays off the axis's far side)
                            let mut best = f64::INFINITY;
                            for da in [a1 - a0, a1 - a0 + 2.0 * PI, a1 - a0 - 2.0 * PI] {
                                let n = 400;
                                let (mut ar, mut ok) = (0.0, true);
                                for k in 0..n {
                                    let a = a0 + da * (k as f64 + 0.5) / n as f64;
                                    let r = pc[1] + minor * a.sin();
                                    if r < -1e-6 {
                                        ok = false;
                                        break;
                                    }
                                    ar += 2.0 * PI * r * minor * da.abs() / n as f64;
                                }
                                if ok && da.abs() <= 2.0 * PI {
                                    best = best.min((ar - fc.area).abs());
                                }
                            }
                            best
                        };
                        let keep = if area(poles[0]) <= area(poles[1]) { poles[0] } else { poles[1] };
                        pts = vec![rims[0], keep];
                    }
                }
                // (a round whose edges are whole circles has no corners: its ends are where it
                // touches the faces beside it, the feet of its centre on their profile lines)
                if pts.len() < 2 {
                    let foot = |p0: [f64; 2], p1: [f64; 2]| -> [f64; 2] {
                        let (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
                        let l2 = (dx * dx + dy * dy).max(1e-18);
                        let k = ((pc[0] - p0[0]) * dx + (pc[1] - p0[1]) * dy) / l2;
                        [p0[0] + k * dx, p0[1] + k * dy]
                    };
                    for &j in &fc.neighbours {
                        let g = &b.faces[j];
                        let line = match g.surf {
                            Surf::Cyl { o, a, r } if Line::of(o, a).same(&main) => Some(([main.t(o), r], [main.t(o) + 1.0, r])),
                            Surf::Cone { o, a, r, half } if Line::of(o, a).same(&main) => Some(([main.t(o), r], [main.t(add(o, a)), r + half.tan()])),
                            Surf::Plane { o, n } if dot(n, d).abs() > 1.0 - ANG => Some(([main.t(o), 0.0], [main.t(o), 1.0])),
                            _ => None,
                        };
                        if let Some((p0, p1)) = line {
                            let q = foot(p0, p1);
                            if ((q[0] - pc[0]).hypot(q[1] - pc[1]) - minor).abs() < 0.01 {
                                pts.push(q);
                            }
                        }
                    }
                }
                if envelope && far_on_flats() {
                    let far = pts.iter().copied().max_by(|p, q| p[1].total_cmp(&q[1])).unwrap();
                    let dr = big - major;
                    if dr.abs() > minor {
                        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                            eprintln!("  face {i}: round r {minor} at {:?} meets the corners' radius {big}, far point {far:?}", pc);
                        }
                        return Err("a rounded edge on a hex or square's corners".into());
                    }
                    let dt = (minor * minor - dr * dr).sqrt();
                    let t = if far[0] >= pc[0] { pc[0] + dt } else { pc[0] - dt };
                    pts.push([t, big]);
                    env.push(t);
                }
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() && covering_arc(pc, minor, &pts).is_none() {
                    eprintln!("  face {i}: torus round {pc:?} r {minor}, ends {pts:?}");
                }
                ents.push(covering_arc(pc, minor, &pts).ok_or_else(|| "a rounded edge whose ends can't be found".to_string())?);
                used.push(i);
            }
            Surf::Sphere { c, r } if on_axis(c) => {
                let pc = [main.t(c), 0.0];
                let mut q = pts.clone();
                let mut angs: Vec<f64> = q.iter().map(|p| angle(pc, *p)).collect();
                angs.sort_by(|x, y| x.total_cmp(y));
                angs.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
                if angs.len() < 2 {
                    // a cap with one edge runs to the pole at its end of the part
                    // (the pole the face reaches: its box's end there; a ball, more than half a
                    // sphere, reaches the pole at the far end from its edge)
                    let bb = fc.bbox;
                    let ts: Vec<f64> = (0..8)
                        .map(|k| main.t([bb[if k & 1 == 0 { 0 } else { 3 }], bb[if k & 2 == 0 { 1 } else { 4 }], bb[if k & 4 == 0 { 2 } else { 5 }]]))
                        .collect();
                    let tmax = ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let tmin = ts.iter().copied().fold(f64::INFINITY, f64::min);
                    q.push(if (tmax - (pc[0] + r)).abs() <= (tmin - (pc[0] - r)).abs() { [pc[0] + r, 0.0] } else { [pc[0] - r, 0.0] });
                }
                if envelope && far_on_flats() {
                    // a domed head over a hex: the dome runs on out past its corners
                    let far = q.iter().copied().max_by(|p, q| p[1].total_cmp(&q[1])).unwrap();
                    if big >= r {
                        return Err("a domed hex whose dome is smaller than its corners".into());
                    }
                    let dt = (r * r - big * big).sqrt();
                    let t = if far[0] >= pc[0] { pc[0] + dt } else { pc[0] - dt };
                    q.push([t, big]);
                    env.push(t);
                }
                ents.push(covering_arc(pc, r, &q).ok_or_else(|| "a domed end whose ends can't be found".to_string())?);
                used.push(i);
            }
            _ => {}
        }
    }
    // A modelled external thread: free-form faces round the axis, outside it. The shank is
    // made at the thread's major diameter (the diameter the chamfer or shoulder next to it
    // meets, else the crests), from end to end of the thread.
    let mut outer_thread: Option<(Vec<usize>, f64, Vec<f64>, Vec<CosThread>)> = None;
    // (a face's corners, or its box's when it has none, as a closed thread face may not)
    let pts_of = |i: usize| -> Vec<V3> {
        let fc = &b.faces[i];
        if !fc.verts.is_empty() {
            return fc.verts.clone();
        }
        let bb = fc.bbox;
        (0..8).map(|k| [bb[if k & 1 == 0 { 0 } else { 3 }], bb[if k & 2 == 0 { 1 } else { 4 }], bb[if k & 4 == 0 { 2 } else { 5 }]]).collect()
    };
    let tf_all: Vec<usize> = (0..b.faces.len())
        .filter(|&i| {
            let fc = &b.faces[i];
            matches!(fc.surf, Surf::Other(_)) && !keyway_faces.contains(&i) && {
                let rmax = pts_of(i).iter().map(|p| main.dist(*p)).fold(0.0, f64::max);
                main.dist(fc.centre()) < 0.95 * rmax
            }
        })
        .collect();
    // one thread per run of faces along the axis (a rod may be threaded at both ends)
    let span = |i: usize| {
        let ts: Vec<f64> = pts_of(i).iter().map(|p| main.t(*p)).collect();
        (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let mut runs_t: Vec<(f64, f64, Vec<usize>)> = Vec::new();
    let mut order_t = tf_all.clone();
    order_t.sort_by(|&a, &c| span(a).0.total_cmp(&span(c).0));
    for i in order_t {
        let (a, c) = span(i);
        match runs_t.last_mut() {
            Some(r) if a <= r.1 + 0.01 => {
                r.1 = r.1.max(c);
                r.2.push(i);
            }
            _ => runs_t.push((a, c, vec![i])),
        }
    }
    for (_, _, mut tf) in runs_t {
        {
            let (mut tlo, mut thi, mut rmax, mut rmin) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, f64::INFINITY);
            for &i in &tf {
                for p in &pts_of(i) {
                    tlo = tlo.min(main.t(*p));
                    thi = thi.max(main.t(*p));
                    rmax = rmax.max(main.dist(*p));
                    rmin = rmin.min(main.dist(*p));
                }
            }
            let mut ends: Vec<[f64; 2]> = Vec::new();
            for e in &ents {
                if let Some((a, b2)) = ends_of(e) {
                    ends.extend([a, b2]);
                }
            }
            // a tapped bore (the part's own diameter outside it along the thread) is cut at
            // its roots, the tap drill; a thread on the outside is made at its crests
            let mid = (tlo + thi) / 2.0;
            // (or the thread's flanks facing the axis: a nut's bore, its outside flats not in the
            // profile)
            let facing_in = {
                let (mut k, mut n) = (0.0, 0usize);
                for &i in &tf {
                    for (p, nr) in &b.faces[i].mesh {
                        let v = sub(*p, add(main.f, mul(main.d, main.t(*p))));
                        if norm(v) > 1e-9 {
                            k += dot(unit(v), unit(*nr));
                            n += 1;
                        }
                    }
                }
                n > 0 && k < -0.2 * n as f64
            };
            let tapped = facing_in || ents.iter().any(|e| matches!(e, Ent::Line(a, b2) if (a[1] - b2[1]).abs() < 1e-6 && a[1] > rmax + TOL && a[0].min(b2[0]) < mid && a[0].max(b2[0]) > mid));
            let want = if tapped { rmin } else { rmax };
            let r = ends.iter().map(|p| p[1]).filter(|r| (r - want).abs() < 0.12 * want).min_by(|a, b2| (a - want).abs().total_cmp(&(b2 - want).abs())).unwrap_or(want);
            let snap = |t: f64| -> f64 {
                let mut best = (f64::INFINITY, t);
                for p in &ends {
                    if (p[1] - r).abs() < 0.01 && (p[0] - t).abs() < best.0 {
                        best = ((p[0] - t).abs(), p[0]);
                    }
                }
                if best.0 < r.max(0.5) {
                    return best.1;
                }
                // else a shoulder the thread runs up to
                for (pt, _) in &planes {
                    if (pt - t).abs() < best.0 {
                        best = ((pt - t).abs(), *pt);
                    }
                }
                if best.0 < r.max(0.5) { best.1 } else { t }
            };
            let (t0, t1) = (snap(tlo), snap(thi));
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("thread run {} faces: t {tlo:.4}..{thi:.4} -> {t0:.4}..{t1:.4}, r {r:.4} (crests {rmax:.4}, roots {rmin:.4})", tf.len());
        }
            if t1 - t0 > TOL {
                // round strips of the thread's crests and roots (a thread modelled with plain
                // cylinders between its free-form flanks) are the thread's, not the profile's
                // (over the run as its faces reach, or as snapped to the ends it meets, whichever is
                // longer: SolidCraft 0.55 writes a strip as a plain cylinder the whole run long)
                let (a0, a1) = (t0.min(tlo), t1.max(thi));
                if !tapped {
                    for (j, fc) in b.faces.iter().enumerate() {
                        if let Surf::Cyl { o, a, r: rc } = fc.surf {
                            if !fc.reversed && Line::of(o, a).same(&main) && rc > rmin - TOL && rc < rmax + TOL && !tf.contains(&j) {
                                let (lo, hi) = span(j);
                                if lo > a0 - TOL && hi < a1 + TOL {
                                    tf.push(j);
                                }
                            }
                        }
                    }
                    ents.retain(|e| !matches!(e, Ent::Line(p, q) if (p[1] - q[1]).abs() < 1e-6 && p[1] > rmin - TOL && p[1] < rmax + TOL && p[0].min(q[0]) > a0 - TOL && p[0].max(q[0]) < a1 + TOL));
                } else {
                    // (in a tapped bore: the strips at the thread's roots, out past the tap drill, and
                    // its crests, the tap drill's own strips between the flanks,
                    // are the thread's too)
                    for (j, fc) in b.faces.iter().enumerate() {
                        if let Surf::Cyl { o, a, r: rc } = fc.surf {
                            if fc.reversed && Line::of(o, a).same(&main) && rc > r - TOL && rc < rmax + TOL && !tf.contains(&j) {
                                let (lo, hi) = span(j);
                                if lo > a0 - TOL && hi < a1 + TOL {
                                    tf.push(j);
                                }
                            }
                        }
                    }
                    ents.retain(|e| !matches!(e, Ent::Line(p, q) if (p[1] - q[1]).abs() < 1e-6 && p[1] > r - TOL && p[1] < rmax + TOL && p[0].min(q[0]) > a0 - TOL && p[0].max(q[0]) < a1 + TOL));
                    // (a relief groove cut out to the thread's roots past its end: its line stops
                    // where the thread ends)
                    for e in ents.iter_mut() {
                        if let Ent::Line(p, q) = e {
                            if (p[1] - q[1]).abs() < 1e-6 && p[1] > r + TOL && p[1] < rmax + TOL {
                                let (lo, hi) = (p[0].min(q[0]), p[0].max(q[0]));
                                let (nlo, nhi) = if lo < t0 - TOL && hi > t0 + TOL && hi < a1 + TOL {
                                    (lo, t0)
                                } else if hi > t1 + TOL && lo < t1 - TOL && lo > a0 - TOL {
                                    (t1, hi)
                                } else {
                                    continue;
                                };
                                *p = [nlo, p[1]];
                                *q = [nhi, q[1]];
                            }
                        }
                    }
                }
                // a flat ring across the axis inside the thread (where its groove ends) is the thread's
                // (the part's own ends along the axis: a flat there closes the part, a screw whose
                // thread runs out to a point at its tip, and stays in the profile)
                let (plo, phi) = b.faces.iter().flat_map(|f| f.verts.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(main.t(*p)), hi.max(main.t(*p))));
                let mut k = 0;
                while k < planes.len() {
                    // (or at its ends, bordering the thread's faces: where a thread cut into a rod
                    // starts and stops, its edge the groove's helix)
                    // (a small face, not the rod's end, a whole disc the thread runs out on)
                    let pf = &b.faces[plane_faces[k]];
                    // (or one that doesn't go round the axis: a coarse thread's groove ends in a
                    // big part-ring, its centre off the axis; a shoulder's ring is centred on it)
                    let off_axis = main.dist(pf.centre()) > 0.1 * r;
                    let borders = pf.neighbours.iter().any(|n| tf.contains(n)) && (pf.area < 0.5 * PI * rmax * rmax || off_axis);
                    let within = planes[k].0 > t0 + TOL && planes[k].0 < t1 - TOL;
                    let inside_part = planes[k].0 > plo + TOL && planes[k].0 < phi - TOL;
                    let at_end = borders && inside_part && planes[k].0 > t0 - TOL && planes[k].0 < t1 + TOL;
                    if (within || at_end) && planes[k].1 < r + TOL {
                        planes.remove(k);
                        tf.push(plane_faces.remove(k));
                    } else {
                        k += 1;
                    }
                }
                if !tapped && rmax > r + TOL {
                    // (an end face the crests run out on, a hair past the thread's line: it stops
                    // at the line)
                    for pl in planes.iter_mut() {
                        if ((pl.0 - t0).abs() < TOL || (pl.0 - t1).abs() < TOL) && pl.1 > r + TOL && pl.1 < rmax + TOL {
                            pl.1 = r;
                        }
                    }
                }
                if tapped {
                    // the bore's floor reaches the tap drill, not the thread's crests
                    // (not a ring whose inner edge is the tap drill: where the thread ends on a
                    // relief groove cut wider below it, the ring steps out to the groove)
                    // (a ring has no area inside the tap drill; a floor's disc has, its corners all
                    // on its rim)
                    for (k, pl) in planes.iter_mut().enumerate() {
                        let disc = plane_faces.get(k).map(|&i| b.faces[i].area > 0.5 * PI * r * r).unwrap_or(true);
                        if ((pl.0 - t0).abs() < TOL || (pl.0 - t1).abs() < TOL) && pl.1 < rmax + TOL && disc {
                            pl.1 = r;
                        }
                    }
                }
                // (a thread cut into a rod whose own surface runs over it: that surface is its crests)
                let covered = ents.iter().any(|e| matches!(e, Ent::Line(a, c) if (a[1] - r).abs() < TOL && (c[1] - r).abs() < TOL && a[0].min(c[0]) < t0 + TOL && a[0].max(c[0]) > t1 - TOL));
                if !covered {
                    ents.push(Ent::Line([t0, r], [t1, r]));
                }
                let v = if tapped {
                    PI * (rmax * rmax - r * r) * (t1 - t0) * 0.5
                } else {
                    // (the roots as measured, a deep modelled thread's too: at least 0.4 of the
                    // crests, so a stray reading can't widen the check without end)
                    let rmin = rmin.max(0.4 * r).min(r);
                    PI * (r * r - rmin * rmin) * (t1 - t0) * 0.5
                };
                // the cosmetic thread: on the profile's line at r over the run, from the end of
                // that line the run reaches (a free end or a shoulder), else the nearer one
                let (lo, hi) = ents
                    .iter()
                    .find_map(|e| match e {
                        Ent::Line(a, c) if (a[1] - r).abs() < TOL && (c[1] - r).abs() < TOL && a[0].min(c[0]) < t0 + TOL && a[0].max(c[0]) > t1 - TOL => Some((a[0].min(c[0]), a[0].max(c[0]))),
                        _ => None,
                    })
                    .unwrap_or((t0, t1));
                let (start, offset) = if (hi - t1).abs() < TOL {
                    (hi, 0.0)
                } else if (lo - t0).abs() < TOL {
                    (lo, 0.0)
                } else if hi - t1 < t0 - lo {
                    (hi, hi - t1)
                } else {
                    (lo, t0 - lo)
                };
                let (pu, _) = frame_of(main.d);
                let at = |t: f64| add(add(main.f, mul(main.d, t)), mul(pu, r));
                let ct = CosThread { face: at((t0 + t1) / 2.0), from: at(start), offset, length: t1 - t0, major: 2.0 * rmax, on: 2.0 * r, internal: tapped };
                outer_thread = Some(match outer_thread.take() {
                    Some((mut f0, v0, mut r0, mut c0)) => {
                        f0.extend(tf.iter().copied());
                        r0.push(r);
                        c0.push(ct);
                        (f0, v0 + v, r0, c0)
                    }
                    None => (tf.clone(), v, vec![r], vec![ct]),
                });
                used.extend(tf.iter().copied());
            }
        }
    }
    if let Some((w, open, _)) = &socket {
        match (sock_cone, sock_floor) {
            (Some((t, r)), _) => {
                ents.push(Ent::Line([t, r], [*w, r]));
                ents.push(Ent::Line([*w, r], [*open, r]));
            }
            (None, Some(_)) => {}
            (None, None) => return Err("a socket without a floor".into()),
        }
    }
    // The envelope: a diameter clear of the prism's corners between the places it starts and ends.
    env.sort_by(|a, b| a.total_cmp(b));
    env.dedup_by(|a, b| (*a - *b).abs() < 0.002);
    if env.len() % 2 == 1 {
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("envelope ends {:?} (r {big:.4}), profile so far {:?}", env, ents);
        }
        return Err("a hex or square whose ends can't be found".into());
    }
    for pair in env.chunks(2) {
        ents.push(Ent::Line([pair[0], big], [pair[1], big]));
    }
    // A flat face across the axis runs in to the next diameter that ends there, or to the axis.
    // (not past the face's own inner edge, where it has corners there: a ring whose outer
    // edge a thread's crest line ends just inside runs on in to the bore, split where the
    // profile's other lines end on it)
    let mut across = Vec::new();
    for (k, (t, rmax)) in planes.iter().enumerate() {
        if let Some(Some(r0)) = ring_from.get(k) {
            if *rmax > r0 + TOL {
                across.push(Ent::Line([*t, *r0], [*t, *rmax]));
            }
            continue;
        }
        let own_in = plane_faces.get(k).map(|&i| b.faces[i].verts.iter().map(|p| main.dist(*p)).fold(f64::INFINITY, f64::min)).filter(|r| r.is_finite()).unwrap_or(*rmax);
        let mut rin: f64 = 0.0;
        let mut on: Vec<f64> = Vec::new();
        let mut inside = false;
        for e in &ents {
            if let Some((a, b)) = ends_of(e) {
                for p in [a, b] {
                    if (p[0] - t).abs() < 0.002 && p[1] < rmax - TOL {
                        if p[1] <= own_in + TOL {
                            rin = rin.max(p[1]);
                            inside = true;
                        } else {
                            on.push(p[1]);
                        }
                    }
                }
            }
        }
        // (nothing ends at or inside the face's own inner edge, a square's corners say: it
        // runs in to the nearest diameter that ends there, as before)
        if !inside && !on.is_empty() {
            rin = on.iter().copied().fold(0.0, f64::max);
            on.clear();
        }
        let mut stops: Vec<f64> = vec![rin];
        on.sort_by(|a, c| a.total_cmp(c));
        for r in on {
            if r > stops[stops.len() - 1] + TOL {
                stops.push(r);
            }
        }
        stops.push(*rmax);
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  across at t {t:.4}: face {:?} own in {own_in:.4}, stops {:?}", plane_faces.get(k).map(|&i| &b.faces[i].id), stops);
        }
        for w in stops.windows(2) {
            across.push(Ent::Line([*t, w[0]], [*t, w[1]]));
        }
    }
    ents.extend(across);
    // ...closed along the axis.
    for e in ents.iter_mut() {
        match e {
            Ent::Line(a, b) => {
                for p in [a, b] {
                    if p[1].abs() < 0.002 {
                        p[1] = 0.0;
                    }
                }
            }
            Ent::Arc { s, e, .. } => {
                for p in [s, e] {
                    if p[1].abs() < 0.002 {
                        p[1] = 0.0;
                    }
                }
            }
            Ent::Circle { .. } | Ent::Ellipse { .. } | Ent::Spline { .. } => {}
        }
    }
    ents.retain(|e| match e {
        Ent::Line(a, b) => (a[0] - b[0]).hypot(a[1] - b[1]) > 1e-6,
        _ => true,
    });
    // a face split in two by a slot gives the same piece of profile twice
    let same_pt = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6;
    let same_ent = |x: &Ent, y: &Ent| match (x, y) {
        (Ent::Line(a, b), Ent::Line(c, e)) => same_pt(*a, *c) && same_pt(*b, *e) || same_pt(*a, *e) && same_pt(*b, *c),
        (Ent::Arc { s, e, m }, Ent::Arc { s: s2, e: e2, m: m2 }) => same_pt(*m, *m2) && (same_pt(*s, *s2) && same_pt(*e, *e2) || same_pt(*s, *e2) && same_pt(*e, *s2)),
        _ => false,
    };
    let mut uniq: Vec<Ent> = Vec::new();
    for e in ents {
        if !uniq.iter().any(|x| same_ent(x, &e)) {
            uniq.push(e);
        }
    }
    // (and a piece of a line that another line along it already covers: a face split by a
    // thread's flanks)
    let within = |x: &Ent, y: &Ent| match (x, y) {
        (Ent::Line(a, b), Ent::Line(c, e)) => {
            let (dx, dy) = (e[0] - c[0], e[1] - c[1]);
            let l2 = dx * dx + dy * dy;
            l2 > 1e-12 && [a, b].iter().all(|p| {
                let s = ((p[0] - c[0]) * dx + (p[1] - c[1]) * dy) / l2;
                let off = ((p[0] - c[0]) * dy - (p[1] - c[1]) * dx).abs() / l2.sqrt();
                off < 1e-4 && s > -1e-6 && s < 1.0 + 1e-6
            }) && (a[0] - b[0]).hypot(a[1] - b[1]) < l2.sqrt() - 1e-6
        }
        _ => false,
    };
    let ents: Vec<Ent> = uniq.iter().filter(|x| !uniq.iter().any(|y| within(x, y))).cloned().collect();
    let mut ents = ents;
    let mut on: Vec<f64> = Vec::new();
    for e in &ents {
        if let Some((a, b)) = ends_of(e) {
            for p in [a, b] {
                if p[1] == 0.0 && !on.iter().any(|t| (t - p[0]).abs() < 0.002) {
                    on.push(p[0]);
                }
            }
        }
    }
    match on.len() {
        0 => {}
        2 => ents.push(Ent::Line([on[0].min(on[1]), 0.0], [on[0].max(on[1]), 0.0])),
        _ => {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("profile meets the axis at {:?}: {:?}", on, ents);
            }
            return Err(none());
        }
    }
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("profile on {:?}: env {:?} big {big:.4}: {:?}", d, env, ents);
    }
    // (a rod taken out of a compound body has gaps where the parts it runs through were:
    // lines at one radius, end to end across a gap, joined)
    let ents = if IN_COMPOUND.with(|c| c.get()) {
        let mut ents = ents;
        loop {
            let flat: Vec<(usize, f64, f64, f64)> = ents.iter().enumerate().filter_map(|(k, e)| match e {
                Ent::Line(a, c) if (a[1] - c[1]).abs() < 1e-6 && a[1] > TOL => Some((k, a[0].min(c[0]), a[0].max(c[0]), a[1])),
                _ => None,
            }).collect();
            let pair = flat.iter().find_map(|x| {
                flat.iter().filter(|y| y.0 != x.0 && (y.3 - x.3).abs() < 1e-4 && y.1 > x.2 + 1e-6 && y.1 - x.2 < 50.0)
                    .min_by(|p, q| p.1.total_cmp(&q.1))
                    .filter(|y| !ents.iter().enumerate().any(|(k, e)| k != x.0 && k != y.0 && ends_of(e).is_some_and(|(a, c)| [a, c].iter().any(|p| p[0] > x.2 + 1e-6 && p[0] < y.1 - 1e-6))))
                    .map(|y| (x.0, y.0, x.1, y.2, x.3))
            });
            let Some((i, j, lo, hi, r)) = pair else { break };
            let (i, j) = (i.max(j), i.min(j));
            ents.remove(i);
            ents.remove(j);
            ents.push(Ent::Line([lo, r], [hi, r]));
        }
        ents
    } else {
        ents
    };
    let ents = close(ents, "a turned profile").map_err(|_| none())?;
    // (a whole made from a half: lines in line across the plane it was split on, one line)
    let ents = if IN_HALF.with(|c| c.get()) { join_in_line(ents) } else { ents };
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("turned on {:?} {:?}: {} flats (closed {closed}, envelope {envelope}, r {big:.4}), profile {:?}", d, f, k, ents);
    }

    // The cuts, each over the flats' length, run on past ends that are clear.
    let span_of = |faces: &[usize]| -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        // (its corners, and on an axis along x, y or z its measured box too: a flat that
        // meets a rounded end has an arc edge bulging past its corners)
        let square = main.d.iter().any(|c| c.abs() > 1.0 - 1e-9);
        for &i in faces {
            for p in &b.faces[i].verts {
                lo = lo.min(main.t(*p));
                hi = hi.max(main.t(*p));
            }
            let bb = b.faces[i].bbox;
            if square && bb.iter().all(|x| x.is_finite()) {
                for k in 0..8 {
                    let c = [bb[if k & 1 == 0 { 0 } else { 3 }], bb[if k & 2 == 0 { 1 } else { 4 }], bb[if k & 4 == 0 { 2 } else { 5 }]];
                    lo = lo.min(main.t(c));
                    hi = hi.max(main.t(c));
                }
            }
        }
        (lo, hi)
    };
    let rmax_all = b.faces.iter().flat_map(|fc| fc.verts.iter()).map(|p| main.dist(*p)).fold(big, f64::max) + 1.0;
    let clear = |t: f64, rin: f64| -> bool { (0..=12).all(|j| !inside(&ents, [t, rin + (rmax_all - rin) * j as f64 / 12.0])) };
    let run_on = |t: f64, sign: f64, rin: f64| -> f64 {
        let mut ok = 0.0;
        for j in 1..=10 {
            let dt = 0.1 * j as f64;
            if (1..=4).all(|m| clear(t + sign * (dt - 0.1) + sign * 0.025 * m as f64, rin - TOL)) {
                ok = dt;
            } else {
                break;
            }
        }
        ok
    };
    let mut prisms = Vec::new();
    if closed {
        let all: Vec<usize> = flats.iter().flat_map(|s| s.faces.iter().copied()).chain(corner_round.iter().map(|x| x.3)).collect();
        let (vlo, vhi) = span_of(&all);
        let rin = flats.iter().map(|s| s.h).fold(f64::INFINITY, f64::min);
        // Where the turned profile reaches out past the flats (a flat runs on up a chamfer
        // past its corners): the cut covers those lengths that hold the flats, and runs on
        // into the clear space either side, at most 1 mm.
        let (mut tmin, mut tmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in &ents {
            if let Some((a, b)) = ends_of(e) {
                for p in [a, b] {
                    tmin = tmin.min(p[0]);
                    tmax = tmax.max(p[0]);
                }
            }
        }
        let steps = 4000;
        let dt = (tmax - tmin) / steps as f64;
        let mut runs: Vec<(f64, f64)> = Vec::new();
        let mut open: Option<f64> = None;
        for j in 0..=steps {
            let t = tmin + dt * (j as f64 + 0.5).min(steps as f64);
            let out = !clear(t, rin + TOL);
            match (out, open) {
                (true, None) => open = Some(t),
                (false, Some(t0)) => {
                    runs.push((t0, t - dt));
                    open = None;
                }
                _ => {}
            }
        }
        if let Some(t0) = open {
            runs.push((t0, tmax));
        }
        let mine: Vec<usize> = (0..runs.len()).filter(|&j| runs[j].0 <= vhi + dt && runs[j].1 >= vlo - dt).collect();
        let (Some(&j0), Some(&j1)) = (mine.first(), mine.last()) else {
            return Err("a hex or square the turned profile doesn't reach".into());
        };
        let before = if j0 > 0 { runs[j0].0 - runs[j0 - 1].1 } else { f64::INFINITY };
        let after = if j1 + 1 < runs.len() { runs[j1 + 1].0 - runs[j1].1 } else { f64::INFINITY };
        // (a run that reaches on past the flats' own ends is a diameter the square or hex
        // is milled out of, as one smaller than the shaft either side of it, or a flange wider
        // than it: the cut stops where the flats do)
        // (only where the profile there is a plain diameter: a chamfer on a head's corners runs
        // on past the flats' ends, and the cut over it)
        // (or a diameter wider than the prism's corners, a flange behind a hex: the cut would
        // take its rim)
        let plain_at = |t: f64| {
            ents.iter().any(|e| matches!(e, Ent::Line(a, c) if (a[1] - c[1]).abs() < 1e-6 && a[1] > rin + TOL && (a[1] < big - TOL || a[1] > big + TOL) && a[0].min(c[0]) < t && a[0].max(c[0]) > t))
        };
        let lo = if runs[j0].0 < vlo - 2.0 * dt - TOL && plain_at(vlo - 0.05) { vlo } else { runs[j0].0 - (before / 2.0).min(1.0) };
        let hi = if runs[j1].1 > vhi + 2.0 * dt + TOL && plain_at(vhi + 0.05) { vhi } else { runs[j1].1 + (after / 2.0).min(1.0) };
        let m = rmax_all;
        let mut e = vec![
            Ent::Line([-m, -m], [m, -m]),
            Ent::Line([m, -m], [m, m]),
            Ent::Line([m, m], [-m, m]),
            Ent::Line([-m, m], [-m, -m]),
        ];
        e.extend(outline);
        let name = match k {
            6 => "Hex".to_string(),
            4 => "Square".to_string(),
            _ => format!("{k} flats"),
        };
        prisms.push(Prism { t0: lo, t1: hi, ents: e, name, plane: None });
    } else {
        for (j, s) in flats.iter().enumerate() {
            let (lo, hi) = span_of(&s.faces);
            let (lo, hi) = (lo - run_on(lo, -1.0, s.h), hi + run_on(hi, 1.0, s.h));
            let m = rmax_all;
            let p0 = [s.n2[0] * s.h, s.n2[1] * s.h];
            let tt = [-s.n2[1], s.n2[0]];
            let at = |a: f64, o: f64| [p0[0] + tt[0] * a + s.n2[0] * o, p0[1] + tt[1] * a + s.n2[1] * o];
            let e = vec![
                Ent::Line(at(-m, 0.0), at(m, 0.0)),
                Ent::Line(at(m, 0.0), at(m, m)),
                Ent::Line(at(m, m), at(-m, m)),
                Ent::Line(at(-m, m), at(-m, 0.0)),
            ];
            prisms.push(Prism { t0: lo, t1: hi, ents: e, name: format!("Flat {}", j + 1), plane: None });
        }
    }
    if let Some((mut t0, mut t1, wend, n2, ha, hb)) = slot {
        // the floor itself (rounded corners end the walls short of it)
        let fl = floor_at.ok_or("a slot without a floor")?;
        if (t0 - wend).abs() < 1e-12 {
            t0 = fl;
        } else {
            t1 = fl;
        }
        let m = rmax_all;
        let tt = [-n2[1], n2[0]];
        let at = |a: f64, o: f64| [tt[0] * a + n2[0] * o, tt[1] * a + n2[1] * o];
        let e = vec![
            Ent::Line(at(-m, ha), at(m, ha)),
            Ent::Line(at(m, ha), at(m, hb)),
            Ent::Line(at(m, hb), at(-m, hb)),
            Ent::Line(at(-m, hb), at(-m, ha)),
        ];
        prisms.push(Prism { t0, t1, ents: e, name: "Slot".into(), plane: None });
    }
    if let Some((w, open, ord)) = &socket {
        let meet = |a: &Flat, b: &Flat| -> [f64; 2] {
            let det = a.n2[0] * b.n2[1] - a.n2[1] * b.n2[0];
            [(a.h * b.n2[1] - b.h * a.n2[1]) / det, (a.n2[0] * b.h - b.n2[0] * a.h) / det]
        };
        let k2 = ord.len();
        let pts: Vec<[f64; 2]> = (0..k2).map(|i| meet(&inward[ord[i]], &inward[ord[(i + 1) % k2]])).collect();
        let e: Vec<Ent> = (0..k2).map(|i| Ent::Line(pts[(i + k2 - 1) % k2], pts[i])).collect();
        let (t0, t1) = if open > w { (*w, open + 1.0) } else { (open - 1.0, *w) };
        let name = match k2 {
            6 => "Hex socket".to_string(),
            4 => "Square socket".to_string(),
            _ => format!("{k2}-sided socket"),
        };
        prisms.push(Prism { t0, t1, ents: e, name, plane: None });
    }
    prisms.extend(keyways);
    if let Some(s) = &split {
        // the other half, cut away along the whole part
        let m = rmax_all * 1.5 + 1.0;
        let tt = [-s.n2[1], s.n2[0]];
        let at = |a: f64, o: f64| [tt[0] * a + s.n2[0] * o, tt[1] * a + s.n2[1] * o];
        let e = vec![
            Ent::Line(at(-m, 0.0), at(m, 0.0)),
            Ent::Line(at(m, 0.0), at(m, m)),
            Ent::Line(at(m, m), at(-m, m)),
            Ent::Line(at(-m, m), at(-m, 0.0)),
        ];
        prisms.push(Prism { t0: tlo - 1.0, t1: thi + 1.0, ents: e, name: "Split".into(), plane: None });
    }
    Ok((Stock::Turned { f, d, u, ents, prisms, outer_thread }, used))
}

/// Directions a plate could be stacked along: the normals of its flat faces, the most flat
/// area square to them first.
fn plate_dirs(b: &Brep) -> Vec<V3> {
    let mut dirs: Vec<(V3, f64)> = Vec::new();
    for f in &b.faces {
        if let Some((_, n)) = f.plane_normal() {
            let n = canon_dir(n);
            match dirs.iter_mut().find(|x| norm(sub(x.0, n)) < ANG * 10.0) {
                Some(x) => x.1 += f.area,
                None => dirs.push((n, f.area)),
            }
        }
    }
    dirs.sort_by(|a, b| b.1.total_cmp(&a.1));
    dirs.into_iter().take(3).map(|x| x.0).collect()
}

/// A plate along d: every face square to d (its levels) or running along it (the walls of
/// its outline: flat, or round about an axis along d). A bore with a modelled thread is
/// left to the holes. Rounded and chamfered edges (`skip`) are made afterwards.
/// Round bosses standing out of a plate's side: an outside cylinder all the way round, its
/// ends each a flat disc (free), a flat face it stands on (square to its axis or sloped: then
/// it starts deeper, its whole circle inside), or a round boss it runs into (a rod between
/// two eyes: it starts inside the eye's ring, clear of its bore). (start, axis, radius,
/// length, its faces: cylinder and free ends)
fn cross_bosses(b: &Brep, d: V3) -> (Vec<(V3, V3, f64, f64, Vec<usize>)>, Vec<Fillet>) {
    cross_bosses_on(b, d)
}

/// Branches standing out of a turned part's side (a pipe tee): an outside cylinder all the
/// way round, square to the axis and crossing it, ending in a flat face, its other end on
/// the turned part's outside diameter. Each starts on the axis, so it fills across the
/// bore: the bores on the axis are cut again after it (the second list: start, axis,
/// radius, length). (start, axis, radius, length, its faces: cylinder and free end)
type BossList = Vec<(V3, V3, f64, f64, Vec<usize>)>;
fn turned_bosses(b: &Brep, main: &Line) -> (BossList, Vec<(V3, V3, f64, f64)>, Vec<Fillet>) {
    let none = || (Vec::new(), Vec::new(), Vec::new());
    let ts: Vec<f64> = b.faces.iter().flat_map(|f| f.verts.iter()).map(|p| main.t(*p)).collect();
    let (tlo, thi) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    // the bores on the axis: (t0, t1, r)
    let mut bores: Vec<(f64, f64, f64)> = Vec::new();
    // (a tapered bore can't be cut again as a cylinder: only a branch from the axis crosses the
    // bores, so it stops those, not spokes out to a drafted rim)
    let mut tapered = false;
    for f in &b.faces {
        match f.surf {
            Surf::Cyl { o, a, r } if f.reversed && Line::of(o, a).same(main) => {
                let (t0, t1) = if f.ax.0.is_finite() && f.ax.1.is_finite() {
                    (main.t(add(o, mul(a, f.ax.0))), main.t(add(o, mul(a, f.ax.1))))
                } else {
                    let v: Vec<f64> = f.verts.iter().map(|p| main.t(*p)).collect();
                    (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                };
                if !(t0.is_finite() && t1.is_finite()) {
                    return none();
                }
                bores.push((t0.min(t1), t0.max(t1), r));
            }
            Surf::Cone { o, a, .. } if f.reversed && Line::of(o, a).same(main) => tapered = true,
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut blends: Vec<Fillet> = Vec::new();
    let mut branches = 0;
    // (the turned part's outside diameter, round a face)
    let outer_r = |j: usize| -> Option<f64> {
        match b.faces[j].surf {
            Surf::Cyl { o, a, r } if !b.faces[j].reversed && Line::of(o, a).same(main) => Some(r),
            _ => None,
        }
    };
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Cyl { o, a, r } = f.surf else { continue };
        if !f.reversed && dot(a, main.d).abs() <= ANG && f.sweep < 2.0 * PI - 0.05 && std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  branch face {i}: sweep {:.3}, not all round", f.sweep);
        }
        if f.reversed || f.sweep < 2.0 * PI - 0.05 || dot(a, main.d).abs() > ANG {
            continue;
        }
        let l = Line::of(o, a);
        let w = cross(l.d, main.d);
        if norm(w) < 1e-9 || dot(sub(l.f, main.f), unit(w)).abs() > TOL {
            continue; // its axis misses the turned axis
        }
        // where the axes cross, along the branch
        let n2 = unit(cross(main.d, w));
        let tc = dot(sub(main.f, l.f), n2) / dot(l.d, n2);
        let mut free: Option<(usize, f64)> = None;
        let mut on_body = false;
        let mut blend: Option<(usize, f64)> = None; // a rounded joint: its face, the outside radius it meets
        let mut rim: Option<f64> = None; // a spoke's far end: the bore of the rim it meets
        let mut roots: Vec<usize> = Vec::new(); // a spoke's rounded joints (free-form)
        let mut ok = true;
        for &j in &f.neighbours {
            let g = &b.faces[j];
            if let (Surf::Other(_), None) = (&g.surf, blend) {
                if let Some(rm) = g.neighbours.iter().find_map(|&k| outer_r(k)) {
                    blend = Some((j, rm));
                    on_body = true;
                    continue;
                }
            }
            match g.surf {
                Surf::Plane { .. } => {
                    let (po, n) = g.plane_normal().unwrap();
                    if dot(n, l.d).abs() > 1.0 - ANG && free.is_none() {
                        free = Some((j, l.t(po)));
                    } else {
                        ok = false;
                    }
                }
                Surf::Cyl { o: o2, a: a2, r: r2 } if !g.reversed && Line::of(o2, a2).same(main) && r2 > r => on_body = true,
                Surf::Cyl { o: o2, a: a2, r: r2 } if g.reversed && Line::of(o2, a2).same(main) && r2 > r && rim.is_none() => rim = Some(r2),
                // (a drafted hub or rim, a casting pattern's: its radius where the spoke meets it)
                Surf::Cone { o: o2, a: a2, .. } if !g.reversed && Line::of(o2, a2).same(main) => on_body = true,
                // (a pattern's rim is drafted both ways from its parting plane: two cones)
                Surf::Cone { o: o2, a: a2, r: r2, half } if g.reversed && Line::of(o2, a2).same(main) => {
                    let at = add(l.f, mul(l.d, tc));
                    let rr = r2 + dot(sub(at, o2), a2) * half.tan();
                    if rr > r {
                        rim = Some(rim.map_or(rr, |x: f64| x.min(rr)));
                    } else {
                        ok = false;
                    }
                }
                Surf::Other(_) if !g.reversed => roots.push(j),
                _ => {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        eprintln!("  branch face {i}: neighbour {j} {}{} {:?} stops it", if g.reversed { "inside " } else { "" }, g.kind(), g.surf);
                        let pts: Vec<V3> = g.verts.iter().copied().chain(g.mesh.iter().map(|(p, _)| *p)).collect();
                        let dl: Vec<f64> = pts.iter().map(|p| l.dist(*p)).collect();
                        let tl: Vec<f64> = pts.iter().map(|p| l.t(*p) - tc).collect();
                        let tm: Vec<f64> = pts.iter().map(|p| main.t(*p)).collect();
                        let mm = |v: &Vec<f64>| (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                        eprintln!("    its points: {} , from the branch's axis {:?}, along it {:?}, along the turned axis {:?}; its neighbours {:?}", pts.len(), mm(&dl), mm(&tl), mm(&tm),
                            g.neighbours.iter().map(|&q| format!("{}{}", if b.faces[q].reversed { "in-" } else { "" }, b.faces[q].kind())).collect::<Vec<_>>());
                    }
                    ok = false
                }
            }
        }
        // A spoke: from the hub (a flat or the hub's outside, where it starts) out to a rim's
        // bore. Joined from just inside the hub to just inside the rim: it never reaches the
        // axis, so no bore is cut again.
        if let Some(rb) = rim {
            // (a rounded joint taken for an axis branch's is a spoke's root here)
            if let Some((bj, _)) = blend {
                if !roots.contains(&bj) {
                    roots.push(bj);
                }
            }
            if !ok {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  spoke face {i}: a neighbour that isn't the hub or rim");
                }
                continue;
            }
            let ds: Vec<f64> = if f.ax.0.is_finite() && f.ax.1.is_finite() {
                [f.ax.0, f.ax.1].iter().map(|s| l.t(add(o, mul(a, *s))) - tc).collect()
            } else {
                f.verts.iter().map(|p| l.t(*p) - tc).collect()
            };
            let side = ds.iter().sum::<f64>().signum();
            if ds.is_empty() || ds.iter().any(|d| d * side <= 0.0) {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  spoke face {i}: runs both ways from the axis {ds:?}");
                }
                continue;
            }
            let near = ds.iter().map(|d| d.abs()).fold(f64::INFINITY, f64::min);
            // (the rim's outside)
            let at = add(l.f, mul(l.d, tc));
            let Some(ro) = b.faces.iter().filter_map(|g| match g.surf {
                Surf::Cyl { o: o2, a: a2, r: r2 } if !g.reversed && r2 > rb && Line::of(o2, a2).same(main) => Some(r2),
                Surf::Cone { o: o2, a: a2, r: r2, half } if !g.reversed && Line::of(o2, a2).same(main) => {
                    Some(r2 + dot(sub(at, o2), a2) * half.tan()).filter(|x| *x > rb)
                }
                _ => None,
            }).reduce(f64::min) else { continue };
            let s0 = near - (0.5f64).min(near / 2.0);
            let s1 = rb + (0.5f64).min((ro - rb) / 2.0);
            if (s1 * s1 + r * r).sqrt() >= ro - TOL {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  spoke face {i}: would stand out of the rim (to {s1:.4}, rim {rb:.4}..{ro:.4})");
                }
                continue;
            }
            let dir = mul(l.d, side);
            // Its rounded joints, at the hub and at the rim: each round's radius from how far
            // along the spoke it runs past the sharp joint (where the joint is deepest, in the
            // plane of the two axes: the hub's or the rim's radius there).
            let mut faces = vec![i];
            if !roots.is_empty() {
                let pc = add(l.f, mul(l.d, tc));
                let tm = main.t(pc);
                let rad_at = |g: &Face, t: f64| -> Option<f64> {
                    match g.surf {
                        Surf::Cyl { o: o2, a: a2, r: r2 } if Line::of(o2, a2).same(main) => Some(r2),
                        Surf::Cone { o: o2, a: a2, r: r2, half } if Line::of(o2, a2).same(main) => {
                            Some(r2 + dot(sub(add(main.f, mul(main.d, t)), o2), a2) * half.tan())
                        }
                        _ => None,
                    }
                };
                // (the hub: the outside face on the axis the roots near the axis meet)
                let mid = (near + rb) / 2.0;
                let (mut hub_t, mut rim_t) = (f64::NEG_INFINITY, f64::INFINITY);
                let mut hub_r: Option<f64> = None;
                let mut fine = true;
                for &j in &roots {
                    let g = &b.faces[j];
                    let ts: Vec<f64> = g.verts.iter().chain(g.mesh.iter().map(|(p, _)| p)).map(|p| (l.t(*p) - tc) * side).collect();
                    if ts.is_empty() {
                        fine = false;
                        break;
                    }
                    let (lo, hi) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    if hi < mid {
                        hub_t = hub_t.max(hi);
                        if hub_r.is_none() {
                            hub_r = g.neighbours.iter().filter(|&&q| !b.faces[q].reversed).find_map(|&q| rad_at(&b.faces[q], tm + r));
                        }
                    } else if lo > mid {
                        rim_t = rim_t.min(lo);
                    } else {
                        fine = false;
                        break;
                    }
                }
                // Measured beside the spoke, square to both axes, where the joint is cleanest:
                // how far along the spoke the round leaves it (d), past the sharp joint (x0);
                // the faces there meet at an angle th, and d = rf / tan(th / 2).
                let sidev0 = unit(cross(main.d, mul(l.d, side)));
                let rpts: Vec<V3> = roots.iter().flat_map(|&j| {
                    let g = &b.faces[j];
                    g.verts.iter().copied().chain(g.segs.iter().flat_map(|(p, q)| [*p, *q])).chain(g.mesh.iter().map(|(p, _)| *p)).collect::<Vec<_>>()
                }).collect();
                let on_spoke: Vec<f64> = rpts.iter().filter(|p| (l.dist(**p) - r).abs() < 0.05 && dot(sub(**p, add(l.f, mul(l.d, tc))), main.d).abs() < 0.35 * r)
                    .map(|p| (l.t(*p) - tc) * side).collect();
                let at_side = |rad: f64, hub: bool| -> Option<f64> {
                    let x0 = (rad * rad - r * r).max(0.0).sqrt();
                    let t = if hub {
                        on_spoke.iter().copied().filter(|t| *t < mid).fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        on_spoke.iter().copied().filter(|t| *t > mid).fold(f64::INFINITY, f64::min)
                    };
                    if !t.is_finite() {
                        return None;
                    }
                    let d = if hub { t - x0 } else { x0 - t };
                    let n_other = unit(add(mul(mul(l.d, side), x0), mul(sidev0, r)));
                    let n_other = if hub { n_other } else { mul(n_other, -1.0) };
                    let th = PI - dot(sidev0, n_other).clamp(-1.0, 1.0).acos();
                    (d > 0.0).then(|| d * (th / 2.0).tan())
                };
                let rf_hub = hub_r.filter(|_| hub_t.is_finite()).and_then(|h| at_side(h, true).or(Some(hub_t - h)));
                let rf_rim = rim_t.is_finite().then(|| at_side(rb, false).unwrap_or(rb - rim_t));
                let sane = |x: f64| x > 0.05 && x < 2.0 * r;
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  spoke face {i}: {} rounded joint face(s), hub round {rf_hub:?} (hub r {hub_r:?}), rim round {rf_rim:?}", roots.len());
                }
                if !fine || rf_hub.is_some_and(|x| !sane(x)) || rf_rim.is_some_and(|x| !sane(x)) || (hub_t.is_finite() && rf_hub.is_none()) {
                    continue;
                }
                // (on the sharp joint at the side of the spoke, square to both axes: a spoke as
                // thick as the hub or rim meets its faces, or their rounded edges, at top and bottom)
                let sidev = unit(cross(main.d, dir));
                let (cs, sn) = (0.0f64, 1.0f64);
                let off = add(mul(sidev, r * sn), mul(main.d, r * cs));
                let on_joint = |rad: f64| {
                    let x = (rad * rad - r * r * sn * sn).max(0.0).sqrt();
                    add(add(pc, off), mul(dir, x))
                };
                if let (Some(rf), Some(h)) = (rf_hub, hub_r) {
                    blends.push(Fillet { r: rf, at: on_joint(h), face: roots[0], concave: true, hole_end: None, g2: false, pass: 0 });
                }
                if let Some(rf) = rf_rim {
                    blends.push(Fillet { r: rf, at: on_joint(rb), face: roots[0], concave: true, hole_end: None, g2: false, pass: 0 });
                }
                faces.extend(roots.iter().copied());
            }
            out.push((add(add(l.f, mul(l.d, tc)), mul(dir, s0)), dir, r, s1 - s0, faces));
            continue;
        }
        if tapered || !roots.is_empty() {
            continue;
        }
        let Some((fj, tf)) = free else {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  branch face {i}: no rim and no flat end (on body {on_body}, ok {ok})");
            }
            continue;
        };
        if !ok || !on_body {
            continue;
        }
        let pc = add(l.f, mul(l.d, tc));
        let tm = main.t(pc);
        // (it starts on the axis: it must fit inside the bores it crosses)
        if bores.iter().any(|&(t0, t1, rb)| t0 < tm + r && t1 > tm - r && rb <= r + TOL) {
            continue;
        }
        let dir = if tf > tc { l.d } else { mul(l.d, -1.0) };
        let mut faces = vec![i, fj];
        if let Some((bj, rm)) = blend {
            // The round's radius: where it leaves the branch nearest the axis (the crotch,
            // square to the turned axis), a circle of radius rf touches both:
            // x^2 = (rm + rf)^2 - (r + rf)^2.
            if rm <= r + TOL {
                continue;
            }
            // (its measured length along its axis: its corners may lie off the crotch)
            let x = if f.ax.0.is_finite() && f.ax.1.is_finite() {
                [f.ax.0, f.ax.1].iter().map(|s| (l.t(add(o, mul(a, *s))) - tc).abs()).fold(f64::INFINITY, f64::min)
            } else {
                f.verts.iter().map(|p| (l.t(*p) - tc).abs()).fold(f64::INFINITY, f64::min)
            };
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("branch face {i} r {r:.4} on r {rm:.4}: rounded joint from {x:.4}, radius {:.4}", (x * x - (rm * rm - r * r)) / (2.0 * (rm - r)));
            }
            let rf = (x * x - (rm * rm - r * r)) / (2.0 * (rm - r));
            if !(rf > 0.01 && rf < r) {
                continue;
            }
            faces.push(bj);
            // (on the sharp edge the join leaves: beside the branch, on the outside diameter)
            blends.push(Fillet { r: rf, at: add(add(pc, mul(main.d, r)), mul(dir, rm)), face: bj, concave: true, hole_end: None, g2: false, pass: 0 });
        }
        out.push((pc, dir, r, (tf - tc).abs(), faces));
        branches += 1;
    }
    if out.is_empty() {
        return none();
    }
    // (only a branch from the axis crosses the bores; spokes alone leave them be)
    if branches == 0 {
        return (out, Vec::new(), blends);
    }
    // (a bore open at an end of the part runs on past it)
    let recut = bores
        .iter()
        .map(|&(t0, t1, r)| {
            let t0 = if (t0 - tlo).abs() < TOL { t0 - 1.0 } else { t0 };
            let t1 = if (t1 - thi).abs() < TOL { t1 + 1.0 } else { t1 };
            (add(main.f, mul(main.d, t0)), main.d, r, t1 - t0)
        })
        .collect();
    (out, recut, blends)
}

fn cross_bosses_on(b: &Brep, d: V3) -> (Vec<(V3, V3, f64, f64, Vec<usize>)>, Vec<Fillet>) {
    let mut out = Vec::new();
    let mut blends: Vec<Fillet> = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        let Surf::Cyl { o, a, r } = f.surf else { continue };
        if f.reversed || dot(a, d).abs() > 1.0 - ANG || f.sweep < 2.0 * PI - 0.05 {
            continue;
        }
        let line = Line::of(o, a);
        // each end: (t of the face along the axis, how far on into the material, a free end's face)
        let mut ends: Vec<(f64, f64, Option<usize>)> = Vec::new();
        let mut square_base = false;
        let mut ok = true;
        let mut feet: Vec<(usize, Fillet)> = Vec::new();
        for &j in &f.neighbours {
            let g = &b.faces[j];
            match g.surf {
                // a rounded foot: a round about the rod's own axis, into a flat face square
                // to it (the rod stands on that face; the round goes on after)
                Surf::Torus { c: tc0, a: ta, major, minor } if dot(ta, a).abs() > 1.0 - ANG && line.dist(tc0) < TOL && (major - (r + minor)).abs() < TOL => {
                    let foot = g.neighbours.iter().filter(|&&k| k != i).find_map(|&k| {
                        let (po, n) = b.faces[k].plane_normal()?;
                        (dot(n, a).abs() > 1.0 - ANG).then(|| dot(sub(po, line.f), n) / dot(line.d, n))
                    });
                    let Some(tf) = foot else {
                        ok = false;
                        break;
                    };
                    square_base = true;
                    if !ends.iter().any(|e| e.1 == 0.0 && e.2.is_none() && (e.0 - tf).abs() < TOL) {
                        ends.push((tf, 0.0, None));
                    }
                    let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                    let side = unit(sub(h, mul(a, dot(h, a))));
                    feet.push((j, Fillet { r: minor, at: add(add(line.f, mul(line.d, tf)), mul(side, r)), face: j, concave: true, hole_end: None, g2: false, pass: 0 }));
                }
                Surf::Plane { .. } => {
                    let (po, n) = g.plane_normal().unwrap();
                    let c = dot(n, a).abs();
                    if c < ANG {
                        ok = false; // a flat along it: not a plain round boss
                        break;
                    }
                    let tc = dot(sub(po, line.f), n) / dot(line.d, n);
                    if c < 1.0 - ANG {
                        ends.push((tc, r * (1.0 - c * c).sqrt() / c, None));
                        continue;
                    }
                    // (a ring: the end of a boss a hole runs through, the holes take the hole)
                    let ring = g.neighbours.iter().filter(|&&k| k != i).find_map(|&k| match b.faces[k].surf {
                        Surf::Cyl { o: oh, a: ah, r: rh } if b.faces[k].reversed && dot(ah, a).abs() > 1.0 - ANG && rh < r && line.dist(oh) < r - rh => Some(rh),
                        _ => None,
                    });
                    let ring_ok = ring.is_some_and(|rh| g.neighbours.len() == 2 && (g.area - PI * (r * r - rh * rh)).abs() < 0.01 * PI * r * r);
                    let disc = ring_ok || ((g.area - PI * r * r).abs() < 0.01 * PI * r * r && g.neighbours.len() == 1);
                    if disc {
                        ends.push((tc, 0.0, Some(j)));
                    } else {
                        square_base = true;
                        // (a base split in several faces at one level is one end)
                        if !ends.iter().any(|e| e.1 == 0.0 && e.2.is_none() && (e.0 - tc).abs() < TOL) {
                            ends.push((tc, 0.0, None));
                        }
                    }
                }
                // an eye: an outside cylinder square to the rod, its axis crossing the rod's
                Surf::Cyl { o: oe, a: ae, r: re } if !g.reversed && dot(ae, a).abs() < ANG => {
                    let le = Line::of(oe, ae);
                    // (where the axes cross: the foot of the eye's axis on the rod's)
                    let w = cross(a, ae);
                    if norm(w) < 1e-9 || dot(sub(oe, line.f), unit(w)).abs() > TOL || re <= r {
                        ok = false;
                        break;
                    }
                    // where the rod's axis meets the eye's
                    let n2 = unit(cross(ae, w)); // square to the eye's axis, in the rod's plane
                    let te = dot(sub(oe, line.f), n2) / dot(a, n2);
                    // its bore, if any (an inside cylinder on the eye's axis)
                    let bore = b
                        .faces
                        .iter()
                        .filter_map(|h| match h.surf {
                            Surf::Cyl { o: ob, a: ab, r: rb } if h.reversed && Line::of(ob, ab).same(&le) => Some(rb),
                            _ => None,
                        })
                        .fold(0.0, f64::max);
                    // the rod's end disc lies within the ring between s_min and s_max from
                    // the eye's axis: halfway
                    let s_max = (re * re - r * r).sqrt();
                    if bore >= s_max - TOL {
                        ok = false; // no room: the rod would break into the bore
                        break;
                    }
                    ends.push((te, -(bore + s_max) / 2.0, None)); // (negative: an eye, this far from its axis)
                }
                // a rounded joint into an eye: a free-form round between the rod and an outside
                // cylinder square to it, its axis crossing the rod's
                Surf::Other(_) => {
                    let eye = g.neighbours.iter().filter(|&&k| k != i).find_map(|&k| match b.faces[k].surf {
                        Surf::Cyl { o: oe, a: ae, r: re } if !b.faces[k].reversed && dot(ae, a).abs() < ANG && re > r + TOL => Some((oe, ae, re)),
                        _ => None,
                    });
                    let Some((oe, ae, re)) = eye else {
                        // else a rounded foot on a flat face, square to the rod or sloped
                        let flat = g.neighbours.iter().filter(|&&k| k != i).find_map(|&k| b.faces[k].plane_normal().filter(|(_, n)| dot(*n, a).abs() > ANG));
                        let Some((po, n)) = flat else {
                            ok = false;
                            break;
                        };
                        let Some(rf) = foot_round(&g.mesh, po, n, &line, r) else {
                            ok = false;
                            break;
                        };
                        let c = dot(n, a).abs();
                        let tc = dot(sub(po, line.f), n) / dot(line.d, n);
                        if c > 1.0 - ANG {
                            square_base = true;
                            if !ends.iter().any(|e| e.1 == 0.0 && e.2.is_none() && (e.0 - tc).abs() < TOL) {
                                ends.push((tc, 0.0, None));
                            }
                        } else {
                            ends.push((tc, r * (1.0 - c * c).sqrt() / c, None));
                        }
                        // (on the sharp edge: the rod's side line that lies along the face)
                        let side = unit(cross(a, n));
                        feet.push((j, Fillet { r: rf, at: add(add(line.f, mul(line.d, tc)), mul(side, r)), face: j, concave: true, hole_end: None, g2: false, pass: 0 }));
                        continue;
                    };
                    let le = Line::of(oe, ae);
                    let w = cross(a, ae);
                    if norm(w) < 1e-9 || dot(sub(oe, line.f), unit(w)).abs() > TOL {
                        ok = false;
                        break;
                    }
                    let n2 = unit(cross(ae, w));
                    let te = dot(sub(oe, line.f), n2) / dot(a, n2);
                    let bore = b
                        .faces
                        .iter()
                        .filter_map(|h| match h.surf {
                            Surf::Cyl { o: ob, a: ab, r: rb } if h.reversed && Line::of(ob, ab).same(&le) => Some(rb),
                            _ => None,
                        })
                        .fold(0.0, f64::max);
                    let s_max = (re * re - r * r).sqrt();
                    if bore >= s_max - TOL {
                        ok = false;
                        break;
                    }
                    // the round's radius: where it leaves the rod, x from the eye's axis, a circle
                    // of radius rf touches both: x^2 = (re + rf)^2 - (r + rf)^2
                    let ts: Vec<f64> = if f.ax.0.is_finite() && f.ax.1.is_finite() {
                        [f.ax.0, f.ax.1].iter().map(|s| line.t(add(o, mul(a, *s)))).collect()
                    } else {
                        f.verts.iter().map(|p| line.t(*p)).collect()
                    };
                    let Some(near) = ts.iter().copied().min_by(|x, y| (x - te).abs().total_cmp(&(y - te).abs())) else {
                        ok = false;
                        break;
                    };
                    let x = (near - te).abs();
                    let rf = (x * x - (re * re - r * r)) / (2.0 * (re - r));
                    if !(rf > 0.01 && rf < r) {
                        ok = false;
                        break;
                    }
                    ends.push((te, -(bore + s_max) / 2.0, None));
                    let side = if near > te { 1.0 } else { -1.0 };
                    // (on the sharp edge the join leaves: beside the rod, where it meets the eye)
                    let at = add(add(line.f, mul(line.d, te + side * re)), mul(unit(ae), r));
                    feet.push((j, Fillet { r: rf, at, face: j, concave: true, hole_end: None, g2: false, pass: 0 }));
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || ends.len() != 2 {
            continue;
        }
        // a boss square to d stands on a square base; others need a sloped base or eyes
        if square_base && dot(a, d).abs() > ANG {
            continue;
        }
        ends.sort_by(|x, y| x.0.total_cmp(&y.0));
        let ((t0, k0, f0), (t1, k1, f1)) = (ends[0], ends[1]);
        // the rod from t0 to t1: an eye's end that far from its axis, towards the rod; a
        // sloped base's on into the material
        if f0.is_some() && f1.is_some() {
            continue; // free at both ends: not standing on anything
        }
        // (k: a sloped base's run-on, or minus an eye's distance from its axis)
        let (lo, hi) = (t0 - k0, t1 + k1);
        if hi - lo < TOL {
            continue;
        }
        let mut faces = vec![i];
        faces.extend([f0, f1].into_iter().flatten());
        faces.extend(feet.iter().map(|x| x.0));
        blends.extend(feet.into_iter().map(|x| x.1));
        out.push((add(line.f, mul(line.d, lo)), line.d, r, hi - lo, faces));
    }
    (out, blends)
}

fn plate_on(b: &Brep, d: V3, skip: &[usize], apart: &[usize]) -> Result<(Stock, Vec<usize>), String> {
    let h = if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit(sub(h, mul(d, dot(h, d))));
    let w = cross(d, u);
    let q2 = |p: V3| [dot(p, u), dot(p, w)];
    // (a spline wall swept along d, a sketched spline extruded, is a wall: its section curve)
    let spline_wall = |f: &Face| f.extr.as_ref().is_some_and(|e| dot(e.dir, d).abs() > 1.0 - ANG);
    let threads: Vec<V3> = b.faces.iter().filter(|f| matches!(f.surf, Surf::Other(_)) && f.extr.is_none()).map(|f| f.centre()).collect();
    let mut levels: Vec<f64> = Vec::new();
    let mut walls: Vec<usize> = Vec::new();
    let mut used: Vec<usize> = apart.to_vec();
    let mut tops: Vec<usize> = Vec::new();
    let mut stop: Option<String> = None;
    let mut slopes: Vec<usize> = Vec::new();
    for (i, f) in b.faces.iter().enumerate() {
        if apart.contains(&i) {
            continue;
        }
        // (a rounded end tangent to both sides of a lever looks like a rounded edge, but
        // along d it is the outline's)
        // (nor is a narrow facet of a faceted curve in the outline, which the edge breaks
        // can take for a small chamfer: any face running along d is the outline's)
        // (a sloped face already taken as a chamfer, round or break isn't a wall)
        let along = match f.surf {
            Surf::Cyl { a, .. } => dot(a, d).abs() > 1.0 - ANG,
            Surf::Plane { n, .. } => dot(n, d).abs() < ANG || (dot(n, d).abs() < DRAFT && !skip.contains(&i)),
            Surf::Cone { a, half, .. } => dot(a, d).abs() > 1.0 - ANG && half.abs() < DRAFT_ANG && !skip.contains(&i),
            Surf::Other(_) => spline_wall(f),
            _ => false,
        };
        // (nor the end of a shallow flat across the plate, small as an edge break, where it
        // meets a wall that isn't one: the flat needs its layers)
        let flat_end = matches!(f.surf, Surf::Plane { n, .. } if dot(n, d).abs() > 1.0 - ANG)
            && f.neighbours.iter().any(|&j| !skip.contains(&j) && matches!(b.faces[j].surf, Surf::Plane { n, .. } if dot(n, d).abs() < ANG));
        if skip.contains(&i) && !along && !flat_end {
            continue;
        }
        match f.surf {
            Surf::Plane { o, n } if dot(n, d).abs() > 1.0 - ANG => {
                let t = dot(o, d);
                if !levels.iter().any(|l| (l - t).abs() < TOL) {
                    levels.push(t);
                }
                used.push(i);
            }
            Surf::Plane { n, .. } if dot(n, d).abs() < DRAFT => walls.push(i),
            // an elliptic wall: a whole ellipse
            Surf::Ellip { a, .. } if dot(a, d).abs() > 1.0 - ANG => walls.push(i),
            // a sloped round wall (a drafted corner)
            Surf::Cone { a, half, .. } if dot(a, d).abs() > 1.0 - ANG && half.abs() < DRAFT_ANG => walls.push(i),
            Surf::Cyl { o, a, r } if dot(a, d).abs() > 1.0 - ANG => {
                // a tapped bore: the holes take it, with its thread
                let l = Line::of(o, a);
                if f.reversed && threads.iter().any(|c| l.dist(*c) < r * 1.6 + TOL) {
                    continue;
                }
                walls.push(i);
            }
            Surf::Other(_) if spline_wall(f) => walls.push(i),
            Surf::Other(_) => {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("plate along {d:?} leaves out a {} face {i} (area {:.2})", f.kind(), f.area);
                }
            }
            // a hole drilled across the plate (into its edge), with its drill point or
            // countersink: the holes take it, as on a block
            Surf::Cyl { .. } | Surf::Cone { .. } if f.reversed => {}
            // a rounded top across d (a tab's end rounded seen from the side): cut after
            Surf::Cyl { a, .. } if dot(a, d).abs() < ANG => {
                tops.push(i);
                used.push(i);
            }
            // a sloped flat face (a bevel, a slanted top): the layers run on as if it weren't
            // there, and what lies beyond it is cut away from the side after
            Surf::Plane { .. } => {
                slopes.push(i);
                used.push(i);
            }
            _ => {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  face {i} stops the plate along {d:?}: {}{} {:?} centre {:?} sweep {:.3} ax {:?} area {:.2} nb {:?}", if f.reversed { "inside " } else { "" }, f.kind(), f.surf, f.centre(), f.sweep, f.ax, f.area, f.neighbours);
                    for &j in &f.neighbours {
                        let g = &b.faces[j];
                        eprintln!("    nb {j}: {}{} {:?} area {:.2}{}", if g.reversed { "inside " } else { "" }, g.kind(), g.surf, g.area, if skip.contains(&j) { " (skipped)" } else { "" });
                    }
                }
                // (under debug every face that stops it is listed, not only the first)
                if std::env::var_os("F3DCONVERT_DEBUG").is_none() {
                    return Err(format!("a {} face in a plate", f.kind()));
                }
                stop.get_or_insert_with(|| format!("a {} face in a plate", f.kind()));
            }
        }
    }
    if let Some(e) = stop {
        return Err(e);
    }
    let mut cuts: Vec<SideCut> = Vec::new();
    // each sloped face's reach along d, and which way it looks (up: the walls under it run on
    // up to its top; down: down to its bottom)
    let mut slope_reach: Vec<(usize, f64, f64, f64)> = Vec::new();
    let mut blocks: Vec<BlockCut> = Vec::new();
    if !slopes.is_empty() {
        SLOPES_CUT.with(|c| c.set(true));
        let (sc, bc, reach) = slope_cuts(b, d, &slopes)?;
        cuts.extend(sc);
        blocks = bc;
        slope_reach = reach;
        for &(_, sg, c0, c1) in &slope_reach {
            let t = if sg > 0.0 { c1 } else { c0 };
            if !levels.iter().any(|l| (l - t).abs() < TOL) {
                levels.push(t);
            }
        }
    }
    // the rounded tops: the layer runs up to each one's top, and what lies over its arc (seen
    // along its axis) is cut away from the side, through the whole part
    if !tops.is_empty() {
        let pts: Vec<V3> = b.faces.iter().flat_map(|f| f.verts.iter().copied().chain(f.mesh.iter().map(|(p, _)| *p))).collect();
        for &i in &tops {
            let f = &b.faces[i];
            let Surf::Cyl { o, a, r } = f.surf else { continue };
            let e = canon_dir(a);
            let x = cross(d, e);
            let y = d;
            let Some(Ent::Arc { s: a0, e: a1, m }) = face_along(b, i, e, x, y) else { return Err("a rounded top that isn't an arc".into()) };
            let q = |p: V3| [dot(p, x), dot(p, y)];
            let mut top = f.verts.iter().chain(f.mesh.iter().map(|(p, _)| p)).map(|p| dot(*p, d)).fold(f64::NEG_INFINITY, f64::max);
            // (and the arc's highest point, when the arc runs over it: a vertex is only at its ends)
            {
                let c2 = q(o);
                let ang = |p: [f64; 2]| (p[1] - c2[1]).atan2(p[0] - c2[0]);
                let (t0, tm, t1, up) = (ang(a0), ang(m), ang(a1), std::f64::consts::FRAC_PI_2);
                let ccw = |from: f64, to: f64| (to - from).rem_euclid(2.0 * PI);
                // going round from a0 the way that passes m before a1
                let on = if ccw(t0, tm) < ccw(t0, t1) { ccw(t0, up) <= ccw(t0, t1) } else { ccw(t1, up) <= ccw(t1, t0) };
                if on {
                    top = top.max(c2[1] + r);
                }
            }
            // (the arc bulges toward the top: its middle above its ends)
            if !(m[1] > a0[1].max(a1[1]) + TOL) {
                return Err("a rounded face across a plate that isn't its top".into());
            }
            let h = top + 1.0;
            let ents = vec![Ent::Line(a0, [a0[0], h]), Ent::Line([a0[0], h], [a1[0], h]), Ent::Line([a1[0], h], a1), Ent::Arc { s: a1, e: a0, m }];
            if pts.iter().any(|p| {
                let v = q(*p);
                inside(&ents, v) && !near_outline(&ents, v) && (v[1] - top - 1.0).abs() > 1e-3
            }) {
                return Err("a rounded top whose cut would take part of the part".into());
            }
            let es: Vec<f64> = pts.iter().map(|p| dot(*p, e)).collect();
            let (e0, e1) = (es.iter().copied().fold(f64::INFINITY, f64::min) - 1.0, es.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 1.0);
            if !levels.iter().any(|l| (l - top).abs() < TOL) {
                levels.push(top);
            }
            cuts.push(SideCut { o: mul(e, e0), x, y, len: e1 - e0, ents });
        }
    }
    let span0 = |i: usize| {
        let f = &b.faces[i];
        // a round wall's own length along its axis (its corners may all be at one end)
        if let Surf::Cyl { o, a, .. } | Surf::Cone { o, a, .. } = f.surf {
            if f.ax.0.is_finite() && f.ax.1.is_finite() {
                let (t0, t1) = (dot(add(o, mul(a, f.ax.0)), d), dot(add(o, mul(a, f.ax.1)), d));
                return (t0.min(t1), t0.max(t1));
            }
        }
        let ts: Vec<f64> = f.verts.iter().map(|p| dot(*p, d)).collect();
        (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    // (a round wall runs on across a ring round on its own axis left off for later, a boss's
    // rounded top edge, to the flat face across d beyond it: where the sharp edge was)
    let span = |i: usize| {
        let (mut t0, mut t1) = span0(i);
        // (a wall cut short by a sloped face runs on to where the slope ends: the cut takes
        // the rest)
        for &(j, sg, c0, c1) in &slope_reach {
            if b.faces[i].neighbours.contains(&j) {
                if sg > 0.0 && t1 < c1 {
                    t1 = c1;
                } else if sg < 0.0 && t0 > c0 {
                    t0 = c0;
                }
            }
        }
        // (and a flat wall runs on across a rounded edge left off for later, a round along
        // the wall square to d: a flange whose top edges are rounded deeper than its middle)
        let flat = matches!(b.faces[i].surf, Surf::Plane { n, .. } if dot(n, d).abs() < DRAFT);
        let wl = match b.faces[i].surf {
            Surf::Cyl { o: wo, a: wa, .. } | Surf::Cone { o: wo, a: wa, .. } => Some(Line::of(wo, wa)),
            _ if flat => None,
            _ => return (t0, t1),
        };
        for &j in &b.faces[i].neighbours {
            if !skip.contains(&j) {
                continue;
            }
            let rounds = match (&wl, &b.faces[j].surf) {
                (Some(wl), Surf::Torus { c, a, .. }) => Line::of(*c, *a).same(wl),
                (None, Surf::Cyl { a, .. }) => dot(*a, d).abs() < ANG,
                _ => false,
            };
            if !rounds {
                continue;
            }
            for &k in &b.faces[j].neighbours {
                if k == i {
                    continue;
                }
                let Some((po, n)) = b.faces[k].plane_normal() else { continue };
                if dot(n, d).abs() < 1.0 - ANG {
                    continue;
                }
                let lv = dot(po, d);
                if lv > t1 && lv - t1 < 10.0 {
                    t1 = lv;
                } else if lv < t0 && t0 - lv < 10.0 {
                    t0 = lv;
                }
            }
        }
        (t0, t1)
    };
    // a sloped wall starts or ends a layer, flat face there or not (a wall straight up to a
    // height and drafted above it)
    for &i in &walls {
        let f = &b.faces[i];
        let sloped = match f.surf {
            Surf::Plane { n, .. } => dot(n, d).abs() >= ANG,
            Surf::Cone { .. } => true,
            _ => false,
        };
        if sloped {
            // (run on across a rounded edge, as its layer is)
            let (t0, t1) = span(i);
            for t in [t0, t1] {
                if t.is_finite() && !levels.iter().any(|l| (l - t).abs() < TOL) {
                    levels.push(t);
                }
            }
        }
    }
    if levels.len() < 2 || walls.is_empty() {
        return Err("not a plate".into());
    }
    levels.sort_by(|a, b| a.total_cmp(b));
    // A bore along d that ends inside another bore across it (between levels, its end in
    // that bore's space) is a hole drilled into it: the holes take it, run on into the space.
    let in_cross_bore = |p: V3| {
        b.faces.iter().any(|g| match g.surf {
            Surf::Cyl { o, a, r } if g.reversed && dot(a, d).abs() < 1.0 - ANG && g.ax.0.is_finite() && g.ax.1.is_finite() => {
                let l = Line::of(o, a);
                let (t0, t1) = (l.t(add(o, mul(a, g.ax.0))), l.t(add(o, mul(a, g.ax.1))));
                let t = l.t(p);
                l.dist(p) < r - TOL && t > t0.min(t1) && t < t0.max(t1)
            }
            _ => false,
        })
    };
    let walls: Vec<usize> = walls
        .into_iter()
        .filter(|&i| {
            let f = &b.faces[i];
            let Surf::Cyl { o, a, .. } = f.surf else { return true };
            if !f.reversed {
                return true;
            }
            let (t0, t1) = span(i);
            let line = Line::of(o, a);
            // (a bore drawn to 0.004 mm short of a level is at it)
            let end_in = |t: f64| !levels.iter().any(|l| (l - t).abs() < 0.01) && in_cross_bore(add(line.f, mul(line.d, (t - dot(line.f, d)) / dot(line.d, d))));
            !(end_in(t0) || end_in(t1))
        })
        .collect();
    let mut slabs: Vec<(f64, f64, Vec<Ent>, Vec<f64>)> = Vec::new();
    for k in 0..levels.len() - 1 {
        let (ta, tb) = (levels[k], levels[k + 1]);
        let mid = (ta + tb) / 2.0;
        let mut ents: Vec<Ent> = Vec::new();
        let mut nds: Vec<f64> = Vec::new();
        for &i in &walls {
            let (t0, t1) = span(i);
            if !(t0 < mid && t1 > mid) {
                continue;
            }
            let f = &b.faces[i];
            let pts: Vec<[f64; 2]> = f.verts.iter().map(|p| q2(*p)).collect();
            // (a cone is its circle at the layer's middle, as a cylinder)
            let surf = match f.surf {
                Surf::Cone { o, a, r, half } => {
                    let s = (mid - dot(o, d)) / dot(a, d);
                    Surf::Cyl { o, a, r: r + s * half.tan() }
                }
                _ => f.surf.clone(),
            };
            let nd = match f.surf {
                Surf::Plane { n, .. } => {
                    let v = dot(if f.reversed { mul(n, -1.0) } else { n }, d);
                    if v.abs() < ANG { 0.0 } else { v }
                }
                Surf::Cone { a, half, .. } => -half.sin() * dot(a, d) * if f.reversed { -1.0 } else { 1.0 },
                _ => 0.0,
            };
            // (a polynomial spline taken as a round only comes close to it: its own curve, so
            // that it meets its neighbours exactly; a plane is exact)
            let surf = match f.surf {
                Surf::Plane { .. } => surf,
                Surf::Other(_) => surf,
                _ if spline_wall(f) && f.extr.as_ref().is_some_and(|e| e.w.iter().all(|x| (x - e.w[0]).abs() < 1e-12)) => Surf::Other("spline".into()),
                _ => surf,
            };
            let before = ents.len();
            if let Surf::Ellip { o, u: eu, ra, rb, .. } = surf {
                let c = q2(o);
                ents.push(Ent::Ellipse { c, u: [dot(eu, u) * ra, dot(eu, w) * ra], rb });
            }
            match surf {
                Surf::Plane { o, n } => {
                    let n2 = [dot(n, u), dot(n, w)];
                    let l = n2[0].hypot(n2[1]);
                    let n2 = [n2[0] / l, n2[1] / l];
                    // (where the wall crosses the layer's middle: a sloped wall moves across it)
                    let hh = (dot(o, n) - mid * dot(n, d)) / l;
                    let tt = [-n2[1], n2[0]];
                    // the wall where it crosses this layer: a wall that isn't a rectangle (an
                    // L beside a step or notch) is narrower in some layers than its corners
                    let mut sv: Vec<f64> = Vec::new();
                    for (p, q) in &f.segs {
                        let (tp, tq) = (dot(*p, d), dot(*q, d));
                        if (tp - mid) * (tq - mid) < 0.0 {
                            let x = add(*p, mul(sub(*q, *p), (mid - tp) / (tq - tp)));
                            let x2 = q2(x);
                            sv.push(x2[0] * tt[0] + x2[1] * tt[1]);
                        }
                    }
                    if sv.len() < 2 {
                        sv = pts.iter().map(|p| p[0] * tt[0] + p[1] * tt[1]).collect();
                    }
                    let at = |s: f64| [n2[0] * hh + tt[0] * s, n2[1] * hh + tt[1] * s];
                    // (a wall that crosses the layer more than once, a U round a gap between two
                    // blocks: its edges cross in pairs, the wall between each pair)
                    sv.sort_by(|x, y| x.total_cmp(y));
                    sv.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
                    if sv.len() >= 4 && sv.len() % 2 == 0 {
                        for pr in sv.chunks(2) {
                            ents.push(Ent::Line(at(pr[0]), at(pr[1])));
                        }
                    } else {
                        let (s0, s1) = (sv.iter().copied().fold(f64::INFINITY, f64::min), sv.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                        ents.push(Ent::Line(at(s0), at(s1)));
                    }
                }
                Surf::Cyl { o, r, .. } => {
                    let c = q2(o);
                    // where it crosses this layer (as a flat wall), else its corners
                    let mut cross: Vec<[f64; 2]> = Vec::new();
                    for (p, q) in &f.segs {
                        let (tp, tq) = (dot(*p, d), dot(*q, d));
                        if (tp - mid) * (tq - mid) < 0.0 {
                            cross.push(q2(add(*p, mul(sub(*q, *p), (mid - tp) / (tq - tp)))));
                        }
                    }
                    // (crossings at one angle are a seam stored as two edges: none)
                    let distinct = {
                        let mut a: Vec<f64> = cross.iter().map(|p| angle(c, *p)).collect();
                        a.sort_by(|x, y| x.total_cmp(y));
                        a.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
                        a.len()
                    };
                    if distinct < 2 {
                        cross.clear();
                    }
                    // (a whole round with a flat in one layer is an arc there)
                    if f.sweep > 2.0 * PI - 0.05 && cross.len() < 2 {
                        ents.push(Ent::Circle { c, r });
                    } else {
                        // then the way round its measured sweep goes
                        let clipped = cross.len() >= 2;
                        let pts = if clipped { cross } else { pts.clone() };
                        let a = covering_arc(c, r, &pts).ok_or("a rounded wall whose ends can't be found")?;
                        let a = match a {
                            Ent::Arc { s: sa, e: ea, m } => {
                                let span = |m: [f64; 2]| {
                                    let (a0, am, a1) = (angle(c, sa), angle(c, m), angle(c, ea));
                                    let ccw = (am - a0).rem_euclid(2.0 * PI) < (a1 - a0).rem_euclid(2.0 * PI);
                                    if ccw { (a1 - a0).rem_euclid(2.0 * PI) } else { (a0 - a1).rem_euclid(2.0 * PI) }
                                };
                                let other = [2.0 * c[0] - m[0], 2.0 * c[1] - m[1]];
                                // near a half circle both ways measure alike: then the way the
                                // face itself lies (its middle's side of the chord)
                                let (dm, dother) = ((span(m) - f.sweep).abs(), (span(other) - f.sweep).abs());
                                // (a slice of a wall in one layer can't go further round than the
                                // whole wall does)
                                let use_other = if clipped && span(m) > f.sweep + 0.05 {
                                    true
                                } else if clipped && span(other) > f.sweep + 0.05 {
                                    false
                                } else if clipped && f.sweep < PI - 0.05 {
                                    // (a half circle, give or take rounding, goes by the side the
                                    // face lies on, below: both ways measure alike)
                                    span(other) < span(m)
                                } else if (dm - dother).abs() > 0.05 {
                                    dother < dm
                                } else {
                                    let fc = q2(f.centre());
                                    let side = |p: [f64; 2]| (p[0] - c[0]) * (fc[0] - c[0]) + (p[1] - c[1]) * (fc[1] - c[1]);
                                    side(other) > side(m)
                                };
                                if use_other { Ent::Arc { s: sa, e: ea, m: other } } else { Ent::Arc { s: sa, e: ea, m } }
                            }
                            x => x,
                        };
                        ents.push(a);
                    }
                }
                Surf::Other(_) if f.extr.is_some() => {
                    let e = f.extr.as_ref().unwrap();
                    // the section curve in the layer's plane (swept along d, alike in every layer)
                    let p2: Vec<[f64; 2]> = e.pts.iter().map(|p| q2(*p)).collect();
                    let whole = Ent::Spline { p: p2.clone(), w: e.w.clone(), deg: e.deg, k: e.knots.clone() };
                    // the face's stretch of it: between where its edges cross the layer, else
                    // between its corners
                    let mut cross: Vec<[f64; 2]> = Vec::new();
                    for (p, q) in &f.segs {
                        let (tp, tq) = (dot(*p, d), dot(*q, d));
                        if (tp - mid) * (tq - mid) < 0.0 {
                            cross.push(q2(add(*p, mul(sub(*q, *p), (mid - tp) / (tq - tp)))));
                        }
                    }
                    if cross.len() < 2 {
                        cross = pts.clone();
                    }
                    let (k0, k1) = (e.knots[0], e.knots[e.knots.len() - 1]);
                    let snap = |t: f64| e.knots.iter().copied().find(|x| (x - t).abs() < 1e-7 * (k1 - k0)).unwrap_or(t);
                    let ts: Vec<f64> = cross.iter().map(|q| snap(spl_near(&whole, *q).0)).collect();
                    let (t0, t1) = (ts.iter().copied().fold(f64::INFINITY, f64::min), ts.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    // (no corners on it, or both at one place: the whole closed curve)
                    let (t0, t1) = if t1 - t0 < 1e-9 * (k1 - k0) { (k0, k1) } else { (t0, t1) };
                    match spl_piece(&p2, &e.w, e.deg, &e.knots, t0, t1) {
                        Some(sp) => ents.push(sp),
                        None => return Err("a spline wall SolidCraft can't draw".into()),
                    }
                }
                ref other => {
                    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                        let kind = format!("{other:?}");
                        eprintln!("plate layer skips a {} wall", kind.split([' ', '{', '(']).next().unwrap_or("?"));
                    }
                }
            }
            for _ in before..ents.len() {
                nds.push(nd);
            }
        }
        if ents.is_empty() {
            continue;
        }
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("plate layer {ta:.4}..{tb:.4}: {:?}", ents);
        }
        // a piece shorter than the snap (a sliver face of a faceted curve) would fold back
        // on itself once its ends are snapped: left out, its neighbours meet across it
        if ents.len() > 3 {
            let keep: Vec<bool> = ents
                .iter()
                .map(|e| match e {
                    Ent::Line(a, b) => (b[0] - a[0]).hypot(b[1] - a[1]) >= 0.002,
                    Ent::Arc { s, e, .. } => (e[0] - s[0]).hypot(e[1] - s[1]) >= 0.002,
                    Ent::Circle { .. } | Ent::Ellipse { .. } | Ent::Spline { .. } => true,
                })
                .collect();
            let mut it = keep.iter();
            ents.retain(|_| *it.next().unwrap());
            let mut it = keep.iter();
            nds.retain(|_| *it.next().unwrap());
        }
        // (an outline that won't close beside a sloped face that runs down to its edge, with no
        // wall under it there: the face's own edge closes it, where the layer is widest, at its
        // bottom under a face looking up, its top over one looking down; the cut takes the rest)
        let ents = match close(ents.clone(), "a plate's outline") {
            Ok(e) => e,
            Err(err) => {
                let mut more = ents;
                for &(j, sg, _, _) in &slope_reach {
                    let f = &b.faces[j];
                    let Some((o, n)) = f.plane_normal() else { continue };
                    let fd: Vec<f64> = f.verts.iter().map(|p| dot(*p, d)).collect();
                    let (fd0, fd1) = (fd.iter().copied().fold(f64::INFINITY, f64::min), fd.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    if !(fd0 < mid && fd1 > mid) {
                        continue;
                    }
                    let tl = if sg > 0.0 { ta.max(fd0 + 1e-6) } else { tb.min(fd1 - 1e-6) };
                    let n2 = [dot(n, u), dot(n, w)];
                    let l = n2[0].hypot(n2[1]);
                    if l < 1e-9 {
                        continue;
                    }
                    let n2 = [n2[0] / l, n2[1] / l];
                    let hh = (dot(o, n) - tl * dot(n, d)) / l;
                    let tt = [-n2[1], n2[0]];
                    let mut sv: Vec<f64> = Vec::new();
                    for (p, q) in &f.segs {
                        let (tp, tq) = (dot(*p, d), dot(*q, d));
                        if (tp - tl) * (tq - tl) < 0.0 {
                            let x2 = q2(add(*p, mul(sub(*q, *p), (tl - tp) / (tq - tp))));
                            sv.push(x2[0] * tt[0] + x2[1] * tt[1]);
                        }
                    }
                    if sv.len() < 2 {
                        continue;
                    }
                    let at = |s: f64| [n2[0] * hh + tt[0] * s, n2[1] * hh + tt[1] * s];
                    let (s0, s1) = (sv.iter().copied().fold(f64::INFINITY, f64::min), sv.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    if s1 - s0 > 1e-6 {
                        more.push(Ent::Line(at(s0), at(s1)));
                        nds.push(0.0);
                    }
                }
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("plate layer {ta:.4}..{tb:.4}: {err}; with the sloped faces' edges: {} pieces", more.len());
                }
                close(more, "a plate's outline").map_err(|_| err)?
            }
        };
        let sloped = nds.iter().any(|v| v.abs() > 1e-9);
        if sloped {
            let loops = loop_tapers(&ents, &nds)?;
            // (an island inside a hole of a sloped layer would be cut by the hole)
            if loops.iter().filter(|l| l.1).count() > 1 && loops.iter().any(|l| !l.1) {
                return Err("a sloped plate layer with islands in its holes".into());
            }
        }
        // a layer like the one under it makes that one thicker (straight walls only)
        let same = |a: &[Ent], b2: &[Ent]| a.len() == b2.len() && format!("{a:?}") == format!("{b2:?}");
        match slabs.last_mut() {
            Some(last) if !sloped && last.3.iter().all(|v| v.abs() < 1e-9) && (last.1 - ta).abs() < 1e-9 && same(&last.2, &ents) => last.1 = tb,
            _ => slabs.push((ta, tb, ents, nds)),
        }
    }
    if slabs.is_empty() {
        return Err("not a plate".into());
    }
    // (a bore in no layer, shorter than its layer's middle, a countersunk hole's short shank
    // under its countersink: the holes take it)
    let in_layer = |i: usize| {
        let (t0, t1) = span(i);
        levels.windows(2).any(|l| {
            let mid = (l[0] + l[1]) / 2.0;
            t0 < mid && t1 > mid
        })
    };
    used.extend(walls.iter().copied().filter(|&i| !(b.faces[i].reversed && matches!(b.faces[i].surf, Surf::Cyl { .. }) && !in_layer(i))));
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("plate along {:?}: {} layer(s) {:?}", d, slabs.len(), slabs.iter().map(|s| (s.0, s.1, s.2.len(), pieces(&s.2))).collect::<Vec<_>>());
    }
    Ok((Stock::Plate { d, u, slabs, cuts, blocks }, used))
}

/// Where two circles in a plane cross (none, or two points; tangent circles give one twice).
fn circle_cross(c1: [f64; 2], r1: f64, c2: [f64; 2], r2: f64) -> Vec<[f64; 2]> {
    let (dx, dy) = (c2[0] - c1[0], c2[1] - c1[1]);
    let d = dx.hypot(dy);
    if d < 1e-12 || d > r1 + r2 + 1e-6 || d < (r1 - r2).abs() - 1e-6 {
        return Vec::new();
    }
    let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
    let h = (r1 * r1 - a * a).max(0.0).sqrt();
    let (mx, my) = (c1[0] + a * dx / d, c1[1] + a * dy / d);
    vec![[mx - h * dy / d, my + h * dx / d], [mx + h * dy / d, my - h * dx / d]]
}

/// How far the rebuild's box may stand off the original's along world axis `k` (0, 1, 2): a
/// modelled thread's helix may stand out across its axis (`loose`), but along it the part's
/// length must hold (`tight`), unless another thread runs across that axis.
pub fn box_tol(plan: &Plan, k: usize, loose: f64, tight: f64) -> f64 {
    if plan.thread_radii.is_empty() || plan.thread_radii.iter().all(|(d, _, _)| d[k].abs() > 0.99) {
        tight
    } else {
        loose
    }
}

/// A point on a B-spline (rational when its weights differ), de Boor's way.
fn spl_at(p: &[[f64; 2]], w: &[f64], deg: usize, k: &[f64], t: f64) -> [f64; 2] {
    let n = p.len();
    let t = t.clamp(k[deg], k[n]);
    let mut s = deg;
    while s + 1 < n && k[s + 1] <= t {
        s += 1;
    }
    let mut d: Vec<[f64; 3]> = (0..=deg).map(|j| {
        let i = j + s - deg;
        [p[i][0] * w[i], p[i][1] * w[i], w[i]]
    }).collect();
    for r in 1..=deg {
        for j in (r..=deg).rev() {
            let i = j + s - deg;
            let den = k[i + deg - r + 1] - k[i];
            let a = if den > 0.0 { (t - k[i]) / den } else { 0.0 };
            for c in 0..3 {
                d[j][c] = (1.0 - a) * d[j - 1][c] + a * d[j][c];
            }
        }
    }
    [d[deg][0] / d[deg][2], d[deg][1] / d[deg][2]]
}

/// A spline's points, `per` to each knot span, with their parameters.
fn spl_samples(e: &Ent, per: usize) -> Vec<(f64, [f64; 2])> {
    let Ent::Spline { p, w, deg, k } = e else { return Vec::new() };
    let mut out = Vec::new();
    for s in *deg..p.len() {
        let (a, b) = (k[s], k[s + 1]);
        if b <= a {
            continue;
        }
        for j in 0..per {
            let t = a + (b - a) * j as f64 / per as f64;
            out.push((t, spl_at(p, w, *deg, k, t)));
        }
    }
    let t = k[p.len()];
    out.push((t, spl_at(p, w, *deg, k, t)));
    out
}

/// A spline as a polyline (for inside tests and loop points).
fn spl_poly(e: &Ent) -> Vec<[f64; 2]> {
    spl_samples(e, 24).into_iter().map(|s| s.1).collect()
}

/// The parameter on a spline nearest a point, and its distance.
fn spl_near(e: &Ent, q: [f64; 2]) -> (f64, f64) {
    let Ent::Spline { p, w, deg, k } = e else { return (0.0, f64::INFINITY) };
    let pts = spl_samples(e, 64);
    let dist = |t: f64| {
        let x = spl_at(p, w, *deg, k, t);
        (x[0] - q[0]).hypot(x[1] - q[1])
    };
    let i = (0..pts.len()).min_by(|&a, &b| {
        let (pa, pb) = (pts[a].1, pts[b].1);
        (pa[0] - q[0]).hypot(pa[1] - q[1]).total_cmp(&(pb[0] - q[0]).hypot(pb[1] - q[1]))
    }).unwrap_or(0);
    let (mut lo, mut hi) = (pts[i.saturating_sub(1)].0, pts[(i + 1).min(pts.len() - 1)].0);
    // (golden section between the neighbours of the nearest sample)
    let g = 0.618_033_988_75;
    for _ in 0..60 {
        let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if dist(a) < dist(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let t = (lo + hi) / 2.0;
    (t, dist(t))
}

fn spl_dist(e: &Ent, q: [f64; 2]) -> f64 {
    spl_near(e, q).1
}

/// Insert a knot once (Boehm), on homogeneous control points.
fn spl_insert(k: &mut Vec<f64>, h: &mut Vec<[f64; 3]>, deg: usize, t: f64) {
    let n = h.len();
    let mut kk = deg;
    while kk + 1 < n && k[kk + 1] <= t {
        kk += 1;
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        if i + deg <= kk {
            out.push(h[i]);
        } else if i > kk {
            out.push(h[i - 1]);
        } else {
            let den = k[i + deg] - k[i];
            let a = if den > 0.0 { (t - k[i]) / den } else { 0.0 };
            out.push([0, 1, 2].map(|c| (1.0 - a) * h[i - 1][c] + a * h[i][c]));
        }
    }
    k.insert(kk + 1, t);
    *h = out;
}

/// The stretch of a spline from parameter t0 to t1, as its own clamped spline. None when
/// SolidCraft can't draw it exactly (rational but not a quadratic).
fn spl_piece(p: &[[f64; 2]], w: &[f64], deg: usize, k: &[f64], t0: f64, t1: f64) -> Option<Ent> {
    if p.len() < deg + 1 || k.len() != p.len() + deg + 1 || !(t1 > t0) {
        return None;
    }
    // (clamped only: a periodic spline's ends are left as they are)
    if k[..=deg].iter().any(|x| *x != k[0]) || k[k.len() - deg - 1..].iter().any(|x| *x != k[k.len() - 1]) {
        return None;
    }
    let (t0, t1) = (t0.max(k[0]), t1.min(k[k.len() - 1]));
    let mut k = k.to_vec();
    let mut h: Vec<[f64; 3]> = p.iter().zip(w).map(|(q, w)| [q[0] * w, q[1] * w, *w]).collect();
    let eps = 1e-12 * (k[k.len() - 1] - k[0]).abs().max(1.0);
    for t in [t0, t1] {
        while k.iter().filter(|x| (*x - t).abs() <= eps).count() < deg + 1 {
            spl_insert(&mut k, &mut h, deg, t);
        }
    }
    let a = k.iter().position(|x| (x - t0).abs() <= eps)?;
    let b = k.iter().rposition(|x| (x - t1).abs() <= eps)?;
    if b < a + 2 * deg + 1 {
        return None;
    }
    let ks: Vec<f64> = k[a..=b].to_vec();
    let hs = &h[a..=b - deg - 1];
    let w: Vec<f64> = hs.iter().map(|q| q[2]).collect();
    let rational = w.iter().any(|x| (x / w[0] - 1.0).abs() > 1e-9);
    if rational && deg != 2 {
        return None;
    }
    let pts: Vec<[f64; 2]> = hs.iter().map(|q| [q[0] / q[2], q[1] / q[2]]).collect();
    let w = if rational { w } else { vec![1.0; pts.len()] };
    Some(Ent::Spline { p: pts, w, deg, k: ks })
}

/// The sloped flat faces of a plate along `d` as cuts from the side: faces meeting in a valley
/// (each one's centre in front of the other's plane) make one convex cut, seen edge-on along the
/// line their planes share, and cut through the part along it (or only across the faces' own
/// width, when through would take part of the part). With each face, which way it looks along
/// d (+1 up, -1 down) and its cut's reach along d, for the walls it cuts short.
#[allow(clippy::type_complexity)]
fn slope_cuts(b: &Brep, d: V3, slopes: &[usize]) -> Result<(Vec<SideCut>, Vec<BlockCut>, Vec<(usize, f64, f64, f64)>), String> {
    let pts: Vec<V3> = b.faces.iter().flat_map(|f| f.verts.iter().copied().chain(f.mesh.iter().map(|(p, _)| *p))).collect();
    // (faces meeting in a valley, a notch: each one's centre in front of the other's plane;
    // faces meeting in a ridge are cut one by one)
    let ridge = |i: usize, j: usize| {
        let (Some((oi, ni)), Some((oj, nj))) = (b.faces[i].plane_normal(), b.faces[j].plane_normal()) else { return false };
        dot(ni, sub(b.faces[j].centre(), oi)) > -TOL && dot(nj, sub(b.faces[i].centre(), oj)) > -TOL
    };
    let mut group: Vec<usize> = (0..slopes.len()).collect();
    for x in 0..slopes.len() {
        for y in 0..slopes.len() {
            if x != y && b.faces[slopes[x]].neighbours.contains(&slopes[y]) && ridge(slopes[x], slopes[y]) {
                let (gx, gy) = (group[x], group[y]);
                if gx != gy {
                    for g in group.iter_mut() {
                        if *g == gy {
                            *g = gx;
                        }
                    }
                }
            }
        }
    }
    let mut gs = group.clone();
    gs.sort();
    gs.dedup();
    let mut cuts = Vec::new();
    let mut blocks = Vec::new();
    let mut reach = Vec::new();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for q in &pts {
        for i in 0..3 {
            lo[i] = lo[i].min(q[i]);
            hi[i] = hi[i].max(q[i]);
        }
    }
    let (mid, size) = (mul(add(lo, hi), 0.5), norm(sub(hi, lo)).max(1.0));
    for g in gs {
        let faces: Vec<usize> = (0..slopes.len()).filter(|&x| group[x] == g).map(|x| slopes[x]).collect();
        let mut planes: Vec<(V3, V3)> = Vec::new();
        for &i in &faces {
            let (o, n) = b.faces[i].plane_normal().ok_or("a sloped face that isn't flat")?;
            if !planes.iter().any(|(o2, n2)| norm(sub(*n2, n)) < 1e-6 && dot(sub(o, *o2), n).abs() < TOL) {
                planes.push((o, n));
            }
        }
        let ds: Vec<f64> = faces.iter().flat_map(|&i| b.faces[i].verts.iter()).map(|p| dot(*p, d)).collect();
        let (c0, c1) = (ds.iter().copied().fold(f64::INFINITY, f64::min), ds.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        for &i in &faces {
            let n = b.faces[i].plane_normal().map(|x| x.1).unwrap_or(d);
            reach.push((i, dot(n, d).signum(), c0, c1));
        }
        let e = unit(cross(planes[0].1, d));
        if planes.iter().any(|(_, n)| dot(*n, e).abs() > 1e-3) {
            // (a notch of faces in several directions, a corner's: a block trimmed back to
            // them, no further along d than they reach)
            let mut ps = planes.clone();
            if planes.iter().all(|(_, n)| dot(*n, d) > 0.0) {
                ps.push((mul(d, c1), mul(d, -1.0)));
            } else if planes.iter().all(|(_, n)| dot(*n, d) < 0.0) {
                ps.push((mul(d, c0), d));
            }
            // (and no further than the faces' own box: the notch lies within it)
            let fv: Vec<V3> = faces.iter().flat_map(|&i| b.faces[i].verts.iter().copied().chain(b.faces[i].mesh.iter().map(|(p, _)| *p))).collect();
            for k in 0..3 {
                let ax = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][k];
                let (l, h) = (fv.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min), fv.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
                if h - l > TOL {
                    ps.push((mul(ax, l), ax));
                    ps.push((mul(ax, h), mul(ax, -1.0)));
                }
            }
            if pts.iter().any(|p| ps.iter().all(|(o, n)| dot(sub(*p, *o), *n) > 0.01)) {
                if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                    eprintln!("  sloped faces {faces:?} in several directions: the cut would take part of the part");
                }
                return Err("sloped faces in a plate whose cut would take part of the part".into());
            }
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  sloped faces {faces:?} in several directions: cut by a block");
            }
            blocks.push(BlockCut { planes: ps, mid, size });
            continue;
        }
        let (x, y) = (cross(d, e), d);
        let q = |p: V3| [dot(p, x), dot(p, y)];
        let qs: Vec<[f64; 2]> = pts.iter().map(|p| q(*p)).collect();
        let lo = |k: usize| qs.iter().map(|v| v[k]).fold(f64::INFINITY, f64::min);
        let hi = |k: usize| qs.iter().map(|v| v[k]).fold(f64::NEG_INFINITY, f64::max);
        let m = 1.0 + 0.1 * (hi(0) - lo(0)).max(hi(1) - lo(1));
        let (x0, x1, y0, y1) = (lo(0) - m, hi(0) + m, lo(1) - m, hi(1) + m);
        // (the wedge over the faces only: across d as wide as they are, along d to where they
        // end, the walls they cut short run on that far)
        let fq: Vec<[f64; 2]> = faces.iter().flat_map(|&i| b.faces[i].verts.iter().chain(b.faces[i].mesh.iter().map(|(p, _)| p))).map(|p| q(*p)).collect();
        let (fx0, fx1) = (fq.iter().map(|v| v[0]).fold(f64::INFINITY, f64::min), fq.iter().map(|v| v[0]).fold(f64::NEG_INFINITY, f64::max));
        let (fy0, fy1) = (fq.iter().map(|v| v[1]).fold(f64::INFINITY, f64::min), fq.iter().map(|v| v[1]).fold(f64::NEG_INFINITY, f64::max));
        let ups: Vec<f64> = planes.iter().map(|(_, n)| dot(*n, d)).collect();
        let (y0, y1) = if ups.iter().all(|u| *u > 0.0) { (y0, fy1) } else if ups.iter().all(|u| *u < 0.0) { (fy0, y1) } else { (y0, y1) };
        let mut poly: Vec<[f64; 2]> = vec![[fx0, y0], [fx1, y0], [fx1, y1], [fx0, y1]];
        let _ = (x0, x1);
        for (o, n) in &planes {
            let n2 = [dot(*n, x), dot(*n, y)];
            let c = dot(*o, *n);
            let side = |v: [f64; 2]| n2[0] * v[0] + n2[1] * v[1] - c;
            let mut out: Vec<[f64; 2]> = Vec::new();
            for k in 0..poly.len() {
                let (a, bb) = (poly[k], poly[(k + 1) % poly.len()]);
                let (sa, sb) = (side(a), side(bb));
                if sa >= 0.0 {
                    out.push(a);
                }
                if (sa >= 0.0) != (sb >= 0.0) {
                    let t = sa / (sa - sb);
                    out.push([a[0] + t * (bb[0] - a[0]), a[1] + t * (bb[1] - a[1])]);
                }
            }
            poly = out;
        }
        // (a clip through a corner leaves it twice)
        poly.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6);
        while poly.len() > 1 && (poly[0][0] - poly[poly.len() - 1][0]).hypot(poly[0][1] - poly[poly.len() - 1][1]) < 1e-6 {
            poly.pop();
        }
        let area = (0..poly.len()).map(|k| {
            let (a, bb) = (poly[k], poly[(k + 1) % poly.len()]);
            a[0] * bb[1] - bb[0] * a[1]
        }).sum::<f64>() / 2.0;
        if poly.len() < 3 || area.abs() < 1e-6 {
            return Err("a sloped face in a plate with nothing beyond it".into());
        }
        // (strictly inside the wedge: past every side of it by more than a hundredth)
        let beyond = |p: &V3| {
            let v = q(*p);
            (0..poly.len()).all(|k| {
                let (a, bb) = (poly[k], poly[(k + 1) % poly.len()]);
                let (ex, ey) = (bb[0] - a[0], bb[1] - a[1]);
                let l = ex.hypot(ey);
                l < 1e-9 || (ex * (v[1] - a[1]) - ey * (v[0] - a[0])) / l * area.signum() > 0.01
            })
        };
        let es: Vec<f64> = pts.iter().map(|p| dot(*p, e)).collect();
        let (pe0, pe1) = (es.iter().copied().fold(f64::INFINITY, f64::min), es.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let fe: Vec<f64> = faces.iter().flat_map(|&i| b.faces[i].verts.iter().chain(b.faces[i].mesh.iter().map(|(p, _)| p))).map(|p| dot(*p, e)).collect();
        let (ge0, ge1) = (fe.iter().copied().fold(f64::INFINITY, f64::min), fe.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let (e0, e1) = if !pts.iter().any(beyond) {
            (pe0 - 1.0, pe1 + 1.0)
        } else if !pts.iter().zip(&es).any(|(p, &t)| t > ge0 + 0.01 && t < ge1 - 0.01 && beyond(p)) {
            (ge0, ge1)
        } else {
            if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
                eprintln!("  sloped faces {faces:?}: the cut would take part of the part");
            }
            return Err("a sloped face in a plate whose cut would take part of the part".into());
        };
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("  sloped faces {faces:?} cut from the side along {e:?}, {:.3} to {:.3}", e0, e1);
        }
        let ents: Vec<Ent> = (0..poly.len()).map(|k| Ent::Line(poly[k], poly[(k + 1) % poly.len()])).collect();
        cuts.push(SideCut { o: mul(e, e0), x, y, len: e1 - e0, ents });
    }
    Ok((cuts, blocks, reach))
}
