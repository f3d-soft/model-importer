//! Fusion text a sketch extruded, as SolidCraft's own text.
//!
//! Fusion's text record gives the words, font, weight, angle, alignment and anchor. The finished part's
//! letters (flat tops, embossed; floors, engraved) then place them exactly: SolidCraft writes
//! the same words in the same font once, and that is scaled and moved onto the original's
//! letters. The check compares the two sets of letters afterwards.

use crate::brep::V3;
use std::path::Path;

/// A flat face of the original part: its plane, its area and box.
#[derive(Clone)]
pub struct PFace {
    pub o: V3,
    pub n: V3,
    /// Its triangles, from cadmpeg's mesher: they cover it exactly (its edges' ends alone
    /// make a curved edge one straight chord).
    pub tris: Vec<[V3; 3]>,
    pub area: f64,
}

/// One face in the sketch's frame: its triangles box, area.
struct Glyph {
    tris: Vec<[[f64; 2]; 3]>,
    bb: [f64; 4],
    area: f64,
}

/// One text of a sketch, as Fusion states it, in the sketch's frame (mm, degrees).
#[derive(Clone, Debug)]
pub struct Spec {
    pub text: String,
    pub font: Option<String>,
    pub bold: bool,
    /// Fusion's nominal height, when it is known.
    pub height: Option<f64>,
    /// Baseline direction, degrees counter-clockwise from sketch X.
    pub angle: f64,
    /// SolidCraft's `align`: left, center or right.
    pub align: &'static str,
    /// The corners of the place its letters lie in, roughly.
    pub frame: Vec<[f64; 2]>,
}

/// One text as SolidCraft's `sketch.text` takes it.
#[derive(Clone, Debug)]
pub struct Line {
    pub text: String,
    pub font: Option<String>,
    pub bold: bool,
    pub align: &'static str,
    /// Capital height, mm.
    pub height: f64,
    /// Where the first line's baseline starts (or its middle or end, by `align`).
    pub at: [f64; 2],
    pub angle: f64,
    /// Extra space between letters, mm.
    pub spacing: f64,
}

impl Line {
    /// The same text level at [0, 0], to be measured.
    pub fn flat(&self) -> Line {
        Line { at: [0.0, 0.0], angle: 0.0, ..self.clone() }
    }

    pub fn params(&self) -> serde_json::Value {
        let r6 = |v: f64| (v * 1e6).round() / 1e6;
        let mut p = serde_json::json!({"text": self.text, "height": r6(self.height), "at": [r6(self.at[0]), r6(self.at[1])], "angle": r6(self.angle), "align": self.align});
        if let Some(f) = &self.font {
            p["font"] = serde_json::json!(f);
        }
        if self.spacing.abs() > 1e-4 {
            p["letter_spacing"] = serde_json::json!(r6(self.spacing));
        }
        if self.bold {
            p["bold"] = serde_json::json!(true);
        }
        p
    }
}

/// How a text is measured: written flat at [0, 0], how far its letters reach left, right, down
/// and up.
pub type Measure = fn(&Line, &Path, usize) -> Result<[f64; 4], String>;

/// `place`'s error where the text in `WANTED` must be measured first.
pub const WAITING: &str = "a text to be measured";

thread_local! {
    /// The app's way to measure a text: SolidCraft's command line.
    pub static MEASURE: std::cell::Cell<Option<Measure>> = const { std::cell::Cell::new(None) };
    /// The plugin's: texts measured already (what `Line::params` gives, flat), and the one
    /// asked for next. It measures between tries, as only it holds SolidCraft's test builds.
    #[allow(clippy::type_complexity)]
    pub static KNOWN: std::cell::RefCell<Vec<(serde_json::Value, Result<[f64; 4], String>)>> = const { std::cell::RefCell::new(Vec::new()) };
    pub static WANTED: std::cell::RefCell<Option<serde_json::Value>> = const { std::cell::RefCell::new(None) };
}

fn measure(l: &Line, work: &Path, i: usize) -> Result<[f64; 4], String> {
    if let Some(m) = MEASURE.with(|m| m.get()) {
        return m(l, work, i);
    }
    let p = l.flat().params();
    if let Some(r) = KNOWN.with(|k| k.borrow().iter().find(|(q, _)| *q == p).map(|(_, r)| r.clone())) {
        return r;
    }
    WANTED.with(|w| *w.borrow_mut() = Some(p));
    Err(WAITING.into())
}

/// The texts one step extrudes, placed; and for the check the letters' box (model space) and
/// volume.
#[derive(Clone, Debug)]
pub struct Read {
    pub lines: Vec<Line>,
    pub bbox: [f64; 6],
    pub volume: f64,
    /// The sketch's plane, the letters' offset from it and their box in its frame, for
    /// comparing the rebuild's letters with these.
    pub o: V3,
    pub x: V3,
    pub y: V3,
    pub h: f64,
    pub uv: [f64; 4],
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// A point turned counter-clockwise by an angle in degrees.
fn turn(p: [f64; 2], deg: f64) -> [f64; 2] {
    let (s, c) = deg.to_radians().sin_cos();
    [p[0] * c - p[1] * s, p[0] * s + p[1] * c]
}

/// The box of some points: [x0, y0, x1, y1].
fn hull(pts: impl Iterator<Item = [f64; 2]>) -> [f64; 4] {
    pts.fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
}

/// `specs` placed on the original's letters, which lie on the plane (o, x, y) at one of the
/// offsets `heights` along its normal.
pub fn place(specs: &[Spec], faces: &[PFace], o: V3, x: V3, y: V3, heights: &[f64], work: &Path, first: usize) -> Result<Read, String> {
    let n = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    // the faces at each offset; the offset with the most
    let mut best: (Vec<&PFace>, f64) = (Vec::new(), 0.0);
    for &h in heights {
        let at: Vec<&PFace> = faces.iter().filter(|f| dot(f.n, n).abs() > 0.999 && (dot(sub(f.o, o), n) - h).abs() < 1e-3).collect();
        if at.len() > best.0.len() {
            best = (at, h);
        }
    }
    let (cands, h) = best;
    let uv = |p: V3| -> [f64; 2] {
        let v = sub(p, o);
        [dot(v, x), dot(v, y)]
    };
    let mut glyphs: Vec<Glyph> = cands
        .iter()
        .filter(|f| !f.tris.is_empty())
        .map(|f| {
            let tris: Vec<[[f64; 2]; 3]> = f.tris.iter().map(|t| [uv(t[0]), uv(t[1]), uv(t[2])]).collect();
            let bb = hull(tris.iter().flatten().copied());
            Glyph { tris, bb, area: f.area }
        })
        .collect();
    // (the part's own faces at that level, much bigger than a letter, left out)
    let mut diag: Vec<f64> = glyphs.iter().map(|g| (g.bb[2] - g.bb[0]).hypot(g.bb[3] - g.bb[1])).collect();
    diag.sort_by(|a, b| a.total_cmp(b));
    let med = diag.get(diag.len() / 2).copied().unwrap_or(0.0);
    glyphs.retain(|g| (g.bb[2] - g.bb[0]).hypot(g.bb[3] - g.bb[1]) <= 6.0 * med + 1e-9);
    if glyphs.is_empty() {
        return Err("no letter faces at the extrude's distance".into());
    }
    // each letter to the text whose place it is nearest
    let far = |g: &Glyph, s: &Spec| -> f64 {
        let f = hull(s.frame.iter().map(|p| turn(*p, -s.angle)));
        let c = turn([(g.bb[0] + g.bb[2]) / 2.0, (g.bb[1] + g.bb[3]) / 2.0], -s.angle);
        (f[0] - c[0]).max(c[0] - f[2]).max(0.0).hypot((f[1] - c[1]).max(c[1] - f[3]).max(0.0))
    };
    let owner: Vec<usize> = glyphs.iter().map(|g| (0..specs.len()).min_by(|a, b| far(g, &specs[*a]).total_cmp(&far(g, &specs[*b]))).unwrap_or(0)).collect();
    let mut lines = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        // the original's letters in the text's own direction
        let b = hull(glyphs.iter().zip(&owner).filter(|(_, w)| **w == i).flat_map(|(g, _)| g.tris.iter().flatten().map(|p| turn(*p, -s.angle))));
        if !b[0].is_finite() {
            return Err(format!("no letters found for \"{}\"", s.text));
        }
        let mut l = Line { text: s.text.clone(), font: s.font.clone(), bold: s.bold, align: s.align, height: s.height.unwrap_or(10.0), at: [0.0, 0.0], angle: s.angle, spacing: 0.0 };
        // the font by its name, then Arial, which Fusion draws where the named one isn't
        // installed. (A bold face by its full name: SolidCraft 0.69.1's `bold` takes Arial to
        // Arial Narrow Bold; `bold` only where no face has that name.)
        let mut faces: Vec<(Option<String>, bool)> = Vec::new();
        for f in s.font.iter().map(String::as_str).chain(["Arial"]) {
            if s.bold {
                faces.push((Some(if f.to_lowercase().contains("bold") { f.to_string() } else { format!("{f} Bold") }), false));
            }
            faces.push((Some(f.to_string()), s.bold));
        }
        let mut found = None;
        let mut why = String::new();
        for (font, bold) in faces {
            let named = Line { font, bold, ..l.clone() };
            match measure(&named, work, first + i) {
                Ok(m) => {
                    l = named;
                    found = Some(m);
                    break;
                }
                Err(e) if e == WAITING => return Err(e),
                Err(e) if why.is_empty() => why = e,
                Err(_) => {}
            }
        }
        let mut m = found.ok_or(why)?;
        // its size from the letters' height (Fusion's own kept when it is right already: its
        // older texts state the font's height, not the capitals')
        let k = (b[3] - b[1]) / (m[3] - m[2]);
        let k = if s.height.is_some() && (k - 1.0).abs() < 2e-3 { 1.0 } else { k };
        l.height *= k;
        m = m.map(|v| v * k);
        // a line clearly longer or shorter than the font makes it: Fusion's letters stand
        // further apart, or closer (a little is only the kerning of some pairs)
        let gaps = s.text.lines().map(|t| t.chars().count()).max().unwrap_or(1).saturating_sub(1);
        let over = (b[2] - b[0]) - (m[1] - m[0]);
        if gaps > 0 && over.abs() > 0.03 * (b[2] - b[0]) {
            l.spacing = (over / gaps as f64).clamp(-0.3 * l.height, 0.6 * l.height);
            m = measure(&l, work, first + i)?;
        }
        let across = match s.align {
            "right" => b[2] - m[1],
            "center" => (b[0] + b[2]) / 2.0 - (m[0] + m[1]) / 2.0,
            _ => b[0] - m[0],
        };
        let at = [across, (b[1] + b[3]) / 2.0 - (m[2] + m[3]) / 2.0];
        l.at = turn(at, s.angle);
        if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
            eprintln!("text {s:?}: scale {k:.4}, spacing {:.4}, width {:.4}", l.spacing, (b[2] - b[0]) / (m[1] - m[0]));
        }
        lines.push(l);
    }
    // for the check: the letters' box, from the sketch plane to the letters' level, a little
    // wider; their volume
    let uvb = hull(glyphs.iter().flat_map(|g| [[g.bb[0], g.bb[1]], [g.bb[2], g.bb[3]]]));
    let mut bb = [f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for (u, v) in [(uvb[0], uvb[1]), (uvb[2], uvb[3]), (uvb[0], uvb[3]), (uvb[2], uvb[1])] {
        for t in [0.0, h] {
            for i in 0..3 {
                let p = o[i] + x[i] * u + y[i] * v + n[i] * t;
                bb[i] = bb[i].min(p);
                bb[i + 3] = bb[i + 3].max(p);
            }
        }
    }
    let grow = 0.3 * lines.iter().map(|l| l.height).fold(0.0, f64::max) + 0.05;
    for i in 0..3 {
        bb[i] -= grow;
        bb[i + 3] += grow;
    }
    let volume = glyphs.iter().map(|g| g.area).sum::<f64>() * h.abs();
    Ok(Read { lines, bbox: bb, volume, o, x, y, h, uv: uvb })
}

/// Whether the rebuild has the original's letters, though some may stand a little aside (a
/// pair kerned differently): as many of them, of the same area. Another font's, or letters
/// cut short, differ.
pub fn same_letters(orig: &[PFace], native: &[PFace], r: &Read) -> bool {
    let n = [r.x[1] * r.y[2] - r.x[2] * r.y[1], r.x[2] * r.y[0] - r.x[0] * r.y[2], r.x[0] * r.y[1] - r.x[1] * r.y[0]];
    let grow = 0.3 * r.lines.iter().map(|l| l.height).fold(0.0, f64::max);
    let sum = |faces: &[PFace]| -> (usize, f64) {
        faces
            .iter()
            .filter(|f| dot(f.n, n).abs() > 0.999 && (dot(sub(f.o, r.o), n) - r.h).abs() < 1e-3 && !f.tris.is_empty())
            .filter(|f| {
                let b = hull(f.tris.iter().flatten().map(|p| {
                    let v = sub(*p, r.o);
                    [dot(v, r.x), dot(v, r.y)]
                }));
                b[0] > r.uv[0] - grow && b[1] > r.uv[1] - grow && b[2] < r.uv[2] + grow && b[3] < r.uv[3] + grow
            })
            .fold((0, 0.0), |a, f| (a.0 + 1, a.1 + f.area))
    };
    let (a, b) = (sum(orig), sum(native));
    if std::env::var_os("F3DCONVERT_DEBUG").is_some() {
        eprintln!("text letters: {} of area {:.3}, rebuilt {} of area {:.3}", a.0, a.1, b.0, b.1);
    }
    a.0 == b.0 && (a.1 - b.1).abs() <= 0.02 * a.1
}

/// How well the rebuild's letters cover the original's: the two drawn on one grid, the
/// pixels both cover over those either covers (1 the same, 0 nothing in common).
pub fn overlap(orig: &[PFace], native: &[PFace], r: &Read) -> f64 {
    let n = [r.x[1] * r.y[2] - r.x[2] * r.y[1], r.x[2] * r.y[0] - r.x[0] * r.y[2], r.x[0] * r.y[1] - r.x[1] * r.y[0]];
    let grow = 0.3 * (r.uv[3] - r.uv[1]).max(r.uv[2] - r.uv[0]).min(20.0);
    let (u0, v0, u1, v1) = (r.uv[0] - grow, r.uv[1] - grow, r.uv[2] + grow, r.uv[3] + grow);
    let scale = (1500.0 / (u1 - u0).max(1e-6)).min(1500.0 / (v1 - v0).max(1e-6)).min(80.0);
    let (pw, ph) = (((u1 - u0) * scale).ceil() as usize + 1, ((v1 - v0) * scale).ceil() as usize + 1);
    let draw = |faces: &[PFace]| -> Vec<bool> {
        let mut img = vec![false; pw * ph];
        let uv = |p: V3| -> [f64; 2] {
            let v = sub(p, r.o);
            [dot(v, r.x), dot(v, r.y)]
        };
        for f in faces.iter().filter(|f| dot(f.n, n).abs() > 0.999 && (dot(sub(f.o, r.o), n) - r.h).abs() < 1e-3) {
            for t in &f.tris {
                let t = [uv(t[0]), uv(t[1]), uv(t[2])];
                let (lo, hi) = (t.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min), t.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max));
                if hi < v0 || lo > v1 {
                    continue;
                }
                let r0 = (((v1 - hi) * scale).floor().max(0.0)) as usize;
                let r1 = (((v1 - lo) * scale).ceil().min(ph as f64)) as usize;
                for row in r0..r1 {
                    let v = v1 - (row as f64 + 0.5) / scale;
                    let mut cut: Vec<f64> = Vec::new();
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        if (a[1] <= v) != (b[1] <= v) {
                            cut.push(a[0] + (v - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                        }
                    }
                    if cut.len() == 2 {
                        let (l, rr) = (cut[0].min(cut[1]), cut[0].max(cut[1]));
                        let c0 = (((l - u0) * scale).round().max(0.0)) as usize;
                        let c1 = (((rr - u0) * scale).round().min(pw as f64)) as usize;
                        for c in c0..c1 {
                            img[row * pw + c] = true;
                        }
                    }
                }
            }
        }
        img
    };
    let (a, b) = (draw(orig), draw(native));
    // (with debug on: the two drawn over each other, the original's alone grey, the
    // rebuild's alone light grey, both black)
    if let (Some(_), Some(w)) = (std::env::var_os("F3DCONVERT_DEBUG"), crate::replay::WORK.with(|w| w.borrow().clone())) {
        let px: Vec<u8> = a.iter().zip(&b).map(|(x, y)| match (*x, *y) { (true, true) => 0, (true, false) => 90, (false, true) => 190, _ => 255 }).collect();
        let mut bytes = format!("P5\n{pw} {ph}\n255\n").into_bytes();
        bytes.extend_from_slice(&px);
        let _ = std::fs::write(w.join(format!("overlap-{:.0}.pgm", r.h * 1000.0)), bytes);
    }
    let both = a.iter().zip(&b).filter(|(x, y)| **x && **y).count();
    let either = a.iter().zip(&b).filter(|(x, y)| **x || **y).count();
    if either == 0 {
        return 0.0;
    }
    both as f64 / either as f64
}
