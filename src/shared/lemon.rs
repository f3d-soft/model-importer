//! A torus whose tube is wider than its ring crosses itself: an outer skin, and a lemon inside
//! it. A dome turned from an arc centred past the axis is on the lemon. The STEP written says
//! only the two radii, so SolidCraft takes the outer skin (a 21 mm knob came in as a 61 mm
//! ball). It reads the lemon where the ring's radius is written negative: which of the two a
//! face is on is told by its corners.
use std::collections::HashMap;

fn refs(s: &str) -> impl Iterator<Item = u32> + '_ {
    s.split('#').skip(1).filter_map(|r| r[..r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len())].parse().ok())
}

fn triple(s: &str) -> Option<[f64; 3]> {
    let (a, b) = (s.rfind('(')?, s.find(')')?);
    let v: Vec<f64> = s.get(a + 1..b)?.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    v.try_into().ok()
}

/// (centre and axis' placement, ring, tube) of a torus.
fn torus(s: &str) -> Option<(u32, f64, f64)> {
    let a = s.strip_prefix("TOROIDAL_SURFACE")?;
    let mut last = a.trim_end().strip_suffix(')')?.rsplitn(3, ',');
    let minor: f64 = last.next()?.trim().parse().ok()?;
    let major: f64 = last.next()?.trim().parse().ok()?;
    Some((refs(last.next()?).last()?, major, minor))
}

/// The STEP with each such torus the faces of which are on its lemon written so; None when
/// there is none.
pub fn told(step: &[u8]) -> Option<Vec<u8>> {
    let mut at: HashMap<u32, &str> = HashMap::new();
    let mut lemons: Vec<(u32, u32, f64, f64)> = Vec::new();
    // (one entity to a line, as cadmpeg writes them; looked at twice only when needed)
    let entity = |l: &'_ [u8]| -> Option<(u32, usize)> {
        let l = l.strip_prefix(b"#")?;
        let e = l.iter().position(|c| *c == b'=')?;
        Some((std::str::from_utf8(&l[..e]).ok()?.trim().parse().ok()?, e + 2))
    };
    for l in step.split(|c| *c == b'\n') {
        if !l.windows(16).any(|w| w == b"TOROIDAL_SURFACE") {
            continue;
        }
        let Some((id, from)) = entity(l) else { continue };
        let Some((place, major, minor)) = std::str::from_utf8(&l[from..]).ok().and_then(|s| torus(s.trim().trim_end_matches(';'))) else { continue };
        if major > 1e-9 && minor > major + 1e-9 {
            lemons.push((id, place, major, minor));
        }
    }
    if lemons.is_empty() {
        return None;
    }
    for l in step.split(|c| *c == b'\n') {
        if let Some((id, s)) = entity(l).and_then(|(id, from)| Some((id, std::str::from_utf8(&l[from..]).ok()?))) {
            at.insert(id, s.trim().trim_end_matches(';'));
        }
    }
    let mut turn: Vec<u32> = Vec::new();
    for (id, place, major, minor) in lemons {
        let Some(p) = at.get(&place) else { continue };
        let mut r = refs(p);
        let (Some(o), Some(a)) = (r.next().and_then(|i| triple(at.get(&i)?)), r.next().and_then(|i| triple(at.get(&i)?))) else { continue };
        let (mut inner, mut outer) = (0, 0);
        for f in at.values().filter(|s| s.starts_with("ADVANCED_FACE")) {
            let r: Vec<u32> = refs(f).collect();
            let Some((surface, bounds)) = r.split_last() else { continue };
            if *surface != id {
                continue;
            }
            let mut todo = bounds.to_vec();
            while let Some(i) = todo.pop() {
                let Some(s) = at.get(&i) else { continue };
                if s.starts_with("CARTESIAN_POINT") {
                    let Some(q) = triple(s) else { continue };
                    let v = [q[0] - o[0], q[1] - o[1], q[2] - o[2]];
                    let z = v[0] * a[0] + v[1] * a[1] + v[2] * a[2];
                    let out = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - z * z).max(0.0).sqrt();
                    // (the two meet on the axis: a corner there tells nothing)
                    let (e, i) = (((out - major).hypot(z) - minor).abs(), ((out + major).hypot(z) - minor).abs());
                    if i < 0.01 && i < 0.2 * e {
                        inner += 1;
                    } else if e < 0.01 && e < 0.2 * i {
                        outer += 1;
                    }
                } else if s.starts_with("EDGE_CURVE") {
                    todo.extend(refs(s).take(2));
                } else {
                    todo.extend(refs(s));
                }
            }
        }
        if inner > 0 && outer == 0 {
            turn.push(id);
        }
    }
    if turn.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(step.len() + turn.len());
    for (n, l) in step.split(|c| *c == b'\n').enumerate() {
        if n > 0 {
            out.push(b'\n');
        }
        match entity(l).filter(|(id, _)| turn.contains(id)).and_then(|_| std::str::from_utf8(l).ok()?.rsplit_once(',')) {
            Some((a, b)) => {
                let (a, major) = a.rsplit_once(',').unwrap_or((a, ""));
                out.extend(format!("{a},-{},{b}", major.trim()).bytes());
            }
            None => out.extend(l),
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    // a dome of the arc through (0, 28.575) and (10.79, 25.855), centred 2.595 past the axis
    fn step(x: f64, y: f64) -> String {
        format!("#1 = CARTESIAN_POINT('',(0.,-4.493767,0.));\n#2 = DIRECTION('',(0.,1.,0.));\n#3 = DIRECTION('',(1.,0.,0.));\n#4 = AXIS2_PLACEMENT_3D('',#1,#2,#3);\n#5 = TOROIDAL_SURFACE('',#4,2.595195,33.170444);\n#6 = CARTESIAN_POINT('',(0.,28.575,0.));\n#7 = VERTEX_POINT('',#6);\n#8 = VERTEX_LOOP('',#7);\n#9 = FACE_BOUND('',#8,.T.);\n#10 = CARTESIAN_POINT('',({x},{y},0.));\n#11 = VERTEX_POINT('',#10);\n#12 = EDGE_CURVE('',#11,#11,#1,.T.);\n#13 = ORIENTED_EDGE('',*,*,#12,.F.);\n#14 = EDGE_LOOP('',(#13));\n#15 = FACE_BOUND('',#14,.T.);\n#16 = ADVANCED_FACE('',(#9,#15),#5,.T.);\n")
    }

    #[test]
    fn a_dome_is_on_the_lemon_and_a_round_is_not() {
        let dome = super::told(step(10.792565, 25.854977).as_bytes()).expect("turned");
        assert!(String::from_utf8(dome).unwrap().contains("TOROIDAL_SURFACE('',#4,-2.595195,33.170444);"));
        // (the outer skin at the same height)
        assert!(super::told(step(15.982955, 25.854977).as_bytes()).is_none());
    }
}
