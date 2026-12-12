//! Alibre Design parts made from an imported file. Alibre keeps such a part's body as ACIS in the
//! compound file's IMPORT_DATA stream, not in the SAB_DATA stream cadmpeg's Alibre reader looks
//! in, so cadmpeg refuses the file. Their timeline holds nothing after the import but the default
//! planes, axes and origin, so the imported body is the part: it is read with cadmpeg's ACIS reader.
//! Shared by the app and Model Importer.

/// How many millimetres one unit of an Alibre part's body is, against the centimetre cadmpeg
/// reads every binary ACIS stream in (its Alibre reader as well as its ACIS one): the body keeps
/// the unit its header states (Alibre's own parts mostly centimetres, but millimetres for one
/// saved by ACIS 19, inches or metres for an imported body). None for a file that isn't an
/// Alibre part, or one already in centimetres.
pub fn unit_scale(file: &[u8]) -> Option<f64> {
    let streams = streams(file)?;
    let (_, sab) = streams.iter().find(|(n, _)| n == "SAB_DATA").or_else(|| streams.iter().find(|(n, _)| n == "IMPORT_DATA"))?;
    let mm_per_unit = header_scale(sab)?;
    let k = mm_per_unit / 10.0;
    (k.is_finite() && k > 0.0 && (k - 1.0).abs() > 1e-9).then_some(k)
}

/// The header's millimetres per unit: after the 15-byte magic and four 32-bit counts (the first
/// is the ACIS version, whose low byte follows the magic: "BinaryFile4" for 21, "...l" for 19),
/// or four 64-bit ones, the product strings (0x07, a length byte, the text), then the first of
/// three 0x06-tagged f64s.
fn header_scale(sab: &[u8]) -> Option<f64> {
    for start in [31usize, 47] {
        if sab.get(start) != Some(&0x07) {
            continue;
        }
        let mut i = start;
        while sab.get(i) == Some(&0x07) {
            i += 2 + *sab.get(i + 1)? as usize;
        }
        if sab.get(i) == Some(&0x06) {
            return Some(f64::from_le_bytes(sab.get(i + 1..i + 9)?.try_into().ok()?));
        }
    }
    None
}

/// A STEP cadmpeg wrote from such a part, its length unit made `k` millimetres (a conversion
/// based unit, as an inch STEP declares one), so every size comes out right.
pub fn rescale_step(step: &[u8], k: f64) -> Vec<u8> {
    let text: String = step.iter().map(|&b| b as char).collect(); // latin-1
    // the millimetre unit's entity, however the writer spaces it: (its id, the end of its line)
    let squash = |l: &str| l.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let mut found = None;
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        let q = squash(line);
        if q.contains("LENGTH_UNIT()") && q.contains("SI_UNIT(.MILLI.,.METRE.)") && q.starts_with('#') {
            if let Some(eq) = q.find('=') {
                found = Some((q[..eq].to_string(), pos + line.trim_end_matches(['\r', '\n']).len()));
                break;
            }
        }
        pos += line.len();
    }
    let Some((id, end)) = found else { return step.to_vec() };
    let id = id.as_str();
    let max = text
        .split('#')
        .skip(1)
        .filter_map(|t| t.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    let (dim, measure, unit) = (max + 1, max + 2, max + 3);
    let added = format!(
        "\n#{dim}=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n#{measure}=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({k:?}),{id});\n#{unit}=(CONVERSION_BASED_UNIT('UNIT',#{measure})LENGTH_UNIT()NAMED_UNIT(#{dim}));"
    );
    let mut out = String::with_capacity(text.len() + added.len());
    out.push_str(&text[..end]);
    out.push_str(&added);
    out.push_str(&text[end..]);
    // the model's unit lists name the new unit (the tolerance stays in millimetres)
    let key = "GLOBAL_UNIT_ASSIGNED_CONTEXT(";
    let mut fixed = String::with_capacity(out.len());
    let mut rest = out.as_str();
    while let Some(p) = rest.find(key) {
        let after = &rest[p + key.len()..];
        let inner = after.len() - after.trim_start().len();
        let at = p + key.len() + inner + usize::from(after.trim_start().starts_with('('));
        let (head, tail) = rest.split_at(at);
        fixed.push_str(head);
        let close = tail.find(')').unwrap_or(tail.len());
        let list: Vec<String> = tail[..close].split(',').map(|x| if x.trim() == id { format!("#{unit}") } else { x.to_string() }).collect();
        fixed.push_str(&list.join(","));
        rest = &tail[close..];
    }
    fixed.push_str(rest);
    fixed.chars().map(|c| c as u32 as u8).collect()
}

/// The ACIS of a part whose body is only in IMPORT_DATA (a compound file with no SAB_DATA), or
/// None for any other file.
pub fn imported_body(file: &[u8]) -> Option<Vec<u8>> {
    let streams = streams(file)?;
    if streams.iter().any(|(n, _)| n == "SAB_DATA") {
        return None;
    }
    let (_, data) = streams.into_iter().find(|(n, _)| n == "IMPORT_DATA")?;
    (data.starts_with(b"ACIS BinaryFile") || data.starts_with(b"ASM BinaryFile")).then_some(data)
}

/// The streams of a Microsoft compound file (name, bytes), or None for anything else.
fn streams(b: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    const END: u32 = 0xFFFF_FFFA;
    if b.len() < 512 || b[..8] != [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1] {
        return None;
    }
    let u16_at = |i: usize| -> Option<u16> { Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?)) };
    let u32_at = |i: usize| -> Option<u32> { Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?)) };
    let ss = 1usize << u16_at(30)?.min(16);
    let mss = 1usize << u16_at(32)?.min(16);
    let (nfat, dir1, mini_cut, mini1, nmini, difat1, ndifat) = (u32_at(44)?, u32_at(48)?, u32_at(56)? as usize, u32_at(60)?, u32_at(64)?, u32_at(68)?, u32_at(72)?);
    let sec = |i: u32| -> Option<&[u8]> { b.get(512 + i as usize * ss..512 + (i as usize + 1) * ss) };
    let words = |s: &[u8]| -> Vec<u32> { s.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let mut difat: Vec<u32> = (0..109).filter_map(|k| u32_at(76 + 4 * k)).collect();
    let mut d = difat1;
    for _ in 0..ndifat.min(1 << 16) {
        let w = words(sec(d)?);
        let (last, rest) = w.split_last()?;
        difat.extend_from_slice(rest);
        d = *last;
    }
    let mut fat = Vec::new();
    for &f in difat.iter().take(nfat as usize) {
        fat.extend(words(sec(f)?));
    }
    let chain = |mut s: u32| -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut guard = 0usize;
        while s < END {
            out.extend_from_slice(sec(s)?);
            s = *fat.get(s as usize)?;
            guard += 1;
            if guard > fat.len() {
                return None;
            }
        }
        Some(out)
    };
    let dirs = chain(dir1)?;
    let mut entries = Vec::new();
    for e in dirs.chunks_exact(128) {
        let nl = (u16::from_le_bytes([e[64], e[65]]) as usize).min(64);
        let name: Vec<u16> = e[..nl.saturating_sub(2)].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let start = u32::from_le_bytes([e[116], e[117], e[118], e[119]]);
        let size = u32::from_le_bytes([e[120], e[121], e[122], e[123]]) as usize;
        entries.push((String::from_utf16_lossy(&name), e[66], start, size));
    }
    let root = entries.first()?;
    let ministream = if root.2 < END { chain(root.2)? } else { Vec::new() };
    let minifat = if nmini > 0 { words(&chain(mini1)?) } else { Vec::new() };
    let mut out = Vec::new();
    for (name, kind, start, size) in &entries {
        if *kind != 2 {
            continue;
        }
        let data = if *size >= mini_cut {
            let mut d = chain(*start)?;
            d.truncate(*size);
            d
        } else {
            let mut d = Vec::new();
            let (mut s, mut guard) = (*start, 0usize);
            while s < END && d.len() < *size {
                d.extend_from_slice(ministream.get(s as usize * mss..(s as usize + 1) * mss)?);
                s = *minifat.get(s as usize)?;
                guard += 1;
                if guard > minifat.len() {
                    return None;
                }
            }
            d.truncate(*size);
            d
        };
        out.push((name.clone(), data));
    }
    Some(out)
}

/// The compound file's streams, for the probes in importer/examples.
pub fn streams_pub(b: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    streams(b)
}
