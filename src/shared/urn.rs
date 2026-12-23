//! Linked designs that a Fusion file names by their version URN alone, which cadmpeg refuses.
//! Shared by the app and the File Importer plugin.

/// The Fusion file's bytes with each linked design that its MetaStream names by URN alone given
/// the "GUID_urn:..." form cadmpeg reads, at the same length, so that nothing after it moves: a
/// GUID of zeros, then as much of the URN as fits. cadmpeg only steps over these names. None
/// when the file has no such name.
/// `unzstd` unpacks an entry this build's zip reader can't (the plugin's has no zstd).
pub fn bare_urn_copy(file: &[u8], unzstd: fn(&[u8]) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
    use std::io::{Read, Write};
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(file)).ok()?;
    let mut out = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut mended = 0;
    for i in 0..z.len() {
        if z.name_for_index(i)?.ends_with("/MetaStream.dat") {
            let mut buf = Vec::new();
            if !z.by_index(i).is_ok_and(|mut f| f.read_to_end(&mut buf).is_ok()) {
                let mut raw = Vec::new();
                z.by_index_raw(i).ok()?.read_to_end(&mut raw).ok()?;
                buf = unzstd(&raw)?;
            }
            mended += complete_bare_urns(&mut buf);
            out.start_file(z.name_for_index(i)?, stored).ok()?;
            out.write_all(&buf).ok()?;
        } else {
            out.raw_copy_file(z.by_index_raw(i).ok()?).ok()?;
        }
    }
    (mended > 0).then_some(())?;
    Some(out.finish().ok()?.into_inner())
}

/// Give each bare URN that stands where a linked design's GUID belongs a GUID of zeros; how many.
/// A linked design is written: an 8-byte token, its GUID (here missing: the URN), a revision
/// GUID, the revision's URN, another GUID. The strings are UTF-16 after a count of characters.
fn complete_bare_urns(b: &mut [u8]) -> usize {
    // (the string at `at`, and where it ends)
    fn text(b: &[u8], at: usize) -> Option<(String, usize)> {
        let n = u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        if !(1..=1100).contains(&n) {
            return None;
        }
        let end = at + 4 + 2 * n;
        let s = b.get(at + 4..end)?.chunks_exact(2).map(|c| (c[1] == 0 && c[0].is_ascii_graphic()).then_some(c[0] as char)).collect::<Option<String>>()?;
        Some((s, end))
    }
    let guid = |s: &str| s.len() == 36 && s.bytes().enumerate().all(|(i, c)| if [8, 13, 18, 23].contains(&i) { c == b'-' } else { c.is_ascii_hexdigit() });
    let urn = |s: &str| s.len() > 4 && s[..4].eq_ignore_ascii_case("urn:");
    let mut n = 0;
    let mut at = 0;
    while at + 4 < b.len() {
        let hit = (|| {
            let (name, a) = text(b, at).filter(|(s, _)| urn(s) && s.len() >= 42)?;
            let (_, c) = text(b, a).filter(|(s, _)| guid(s))?;
            let (_, e) = text(b, c).filter(|(s, _)| urn(s))?;
            text(b, e).filter(|(s, _)| guid(s))?;
            Some((name, a))
        })();
        let Some((name, end)) = hit else {
            at += 1;
            continue;
        };
        let full = format!("00000000-0000-0000-0000-000000000000_{name}");
        for (k, c) in full.bytes().take(name.len()).enumerate() {
            b[at + 4 + 2 * k] = c;
        }
        n += 1;
        at = end;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::complete_bare_urns;

    fn text(s: &str) -> Vec<u8> {
        let mut b = (s.len() as u32).to_le_bytes().to_vec();
        b.extend(s.bytes().flat_map(|c| [c, 0]));
        b
    }

    #[test]
    fn a_linked_design_named_by_urn_alone_gets_a_guid() {
        let guid = "8af7b03a-d3d5-4c6d-93ea-0325d1d5e54a";
        let urn = "urn:adsk.wipprod:fs.file:vf.AAAAAAAAAAAAAAAAAAAAAA?version=1";
        let design = |name: &str| [vec![7u8; 8], text(name), text(guid), text(urn), text(guid), vec![0; 4]].concat();
        let whole = design(&format!("{guid}_{urn}"));
        let mut b = [whole.clone(), design(urn), whole.clone()].concat();
        let n = b.len();
        assert_eq!(complete_bare_urns(&mut b), 1);
        assert_eq!(b.len(), n);
        // (the designs named in full are left as they were, and a second pass finds nothing)
        assert_eq!(b[..whole.len()], whole[..]);
        assert_eq!(b[n - whole.len()..], whole[..]);
        assert_eq!(complete_bare_urns(&mut b), 0);
    }
}
