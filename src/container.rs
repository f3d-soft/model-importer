//! SolidCraft's design file: a zip holding `document.json` (the design), `container.json` (the
//! container's version) and `blobs/<sha256>.step` (the geometry an Import keeps). The app works
//! out the rest (its model cache, the thumbnail) when it opens the design.

use sha2::{Digest, Sha256};

pub const CONTAINER: &str = "solidcraft-container/1";

struct Entry {
    name: String,
    crc: u32,
    method: u16,
    size: u32,
    packed: u32,
    offset: u32,
}

/// A zip written in memory, entries deflated or stored (zip 2.0, no zip64: a design over
/// 4 GB is far past what an importer may write anyway).
#[derive(Default)]
pub struct Zip {
    out: Vec<u8>,
    entries: Vec<Entry>,
}

impl Zip {
    pub fn add(&mut self, name: &str, data: &[u8], deflate: bool) -> Result<(), String> {
        if data.len() > u32::MAX as usize || self.out.len() > u32::MAX as usize {
            return Err("the design is too large to write".into());
        }
        let crc = crc32fast::hash(data);
        let packed_data = if deflate { miniz_oxide::deflate::compress_to_vec(data, 6) } else { Vec::new() };
        let (method, body): (u16, &[u8]) = if deflate && packed_data.len() < data.len() { (8, &packed_data) } else { (0, data) };
        let offset = self.out.len() as u32;
        let o = &mut self.out;
        o.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        o.extend_from_slice(&20u16.to_le_bytes()); // version needed
        o.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
        o.extend_from_slice(&method.to_le_bytes());
        o.extend_from_slice(&0u16.to_le_bytes()); // time
        o.extend_from_slice(&0x0021u16.to_le_bytes()); // date: 1980-01-01
        o.extend_from_slice(&crc.to_le_bytes());
        o.extend_from_slice(&(body.len() as u32).to_le_bytes());
        o.extend_from_slice(&(data.len() as u32).to_le_bytes());
        o.extend_from_slice(&(name.len() as u16).to_le_bytes());
        o.extend_from_slice(&0u16.to_le_bytes());
        o.extend_from_slice(name.as_bytes());
        o.extend_from_slice(body);
        self.entries.push(Entry { name: name.into(), crc, method, size: data.len() as u32, packed: body.len() as u32, offset });
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let start = self.out.len() as u32;
        for e in &self.entries {
            let o = &mut self.out;
            o.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            o.extend_from_slice(&20u16.to_le_bytes()); // made by
            o.extend_from_slice(&20u16.to_le_bytes()); // needed
            o.extend_from_slice(&0x0800u16.to_le_bytes());
            o.extend_from_slice(&e.method.to_le_bytes());
            o.extend_from_slice(&0u16.to_le_bytes());
            o.extend_from_slice(&0x0021u16.to_le_bytes());
            o.extend_from_slice(&e.crc.to_le_bytes());
            o.extend_from_slice(&e.packed.to_le_bytes());
            o.extend_from_slice(&e.size.to_le_bytes());
            o.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
            o.extend_from_slice(&[0u8; 8]); // extra and comment lengths, disk, internal attrs
            o.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            o.extend_from_slice(&e.offset.to_le_bytes());
            o.extend_from_slice(e.name.as_bytes());
        }
        let size = self.out.len() as u32 - start;
        let n = self.entries.len() as u16;
        let o = &mut self.out;
        o.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        o.extend_from_slice(&[0u8; 4]);
        o.extend_from_slice(&n.to_le_bytes());
        o.extend_from_slice(&n.to_le_bytes());
        o.extend_from_slice(&size.to_le_bytes());
        o.extend_from_slice(&start.to_le_bytes());
        o.extend_from_slice(&0u16.to_le_bytes());
        self.out
    }
}

/// The blob path a STEP is kept at: its content's SHA-256.
pub fn step_blob(step: &[u8]) -> String {
    let h = Sha256::digest(step);
    let hex: String = h.iter().map(|b| format!("{b:02x}")).collect();
    format!("blobs/{hex}.step")
}

/// The whole design file: `document`, and the STEP payloads it names.
pub fn design(document: &serde_json::Value, steps: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let mut z = Zip::default();
    for (path, bytes) in steps {
        z.add(path, bytes, true)?;
    }
    let doc = serde_json::to_vec(document).map_err(|e| e.to_string())?;
    z.add("document.json", &doc, true)?;
    z.add("container.json", serde_json::json!({ "format": CONTAINER }).to_string().as_bytes(), false)?;
    Ok(z.finish())
}

#[cfg(test)]
mod tests {
    #[test]
    fn zip_is_readable() {
        let mut z = super::Zip::default();
        z.add("a.txt", b"hello hello hello hello hello", true).unwrap();
        z.add("b.json", b"{}", false).unwrap();
        let bytes = z.finish();
        // End of central directory: 2 entries.
        let eocd = bytes.len() - 22;
        assert_eq!(&bytes[eocd..eocd + 4], &0x0605_4b50u32.to_le_bytes());
        assert_eq!(u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]), 2);
    }
}

/// One member of a zip archive, by name (stored or deflated): the plugin's own small reader.
pub fn zip_member(zip: &[u8], name: &str) -> Option<Vec<u8>> {
    let u16_at = |i: usize| zip.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize);
    let u32_at = |i: usize| zip.get(i..i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    // the end of central directory record, searched from the end (a comment may follow it)
    let lo = zip.len().saturating_sub(22 + 65_535);
    let eocd = (lo..zip.len().saturating_sub(21)).rev().find(|&i| u32_at(i) == Some(0x0605_4b50))?;
    let (count, mut at) = (u16_at(eocd + 10)?, u32_at(eocd + 16)?);
    for _ in 0..count {
        if u32_at(at)? != 0x0201_4b50 {
            return None;
        }
        let (method, csize, nlen, xlen, clen, local) = (u16_at(at + 10)?, u32_at(at + 20)?, u16_at(at + 28)?, u16_at(at + 30)?, u16_at(at + 32)?, u32_at(at + 42)?);
        let n = zip.get(at + 46..at + 46 + nlen)?;
        if n == name.as_bytes() {
            let data = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
            let raw = zip.get(data..data + csize)?;
            return match method {
                0 => Some(raw.to_vec()),
                8 => miniz_oxide::inflate::decompress_to_vec(raw).ok(),
                _ => None,
            };
        }
        at += 46 + nlen + xlen + clen;
    }
    None
}
