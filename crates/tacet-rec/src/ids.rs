use std::collections::HashMap;

/// Compact UUID-packed ID table: stores canonical 36-char MBIDs as `[u8; 16]`
/// (zero per-ID heap allocation; ~4x less RAM than `Vec<String> + HashMap<String, usize>`).
/// Falls back gracefully for any non-UUID IDs (e.g. in unit tests).
pub struct EntityIdTable {
    uuids: Vec<[u8; 16]>,
    uuid_to_idx: HashMap<[u8; 16], u32>,
    fallback_str: HashMap<u32, String>,
    fallback_to_idx: HashMap<String, u32>,
}

impl EntityIdTable {
    pub fn from_strings(ids: Vec<String>) -> Self {
        let n = ids.len();
        let mut uuids = Vec::with_capacity(n);
        let mut uuid_to_idx = HashMap::with_capacity(n);
        let mut fallback_str = HashMap::new();
        let mut fallback_to_idx = HashMap::new();

        for (i, s) in ids.into_iter().enumerate() {
            let idx = i as u32;
            if let Some(bytes) = parse_uuid_bytes(&s) {
                uuids.push(bytes);
                uuid_to_idx.insert(bytes, idx);
            } else {
                uuids.push([0u8; 16]);
                fallback_to_idx.insert(s.clone(), idx);
                fallback_str.insert(idx, s);
            }
        }
        Self {
            uuids,
            uuid_to_idx,
            fallback_str,
            fallback_to_idx,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.uuids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.uuids.is_empty()
    }

    #[inline]
    pub fn get_index(&self, id: &str) -> Option<usize> {
        if let Some(bytes) = parse_uuid_bytes(id)
            && let Some(&idx) = self.uuid_to_idx.get(&bytes)
        {
            return Some(idx as usize);
        }
        self.fallback_to_idx.get(id).map(|&i| i as usize)
    }

    #[inline]
    pub fn contains(&self, id: &str) -> bool {
        self.get_index(id).is_some()
    }

    #[inline]
    pub fn get_id(&self, idx: usize) -> String {
        if let Some(s) = self.fallback_str.get(&(idx as u32)) {
            return s.clone();
        }
        format_uuid_bytes(&self.uuids[idx])
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Fast zero-allocation parser for canonical 36-char dashed UUIDs (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
#[inline]
pub fn parse_uuid_bytes(s: &str) -> Option<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let mut out = [0u8; 16];
    let mut out_i = 0usize;
    let mut i = 0usize;
    while i < 36 {
        if i == 8 || i == 13 || i == 18 || i == 23 {
            i += 1;
            continue;
        }
        let hi = hex_val(b[i])?;
        let lo = hex_val(b[i + 1])?;
        out[out_i] = (hi << 4) | lo;
        out_i += 1;
        i += 2;
    }
    Some(out)
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
pub fn format_uuid_bytes(bytes: &[u8; 16]) -> String {
    let mut buf = [0u8; 36];
    let mut pos = 0usize;
    for (i, &byte) in bytes.iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            buf[pos] = b'-';
            pos += 1;
        }
        buf[pos] = HEX_LOWER[(byte >> 4) as usize];
        buf[pos + 1] = HEX_LOWER[(byte & 0x0F) as usize];
        pos += 2;
    }
    // SAFETY: HEX_LOWER and '-' are valid ASCII/UTF-8.
    unsafe { String::from_utf8_unchecked(buf.to_vec()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_roundtrip() {
        let u = "a74b1b7f-71a5-4011-9441-d0b5e4122711";
        let b = parse_uuid_bytes(u).expect("valid uuid");
        assert_eq!(format_uuid_bytes(&b), u);
        assert!(parse_uuid_bytes("not-a-uuid").is_none());
    }
}
