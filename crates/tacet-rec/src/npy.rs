use crate::error::{RecError, Result};
use half::f16;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NpyHeader {
    pub descr: String,
    pub fortran_order: bool,
    pub shape: Vec<usize>,
    pub data_offset: usize,
}

/// Zero-copy memory-mapped NumPy `.npy` file (supports v1.0, v2.0, v3.0 C-order arrays).
pub struct MmapNpy {
    mmap: Mmap,
    pub header: NpyHeader,
}

impl MmapNpy {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Bundle `.npy` files are immutable read-only artifacts.
        let mmap = unsafe { Mmap::map(&file)? };
        let header = parse_npy_header(&mmap)?;
        if header.fortran_order {
            return Err(RecError::Bundle(format!(
                "Fortran-order .npy not supported: {}",
                path.display()
            )));
        }
        Ok(Self { mmap, header })
    }

    pub fn data_bytes(&self) -> &[u8] {
        &self.mmap[self.header.data_offset..]
    }

    pub fn as_u8_slice(&self) -> Result<&[u8]> {
        if self.header.descr != "|u1" && self.header.descr != "<u1" {
            return Err(RecError::Bundle(format!(
                "expected uint8 .npy, got {}",
                self.header.descr
            )));
        }
        Ok(self.data_bytes())
    }

    pub fn as_i8_slice(&self) -> Result<&[i8]> {
        if self.header.descr != "|i1" && self.header.descr != "<i1" {
            return Err(RecError::Bundle(format!(
                "expected int8 .npy, got {}",
                self.header.descr
            )));
        }
        let bytes = self.data_bytes();
        // SAFETY: i8 has alignment 1 and identical size to u8.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) })
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let bytes = self.data_bytes();
        match self.header.descr.as_str() {
            "<f4" => {
                if !bytes.len().is_multiple_of(4) {
                    return Err(RecError::Bundle("misaligned f32 .npy byte length".into()));
                }
                let (chunks, _) = bytes.as_chunks::<4>();
                Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
            }
            "<f2" => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(RecError::Bundle("misaligned f16 .npy byte length".into()));
                }
                let (chunks, _) = bytes.as_chunks::<2>();
                Ok(chunks
                    .iter()
                    .map(|&c| f16::from_le_bytes(c).to_f32())
                    .collect())
            }
            other => Err(RecError::Bundle(format!(
                "expected <f4 or <f2 .npy, got {other}"
            ))),
        }
    }
}

fn parse_npy_header(bytes: &[u8]) -> Result<NpyHeader> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(RecError::Bundle("invalid .npy magic header".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(RecError::Bundle("truncated v2/v3 .npy header".into()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => {
            return Err(RecError::Bundle(format!(
                "unsupported .npy major version {major}"
            )));
        }
    };
    let hdr_end = hdr_start + hdr_len;
    if bytes.len() < hdr_end {
        return Err(RecError::Bundle("truncated .npy header payload".into()));
    }
    let hdr_str = std::str::from_utf8(&bytes[hdr_start..hdr_end])
        .map_err(|e| RecError::Bundle(format!("invalid utf8 in .npy header: {e}")))?;

    let descr = extract_quoted_field(hdr_str, "descr")
        .ok_or_else(|| RecError::Bundle(format!("missing descr in .npy header: {hdr_str}")))?;
    let fortran_order =
        hdr_str.contains("'fortran_order': True") || hdr_str.contains("\"fortran_order\": True");
    let shape = extract_shape(hdr_str)
        .ok_or_else(|| RecError::Bundle(format!("missing shape in .npy header: {hdr_str}")))?;

    Ok(NpyHeader {
        descr,
        fortran_order,
        shape,
        data_offset: hdr_end,
    })
}

fn extract_quoted_field(hdr: &str, key: &str) -> Option<String> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_shape(hdr: &str) -> Option<Vec<usize>> {
    let idx = hdr.find("shape")?;
    let rest = &hdr[idx + 5..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inner = &rest[open + 1..open + 1 + close];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>().ok()?);
        }
    }
    Some(dims)
}
