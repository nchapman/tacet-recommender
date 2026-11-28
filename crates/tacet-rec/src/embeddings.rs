use crate::error::{RecError, Result};
use crate::math::{LLOYD_MAX_4BIT, dot_f32, l2_normalize_inplace, rht_forward, rht_inverse};
use crate::npy::MmapNpy;
use std::path::Path;

pub enum EmbeddingTable {
    Nf4(Nf4Table),
    Int8(Int8Table),
    Float32(Float32Table),
}

pub struct Nf4Table {
    npy: MmapNpy,
    signs: Vec<f32>,
    lut: [f32; 16],
    n_rows: usize,
    dim: usize,
}

pub struct Int8Table {
    npy: MmapNpy,
    scales: Vec<f32>,
    n_rows: usize,
    dim: usize,
}

pub struct Float32Table {
    data: Vec<f32>,
    n_rows: usize,
    dim: usize,
}

impl EmbeddingTable {
    /// Auto-detects NF4 (`{prefix}_embeddings_nf4.npy`) or Int8 (`{prefix}_embeddings_i8.npy`).
    pub fn load(model_dir: &Path, prefix: &str, rht_signs: Option<&[f32]>) -> Result<Self> {
        let nf4_path = model_dir.join(format!("{prefix}_embeddings_nf4.npy"));
        if nf4_path.exists() {
            let signs = rht_signs.ok_or_else(|| {
                RecError::Bundle(format!("rht_signs.npy required for {}", nf4_path.display()))
            })?;
            let npy = MmapNpy::open(&nf4_path)?;
            if npy.header.shape.len() != 2 {
                return Err(RecError::Bundle(format!(
                    "expected 2D nf4 array in {}",
                    nf4_path.display()
                )));
            }
            let n_rows = npy.header.shape[0];
            let packed_cols = npy.header.shape[1];
            let dim = packed_cols * 2;
            if dim != signs.len() {
                return Err(RecError::Bundle(format!(
                    "nf4 dim {dim} != rht_signs len {}",
                    signs.len()
                )));
            }
            let _ = npy.as_u8_slice()?;
            let scale = 1.0f32 / (dim as f32).sqrt();
            let mut lut = [0.0f32; 16];
            for i in 0..16 {
                lut[i] = LLOYD_MAX_4BIT[i] * scale;
            }
            return Ok(Self::Nf4(Nf4Table {
                npy,
                signs: signs.to_vec(),
                lut,
                n_rows,
                dim,
            }));
        }

        let i8_path = model_dir.join(format!("{prefix}_embeddings_i8.npy"));
        let sc_path = model_dir.join(format!("{prefix}_scales.npy"));
        if i8_path.exists() && sc_path.exists() {
            let npy = MmapNpy::open(&i8_path)?;
            if npy.header.shape.len() != 2 {
                return Err(RecError::Bundle(format!(
                    "expected 2D i8 array in {}",
                    i8_path.display()
                )));
            }
            let n_rows = npy.header.shape[0];
            let dim = npy.header.shape[1];
            let _ = npy.as_i8_slice()?;
            let scales = MmapNpy::open(&sc_path)?.to_f32_vec()?;
            if scales.len() != n_rows {
                return Err(RecError::Bundle(format!(
                    "scales len {} != n_rows {n_rows}",
                    scales.len()
                )));
            }
            return Ok(Self::Int8(Int8Table {
                npy,
                scales,
                n_rows,
                dim,
            }));
        }

        let f32_path = model_dir.join(format!("{prefix}_embeddings.npy"));
        if f32_path.exists() {
            let npy = MmapNpy::open(&f32_path)?;
            if npy.header.shape.len() != 2 {
                return Err(RecError::Bundle(format!(
                    "expected 2D float array in {}",
                    f32_path.display()
                )));
            }
            let n_rows = npy.header.shape[0];
            let dim = npy.header.shape[1];
            let data = npy.to_f32_vec()?;
            return Ok(Self::Float32(Float32Table { data, n_rows, dim }));
        }

        Err(RecError::Bundle(format!(
            "no embedding table found for prefix '{prefix}' in {}",
            model_dir.display()
        )))
    }

    pub fn n_rows(&self) -> usize {
        match self {
            Self::Nf4(t) => t.n_rows,
            Self::Int8(t) => t.n_rows,
            Self::Float32(t) => t.n_rows,
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::Nf4(t) => t.dim,
            Self::Int8(t) => t.dim,
            Self::Float32(t) => t.dim,
        }
    }

    pub fn get_row(&self, idx: usize) -> Vec<f32> {
        match self {
            Self::Nf4(t) => t.get_row(idx),
            Self::Int8(t) => t.get_row(idx),
            Self::Float32(t) => t.get_row(idx),
        }
    }

    pub fn get_rows(&self, idxs: &[usize]) -> Vec<Vec<f32>> {
        idxs.iter().map(|&i| self.get_row(i)).collect()
    }

    /// Exact dot product against `q_vec` for a subset of rows.
    /// For NF4, rotates `q_vec` once and dots directly in rotated space (zero FWHT on rows).
    pub fn dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        match self {
            Self::Nf4(t) => t.dot_subset(idxs, q_vec),
            Self::Int8(t) => t.dot_subset(idxs, q_vec),
            Self::Float32(t) => t.dot_subset(idxs, q_vec),
        }
    }

    /// Multi-query exact dot product: returns `out[q_idx][row_pos] = row[idxs[row_pos]] . queries[q_idx]`.
    /// Single memory pass over `idxs`; for NF4, rotates only the queries (zero FWHT on rows).
    pub fn dot_subset_multi(&self, idxs: &[usize], queries: &[&[f32]]) -> Vec<Vec<f32>> {
        match self {
            Self::Nf4(t) => t.dot_subset_multi(idxs, queries),
            Self::Int8(t) => t.dot_subset_multi(idxs, queries),
            Self::Float32(t) => t.dot_subset_multi(idxs, queries),
        }
    }
}

impl Nf4Table {
    fn get_row(&self, idx: usize) -> Vec<f32> {
        let bytes = self.npy.as_u8_slice().expect("validated u8");
        let cols = self.dim / 2;
        let row = &bytes[idx * cols..(idx + 1) * cols];
        let mut rot = vec![0.0f32; self.dim];
        for (j, &b) in row.iter().enumerate() {
            rot[2 * j] = self.lut[((b >> 4) & 0x0F) as usize];
            rot[2 * j + 1] = self.lut[(b & 0x0F) as usize];
        }
        let mut vec = rht_inverse(&rot, &self.signs);
        l2_normalize_inplace(&mut vec);
        vec
    }

    fn dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        if idxs.is_empty() {
            return Vec::new();
        }
        let bytes = self.npy.as_u8_slice().expect("validated u8");
        let cols = self.dim / 2;
        let q_rot = rht_forward(q_vec, &self.signs);
        let mut out = Vec::with_capacity(idxs.len());
        for &idx in idxs {
            let row = &bytes[idx * cols..(idx + 1) * cols];
            let mut dot = 0.0f32;
            let mut norm_sq = 0.0f32;
            for (j, &b) in row.iter().enumerate() {
                let v_hi = self.lut[((b >> 4) & 0x0F) as usize];
                let v_lo = self.lut[(b & 0x0F) as usize];
                dot += v_hi * q_rot[2 * j] + v_lo * q_rot[2 * j + 1];
                norm_sq += v_hi * v_hi + v_lo * v_lo;
            }
            let norm = norm_sq.max(1e-16).sqrt();
            out.push(dot / norm);
        }
        out
    }

    fn dot_subset_multi(&self, idxs: &[usize], queries: &[&[f32]]) -> Vec<Vec<f32>> {
        let m = queries.len();
        if m == 0 || idxs.is_empty() {
            return vec![Vec::new(); m];
        }
        let bytes = self.npy.as_u8_slice().expect("validated u8");
        let cols = self.dim / 2;
        let q_rots: Vec<Vec<f32>> = queries
            .iter()
            .map(|q| rht_forward(q, &self.signs))
            .collect();
        let mut out = vec![vec![0.0f32; idxs.len()]; m];
        let mut dots = vec![0.0f32; m];

        for (pos, &idx) in idxs.iter().enumerate() {
            let row = &bytes[idx * cols..(idx + 1) * cols];
            dots.fill(0.0);
            let mut norm_sq = 0.0f32;
            for (j, &b) in row.iter().enumerate() {
                let v_hi = self.lut[((b >> 4) & 0x0F) as usize];
                let v_lo = self.lut[(b & 0x0F) as usize];
                norm_sq += v_hi * v_hi + v_lo * v_lo;
                let j2 = 2 * j;
                for q_i in 0..m {
                    let qr = &q_rots[q_i];
                    dots[q_i] += v_hi * qr[j2] + v_lo * qr[j2 + 1];
                }
            }
            let inv_norm = 1.0 / norm_sq.max(1e-16).sqrt();
            for q_i in 0..m {
                out[q_i][pos] = dots[q_i] * inv_norm;
            }
        }
        out
    }
}

impl Int8Table {
    fn get_row(&self, idx: usize) -> Vec<f32> {
        let data = self.npy.as_i8_slice().expect("validated i8");
        let row = &data[idx * self.dim..(idx + 1) * self.dim];
        let mult = self.scales[idx] / 127.0f32;
        row.iter().map(|&v| (v as f32) * mult).collect()
    }

    fn dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        let data = self.npy.as_i8_slice().expect("validated i8");
        let mut out = Vec::with_capacity(idxs.len());
        for &idx in idxs {
            let row = &data[idx * self.dim..(idx + 1) * self.dim];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut j = 0usize;
            while j + 4 <= self.dim {
                s0 += (row[j] as f32) * q_vec[j];
                s1 += (row[j + 1] as f32) * q_vec[j + 1];
                s2 += (row[j + 2] as f32) * q_vec[j + 2];
                s3 += (row[j + 3] as f32) * q_vec[j + 3];
                j += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while j < self.dim {
                acc += (row[j] as f32) * q_vec[j];
                j += 1;
            }
            out.push(acc * (self.scales[idx] / 127.0f32));
        }
        out
    }

    fn dot_subset_multi(&self, idxs: &[usize], queries: &[&[f32]]) -> Vec<Vec<f32>> {
        let m = queries.len();
        if m == 0 || idxs.is_empty() {
            return vec![Vec::new(); m];
        }
        let data = self.npy.as_i8_slice().expect("validated i8");
        let mut out = vec![vec![0.0f32; idxs.len()]; m];
        let mut dots = vec![0.0f32; m];
        for (pos, &idx) in idxs.iter().enumerate() {
            let row = &data[idx * self.dim..(idx + 1) * self.dim];
            let mult = self.scales[idx] / 127.0f32;
            dots.fill(0.0);
            for (j, &raw_v) in row.iter().enumerate() {
                let vf = raw_v as f32;
                for q_i in 0..m {
                    dots[q_i] += vf * queries[q_i][j];
                }
            }
            for q_i in 0..m {
                out[q_i][pos] = dots[q_i] * mult;
            }
        }
        out
    }
}

impl Float32Table {
    fn get_row(&self, idx: usize) -> Vec<f32> {
        self.data[idx * self.dim..(idx + 1) * self.dim].to_vec()
    }

    fn dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        idxs.iter()
            .map(|&idx| dot_f32(&self.data[idx * self.dim..(idx + 1) * self.dim], q_vec))
            .collect()
    }

    fn dot_subset_multi(&self, idxs: &[usize], queries: &[&[f32]]) -> Vec<Vec<f32>> {
        queries.iter().map(|q| self.dot_subset(idxs, q)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::LLOYD_MAX_4BIT;

    fn write_npy(path: &Path, descr: &str, shape: &[usize], raw: &[u8]) {
        let shape_str = match shape.len() {
            1 => format!("({},)", shape[0]),
            2 => format!("({}, {})", shape[0], shape[1]),
            _ => panic!("unsupported shape"),
        };
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        // Align (10 + header_len) to 64 bytes
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = Vec::with_capacity(10 + header.len() + raw.len());
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(raw);
        std::fs::write(path, out).unwrap();
    }

    fn make_unit_rows(n: usize, dim: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                let mut v: Vec<f32> = (0..dim)
                    .map(|j| (((i * 37 + j * 13 + 7) % 97) as f32 - 48.0) / 48.0)
                    .collect();
                l2_normalize_inplace(&mut v);
                v
            })
            .collect()
    }

    #[test]
    fn int8_and_nf4_dot_subset_multi_match_dot_subset_and_exact_cosine() {
        let dim = 64usize;
        let rows = make_unit_rows(6, dim);
        let q1 = rows[0].clone();
        let q2 = rows[3].clone();
        let idxs = vec![0, 2, 3, 5];

        let dir = std::env::temp_dir().join(format!("tacet_emb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1) Int8 table
        let mut i8_bytes = Vec::with_capacity(rows.len() * dim);
        let mut scales_bytes = Vec::with_capacity(rows.len() * 4);
        for row in &rows {
            let max_abs = row.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-8);
            scales_bytes.extend_from_slice(&max_abs.to_le_bytes());
            for &x in row {
                let q = (x * 127.0 / max_abs).round().clamp(-127.0, 127.0) as i8;
                i8_bytes.push(q as u8);
            }
        }
        write_npy(
            &dir.join("t_embeddings_i8.npy"),
            "|i1",
            &[rows.len(), dim],
            &i8_bytes,
        );
        write_npy(
            &dir.join("t_scales.npy"),
            "<f4",
            &[rows.len()],
            &scales_bytes,
        );

        let i8_tbl = EmbeddingTable::load(&dir, "t", None).unwrap();
        let single1 = i8_tbl.dot_subset(&idxs, &q1);
        let single2 = i8_tbl.dot_subset(&idxs, &q2);
        let multi = i8_tbl.dot_subset_multi(&idxs, &[q1.as_slice(), q2.as_slice()]);
        for (a, b) in single1.iter().zip(multi[0].iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in single2.iter().zip(multi[1].iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (&idx, &got) in idxs.iter().zip(single1.iter()) {
            let exact = dot_f32(&rows[idx], &q1);
            assert!(
                (got - exact).abs() < 0.02,
                "i8 drift too large: got={got}, exact={exact}"
            );
        }

        // 2) NF4 + RHT table
        let signs: Vec<f32> = (0..dim)
            .map(|j| if j % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut nf4_bytes = Vec::with_capacity(rows.len() * (dim / 2));
        for row in &rows {
            let rot = rht_forward(row, &signs);
            let mut nibbles = Vec::with_capacity(dim);
            for &val in &rot {
                let z = val / inv_sqrt_d;
                let best = (0..16usize)
                    .min_by(|&a, &b| {
                        (LLOYD_MAX_4BIT[a] - z)
                            .abs()
                            .total_cmp(&(LLOYD_MAX_4BIT[b] - z).abs())
                    })
                    .unwrap() as u8;
                nibbles.push(best);
            }
            for pair in nibbles.as_chunks::<2>().0 {
                nf4_bytes.push(((pair[0] & 0x0f) << 4) | (pair[1] & 0x0f));
            }
        }
        write_npy(
            &dir.join("n_embeddings_nf4.npy"),
            "|u1",
            &[rows.len(), dim / 2],
            &nf4_bytes,
        );
        let nf4_tbl = EmbeddingTable::load(&dir, "n", Some(&signs)).unwrap();
        let nf4_s1 = nf4_tbl.dot_subset(&idxs, &q1);
        let nf4_s2 = nf4_tbl.dot_subset(&idxs, &q2);
        let nf4_multi = nf4_tbl.dot_subset_multi(&idxs, &[q1.as_slice(), q2.as_slice()]);
        for (a, b) in nf4_s1.iter().zip(nf4_multi[0].iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in nf4_s2.iter().zip(nf4_multi[1].iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        for (&idx, &got) in idxs.iter().zip(nf4_s1.iter()) {
            let exact = dot_f32(&rows[idx], &q1);
            assert!(
                (got - exact).abs() < 0.08,
                "nf4 drift too large: got={got}, exact={exact}"
            );
        }
        let recon = nf4_tbl.get_rows(&[0]);
        assert!(dot_f32(&recon[0], &rows[0]) > 0.95);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
