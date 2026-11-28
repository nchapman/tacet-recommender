use crate::error::{RecError, Result};
use crate::math::{packbits_ge_zero, rht_forward};
use std::path::Path;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind, b1x8};

/// Memory-mapped 1-bit Binary USearch HNSW index over Randomized-Hadamard-rotated vectors.
pub struct BinaryHnswIndex {
    index: Index,
    signs: Vec<f32>,
    oversample_factor: usize,
    min_candidates: usize,
}

impl BinaryHnswIndex {
    pub fn view(
        path: &Path,
        signs: &[f32],
        oversample_factor: usize,
        min_candidates: usize,
    ) -> Result<Self> {
        if !path.exists() {
            return Err(RecError::Bundle(format!(
                "HNSW index not found: {}",
                path.display()
            )));
        }
        let opts = IndexOptions {
            dimensions: signs.len(),
            metric: MetricKind::Hamming,
            quantization: ScalarKind::B1,
            connectivity: 0,
            expansion_add: 0,
            expansion_search: 192,
            multi: false,
        };
        let index = Index::new(&opts)
            .map_err(|e| RecError::Bundle(format!("usearch Index::new failed: {e}")))?;
        let path_str = path
            .to_str()
            .ok_or_else(|| RecError::Bundle("non-UTF8 path for usearch index".into()))?;
        index.view(path_str).map_err(|e| {
            RecError::Bundle(format!("usearch view({}) failed: {e}", path.display()))
        })?;
        Ok(Self {
            index,
            signs: signs.to_vec(),
            oversample_factor: oversample_factor.max(1),
            min_candidates,
        })
    }

    pub fn len(&self) -> usize {
        self.index.size()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns oversampled candidate row indices for exact reranking.
    pub fn search_candidates(&self, q_vec: &[f32], k: usize) -> Result<Vec<usize>> {
        let n = self.len();
        if k == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let q_rot = rht_forward(q_vec, &self.signs);
        let q_bits: Vec<b1x8> = packbits_ge_zero(&q_rot).into_iter().map(b1x8).collect();
        let k_fetch = n.min(
            k.saturating_mul(self.oversample_factor)
                .max(self.min_candidates)
                .max(k),
        );
        let matches = self
            .index
            .search(&q_bits, k_fetch)
            .map_err(|e| RecError::Bundle(format!("usearch search failed: {e}")))?;
        Ok(matches.keys.into_iter().map(|key| key as usize).collect())
    }
}
