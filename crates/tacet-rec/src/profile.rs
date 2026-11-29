//! Stateless multi-interest user taste profile builder via deterministic weighted spherical k-means.
//!
//! Splits a user's library (albums, loved tracks, followed artists) into `K` L2-normalized
//! "centers of gravity" on the unit hypersphere, pruning noise clusters and merging
//! near-duplicate centroids so narrow-taste libraries naturally collapse to fewer centers.

use crate::math::{dot_f32, l2_normalize_inplace};

/// Result of clustering a weighted set of unit vectors.
#[derive(Debug, Clone)]
pub struct RawCluster {
    pub weight: f32,
    pub vector: Vec<f32>,
    pub item_count: usize,
}

/// Deterministic weighted spherical k-means with automatic cluster pruning & cosine merging.
///
/// - `vectors`: L2-normalized embeddings (all of equal dimension `dim`).
/// - `weights`: positive per-item weights (same length as `vectors`).
/// - `requested_k`: optional target cluster count; if `None`, chooses `round(sqrt(N / 2)).clamp(1, max_k)`.
/// - `max_k`: upper bound on returned clusters (typically `8`).
pub fn spherical_kmeans(
    vectors: &[Vec<f32>],
    weights: &[f32],
    requested_k: Option<usize>,
    max_k: usize,
) -> Vec<RawCluster> {
    let n = vectors.len();
    if n == 0 || max_k == 0 {
        return Vec::new();
    }
    let dim = vectors[0].len();
    if dim == 0 {
        return Vec::new();
    }

    let safe_weights: Vec<f32> = weights
        .iter()
        .map(|&w| if w.is_finite() && w > 0.0 { w } else { 1.0 })
        .collect();
    let total_w: f32 = safe_weights.iter().sum::<f32>().max(1e-8);

    let k_target = requested_k
        .unwrap_or_else(|| ((n as f32 / 2.0).sqrt().round() as usize).clamp(1, max_k))
        .clamp(1, max_k)
        .min(n);

    if k_target == 1 || n == 1 {
        let mut mean = vec![0.0f32; dim];
        for (v, &w) in vectors.iter().zip(safe_weights.iter()) {
            for (m, &x) in mean.iter_mut().zip(v.iter()) {
                *m += w * x;
            }
        }
        l2_normalize_inplace(&mut mean);
        return vec![RawCluster {
            weight: 1.0,
            vector: mean,
            item_count: n,
        }];
    }

    // 1) Deterministic k-means++ initialization (farthest weighted cosine distance).
    // Start with the highest-weight item so initialization is reproducible.
    let first_idx = (0..n)
        .max_by(|&a, &b| safe_weights[a].total_cmp(&safe_weights[b]))
        .unwrap();
    let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k_target);
    centers.push(vectors[first_idx].clone());

    let mut min_dist = vec![f32::INFINITY; n];
    for _ in 1..k_target {
        let last = centers.last().unwrap();
        let mut best_i = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..n {
            let d = (1.0 - dot_f32(&vectors[i], last)).max(0.0);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            // Weight-aware farthest point so outliers with tiny weight don't steal centers.
            let score = min_dist[i] * safe_weights[i].sqrt();
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }
        if best_score <= 1e-6 {
            break;
        }
        centers.push(vectors[best_i].clone());
    }

    let k = centers.len();
    let mut assign = vec![0usize; n];

    // 2) Spherical k-means Lloyd iterations (cosine assignment + weighted mean + L2 normalize).
    for _ in 0..15 {
        let mut changed = false;
        for i in 0..n {
            let mut best_c = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for (c_idx, c_vec) in centers.iter().enumerate() {
                let s = dot_f32(&vectors[i], c_vec);
                if s > best_sim {
                    best_sim = s;
                    best_c = c_idx;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }

        let mut sums = vec![vec![0.0f32; dim]; k];
        let mut w_sums = vec![0.0f32; k];
        for i in 0..n {
            let c = assign[i];
            let w = safe_weights[i];
            w_sums[c] += w;
            for (dst, &x) in sums[c].iter_mut().zip(vectors[i].iter()) {
                *dst += w * x;
            }
        }
        for c in 0..k {
            if w_sums[c] > 0.0 {
                l2_normalize_inplace(&mut sums[c]);
                centers[c] = sums[c].clone();
            }
        }
        if !changed {
            break;
        }
    }

    // 3) Build cluster summaries, prune empty/tiny noise clusters (< 4% share when k > 1),
    //    and merge near-duplicate clusters (cosine > 0.85) so narrow tastes stay clean.
    let mut clusters: Vec<RawCluster> = Vec::with_capacity(k);
    {
        let mut w_sums = vec![0.0f32; k];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            let c = assign[i];
            w_sums[c] += safe_weights[i];
            counts[c] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                clusters.push(RawCluster {
                    weight: w_sums[c] / total_w,
                    vector: centers[c].clone(),
                    item_count: counts[c],
                });
            }
        }
    }

    // Prune tiny noise clusters (< 4% total weight) by folding into nearest larger cluster.
    let min_share = 0.04f32;
    if clusters.len() > 1 {
        let mut keep = Vec::new();
        let mut dropped = Vec::new();
        for cl in clusters {
            if cl.weight >= min_share {
                keep.push(cl);
            } else {
                dropped.push(cl);
            }
        }
        if keep.is_empty() {
            // All clusters were small (e.g. uniform high-K): keep all of them.
            clusters = dropped;
        } else {
            for d in dropped {
                let mut best_j = 0usize;
                let mut best_sim = f32::NEG_INFINITY;
                for (j, kc) in keep.iter().enumerate() {
                    let s = dot_f32(&d.vector, &kc.vector);
                    if s > best_sim {
                        best_sim = s;
                        best_j = j;
                    }
                }
                let target = &mut keep[best_j];
                let w_old = target.weight;
                let w_new = w_old + d.weight;
                for (a, &b) in target.vector.iter_mut().zip(d.vector.iter()) {
                    *a = w_old * *a + d.weight * b;
                }
                l2_normalize_inplace(&mut target.vector);
                target.weight = w_new;
                target.item_count += d.item_count;
            }
            clusters = keep;
        }
    }

    // Merge near-duplicate centroids (cosine > 0.85) greedily.
    let merge_cos = 0.85f32;
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_pair = None;
        let mut best_sim = merge_cos;
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let s = dot_f32(&clusters[i].vector, &clusters[j].vector);
                if s > best_sim {
                    best_sim = s;
                    best_pair = Some((i, j));
                }
            }
        }
        let Some((i, j)) = best_pair else { break };
        let b = clusters.remove(j);
        let a = &mut clusters[i];
        let wa = a.weight;
        let wb = b.weight;
        for (x, &y) in a.vector.iter_mut().zip(b.vector.iter()) {
            *x = wa * *x + wb * y;
        }
        l2_normalize_inplace(&mut a.vector);
        a.weight = wa + wb;
        a.item_count += b.item_count;
    }

    // Normalize weights to sum to 1.0 and sort descending by weight.
    let w_total: f32 = clusters.iter().map(|c| c.weight).sum::<f32>().max(1e-8);
    for c in &mut clusters {
        c.weight = (c.weight / w_total * 10_000.0).round() / 10_000.0;
    }
    clusters.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    clusters
}

/// Compute parameter-free multi-interest affinity for a candidate given its cosine similarities
/// to each user center (`sims[k] = dot(cand, center_k)`).
///
/// Uses weight-prioritized max-pooling: `max_k (sim_k + 0.06 * ln(weight_k))` so a candidate
/// strongly matching any major taste cluster gets a clean boost without cross-genre averaging.
#[inline]
pub fn profile_affinity_from_sims(sims: &[f32], weights: &[f32]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for (&s, &w) in sims.iter().zip(weights.iter()) {
        let prior = 0.06 * w.clamp(1e-4, 1.0).ln();
        let v = s + prior;
        if v > best {
            best = v;
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perturbed_axis(dim: usize, axis: usize, seed: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[axis] = 1.0;
        v[(axis + 1) % dim] = ((seed % 7) as f32 - 3.0) * 0.02;
        l2_normalize_inplace(&mut v);
        v
    }

    #[test]
    fn separates_three_orthogonal_tastes_deterministically() {
        let dim = 16;
        let mut vecs = Vec::new();
        let mut ws = Vec::new();
        for i in 0..10 {
            vecs.push(perturbed_axis(dim, 0, i));
            ws.push(2.0);
        }
        for i in 0..10 {
            vecs.push(perturbed_axis(dim, 5, i));
            ws.push(1.0);
        }
        for i in 0..10 {
            vecs.push(perturbed_axis(dim, 11, i));
            ws.push(1.0);
        }

        let c1 = spherical_kmeans(&vecs, &ws, Some(3), 8);
        let c2 = spherical_kmeans(&vecs, &ws, Some(3), 8);
        assert_eq!(c1.len(), 3);
        assert_eq!(c1[0].vector, c2[0].vector);
        // Heaviest cluster should hold ~50% weight (20 / 40)
        assert!((c1[0].weight - 0.5).abs() < 0.02, "got {}", c1[0].weight);
        assert!(c1[0].vector[0] > 0.99);
    }

    #[test]
    fn merges_narrow_single_taste_library_to_one_center() {
        let dim = 16;
        let vecs: Vec<Vec<f32>> = (0..25).map(|i| perturbed_axis(dim, 2, i)).collect();
        let ws = vec![1.0; 25];
        let clusters = spherical_kmeans(&vecs, &ws, Some(5), 8);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].item_count, 25);
    }
}
