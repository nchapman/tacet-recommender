//! Stateless multi-interest user taste profiling via weighted spherical k-means.
//!
//! Takes a user's resolved library embeddings (release groups, loved recordings,
//! followed artists) and discovers `K` compact L2-normalized "centers of gravity"
//! on the unit hypersphere. The resulting `TasteProfile` is returned to the client
//! and stored client-side (zero server state, zero PII).

use crate::math::l2_normalize_inplace;

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Internal cluster output before genre auto-labeling.
#[derive(Debug, Clone)]
pub struct RawProfileCluster {
    pub vector: Vec<f32>,
    pub weight: f32,
    pub item_count: usize,
}

/// Deterministic SplitMix64 PRNG for multi-start k-means++ initialization.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Deterministic canonical ordering key for a vector so clustering is
/// completely invariant to client serialization order.
fn canonical_vec_key(v: &[f32], w: f32) -> (u64, u32) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in v {
        // Quantize to 1e-4 to absorb tiny float rounding noise
        let q = (x * 10_000.0).round() as i32 as u32;
        h ^= q as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    (h, (w * 10_000.0).round().max(0.0) as u32)
}

/// Weighted spherical k-means with:
/// 1. Permutation-invariant canonical sorting.
/// 2. Multi-start deterministic k-means++ initialization (5 restarts, picking max
///    weighted cosine objective) to resist 1-item outliers.
/// 3. 15 cosine-assignment Lloyd iterations.
/// 4. True noise pruning: clusters below `min_weight_frac` (4%) are **discarded**
///    unless their cosine similarity to a kept center is `>= 0.55` (never folding
///    orthogonal outliers into real taste clusters).
/// 5. Greedy cosine merging (`cos > 0.78`, calibrated on `v8.2` intra/inter-playlist
///    centroid geometry) followed by 2 cleanup Lloyd iterations.
///
/// - `requested_k`: optional target cluster count; if `None`, chooses
///   `round(sqrt(N_eff / 2)).clamp(1, max_k)` where `N_eff = (sum w)^2 / sum w^2`.
/// - `max_k`: upper bound on clusters (clamped to `1..=16`).
pub fn spherical_kmeans(
    vectors: &[Vec<f32>],
    weights: &[f32],
    requested_k: Option<usize>,
    max_k: usize,
) -> Vec<RawProfileCluster> {
    let n = vectors.len();
    if n == 0 || vectors.len() != weights.len() {
        return Vec::new();
    }
    let dim = vectors[0].len();
    if dim == 0 {
        return Vec::new();
    }
    let max_k = max_k.clamp(1, 16);

    // Canonicalize order so client serialization order never affects output.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| canonical_vec_key(&vectors[i], weights[i]));

    let mut norm_vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut safe_weights: Vec<f32> = Vec::with_capacity(n);
    for &idx in &order {
        let mut v = vectors[idx].clone();
        l2_normalize_inplace(&mut v);
        norm_vecs.push(v);
        let w = weights[idx];
        safe_weights.push(if w.is_finite() && w > 0.0 { w } else { 1.0 });
    }

    let w_sum: f64 = safe_weights.iter().map(|&w| w as f64).sum();
    let w_sq_sum: f64 = safe_weights.iter().map(|&w| (w as f64) * (w as f64)).sum();
    let n_eff = if w_sq_sum > 1e-12 {
        (w_sum * w_sum) / w_sq_sum
    } else {
        n as f64
    };

    let k_target = requested_k
        .unwrap_or_else(|| ((n_eff / 2.0).sqrt().round() as usize).clamp(1, max_k))
        .clamp(1, max_k)
        .min(n);

    if k_target == 1 || n == 1 {
        let mut c = vec![0.0f32; dim];
        for (v, &w) in norm_vecs.iter().zip(safe_weights.iter()) {
            for (dst, &src) in c.iter_mut().zip(v.iter()) {
                *dst += w * src;
            }
        }
        l2_normalize_inplace(&mut c);
        return vec![RawProfileCluster {
            vector: c,
            weight: 1.0,
            item_count: n,
        }];
    }

    // Multi-start deterministic k-means++ (5 restarts) -> pick highest weighted cosine objective.
    let num_restarts = if n <= 2 { 1 } else { 5 };
    let mut best_obj = f64::NEG_INFINITY;
    let mut best_centers: Vec<Vec<f32>> = Vec::new();
    let mut best_assign: Vec<usize> = Vec::new();

    for restart in 0..num_restarts {
        let mut rng =
            SplitMix64(0x5441_4345_5400_0001u64 ^ ((restart as u64) * 0x9E37_79B9_7F4A_7C15));
        let mut centers: Vec<Vec<f32>> = Vec::with_capacity(k_target);

        // First center: weighted sample proportional to w_i (restart 0 uses max-weight item).
        let first_idx = if restart == 0 {
            safe_weights
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        } else {
            sample_weighted(&safe_weights, &mut rng)
        };
        centers.push(norm_vecs[first_idx].clone());

        let mut min_dist: Vec<f32> = norm_vecs
            .iter()
            .map(|v| (1.0 - dot(v, &centers[0])).max(0.0))
            .collect();

        // Subsequent centers: weighted k-means++ sampling proportional to w_i * d_i^2.
        let mut scores = vec![0.0f32; n];
        for _ in 1..k_target {
            for i in 0..n {
                scores[i] = safe_weights[i] * min_dist[i] * min_dist[i];
            }
            let next_idx = sample_weighted(&scores, &mut rng);
            let next_c = norm_vecs[next_idx].clone();
            for (i, v) in norm_vecs.iter().enumerate() {
                let d = (1.0 - dot(v, &next_c)).max(0.0);
                if d < min_dist[i] {
                    min_dist[i] = d;
                }
            }
            centers.push(next_c);
        }

        let (assign, obj) = run_lloyd(&norm_vecs, &safe_weights, &mut centers, 15);
        if obj > best_obj {
            best_obj = obj;
            best_centers = centers;
            best_assign = assign;
        }
    }

    let mut centers = best_centers;
    let assign = best_assign;
    let total_w: f32 = safe_weights.iter().sum::<f32>().max(1e-8);

    // Aggregate per-cluster stats.
    let mut c_weights = vec![0.0f32; k_target];
    let mut c_counts = vec![0usize; k_target];
    for i in 0..n {
        let c = assign[i];
        c_weights[c] += safe_weights[i];
        c_counts[c] += 1;
    }

    let mut clusters: Vec<RawProfileCluster> = centers
        .drain(..)
        .enumerate()
        .filter(|(c, _)| c_counts[*c] > 0 && c_weights[*c] > 0.0)
        .map(|(c, vector)| RawProfileCluster {
            vector,
            weight: c_weights[c] / total_w,
            item_count: c_counts[c],
        })
        .collect();

    // True noise pruning: tiny clusters (< 4% weight) are folded ONLY if near a kept
    // cluster (cos >= 0.55); orthogonal outliers are discarded instead of corrupting real tastes.
    let min_weight_frac = 0.04f32;
    let fold_cos = 0.55f32;
    if clusters.len() > 1 {
        let mut kept: Vec<RawProfileCluster> = Vec::new();
        let mut dropped: Vec<RawProfileCluster> = Vec::new();
        for cl in clusters {
            if cl.weight >= min_weight_frac {
                kept.push(cl);
            } else {
                dropped.push(cl);
            }
        }
        if kept.is_empty() {
            dropped.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            if let Some(top) = dropped.into_iter().next() {
                kept.push(top);
            }
        } else {
            for d in dropped {
                let mut best_k = 0usize;
                let mut best_sim = f32::NEG_INFINITY;
                for (k, kc) in kept.iter().enumerate() {
                    let s = dot(&d.vector, &kc.vector);
                    if s > best_sim {
                        best_sim = s;
                        best_k = k;
                    }
                }
                if best_sim >= fold_cos {
                    let target = &mut kept[best_k];
                    for (a, &b) in target.vector.iter_mut().zip(d.vector.iter()) {
                        *a = *a * target.weight + b * d.weight;
                    }
                    l2_normalize_inplace(&mut target.vector);
                    target.weight += d.weight;
                    target.item_count += d.item_count;
                }
            }
        }
        clusters = kept;
    }

    // Greedy cosine merging of near-duplicate centroids (cos > 0.78, calibrated on v8.2).
    let merge_cos = 0.78f32;
    let mut merged_any = false;
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut best_pair: Option<(usize, usize, f32)> = None;
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let s = dot(&clusters[i].vector, &clusters[j].vector);
                if s > merge_cos && best_pair.is_none_or(|(_, _, bs)| s > bs) {
                    best_pair = Some((i, j, s));
                }
            }
        }
        let Some((i, j, _)) = best_pair else {
            break;
        };
        merged_any = true;
        let cj = clusters.remove(j);
        let ci = &mut clusters[i];
        for (a, &b) in ci.vector.iter_mut().zip(cj.vector.iter()) {
            *a = *a * ci.weight + b * cj.weight;
        }
        l2_normalize_inplace(&mut ci.vector);
        ci.weight += cj.weight;
        ci.item_count += cj.item_count;
    }

    // 2 cleanup Lloyd iterations after merging so centroids stay well-centered on their items.
    if merged_any && clusters.len() > 1 {
        let mut refined: Vec<Vec<f32>> = clusters.iter().map(|c| c.vector.clone()).collect();
        let (final_assign, _) = run_lloyd(&norm_vecs, &safe_weights, &mut refined, 2);
        let k_final = refined.len();
        let mut f_w = vec![0.0f32; k_final];
        let mut f_c = vec![0usize; k_final];
        for i in 0..n {
            // Only count items with reasonable affinity (>= 0.15) so discarded outliers stay out.
            let c = final_assign[i];
            if dot(&norm_vecs[i], &refined[c]) >= 0.15 {
                f_w[c] += safe_weights[i];
                f_c[c] += 1;
            }
        }
        let rebuilt: Vec<RawProfileCluster> = refined
            .into_iter()
            .enumerate()
            .filter(|(c, _)| f_c[*c] > 0 && f_w[*c] > 0.0)
            .map(|(c, vector)| RawProfileCluster {
                vector,
                weight: f_w[c],
                item_count: f_c[c],
            })
            .collect();
        if !rebuilt.is_empty() {
            clusters = rebuilt;
        }
    }

    // Normalize weights and sort descending by weight.
    let kept_w: f32 = clusters.iter().map(|c| c.weight).sum::<f32>().max(1e-8);
    for c in &mut clusters {
        c.weight /= kept_w;
    }
    clusters.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    clusters
}

fn sample_weighted(weights: &[f32], rng: &mut SplitMix64) -> usize {
    let total: f64 = weights.iter().map(|&w| (w.max(0.0)) as f64).sum();
    if total <= 1e-12 {
        return (rng.next_u64() as usize) % weights.len();
    }
    let mut target = rng.next_f64() * total;
    for (i, &w) in weights.iter().enumerate() {
        target -= (w.max(0.0)) as f64;
        if target <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

fn run_lloyd(
    norm_vecs: &[Vec<f32>],
    safe_weights: &[f32],
    centers: &mut [Vec<f32>],
    max_iters: usize,
) -> (Vec<usize>, f64) {
    let n = norm_vecs.len();
    let k = centers.len();
    let dim = norm_vecs[0].len();
    let mut assign = vec![0usize; n];
    let mut last_obj = f64::NEG_INFINITY;

    for _ in 0..max_iters {
        let mut changed = false;
        let mut obj = 0.0f64;
        for (i, v) in norm_vecs.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_sim = f32::NEG_INFINITY;
            for (c, center) in centers.iter().enumerate() {
                let s = dot(v, center);
                if s > best_sim {
                    best_sim = s;
                    best_c = c;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
            obj += (safe_weights[i] as f64) * (best_sim as f64);
        }
        last_obj = obj;

        let mut sums = vec![vec![0.0f32; dim]; k];
        let mut w_sums = vec![0.0f32; k];
        for i in 0..n {
            let c = assign[i];
            let w = safe_weights[i];
            w_sums[c] += w;
            for (dst, &src) in sums[c].iter_mut().zip(norm_vecs[i].iter()) {
                *dst += w * src;
            }
        }
        for c in 0..k {
            if w_sums[c] > 0.0 {
                l2_normalize_inplace(&mut sums[c]);
                centers[c] = std::mem::take(&mut sums[c]);
            }
        }
        if !changed {
            break;
        }
    }
    (assign, last_obj)
}

/// Multi-interest profile affinity for a single candidate given its cosine similarities
/// to each profile center, optional per-center background means (to neutralize tight-cluster
/// hubness), and normalized center weights.
///
/// Uses weighted max-pooling with a gentle log-weight prior (`0.05 * ln(w_k)`):
/// - Disjunctive (soft-OR): a strong match to *any* taste center scores high without
///   cross-genre averaging penalties.
/// - Scale-preserving: remains in the same cosine range as single-seed similarity.
#[inline]
pub fn profile_affinity_from_sims(sims: &[f32], weights: &[f32], bg_means: Option<&[f32]>) -> f32 {
    if sims.is_empty() {
        return 0.0;
    }
    let mut best = f32::NEG_INFINITY;
    for (i, (&s, &w)) in sims.iter().zip(weights.iter()).enumerate() {
        let bg = bg_means.and_then(|b| b.get(i).copied()).unwrap_or(0.0);
        let centered = s - bg;
        let prior = 0.05 * w.max(1e-4).ln();
        let val = centered + prior;
        if val > best {
            best = val;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(dim: usize, hot: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[hot] = 1.0;
        v
    }

    #[test]
    fn separates_three_orthogonal_tastes_deterministically() {
        let mut vecs = Vec::new();
        let mut weights = Vec::new();
        for _ in 0..10 {
            vecs.push(unit(16, 0));
            weights.push(1.0);
        }
        for _ in 0..6 {
            vecs.push(unit(16, 1));
            weights.push(1.0);
        }
        for _ in 0..4 {
            vecs.push(unit(16, 2));
            weights.push(1.0);
        }
        let clusters = spherical_kmeans(&vecs, &weights, None, 8);
        assert_eq!(clusters.len(), 3);
        assert!((clusters[0].weight - 0.5).abs() < 1e-4);
        assert!((clusters[1].weight - 0.3).abs() < 1e-4);
        assert!((clusters[2].weight - 0.2).abs() < 1e-4);

        // Permutation invariance: reversing input order yields identical clusters.
        vecs.reverse();
        weights.reverse();
        let clusters_rev = spherical_kmeans(&vecs, &weights, None, 8);
        assert_eq!(clusters_rev.len(), 3);
        for (a, b) in clusters.iter().zip(clusters_rev.iter()) {
            assert!((a.weight - b.weight).abs() < 1e-4);
            assert!(dot(&a.vector, &b.vector) > 0.999);
        }
    }

    #[test]
    fn merges_narrow_single_taste_library_to_one_center() {
        let mut vecs = Vec::new();
        let mut weights = Vec::new();
        for i in 0..20 {
            let mut v = unit(16, 0);
            v[1] = 0.05 * ((i % 3) as f32);
            l2_normalize_inplace(&mut v);
            vecs.push(v);
            weights.push(1.0);
        }
        let clusters = spherical_kmeans(&vecs, &weights, Some(4), 8);
        assert_eq!(clusters.len(), 1);
        assert!((clusters[0].weight - 1.0).abs() < 1e-5);
    }

    #[test]
    fn discards_orthogonal_outliers_instead_of_corrupting_real_clusters() {
        let mut vecs = Vec::new();
        let mut weights = Vec::new();
        // 50 items in taste 0, 48 items in taste 1, 2 orthogonal outlier items (2% < 4%)
        for _ in 0..50 {
            vecs.push(unit(16, 0));
            weights.push(1.0);
        }
        for _ in 0..48 {
            vecs.push(unit(16, 1));
            weights.push(1.0);
        }
        for _ in 0..2 {
            vecs.push(unit(16, 7));
            weights.push(1.0);
        }
        let clusters = spherical_kmeans(&vecs, &weights, Some(3), 8);
        assert_eq!(clusters.len(), 2);
        // Neither real cluster should have any leakage from dimension 7!
        for c in &clusters {
            assert!(
                c.vector[7].abs() < 1e-4,
                "outlier leaked into cluster: {}",
                c.vector[7]
            );
        }
    }

    #[test]
    fn background_centering_neutralizes_hub_cluster_bias() {
        // Cluster 0 has raw sim 0.72 (hub bg_mean=0.25 -> centered 0.47)
        // Cluster 1 has raw sim 0.60 (niche bg_mean=0.02 -> centered 0.58)
        let raw_0 = profile_affinity_from_sims(&[0.72, 0.10], &[0.5, 0.5], Some(&[0.25, 0.02]));
        let raw_1 = profile_affinity_from_sims(&[0.10, 0.60], &[0.5, 0.5], Some(&[0.25, 0.02]));
        assert!(
            raw_1 > raw_0,
            "niche centered match ({raw_1}) should beat hub ({raw_0})"
        );
    }
}
