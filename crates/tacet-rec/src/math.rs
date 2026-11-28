/// 16-level Lloyd-Max optimal codebook for N(0, 1) (exact match with Python storage.py).
pub const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.732_593_5,
    -2.069_016_7,
    -1.618_046_3,
    -1.256_230_5,
    -0.942_339_5,
    -0.656_759_4,
    -0.388_044_24,
    -0.128_398_28,
    0.128_398_28,
    0.388_044_24,
    0.656_759_4,
    0.942_339_5,
    1.256_230_5,
    1.618_046_3,
    2.069_016_7,
    2.732_593_5,
];

/// In-place orthonormal Fast Walsh-Hadamard Transform (requires power-of-two length).
#[inline]
pub fn fwht_inplace(buf: &mut [f32]) {
    let d = buf.len();
    debug_assert!(d > 0 && d.is_power_of_two());
    let mut h = 1usize;
    while h < d {
        let step = h * 2;
        for chunk in buf.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let a = left[i];
                let b = right[i];
                left[i] = a + b;
                right[i] = a - b;
            }
        }
        h = step;
    }
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    for x in buf.iter_mut() {
        *x *= inv_sqrt_d;
    }
}

/// Orthonormal Randomized Hadamard Transform: y = H * (D * x).
pub fn rht_forward(x: &[f32], signs: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), signs.len());
    let mut out: Vec<f32> = x.iter().zip(signs.iter()).map(|(&a, &s)| a * s).collect();
    fwht_inplace(&mut out);
    out
}

/// Inverse RHT: x = D * (H * y).
pub fn rht_inverse(y: &[f32], signs: &[f32]) -> Vec<f32> {
    debug_assert_eq!(y.len(), signs.len());
    let mut out = y.to_vec();
    fwht_inplace(&mut out);
    for (v, &s) in out.iter_mut().zip(signs.iter()) {
        *v *= s;
    }
    out
}

/// Pack `y >= 0.0` bits in NumPy `np.packbits` big-endian order (bit 7 = index 0).
pub fn packbits_ge_zero(y: &[f32]) -> Vec<u8> {
    let n_bytes = y.len().div_ceil(8);
    let mut out = vec![0u8; n_bytes];
    for (i, &val) in y.iter().enumerate() {
        if val >= 0.0 {
            out[i >> 3] |= 1u8 << (7 - (i & 7));
        }
    }
    out
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    dot_f32(v, v).sqrt()
}

pub fn l2_normalize_inplace(v: &mut [f32]) -> bool {
    let n = l2_norm(v);
    if !n.is_finite() || n <= 1e-12 {
        return false;
    }
    let inv = 1.0 / n;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rht_roundtrip_and_inner_product() {
        let signs: Vec<f32> = (0..64)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let mut x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin()).collect();
        let mut y: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.71).cos()).collect();
        l2_normalize_inplace(&mut x);
        l2_normalize_inplace(&mut y);

        let rx = rht_forward(&x, &signs);
        let ry = rht_forward(&y, &signs);
        let x_rec = rht_inverse(&rx, &signs);
        for (a, b) in x.iter().zip(x_rec.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!((dot_f32(&x, &y) - dot_f32(&rx, &ry)).abs() < 1e-5);
    }

    #[test]
    fn packbits_matches_numpy_big_endian() {
        let v = [1.0, -1.0, 0.0, -0.5, 0.2, 0.3, -0.1, 0.9];
        // bits: 1, 0, 1, 0, 1, 1, 0, 1 -> 0b10101101 = 0xAD
        assert_eq!(packbits_ge_zero(&v), vec![0xAD]);
    }
}
