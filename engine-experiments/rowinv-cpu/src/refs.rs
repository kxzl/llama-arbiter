//! Scalar references: bit-exact replicas of the NEON `Single` kernels, and f64 references.
use crate::*;

/// Bit-exact scalar replica of q8_0::dot_single (lane-wise f32 FMA accumulators).
pub fn q8_0_replica(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> f32 {
    let nb = x.len();
    let mut s = [[0f32; 4]; 2];
    let mut ib = 0;
    while ib + 1 < nb {
        for u in 0..2 {
            let (xb, yb) = (&x[ib + u], &y[ib + u]);
            let sc = f16_to_f32_soft(xb.d) * f16_to_f32_soft(yb.d);
            for l in 0..4 {
                let mut p = 0i32;
                for t in 0..4 {
                    p += xb.qs[4 * l + t] as i32 * yb.qs[4 * l + t] as i32;
                    p += xb.qs[16 + 4 * l + t] as i32 * yb.qs[16 + 4 * l + t] as i32;
                }
                s[u][l] = (p as f32).mul_add(sc, s[u][l]);
            }
        }
        ib += 2;
    }
    let hsum = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
    let mut sumf = hsum(s[0]) + hsum(s[1]);
    while ib < nb {
        let p: i32 = (0..32).map(|j| x[ib].qs[j] as i32 * y[ib].qs[j] as i32).sum();
        sumf += p as f32 * (f16_to_f32_soft(x[ib].d) * f16_to_f32_soft(y[ib].d));
        ib += 1;
    }
    sumf
}

pub fn q8_0_f64(x: &[BlockQ8_0], y: &[BlockQ8_0]) -> (f64, f64) {
    let mut s = 0f64;
    let mut a = 0f64;
    for (xb, yb) in x.iter().zip(y) {
        let sc = f16_to_f32_soft(xb.d) as f64 * f16_to_f32_soft(yb.d) as f64;
        for j in 0..32 {
            let t = sc * xb.qs[j] as f64 * yb.qs[j] as f64;
            s += t;
            a += t.abs();
        }
    }
    (s, a)
}

/// get_scale_min_k4 from ggml (independent of the NEON unpack code).
fn scale_min(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantize-then-dot in f64 (semantic reference for the Q4_K layout). Returns (dot, sum|terms|).
pub fn q4k_f64(x: &[BlockQ4K], y: &[BlockQ8K]) -> (f64, f64) {
    let mut s = 0f64;
    let mut a = 0f64;
    for (xb, yb) in x.iter().zip(y) {
        let d = f16_to_f32_soft(xb.d) as f64;
        let dmin = f16_to_f32_soft(xb.dmin) as f64;
        for g in 0..4 {
            let (sc0, m0) = scale_min(2 * g, &xb.scales);
            let (sc1, m1) = scale_min(2 * g + 1, &xb.scales);
            for l in 0..32 {
                let q = xb.qs[32 * g + l];
                let w0 = d * sc0 as f64 * (q & 0xF) as f64 - dmin * m0 as f64;
                let w1 = d * sc1 as f64 * (q >> 4) as f64 - dmin * m1 as f64;
                let t0 = w0 * yb.d as f64 * yb.qs[64 * g + l] as f64;
                let t1 = w1 * yb.d as f64 * yb.qs[64 * g + 32 + l] as f64;
                s += t0 + t1;
                a += t0.abs() + t1.abs();
            }
        }
    }
    (s, a)
}

/// Bit-exact scalar replica of q4_k::dot_single (integers exact, same float op sequence).
pub fn q4k_replica(x: &[BlockQ4K], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0f32;
    for (xb, yb) in x.iter().zip(y) {
        let d = yb.d * f16_to_f32_soft(xb.d);
        let dmin = yb.d * f16_to_f32_soft(xb.dmin);
        let mut mins_dot = 0i32;
        for j in 0..8 {
            let (_, m) = scale_min(j, &xb.scales);
            mins_dot += m as i32 * (yb.bsums[2 * j] as i32 + yb.bsums[2 * j + 1] as i32);
        }
        sumf -= dmin * mins_dot as f32;
        let mut sumi = 0i32;
        for g in 0..4 {
            let (sc0, _) = scale_min(2 * g, &xb.scales);
            let (sc1, _) = scale_min(2 * g + 1, &xb.scales);
            let mut p1 = 0i32;
            let mut p2 = 0i32;
            for l in 0..32 {
                let q = xb.qs[32 * g + l];
                p1 += (q & 0xF) as i32 * yb.qs[64 * g + l] as i32;
                p2 += (q >> 4) as i32 * yb.qs[64 * g + 32 + l] as i32;
            }
            sumi += p1 * sc0 as i32 + p2 * sc1 as i32;
        }
        sumf += d * sumi as f32;
    }
    sumf
}
