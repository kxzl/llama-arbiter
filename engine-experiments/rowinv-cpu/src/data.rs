//! Random weights and ggml-style activation quantization.
use crate::*;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [0,1)
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// roughly normal (sum of 4 uniforms)
    pub fn gauss(&mut self) -> f32 {
        (self.f() + self.f() + self.f() + self.f() - 2.0) * 1.7
    }
}

pub fn random_q8_0_weights(n: usize, nb: usize, seed: u64) -> q8_0::W {
    let mut r = Rng::new(seed);
    let mut data = Vec::with_capacity(n * nb);
    for _ in 0..n * nb {
        let mut qs = [0i8; 32];
        for q in qs.iter_mut() {
            *q = ((r.next() % 255) as i32 - 127) as i8;
        }
        data.push(BlockQ8_0 { d: f32_to_f16(0.001 + 0.02 * r.f()), qs });
    }
    q8_0::W { n, nb, data }
}

pub fn random_q4k_weights(n: usize, nb: usize, seed: u64) -> q4_k::W {
    let mut r = Rng::new(seed);
    let mut data = Vec::with_capacity(n * nb);
    for _ in 0..n * nb {
        let mut scales = [0u8; 12];
        for s in scales.iter_mut() {
            *s = r.next() as u8;
        }
        let mut qs = [0u8; 128];
        for q in qs.iter_mut() {
            *q = r.next() as u8;
        }
        data.push(BlockQ4K {
            d: f32_to_f16(0.0005 + 0.005 * r.f()),
            dmin: f32_to_f16(0.0005 + 0.005 * r.f()),
            scales,
            qs,
        });
    }
    q4_k::W { n, nb, data }
}

/// ggml quantize_row_q8_0 (reference): d = amax/127, q = round(x/d).
pub fn quantize_q8_0(x: &[f32]) -> Vec<BlockQ8_0> {
    assert!(x.len() % 32 == 0);
    x.chunks(32)
        .map(|c| {
            let amax = c.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0i8; 32];
            for (q, &v) in qs.iter_mut().zip(c) {
                *q = (v * id).round() as i8;
            }
            BlockQ8_0 { d: f32_to_f16(if d == 0.0 { 1e-4 } else { d }), qs }
        })
        .collect()
}

/// ggml quantize_row_q8_K (reference).
pub fn quantize_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    assert!(x.len() % 256 == 0);
    x.chunks(256)
        .map(|c| {
            let mut amax = 0f32;
            let mut max = 0f32;
            for &v in c {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let mut b = BlockQ8K { d: 0.0, qs: [0; 256], bsums: [0; 16] };
            if amax == 0.0 {
                return b;
            }
            let iscale = -127.0 / max;
            for (j, &v) in c.iter().enumerate() {
                let q = ((iscale * v).round_ties_even() as i32).min(127);
                b.qs[j] = q as i8;
                b.bsums[j / 16] += q as i16;
            }
            b.d = 1.0 / iscale;
            b
        })
        .collect()
}

/// `m` activation rows of length `k`, quantized per row.
pub fn random_acts_q8_0(m: usize, k: usize, seed: u64) -> q8_0::A {
    let mut r = Rng::new(seed);
    let mut data = Vec::new();
    for _ in 0..m {
        let row: Vec<f32> = (0..k).map(|_| r.gauss()).collect();
        data.extend(quantize_q8_0(&row));
    }
    q8_0::A { m, nb: k / 32, data }
}
pub fn random_acts_q8_k(m: usize, k: usize, seed: u64) -> q4_k::A {
    let mut r = Rng::new(seed);
    let mut data = Vec::new();
    for _ in 0..m {
        let row: Vec<f32> = (0..k).map(|_| r.gauss()).collect();
        data.extend(quantize_q8_k(&row));
    }
    q4_k::A { m, nb: k / 256, data }
}
