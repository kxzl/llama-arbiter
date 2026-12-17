//! Block formats: dequantize (the reference) and integer dot products
//! against quantized activations (the ggml-compatible CPU path).
//!
//! All functions take byte slices whose lengths were fixed by the validated
//! GGUF view. Block sizes are compile-time constants here; a short slice is
//! a programming error and panics through normal bounds checks, it can not
//! read out of bounds.

use crate::f16::f16_to_f32;
use gguf::TensorType;

pub const QK8_0: usize = 32;
pub const QK_K: usize = 256;

#[inline]
fn h(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// Dequantize one row of `n` elements of type `ty` into `out`.
pub fn dequant_row(ty: TensorType, src: &[u8], out: &mut [f32]) {
    match ty {
        TensorType::F32 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        TensorType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        TensorType::Q8_0 => {
            for (o, b) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = h(b, 0);
                for (j, v) in o.iter_mut().enumerate() {
                    *v = d * (b[2 + j] as i8) as f32;
                }
            }
        }
        TensorType::Q5_0 => {
            for (o, b) in out.chunks_exact_mut(32).zip(src.chunks_exact(22)) {
                let d = h(b, 0);
                let mut q = [0i8; 32];
                q5_0_unpack(b, &mut q);
                for (v, &x) in o.iter_mut().zip(&q) {
                    *v = d * x as f32;
                }
            }
        }
        TensorType::Q4K => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let (sc, mn) = q4k_scales(&b[4..16]);
                let qs = &b[16..144];
                for j in 0..4 {
                    let q = &qs[32 * j..32 * j + 32];
                    let (d1, m1) = (d * sc[2 * j] as f32, dmin * mn[2 * j] as f32);
                    let (d2, m2) = (d * sc[2 * j + 1] as f32, dmin * mn[2 * j + 1] as f32);
                    for l in 0..32 {
                        o[64 * j + l] = d1 * (q[l] & 0xF) as f32 - m1;
                        o[64 * j + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                }
            }
        }
        TensorType::Q6K => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let mut q = [0i8; 256];
                q6k_unpack(b, &mut q);
                let d = h(b, 208);
                let sc = &b[192..208];
                for (g, chunk) in q.chunks_exact(16).enumerate() {
                    let s = d * (sc[g] as i8) as f32;
                    for (l, &x) in chunk.iter().enumerate() {
                        o[16 * g + l] = s * x as f32;
                    }
                }
            }
        }
        other => panic!("dequant_row: {other:?} not in the v0 quant set"),
    }
}

/// Q5_0 block (d: f16, qh: u32, qs: [u8; 16]) to 32 signed values.
#[inline]
fn q5_0_unpack(b: &[u8], q: &mut [i8; 32]) {
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for j in 0..16 {
        let h0 = (((qh >> j) << 4) & 0x10) as u8;
        let h1 = ((qh >> (j + 12)) & 0x10) as u8;
        q[j] = (((qs[j] & 0xF) | h0) as i8) - 16;
        q[j + 16] = (((qs[j] >> 4) | h1) as i8) - 16;
    }
}

/// The 8 six-bit scales and 8 six-bit mins of a Q4_K block.
#[inline]
fn q4k_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        if j < 4 {
            sc[j] = s[j] & 63;
            mn[j] = s[j + 4] & 63;
        } else {
            sc[j] = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
            mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        }
    }
    (sc, mn)
}

/// Q6_K block (ql[128], qh[64], scales[16], d) to 256 values in -32..31.
#[inline]
fn q6k_unpack(b: &[u8], q: &mut [i8; 256]) {
    let (ql, qh) = (&b[0..128], &b[128..192]);
    for n in 0..2 {
        let (ql, qh, y) = (&ql[64 * n..], &qh[32 * n..], &mut q[128 * n..]);
        for l in 0..32 {
            y[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
            y[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            y[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            y[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
        }
    }
}

/// Activations quantized the way ggml does for a given weight type.
pub enum QAct {
    /// Per 32: scale (the f16-rounded value, as ggml stores it) + 32 i8.
    Q8_0 { d: Vec<f32>, q: Vec<i8> },
    /// Per 256: f32 scale, 256 i8, 16 partial sums of 16.
    Q8K { d: Vec<f32>, q: Vec<i8>, bsums: Vec<i32> },
    F32(Vec<f32>),
}

/// The activation format ggml pairs with a weight type (its vec_dot_type).
pub fn act_kind(ty: TensorType) -> TensorType {
    match ty {
        TensorType::Q8_0 | TensorType::Q5_0 => TensorType::Q8_0,
        TensorType::Q4K | TensorType::Q6K => TensorType::Q8K,
        _ => TensorType::F32,
    }
}

pub fn quantize_act(kind: TensorType, x: &[f32]) -> QAct {
    match kind {
        TensorType::Q8_0 => {
            let mut d = Vec::with_capacity(x.len() / QK8_0);
            let mut q = vec![0i8; x.len()];
            for (xb, qb) in x.chunks_exact(QK8_0).zip(q.chunks_exact_mut(QK8_0)) {
                let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                let dd = amax / 127.0;
                let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
                for (o, v) in qb.iter_mut().zip(xb) {
                    // NEON path rounds to nearest even (vcvtnq).
                    *o = (v * id).round_ties_even() as i8;
                }
                d.push(f16_to_f32(crate::f16::f32_to_f16(dd)));
            }
            QAct::Q8_0 { d, q }
        }
        TensorType::Q8K => {
            let nb = x.len() / QK_K;
            let (mut d, mut q, mut bsums) = (vec![0f32; nb], vec![0i8; x.len()], vec![0i32; nb * 16]);
            for i in 0..nb {
                let xb = &x[QK_K * i..QK_K * (i + 1)];
                let (mut max, mut amax) = (0f32, 0f32);
                for &v in xb {
                    if v.abs() > amax {
                        amax = v.abs();
                        max = v;
                    }
                }
                if amax == 0.0 {
                    continue;
                }
                let iscale = -127.0 / max;
                let qb = &mut q[QK_K * i..QK_K * (i + 1)];
                for (o, &v) in qb.iter_mut().zip(xb) {
                    *o = ((iscale * v).round_ties_even() as i32).min(127) as i8;
                }
                for j in 0..16 {
                    bsums[16 * i + j] = qb[16 * j..16 * j + 16].iter().map(|&v| v as i32).sum();
                }
                d[i] = 1.0 / iscale;
            }
            QAct::Q8K { d, q, bsums }
        }
        _ => QAct::F32(x.to_vec()),
    }
}

/// 32-wide i8 dot with fixed-size arrays so LLVM emits NEON widening
/// multiply-adds. Same integer result in any order (integers are exact).
#[inline]
fn dot32(w: &[u8], a: &[i8]) -> i32 {
    let w: &[u8; 32] = w.try_into().expect("32-byte block");
    let a: &[i8; 32] = a.try_into().expect("32-value block");
    let mut acc = [0i32; 8];
    for j in 0..32 {
        acc[j % 8] += (w[j] as i8 as i16 * a[j] as i16) as i32;
    }
    acc.iter().sum()
}

#[inline]
fn idot(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// Dot of one weight row (bytes) with quantized activations.
pub fn vec_dot(ty: TensorType, row: &[u8], act: &QAct) -> f32 {
    match (ty, act) {
        (TensorType::Q8_0, QAct::Q8_0 { d, q }) => {
            let mut s = 0f32;
            for (i, b) in row.chunks_exact(34).enumerate() {
                s += (dot32(&b[2..34], &q[32 * i..32 * i + 32]) as f32) * (h(b, 0) * d[i]);
            }
            s
        }
        (TensorType::Q5_0, QAct::Q8_0 { d, q }) => {
            let mut s = 0f32;
            let mut w = [0i8; 32];
            for (i, b) in row.chunks_exact(22).enumerate() {
                q5_0_unpack(b, &mut w);
                s += (idot(&w, &q[32 * i..32 * i + 32]) as f32) * (h(b, 0) * d[i]);
            }
            s
        }
        (TensorType::Q4K, QAct::Q8K { d, q, bsums }) => {
            let mut s = 0f32;
            for (i, b) in row.chunks_exact(144).enumerate() {
                let (sc, mn) = q4k_scales(&b[4..16]);
                let qs = &b[16..144];
                let qa = &q[QK_K * i..QK_K * (i + 1)];
                let bs = &bsums[16 * i..16 * i + 16];
                let mut sumi = 0i32;
                let mut summ = 0i32;
                for j in 0..4 {
                    let qw = &qs[32 * j..32 * j + 32];
                    let (lo, hi) = (&qa[64 * j..64 * j + 32], &qa[64 * j + 32..64 * j + 64]);
                    let mut a = 0i32;
                    let mut c = 0i32;
                    for l in 0..32 {
                        a += (qw[l] & 0xF) as i32 * lo[l] as i32;
                        c += (qw[l] >> 4) as i32 * hi[l] as i32;
                    }
                    sumi += a * sc[2 * j] as i32 + c * sc[2 * j + 1] as i32;
                }
                for j in 0..8 {
                    summ += mn[j] as i32 * (bs[2 * j] + bs[2 * j + 1]);
                }
                s += h(b, 0) * d[i] * sumi as f32 - h(b, 2) * d[i] * summ as f32;
            }
            s
        }
        (TensorType::Q6K, QAct::Q8K { d, q, .. }) => {
            let mut s = 0f32;
            let mut w = [0i8; 256];
            for (i, b) in row.chunks_exact(210).enumerate() {
                q6k_unpack(b, &mut w);
                let sc = &b[192..208];
                let qa = &q[QK_K * i..QK_K * (i + 1)];
                let mut sumi = 0i32;
                for g in 0..16 {
                    sumi += (sc[g] as i8) as i32 * idot(&w[16 * g..16 * g + 16], &qa[16 * g..16 * g + 16]);
                }
                s += h(b, 208) * d[i] * sumi as f32;
            }
            s
        }
        (ty, QAct::F32(x)) => {
            let mut tmp = vec![0f32; x.len()];
            dequant_row(ty, row, &mut tmp);
            tmp.iter().zip(x).map(|(a, b)| a * b).sum()
        }
        (ty, _) => panic!("vec_dot: activation format does not match {ty:?}"),
    }
}
