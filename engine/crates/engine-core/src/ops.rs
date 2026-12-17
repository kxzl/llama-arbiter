//! CPU reference ops. Plain loops, f32 (sums in f64 where ggml uses
//! ggml_float), one row at a time. Every op is row-invariant: the result for
//! a row never depends on how many rows are processed together.

use crate::f16::{f16_to_f32, f32_to_f16};
use crate::quant::{act_kind, dequant_row, quantize_act, vec_dot};
use gguf::TensorType;

/// A 2-D weight matrix view [rows, cols] over validated GGUF bytes.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub ty: TensorType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub data: &'a [u8],
}

impl<'a> Matrix<'a> {
    pub fn from_tensor(t: &gguf::Tensor<'a>) -> Self {
        Self { ty: t.ty, rows: t.rows() as usize, cols: t.dims[0] as usize, row_bytes: t.row_bytes(), data: t.data }
    }
    pub fn row(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }
}

/// get_rows: dequantize one row (embedding lookup).
pub fn get_row(m: &Matrix, r: usize, out: &mut [f32]) {
    dequant_row(m.ty, m.row(r), out);
}

/// Reference matvec: dequantize each row to f32, dot in f32. Slow, simple,
/// the oracle the fast paths are tested against.
pub fn matvec_ref(m: &Matrix, x: &[f32], y: &mut [f32]) {
    let mut w = vec![0f32; m.cols];
    for (r, yr) in y.iter_mut().enumerate().take(m.rows) {
        dequant_row(m.ty, m.row(r), &mut w);
        *yr = w.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

/// ggml-compatible matvec: quantize x to the weight's activation format,
/// then integer dot products per block. Rows split over `threads`.
pub fn matvec(m: &Matrix, x: &[f32], y: &mut [f32], threads: usize) {
    let act = quantize_act(act_kind(m.ty), x);
    let y = &mut y[..m.rows];
    if threads <= 1 || m.rows < 64 {
        for (r, yr) in y.iter_mut().enumerate() {
            *yr = vec_dot(m.ty, m.row(r), &act);
        }
        return;
    }
    let chunk = m.rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (c, ys) in y.chunks_mut(chunk).enumerate() {
            let act = &act;
            s.spawn(move || {
                for (i, yr) in ys.iter_mut().enumerate() {
                    *yr = vec_dot(m.ty, m.row(c * chunk + i), act);
                }
            });
        }
    });
}

/// RMS norm then elementwise weight (ggml rms_norm + mul).
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let sum: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * scale * g;
    }
}

pub fn add_inplace(x: &mut [f32], b: &[f32]) {
    for (a, &v) in x.iter_mut().zip(b) {
        *a += v;
    }
}

/// NEOX-style rotary embedding on each head of `x` (heads * head_dim),
/// the pair (i, i + head_dim/2). theta is built by repeated multiplication
/// in f32, as ggml's rope cache does.
pub fn rope_neox(x: &mut [f32], head_dim: usize, pos: usize, base: f32) {
    let half = head_dim / 2;
    let theta_scale = base.powf(-2.0 / head_dim as f32);
    let mut cs = vec![(0f32, 0f32); half];
    let mut theta = pos as f32;
    for c in cs.iter_mut() {
        *c = (theta.cos(), theta.sin());
        theta *= theta_scale;
    }
    for h in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (a, b) = (h[i], h[i + half]);
            h[i] = a * c - b * s;
            h[i + half] = a * s + b * c;
        }
    }
}

/// SwiGLU: silu(gate) * up, in place into gate.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut sum = 0f64;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v as f64;
    }
    let inv = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

/// KV cache for one layer, f16 like llama.cpp's default. Layout
/// [pos][kv_head][head_dim].
pub struct KvLayer {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub width: usize,
}

impl KvLayer {
    pub fn new(max_pos: usize, width: usize) -> Self {
        Self { k: vec![0; max_pos * width], v: vec![0; max_pos * width], width }
    }
    pub fn store(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let w = self.width;
        for (d, &s) in self.k[pos * w..(pos + 1) * w].iter_mut().zip(k) {
            *d = f32_to_f16(s);
        }
        for (d, &s) in self.v[pos * w..(pos + 1) * w].iter_mut().zip(v) {
            *d = f32_to_f16(s);
        }
    }
}

/// Causal single-query attention with grouped KV heads over positions
/// 0..=pos. q: n_head * head_dim. out: same shape.
pub fn attention(q: &[f32], kv: &KvLayer, pos: usize, n_head: usize, n_kv: usize, head_dim: usize, out: &mut [f32]) {
    let group = n_head / n_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut att = vec![0f32; pos + 1];
    for h in 0..n_head {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let kh = h / group;
        for (t, a) in att.iter_mut().enumerate() {
            let k = &kv.k[t * kv.width + kh * head_dim..][..head_dim];
            let mut s = 0f32;
            for (x, &y) in qh.iter().zip(k) {
                s += x * f16_to_f32(y);
            }
            *a = s * scale;
        }
        softmax(&mut att);
        let o = &mut out[h * head_dim..(h + 1) * head_dim];
        o.fill(0.0);
        for (t, &a) in att.iter().enumerate() {
            let v = &kv.v[t * kv.width + kh * head_dim..][..head_dim];
            for (x, &y) in o.iter_mut().zip(v) {
                *x += a * f16_to_f32(y);
            }
        }
    }
}

/// f16 fused multiply-add: round_f16(acc + x*y), one rounding.
#[inline]
fn fma_f16(acc: u16, x: u16, y: u16) -> u16 {
    let r = f16_to_f32(acc) as f64 + f16_to_f32(x) as f64 * f16_to_f32(y) as f64;
    f32_to_f16(r as f32)
}

#[inline]
fn add_f16(a: u16, b: u16) -> u16 {
    f32_to_f16(f16_to_f32(a) + f16_to_f32(b))
}

/// Dot product with the summation order and f16 accumulators of ggml's
/// NEON `ggml_vec_dot_f16` (4 registers of 8 f16 lanes, step 32).
pub fn dot_f16_neon_order(x: &[u16], y: &[u16]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let mut sum = [[0u16; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, s) in sum.iter_mut().enumerate() {
            for (l, a) in s.iter_mut().enumerate() {
                let k = i + 8 * j + l;
                *a = fma_f16(*a, x[k], y[k]);
            }
        }
    }
    for l in 0..8 {
        sum[0][l] = add_f16(sum[0][l], sum[2][l]);
        sum[1][l] = add_f16(sum[1][l], sum[3][l]);
    }
    for l in 0..8 {
        sum[0][l] = add_f16(sum[0][l], sum[1][l]);
    }
    let t: Vec<f32> = (0..4).map(|l| f16_to_f32(sum[0][l]) + f16_to_f32(sum[0][l + 4])).collect();
    let mut s = ((t[0] + t[1]) + (t[2] + t[3])) as f64;
    for k in np..n {
        s += (f16_to_f32(x[k]) * f16_to_f32(y[k])) as f64;
    }
    s as f32
}

/// Attention the way ggml's CPU flash-attention path computes it: Q rounded
/// to f16, f16 dot for scores, online softmax in f32, V accumulated in f32
/// with fused multiply-add. Not faster than `attention`; it exists so the PoC
/// can be compared token for token with llama.cpp (which runs this path by
/// default). Same signature as `attention`.
pub fn attention_ggml_fa(q: &[f32], kv: &KvLayer, pos: usize, n_head: usize, n_kv: usize, head_dim: usize, out: &mut [f32]) {
    let group = n_head / n_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut q16 = vec![0u16; head_dim];
    for h in 0..n_head {
        for (d, &s) in q16.iter_mut().zip(&q[h * head_dim..(h + 1) * head_dim]) {
            *d = f32_to_f16(s);
        }
        let kh = h / group;
        let o = &mut out[h * head_dim..(h + 1) * head_dim];
        o.fill(0.0);
        let (mut m, mut sum) = (f32::NEG_INFINITY, 0f32);
        for t in 0..=pos {
            let k = &kv.k[t * kv.width + kh * head_dim..][..head_dim];
            let s = dot_f16_neon_order(k, &q16) * scale;
            let (mut ms, mut vs) = (1f32, 1f32);
            if s > m {
                let old = m;
                m = s;
                ms = (old - m).exp();
                for x in o.iter_mut() {
                    *x *= ms;
                }
            } else {
                vs = (s - m).exp();
            }
            let v = &kv.v[t * kv.width + kh * head_dim..][..head_dim];
            for (x, &y) in o.iter_mut().zip(v) {
                *x = f16_to_f32(y).mul_add(vs, *x);
            }
            sum = sum * ms + vs;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        for x in o.iter_mut() {
            *x *= inv;
        }
    }
}
