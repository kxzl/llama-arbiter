//! Models as data: an architecture is a row in `ARCHS` (which GGUF keys and
//! which block variants it uses). Blocks (attention, gated FFN) are code,
//! shared by every row. Adding a Llama-style model is a new row, not a file.

#![forbid(unsafe_code)]

use engine_core::ops::{self, KvLayer, Matrix};
use gguf::{Gguf, TensorType};

/// One architecture row. Keys are read as `{arch}.{suffix}`.
#[derive(Debug, Clone, Copy)]
pub struct ArchSpec {
    pub name: &'static str,
    /// Q/K/V projections carry a bias (Qwen2).
    pub qkv_bias: bool,
    /// Per-head RMS norm on Q and K before RoPE (Qwen3).
    pub qk_norm: bool,
    /// NEOX rotary (pairs i, i + d/2) vs. normal (pairs 2i, 2i+1).
    pub rope_neox: bool,
}

pub const ARCHS: &[ArchSpec] = &[
    ArchSpec { name: "qwen2", qkv_bias: true, qk_norm: false, rope_neox: true },
    // Rows below are config only: not yet tested end to end.
    ArchSpec { name: "qwen3", qkv_bias: false, qk_norm: true, rope_neox: true },
];

#[derive(Debug, Clone)]
pub struct Config {
    pub spec: ArchSpec,
    pub n_layer: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub vocab: usize,
    pub ctx: usize,
}

#[derive(Debug)]
pub enum LoadError {
    UnknownArch(String),
    MissingKey(String),
    MissingTensor(String),
    BadShape(String),
    UnsupportedType(String, TensorType),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for LoadError {}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, LoadError> {
        let arch = g.get_str("general.architecture").ok_or(LoadError::MissingKey("general.architecture".into()))?;
        let spec = *ARCHS.iter().find(|a| a.name == arch).ok_or_else(|| LoadError::UnknownArch(arch.into()))?;
        let u = |k: &str| -> Result<usize, LoadError> {
            let key = format!("{arch}.{k}");
            g.get_u64(&key).and_then(|v| usize::try_from(v).ok()).ok_or(LoadError::MissingKey(key))
        };
        let f = |k: &str| -> Result<f32, LoadError> {
            let key = format!("{arch}.{k}");
            g.get_f32(&key).ok_or(LoadError::MissingKey(key))
        };
        let d_model = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let n_kv = u("attention.head_count_kv")?;
        if n_head == 0 || n_kv == 0 || n_head % n_kv != 0 || d_model % n_head != 0 {
            return Err(LoadError::BadShape("head counts".into()));
        }
        let head_dim = match g.get_u64(&format!("{arch}.attention.key_length")) {
            Some(v) => v as usize,
            None => d_model / n_head,
        };
        let vocab = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .ok_or(LoadError::MissingKey("tokenizer.ggml.tokens".into()))?;
        Ok(Config {
            spec,
            n_layer: u("block_count")?,
            d_model,
            d_ff: u("feed_forward_length")?,
            n_head,
            n_kv,
            head_dim,
            rope_base: f("rope.freq_base").unwrap_or(10000.0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            vocab,
            ctx: u("context_length")?,
        })
    }
}

/// Attention block: norm, QKV (+bias), optional QK norm, RoPE, KV store,
/// attention, output projection.
pub struct AttnBlock<'a> {
    norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    bias: Option<[Vec<f32>; 3]>,
    qk_norm: Option<[Vec<f32>; 2]>,
}

/// Gated FFN block (SwiGLU): norm, gate and up, silu(gate)*up, down.
pub struct FfnBlock<'a> {
    norm: Vec<f32>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

/// Signature shared by the attention implementations in engine-core.
pub type AttnFn = fn(&[f32], &KvLayer, usize, usize, usize, usize, &mut [f32]);

/// Which attention arithmetic to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMode {
    /// Plain f32 two-pass softmax (the reference).
    Reference,
    /// Emulates llama.cpp's CPU flash-attention rounding (f16 Q and scores).
    GgmlFa,
}

pub struct Model<'a> {
    pub cfg: Config,
    attn_fn: AttnFn,
    embd: Matrix<'a>,
    out_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<(AttnBlock<'a>, FfnBlock<'a>)>,
}

/// The ops the CPU path supports for weight matrices.
const WEIGHT_TYPES: &[TensorType] = &[TensorType::F32, TensorType::F16, TensorType::Q8_0, TensorType::Q5_0, TensorType::Q4K, TensorType::Q6K];

fn vec_f32(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, LoadError> {
    let t = g.tensor(name).ok_or_else(|| LoadError::MissingTensor(name.into()))?;
    if t.n_elements as usize != len {
        return Err(LoadError::BadShape(name.into()));
    }
    let mut v = vec![0f32; len];
    match t.ty {
        TensorType::F32 | TensorType::F16 => engine_core::quant::dequant_row(t.ty, t.data, &mut v),
        ty => return Err(LoadError::UnsupportedType(name.into(), ty)),
    }
    Ok(v)
}

fn mat<'a>(g: &Gguf<'a>, name: &str, rows: usize, cols: usize) -> Result<Matrix<'a>, LoadError> {
    let t = g.tensor(name).ok_or_else(|| LoadError::MissingTensor(name.into()))?;
    if t.dims.len() != 2 || t.dims[0] as usize != cols || t.dims[1] as usize != rows {
        return Err(LoadError::BadShape(format!("{name}: {:?}, want [{cols}, {rows}]", t.dims)));
    }
    if !WEIGHT_TYPES.contains(&t.ty) {
        return Err(LoadError::UnsupportedType(name.into(), t.ty));
    }
    Ok(Matrix::from_tensor(t))
}

impl<'a> Model<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Self, LoadError> {
        let cfg = Config::from_gguf(g)?;
        let (d, hd) = (cfg.d_model, cfg.head_dim);
        let (qd, kvd) = (cfg.n_head * hd, cfg.n_kv * hd);
        let embd = mat(g, "token_embd.weight", cfg.vocab, d)?;
        let output = if g.tensor("output.weight").is_some() { mat(g, "output.weight", cfg.vocab, d)? } else { embd };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let bias = if cfg.spec.qkv_bias {
                Some([vec_f32(g, &p("attn_q.bias"), qd)?, vec_f32(g, &p("attn_k.bias"), kvd)?, vec_f32(g, &p("attn_v.bias"), kvd)?])
            } else {
                None
            };
            let qk_norm = if cfg.spec.qk_norm {
                Some([vec_f32(g, &p("attn_q_norm.weight"), hd)?, vec_f32(g, &p("attn_k_norm.weight"), hd)?])
            } else {
                None
            };
            let attn = AttnBlock {
                norm: vec_f32(g, &p("attn_norm.weight"), d)?,
                q: mat(g, &p("attn_q.weight"), qd, d)?,
                k: mat(g, &p("attn_k.weight"), kvd, d)?,
                v: mat(g, &p("attn_v.weight"), kvd, d)?,
                o: mat(g, &p("attn_output.weight"), d, qd)?,
                bias,
                qk_norm,
            };
            let ffn = FfnBlock {
                norm: vec_f32(g, &p("ffn_norm.weight"), d)?,
                gate: mat(g, &p("ffn_gate.weight"), cfg.d_ff, d)?,
                up: mat(g, &p("ffn_up.weight"), cfg.d_ff, d)?,
                down: mat(g, &p("ffn_down.weight"), d, cfg.d_ff)?,
            };
            layers.push((attn, ffn));
        }
        Ok(Model { attn_fn: ops::attention_ggml_fa, out_norm: vec_f32(g, "output_norm.weight", d)?, embd, output, layers, cfg })
    }

    pub fn set_attention(&mut self, mode: AttnMode) {
        self.attn_fn = match mode {
            AttnMode::Reference => ops::attention,
            AttnMode::GgmlFa => ops::attention_ggml_fa,
        };
    }

    /// All buffers for decoding, allocated once.
    pub fn state(&self, max_pos: usize) -> State {
        let c = &self.cfg;
        let (qd, kvd) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
        State {
            pos: 0,
            kv: (0..c.n_layer).map(|_| KvLayer::new(max_pos, kvd)).collect(),
            x: vec![0.0; c.d_model],
            xn: vec![0.0; c.d_model],
            q: vec![0.0; qd],
            k: vec![0.0; kvd],
            v: vec![0.0; kvd],
            att: vec![0.0; qd],
            tmp: vec![0.0; c.d_model],
            gate: vec![0.0; c.d_ff],
            up: vec![0.0; c.d_ff],
            logits: vec![0.0; c.vocab],
            max_pos,
        }
    }

    /// Run one token at `st.pos`, advance the position, return logits.
    pub fn forward<'s>(&self, st: &'s mut State, token: u32, threads: usize) -> Result<&'s [f32], &'static str> {
        let c = &self.cfg;
        let tok = token as usize;
        if tok >= c.vocab {
            return Err("token id out of range");
        }
        if st.pos >= st.max_pos {
            return Err("context full");
        }
        let pos = st.pos;
        ops::get_row(&self.embd, tok, &mut st.x);
        for (l, (a, f)) in self.layers.iter().enumerate() {
            ops::rmsnorm(&st.x, &a.norm, c.eps, &mut st.xn);
            ops::matvec(&a.q, &st.xn, &mut st.q, threads);
            ops::matvec(&a.k, &st.xn, &mut st.k, threads);
            ops::matvec(&a.v, &st.xn, &mut st.v, threads);
            if let Some([bq, bk, bv]) = &a.bias {
                ops::add_inplace(&mut st.q, bq);
                ops::add_inplace(&mut st.k, bk);
                ops::add_inplace(&mut st.v, bv);
            }
            if let Some([nq, nk]) = &a.qk_norm {
                let mut tmp = vec![0f32; c.head_dim];
                for h in st.q.chunks_exact_mut(c.head_dim) {
                    ops::rmsnorm(h, nq, c.eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                }
                for h in st.k.chunks_exact_mut(c.head_dim) {
                    ops::rmsnorm(h, nk, c.eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                }
            }
            if c.spec.rope_neox {
                ops::rope_neox(&mut st.q, c.head_dim, pos, c.rope_base);
                ops::rope_neox(&mut st.k, c.head_dim, pos, c.rope_base);
            } else {
                return Err("normal rope not in this PoC");
            }
            st.kv[l].store(pos, &st.k, &st.v);
            (self.attn_fn)(&st.q, &st.kv[l], pos, c.n_head, c.n_kv, c.head_dim, &mut st.att);
            ops::matvec(&a.o, &st.att, &mut st.tmp, threads);
            ops::add_inplace(&mut st.x, &st.tmp);

            ops::rmsnorm(&st.x, &f.norm, c.eps, &mut st.xn);
            ops::matvec(&f.gate, &st.xn, &mut st.gate, threads);
            ops::matvec(&f.up, &st.xn, &mut st.up, threads);
            ops::swiglu(&mut st.gate, &st.up);
            ops::matvec(&f.down, &st.gate, &mut st.tmp, threads);
            ops::add_inplace(&mut st.x, &st.tmp);
        }
        ops::rmsnorm(&st.x, &self.out_norm, c.eps, &mut st.xn);
        ops::matvec(&self.output, &st.xn, &mut st.logits, threads);
        st.pos += 1;
        Ok(&st.logits)
    }
}

pub struct State {
    pub pos: usize,
    kv: Vec<KvLayer>,
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    tmp: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
    max_pos: usize,
}

/// Greedy decode: feed `prompt`, then pick argmax `n` times.
pub fn generate_greedy(m: &Model, prompt: &[u32], n: usize, threads: usize) -> Result<Vec<u32>, &'static str> {
    let mut st = m.state(prompt.len() + n);
    let mut last = 0usize;
    for &t in prompt {
        last = ops::argmax(m.forward(&mut st, t, threads)?);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(last as u32);
        if i + 1 < n {
            last = ops::argmax(m.forward(&mut st, last as u32, threads)?);
        }
    }
    Ok(out)
}
