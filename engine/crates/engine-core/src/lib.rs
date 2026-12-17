//! Op set and CPU reference ops.
//!
//! The engine's closed op set is listed in `Op`. Each op has a plain Rust
//! reference in `ops`. Fast kernels (SIMD, Metal, CUDA, ...) are overrides
//! that must match the reference within a stated tolerance, and must give
//! the same bits for a row whatever the batch size (row-invariance).
//! This PoC implements the ops Qwen2 dense needs; the rest are listed so
//! the design is visible in code.

#![forbid(unsafe_code)]
// Block loops read clearer with chunks_exact than as_chunks here.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod f16;
pub mod ops;
pub mod quant;

/// The closed op set (design.md section 3). `implemented` marks the ones the
/// CPU reference covers in this PoC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    GetRows,
    MatVec,
    MatMul,
    RmsNorm,
    LayerNorm,
    Add,
    Mul,
    Scale,
    RopeNeox,
    RopeNorm,
    Softmax,
    Silu,
    Gelu,
    SwiGlu,
    Attention,
    KvStore,
    TopK,
    MoeGate,
    MoeMatVec,
    SsmConv,
    SsmScan,
    Argmax,
    Sample,
    Copy,
    Concat,
}

impl Op {
    pub fn implemented(self) -> bool {
        use Op::*;
        matches!(self, GetRows | MatVec | RmsNorm | Add | RopeNeox | Softmax | SwiGlu | Attention | KvStore | Argmax)
    }
}

#[cfg(test)]
mod tests;
