//! Row-invariance cost study on CPU (aarch64 NEON + dotprod).
//! Weight formats: ggml Q8_0 (activations Q8_0) and Q4_K (activations Q8_K).
//! Kernels per format: `Single` (ggml-structured M=1 matvec), `Inv` (one pass over the
//! weights serving M rows with exactly the per-row op sequence of `Single`), `Fast`
//! (batched, free to change the float accumulation order).
use core::arch::asm;

pub mod data;
pub mod pool;
pub mod q4_k;
pub mod q8_0;
pub mod refs;

pub use pool::Pool;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16, // f16 bits
    pub qs: [i8; 32],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}
const _: () = assert!(core::mem::size_of::<BlockQ8_0>() == 34);
const _: () = assert!(core::mem::size_of::<BlockQ4K>() == 144);
const _: () = assert!(core::mem::size_of::<BlockQ8K>() == 292);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// ggml-structured M=1 kernel, run M times.
    Single,
    /// one weight pass for all M rows, per-row op sequence identical to Single.
    Inv,
    /// (Q4_K only) like Inv, but integer part reduced once per super-block. Integer sums are
    /// exact, so the bits equal Single's; only the float op sequence must match.
    InvOpt,
    /// batched, no constraint on float accumulation order.
    Fast,
}

/// Hardware f16 -> f32 (`ldr h; fcvt s, h`), same as clang's `__fp16` path.
#[inline(always)]
pub unsafe fn f16_to_f32_hw(p: *const u16) -> f32 {
    let r: f32;
    asm!("ldr {t:h}, [{p}]", "fcvt {o:s}, {t:h}",
         p = in(reg) p, t = out(vreg) _, o = lateout(vreg) r,
         options(pure, readonly, nostack, preserves_flags));
    r
}

/// f16 bits -> f32 in software (reference code and tests only).
pub fn f16_to_f32_soft(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    let v = if exp == 0 {
        man as f32 * (2.0f32).powi(-24)
    } else {
        (1.0 + man as f32 / 1024.0) * (2.0f32).powi(exp - 15)
    };
    if sign == 1 { -v } else { v }
}

/// f32 -> f16 bits, round to nearest even, normal range only (used for random scales).
pub fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..=30).contains(&exp));
    let mant = b & 0x7f_ffff;
    let mut half = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    sign | half as u16
}

/// Raw pointer wrapper so closures can be Sync; always go through `.get()`.
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    pub fn get(&self) -> *mut T {
        self.0
    }
}

/// Split `n` output rows over `nt` threads on multiples of 4 rows (rows only, never K).
pub fn split_rows(n: usize, nt: usize, t: usize) -> (usize, usize) {
    let g = 4usize;
    let units = n.div_ceil(g);
    let lo = (units * t / nt) * g;
    let hi = ((units * (t + 1) / nt) * g).min(n);
    (lo.min(n), hi)
}

/// Run `f(thread_idx, n_threads)` on the pool, or inline when there is no pool.
pub fn par(pool: Option<&Pool>, f: &(dyn Fn(usize, usize) + Sync)) {
    match pool {
        Some(p) if p.threads() > 1 => {
            let nt = p.threads();
            p.run(&|t| f(t, nt));
        }
        _ => f(0, 1),
    }
}

/// Software prefetch of a streaming line (prfm pldl1strm). Used by the 4-stream Fast kernel.
#[inline(always)]
pub unsafe fn prefetch_stream<T>(p: *const T) {
    asm!("prfm pldl1strm, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly));
}
