//! Q4_K x Q8_K kernels (ggml layouts, super-blocks of 256). Output layout: out[mi * n + row].
use crate::*;
use core::arch::aarch64::*;

pub struct W {
    pub n: usize,
    pub nb: usize,
    pub data: Vec<BlockQ4K>,
}
pub struct A {
    pub m: usize,
    pub nb: usize,
    pub data: Vec<BlockQ8K>,
}
impl W {
    pub fn bytes(&self) -> usize {
        self.data.len() * 144
    }
}

const KMASK1: u32 = 0x3f3f_3f3f;
const KMASK2: u32 = 0x0f0f_0f0f;
const KMASK3: u32 = 0x0303_0303;

/// Unpack the 12 scale bytes into 8 sub-block scales and 8 sub-block mins (as in ggml).
#[inline(always)]
unsafe fn unpack(sc: &[u8; 12]) -> ([u8; 8], int16x8_t) {
    let mut u = [0u32; 3];
    core::ptr::copy_nonoverlapping(sc.as_ptr(), u.as_mut_ptr() as *mut u8, 12);
    let m0 = u[1] & KMASK1;
    let m1 = ((u[2] >> 4) & KMASK2) | (((u[1] >> 6) & KMASK3) << 4);
    let s1 = (u[2] & KMASK2) | (((u[0] >> 6) & KMASK3) << 4);
    let s0 = u[0] & KMASK1;
    let mut mb = [0u8; 8];
    mb[..4].copy_from_slice(&m0.to_le_bytes());
    mb[4..].copy_from_slice(&m1.to_le_bytes());
    let mut sb = [0u8; 8];
    sb[..4].copy_from_slice(&s0.to_le_bytes());
    sb[4..].copy_from_slice(&s1.to_le_bytes());
    (sb, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mb.as_ptr()))))
}

#[inline(always)]
unsafe fn min_dot(y: *const BlockQ8K, mins: int16x8_t) -> i32 {
    let q8sums = vpaddq_s16(vld1q_s16((*y).bsums.as_ptr()), vld1q_s16((*y).bsums.as_ptr().add(8)));
    let prod = vaddq_s32(
        vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
        vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
    );
    vaddvq_s32(prod)
}

/// ggml `ggml_vec_dot_q4_K_q8_K` dotprod body: per super-block 8 horizontal int reductions,
/// scalar f32 running sum, `sumf -= dmin*mins_dot; sumf += d*dot`.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_single(x: *const BlockQ4K, y: *const BlockQ8K, nb: usize) -> f32 {
    let m4b = vdupq_n_u8(0xf);
    let z = vdupq_n_s32(0);
    let mut sumf = 0f32;
    for i in 0..nb {
        let xi = x.add(i);
        let yi = y.add(i);
        let d = (*yi).d * f16_to_f32_hw(&(*xi).d);
        let dmin = (*yi).d * f16_to_f32_hw(&(*xi).dmin);
        let (sc, mins) = unpack(&(*xi).scales);
        sumf -= dmin * min_dot(yi, mins) as f32;
        let mut q4 = (*xi).qs.as_ptr();
        let mut q8 = (*yi).qs.as_ptr();
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        for j in 0..4 {
            let b0 = vld1q_u8(q4);
            let b1 = vld1q_u8(q4.add(16));
            q4 = q4.add(32);
            let y0 = vld1q_s8(q8);
            let y1 = vld1q_s8(q8.add(16));
            q8 = q8.add(32);
            let l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
            let l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
            let p1 = vdotq_s32(vdotq_s32(z, l0, y0), l1, y1);
            sumi1 += vaddvq_s32(p1) * sc[2 * j] as i32;
            let y2 = vld1q_s8(q8);
            let y3 = vld1q_s8(q8.add(16));
            q8 = q8.add(32);
            let h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0));
            let h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1));
            let p2 = vdotq_s32(vdotq_s32(z, h0, y2), h1, y3);
            sumi2 += vaddvq_s32(p2) * sc[2 * j + 1] as i32;
        }
        sumf += d * (sumi1 + sumi2) as f32;
    }
    sumf
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_single(w: *const BlockQ4K, nb: usize, lo: usize, hi: usize, act: *const BlockQ8K, out: *mut f32) {
    for r in lo..hi {
        *out.add(r) = dot_single(w.add(r * nb), act, nb);
    }
}

/// Weight unpack shared across M rows; per row the ggml op sequence (8 horizontal reductions).
#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_inv<const M: usize>(w: *const BlockQ4K, nb: usize, lo: usize, hi: usize, act: *const BlockQ8K, out: *mut f32, n: usize) {
    let m4b = vdupq_n_u8(0xf);
    let z = vdupq_n_s32(0);
    for r in lo..hi {
        let x = w.add(r * nb);
        let mut sumf = [0f32; M];
        for i in 0..nb {
            let xi = x.add(i);
            let dw = f16_to_f32_hw(&(*xi).d);
            let dminw = f16_to_f32_hw(&(*xi).dmin);
            let (sc, mins) = unpack(&(*xi).scales);
            let mut sumi1 = [0i32; M];
            let mut sumi2 = [0i32; M];
            let q4 = (*xi).qs.as_ptr();
            for j in 0..4 {
                let b0 = vld1q_u8(q4.add(32 * j));
                let b1 = vld1q_u8(q4.add(32 * j + 16));
                let l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                let l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                let h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0));
                let h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1));
                for m in 0..M {
                    let q8 = (*act.add(m * nb + i)).qs.as_ptr().add(64 * j);
                    let y0 = vld1q_s8(q8);
                    let y1 = vld1q_s8(q8.add(16));
                    let y2 = vld1q_s8(q8.add(32));
                    let y3 = vld1q_s8(q8.add(48));
                    let p1 = vdotq_s32(vdotq_s32(z, l0, y0), l1, y1);
                    sumi1[m] += vaddvq_s32(p1) * sc[2 * j] as i32;
                    let p2 = vdotq_s32(vdotq_s32(z, h0, y2), h1, y3);
                    sumi2[m] += vaddvq_s32(p2) * sc[2 * j + 1] as i32;
                }
            }
            for m in 0..M {
                let yi = act.add(m * nb + i);
                let d = (*yi).d * dw;
                let dmin = (*yi).d * dminw;
                sumf[m] -= dmin * min_dot(yi, mins) as f32;
                sumf[m] += d * (sumi1[m] + sumi2[m]) as f32;
            }
        }
        for m in 0..M {
            *out.add(m * n + r) = sumf[m];
        }
    }
}

/// Same float op sequence as `dot_single` (hence the same bits), but the integer part is
/// reduced once per super-block: sum_j scale_j * dot_j is accumulated in an int32x4 and
/// reduced with a single `vaddvq`. Integer addition is exact, so this only saves instructions.
#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_inv_opt<const M: usize>(w: *const BlockQ4K, nb: usize, lo: usize, hi: usize, act: *const BlockQ8K, out: *mut f32, n: usize) {
    let m4b = vdupq_n_u8(0xf);
    let z = vdupq_n_s32(0);
    for r in lo..hi {
        let x = w.add(r * nb);
        let mut sumf = [0f32; M];
        for i in 0..nb {
            let xi = x.add(i);
            let dw = f16_to_f32_hw(&(*xi).d);
            let dminw = f16_to_f32_hw(&(*xi).dmin);
            let (sc, mins) = unpack(&(*xi).scales);
            let mut acc = [z; M];
            let q4 = (*xi).qs.as_ptr();
            for j in 0..4 {
                let b0 = vld1q_u8(q4.add(32 * j));
                let b1 = vld1q_u8(q4.add(32 * j + 16));
                let l0 = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                let l1 = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                let h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0));
                let h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1));
                for m in 0..M {
                    let q8 = (*act.add(m * nb + i)).qs.as_ptr().add(64 * j);
                    let y0 = vld1q_s8(q8);
                    let y1 = vld1q_s8(q8.add(16));
                    let y2 = vld1q_s8(q8.add(32));
                    let y3 = vld1q_s8(q8.add(48));
                    let p1 = vdotq_s32(vdotq_s32(z, l0, y0), l1, y1);
                    let p2 = vdotq_s32(vdotq_s32(z, h0, y2), h1, y3);
                    acc[m] = vmlaq_n_s32(acc[m], p1, sc[2 * j] as i32);
                    acc[m] = vmlaq_n_s32(acc[m], p2, sc[2 * j + 1] as i32);
                }
            }
            for m in 0..M {
                let yi = act.add(m * nb + i);
                let d = (*yi).d * dw;
                let dmin = (*yi).d * dminw;
                sumf[m] -= dmin * min_dot(yi, mins) as f32;
                sumf[m] += d * vaddvq_s32(acc[m]) as f32;
            }
        }
        for m in 0..M {
            *out.add(m * n + r) = sumf[m];
        }
    }
}

/// Fast batched kernel: R weight rows x M activation rows per tile (weight unpack shared by
/// all M, activation loads shared by all R rows). Integer sums stay in int32x4 lanes and are
/// converted and fused into per-(row, m) f32x4 lane accumulators once per super-block; the
/// only horizontal reduction is one `vaddvq_f32` at the end of the row. Different float order
/// from `dot_single` (lane-wise, fused).
#[target_feature(enable = "neon,dotprod")]
unsafe fn tile_fast<const R: usize, const M: usize>(w: *const BlockQ4K, nb: usize, r0: usize, act: *const BlockQ8K, out: *mut f32, n: usize) {
    let m4b = vdupq_n_u8(0xf);
    let z = vdupq_n_s32(0);
    let mut facc = [[vdupq_n_f32(0.0); M]; R];
    for i in 0..nb {
        let mut dw = [0f32; R];
        let mut dminw = [0f32; R];
        let mut sc = [[0u8; 8]; R];
        let mut mins = [vdupq_n_s16(0); R];
        for r in 0..R {
            let xi = w.add((r0 + r) * nb + i);
            dw[r] = f16_to_f32_hw(&(*xi).d);
            dminw[r] = f16_to_f32_hw(&(*xi).dmin);
            let (s, mn) = unpack(&(*xi).scales);
            sc[r] = s;
            mins[r] = mn;
        }
        let mut acc = [[z; M]; R];
        for j in 0..4 {
            let mut lo0 = [vdupq_n_s8(0); R];
            let mut lo1 = [vdupq_n_s8(0); R];
            let mut hi0 = [vdupq_n_s8(0); R];
            let mut hi1 = [vdupq_n_s8(0); R];
            for r in 0..R {
                let q4 = (*w.add((r0 + r) * nb + i)).qs.as_ptr().add(32 * j);
                let b0 = vld1q_u8(q4);
                let b1 = vld1q_u8(q4.add(16));
                lo0[r] = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                lo1[r] = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                hi0[r] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0));
                hi1[r] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1));
            }
            for m in 0..M {
                let q8 = (*act.add(m * nb + i)).qs.as_ptr().add(64 * j);
                let y0 = vld1q_s8(q8);
                let y1 = vld1q_s8(q8.add(16));
                let y2 = vld1q_s8(q8.add(32));
                let y3 = vld1q_s8(q8.add(48));
                for r in 0..R {
                    let p1 = vdotq_s32(vdotq_s32(z, lo0[r], y0), lo1[r], y1);
                    let p2 = vdotq_s32(vdotq_s32(z, hi0[r], y2), hi1[r], y3);
                    acc[r][m] = vmlaq_n_s32(acc[r][m], p1, sc[r][2 * j] as i32);
                    acc[r][m] = vmlaq_n_s32(acc[r][m], p2, sc[r][2 * j + 1] as i32);
                }
            }
        }
        for m in 0..M {
            let yi = act.add(m * nb + i);
            let ya = (*yi).d;
            let bs = vpaddq_s16(vld1q_s16((*yi).bsums.as_ptr()), vld1q_s16((*yi).bsums.as_ptr().add(8)));
            for r in 0..R {
                let prod = vaddq_s32(
                    vmull_s16(vget_low_s16(bs), vget_low_s16(mins[r])),
                    vmull_s16(vget_high_s16(bs), vget_high_s16(mins[r])),
                );
                facc[r][m] = vfmaq_n_f32(facc[r][m], vcvtq_f32_s32(acc[r][m]), ya * dw[r]);
                facc[r][m] = vfmaq_n_f32(facc[r][m], vcvtq_f32_s32(prod), -(ya * dminw[r]));
            }
        }
    }
    for r in 0..R {
        for m in 0..M {
            *out.add(m * n + r0 + r) = vaddvq_f32(facc[r][m]);
        }
    }
}

/// Tile rows per M for the Fast kernel (register pressure: R*M accumulator pairs).
const fn fast_rows(m: usize) -> usize {
    if m <= 4 { 2 } else { 1 }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_fast<const M: usize>(w: *const BlockQ4K, nb: usize, lo: usize, hi: usize, act: *const BlockQ8K, out: *mut f32, n: usize) {
    let mut r = lo;
    if fast_rows(M) == 2 {
        while r + 2 <= hi {
            tile_fast::<2, M>(w, nb, r, act, out, n);
            r += 2;
        }
    }
    while r < hi {
        tile_fast::<1, M>(w, nb, r, act, out, n);
        r += 1;
    }
}

macro_rules! dispatch_m {
    ($m:expr, $f:ident($($a:expr),*)) => {
        match $m {
            1 => $f::<1>($($a),*), 2 => $f::<2>($($a),*), 3 => $f::<3>($($a),*), 4 => $f::<4>($($a),*),
            5 => $f::<5>($($a),*), 6 => $f::<6>($($a),*), 7 => $f::<7>($($a),*), 8 => $f::<8>($($a),*),
            _ => panic!("M must be 1..=8"),
        }
    };
}

pub fn matmul(kind: Kind, w: &W, a: &A, out: &mut [f32], pool: Option<&Pool>) {
    let n = w.n;
    let nb = w.nb;
    assert_eq!(a.nb, nb);
    assert_eq!(out.len(), a.m * n);
    let outp = SendPtr(out.as_mut_ptr());
    let wps = SendPtr(w.data.as_ptr() as *mut BlockQ4K);
    let aps = SendPtr(a.data.as_ptr() as *mut BlockQ8K);
    let m = a.m;
    match kind {
        Kind::Single => {
            for mi in 0..m {
                par(pool, &|t, nt| {
                    let wp: *const _ = wps.get(); let ap: *const _ = aps.get();
                    let (lo, hi) = split_rows(n, nt, t);
                    unsafe { rows_single(wp, nb, lo, hi, ap.add(mi * nb), outp.get().add(mi * n)) }
                });
            }
        }
        Kind::Inv => par(pool, &|t, nt| {
            let wp: *const _ = wps.get(); let ap: *const _ = aps.get();
            let (lo, hi) = split_rows(n, nt, t);
            unsafe { dispatch_m!(m, rows_inv(wp, nb, lo, hi, ap, outp.get(), n)) }
        }),
        Kind::InvOpt => par(pool, &|t, nt| {
            let wp: *const _ = wps.get(); let ap: *const _ = aps.get();
            let (lo, hi) = split_rows(n, nt, t);
            unsafe { dispatch_m!(m, rows_inv_opt(wp, nb, lo, hi, ap, outp.get(), n)) }
        }),
        Kind::Fast => par(pool, &|t, nt| {
            let wp: *const _ = wps.get(); let ap: *const _ = aps.get();
            let (lo, hi) = split_rows(n, nt, t);
            unsafe { dispatch_m!(m, rows_fast(wp, nb, lo, hi, ap, outp.get(), n)) }
        }),
    }
}
