//! Q8_0 x Q8_0 kernels. Weight matrix: n rows, nb blocks (of 32) per row. Activations: m rows.
//! Output layout: out[mi * n + row].
use crate::*;
use core::arch::aarch64::*;

pub struct W {
    pub n: usize,
    pub nb: usize,
    pub data: Vec<BlockQ8_0>,
}
pub struct A {
    pub m: usize,
    pub nb: usize,
    pub data: Vec<BlockQ8_0>,
}
impl W {
    pub fn bytes(&self) -> usize {
        self.data.len() * 34
    }
}

/// ggml `ggml_vec_dot_q8_0_q8_0` NEON body (nrc = 1): two blocks per iteration, two f32x4
/// accumulators with lane-wise fused multiply-add, horizontal add at the end, scalar tail.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_single(x: *const BlockQ8_0, y: *const BlockQ8_0, nb: usize) -> f32 {
    let mut s0 = vdupq_n_f32(0.0);
    let mut s1 = vdupq_n_f32(0.0);
    let z = vdupq_n_s32(0);
    let mut ib = 0usize;
    while ib + 1 < nb {
        let x0 = x.add(ib);
        let x1 = x.add(ib + 1);
        let y0 = y.add(ib);
        let y1 = y.add(ib + 1);
        let x0_0 = vld1q_s8((*x0).qs.as_ptr());
        let x0_1 = vld1q_s8((*x0).qs.as_ptr().add(16));
        let x1_0 = vld1q_s8((*x1).qs.as_ptr());
        let x1_1 = vld1q_s8((*x1).qs.as_ptr().add(16));
        let y0_0 = vld1q_s8((*y0).qs.as_ptr());
        let y0_1 = vld1q_s8((*y0).qs.as_ptr().add(16));
        let y1_0 = vld1q_s8((*y1).qs.as_ptr());
        let y1_1 = vld1q_s8((*y1).qs.as_ptr().add(16));
        let p0 = vaddq_s32(vdotq_s32(z, x0_0, y0_0), vdotq_s32(z, x0_1, y0_1));
        let p1 = vaddq_s32(vdotq_s32(z, x1_0, y1_0), vdotq_s32(z, x1_1, y1_1));
        s0 = vfmaq_n_f32(s0, vcvtq_f32_s32(p0), f16_to_f32_hw(&(*x0).d) * f16_to_f32_hw(&(*y0).d));
        s1 = vfmaq_n_f32(s1, vcvtq_f32_s32(p1), f16_to_f32_hw(&(*x1).d) * f16_to_f32_hw(&(*y1).d));
        ib += 2;
    }
    let mut sumf = vaddvq_f32(s0) + vaddvq_f32(s1);
    while ib < nb {
        sumf += tail_block(x.add(ib), y.add(ib));
        ib += 1;
    }
    sumf
}

#[inline(always)]
unsafe fn tail_block(xb: *const BlockQ8_0, yb: *const BlockQ8_0) -> f32 {
    let mut s = 0i32;
    for j in 0..32 {
        s += (*xb).qs[j] as i32 * (*yb).qs[j] as i32;
    }
    s as f32 * (f16_to_f32_hw(&(*xb).d) * f16_to_f32_hw(&(*yb).d))
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_single(w: *const BlockQ8_0, nb: usize, lo: usize, hi: usize, act: *const BlockQ8_0, out: *mut f32) {
    for r in lo..hi {
        *out.add(r) = dot_single(w.add(r * nb), act, nb);
    }
}

/// One pass over each weight row; the weight block is loaded once and used for M activation
/// rows. For every activation row the operation sequence is exactly `dot_single`'s.
#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_inv<const M: usize>(w: *const BlockQ8_0, nb: usize, lo: usize, hi: usize, act: *const BlockQ8_0, out: *mut f32, n: usize) {
    let z = vdupq_n_s32(0);
    for r in lo..hi {
        let x = w.add(r * nb);
        let mut s0 = [vdupq_n_f32(0.0); M];
        let mut s1 = [vdupq_n_f32(0.0); M];
        let mut ib = 0usize;
        while ib + 1 < nb {
            let x0 = x.add(ib);
            let x1 = x.add(ib + 1);
            let x0_0 = vld1q_s8((*x0).qs.as_ptr());
            let x0_1 = vld1q_s8((*x0).qs.as_ptr().add(16));
            let x1_0 = vld1q_s8((*x1).qs.as_ptr());
            let x1_1 = vld1q_s8((*x1).qs.as_ptr().add(16));
            let dx0 = f16_to_f32_hw(&(*x0).d);
            let dx1 = f16_to_f32_hw(&(*x1).d);
            for m in 0..M {
                let y0 = act.add(m * nb + ib);
                let y1 = y0.add(1);
                let y0_0 = vld1q_s8((*y0).qs.as_ptr());
                let y0_1 = vld1q_s8((*y0).qs.as_ptr().add(16));
                let y1_0 = vld1q_s8((*y1).qs.as_ptr());
                let y1_1 = vld1q_s8((*y1).qs.as_ptr().add(16));
                let p0 = vaddq_s32(vdotq_s32(z, x0_0, y0_0), vdotq_s32(z, x0_1, y0_1));
                let p1 = vaddq_s32(vdotq_s32(z, x1_0, y1_0), vdotq_s32(z, x1_1, y1_1));
                s0[m] = vfmaq_n_f32(s0[m], vcvtq_f32_s32(p0), dx0 * f16_to_f32_hw(&(*y0).d));
                s1[m] = vfmaq_n_f32(s1[m], vcvtq_f32_s32(p1), dx1 * f16_to_f32_hw(&(*y1).d));
            }
            ib += 2;
        }
        for m in 0..M {
            let mut sumf = vaddvq_f32(s0[m]) + vaddvq_f32(s1[m]);
            let mut j = ib;
            while j < nb {
                sumf += tail_block(x.add(j), act.add(m * nb + j));
                j += 1;
            }
            *out.add(m * n + r) = sumf;
        }
    }
}

const PF_BLOCKS: usize = 16;

/// Fast batched kernel: R weight rows x M activation rows per tile. Integer dot products are
/// exact, so they are reduced across lanes first (vpaddq tree, the R rows end up in lanes),
/// then one f32 FMA per (block, m) into a per-(rows, m) accumulator. Different float order
/// from `dot_single`. The float op sequence per row does not depend on R or M.
#[target_feature(enable = "neon,dotprod")]
unsafe fn tile_fast<const R: usize, const M: usize>(w: *const BlockQ8_0, nb: usize, r0: usize, act: *const BlockQ8_0, out: *mut f32, n: usize) {
    let z = vdupq_n_s32(0);
    let mut acc = [vdupq_n_f32(0.0); M];
    for ib in 0..nb {
        let mut wl = [vdupq_n_s8(0); R];
        let mut wh = [vdupq_n_s8(0); R];
        let mut dwv = vdupq_n_f32(0.0);
        for r in 0..R {
            let a = w.add((r0 + r) * nb + ib);
            if ib & 3 == 0 {
                prefetch_stream(a.add(PF_BLOCKS));
            }
            wl[r] = vld1q_s8((*a).qs.as_ptr());
            wh[r] = vld1q_s8((*a).qs.as_ptr().add(16));
            let d = f16_to_f32_hw(&(*a).d);
            dwv = match r {
                0 => vsetq_lane_f32::<0>(d, dwv),
                1 => vsetq_lane_f32::<1>(d, dwv),
                2 => vsetq_lane_f32::<2>(d, dwv),
                _ => vsetq_lane_f32::<3>(d, dwv),
            };
        }
        for m in 0..M {
            let y = act.add(m * nb + ib);
            let yl = vld1q_s8((*y).qs.as_ptr());
            let yh = vld1q_s8((*y).qs.as_ptr().add(16));
            let mut p = [z; R];
            for r in 0..R {
                p[r] = vdotq_s32(vdotq_s32(z, wl[r], yl), wh[r], yh);
            }
            let s = match R {
                1 => vdupq_n_s32(vaddvq_s32(p[0])),
                2 => vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[0], p[1])),
                _ => vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[R - 2], p[R - 1])),
            };
            let da = f16_to_f32_hw(&(*y).d);
            acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(s), vmulq_n_f32(dwv, da));
        }
    }
    for m in 0..M {
        match R {
            1 => *out.add(m * n + r0) = vgetq_lane_f32::<0>(acc[m]),
            2 => {
                *out.add(m * n + r0) = vgetq_lane_f32::<0>(acc[m]);
                *out.add(m * n + r0 + 1) = vgetq_lane_f32::<1>(acc[m]);
            }
            _ => vst1q_f32(out.add(m * n + r0), acc[m]),
        }
    }
}

/// Rows per tile of the Fast kernel, chosen per M from cold-DRAM measurements on M2:
/// 2 rows for M <= 5, 4 rows above (4 weight streams hurt at small M, help once M amortizes).
const fn fast_r(m: usize) -> usize {
    if m <= 5 { 2 } else { 4 }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn rows_fast<const M: usize>(w: *const BlockQ8_0, nb: usize, lo: usize, hi: usize, act: *const BlockQ8_0, out: *mut f32, n: usize) {
    let mut r = lo;
    if fast_r(M) == 4 {
        while r + 4 <= hi {
            tile_fast::<4, M>(w, nb, r, act, out, n);
            r += 4;
        }
    } else {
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

/// out[mi * n + row] = dot(weight row, activation row mi). Threads split output rows only.
pub fn matmul(kind: Kind, w: &W, a: &A, out: &mut [f32], pool: Option<&Pool>) {
    let n = w.n;
    let nb = w.nb;
    assert_eq!(a.nb, nb);
    assert_eq!(out.len(), a.m * n);
    let outp = SendPtr(out.as_mut_ptr());
    let wps = SendPtr(w.data.as_ptr() as *mut BlockQ8_0);
    let aps = SendPtr(a.data.as_ptr() as *mut BlockQ8_0);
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
        Kind::Fast => par(pool, &|t, nt| {
            let wp: *const _ = wps.get(); let ap: *const _ = aps.get();
            let (lo, hi) = split_rows(n, nt, t);
            unsafe { dispatch_m!(m, rows_fast(wp, nb, lo, hi, ap, outp.get(), n)) }
        }),
        Kind::InvOpt => panic!("InvOpt is Q4_K only"),
    }
}
