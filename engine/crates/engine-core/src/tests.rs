//! Differential tests: the ggml-compatible quantized-activation matvec
//! against the f32 reference, and thread-count invariance.

use crate::ops::{matvec, matvec_ref, Matrix};
use gguf::TensorType;

/// Small deterministic PRNG (xorshift), no dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// Random blocks with sane f16 scales (0x2000..0x2400 is about 0.008..0.016).
fn random_matrix(ty: TensorType, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let (bs, bb) = ty.block();
    let blocks = rows * cols / bs as usize;
    let mut v = Vec::with_capacity(blocks * bb as usize);
    for _ in 0..blocks {
        let mut b: Vec<u8> = (0..bb).map(|_| rng.next() as u8).collect();
        let scale = |b: &mut Vec<u8>, at: usize, rng: &mut Rng| {
            let h = 0x2000u16 + (rng.next() % 0x400) as u16;
            b[at..at + 2].copy_from_slice(&h.to_le_bytes());
        };
        match ty {
            TensorType::Q8_0 | TensorType::Q5_0 => scale(&mut b, 0, rng),
            TensorType::Q4K => {
                scale(&mut b, 0, rng);
                scale(&mut b, 2, rng);
            }
            TensorType::Q6K => scale(&mut b, 208, rng),
            _ => unreachable!(),
        }
        v.extend(b);
    }
    v
}

#[test]
fn quantized_matvec_close_to_reference() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    for ty in [TensorType::Q8_0, TensorType::Q5_0, TensorType::Q4K, TensorType::Q6K] {
        let (rows, cols) = (64, 512);
        let data = random_matrix(ty, rows, cols, &mut rng);
        let row_bytes = (cols as u64 / ty.block().0 * ty.block().1) as usize;
        let m = Matrix { ty, rows, cols, row_bytes, data: &data };
        let x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let (mut want, mut got) = (vec![0f32; rows], vec![0f32; rows]);
        matvec_ref(&m, &x, &mut want);
        matvec(&m, &x, &mut got, 1);
        // Scale of the dot: sum |w| * |x| per row.
        let mut wrow = vec![0f32; cols];
        for r in 0..rows {
            crate::quant::dequant_row(ty, m.row(r), &mut wrow);
            let mag: f32 = wrow.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let err = (want[r] - got[r]).abs() / mag.max(1e-6);
            // 8-bit activations: error is a few parts per thousand of |w||x|.
            assert!(err < 1e-2, "{ty:?} row {r}: ref {} got {} rel {err}", want[r], got[r]);
        }
    }
}

#[test]
fn matvec_bits_do_not_depend_on_threads() {
    let mut rng = Rng(42);
    for ty in [TensorType::Q8_0, TensorType::Q4K, TensorType::Q6K] {
        let (rows, cols) = (300, 1024);
        let data = random_matrix(ty, rows, cols, &mut rng);
        let row_bytes = (cols as u64 / ty.block().0 * ty.block().1) as usize;
        let m = Matrix { ty, rows, cols, row_bytes, data: &data };
        let x: Vec<f32> = (0..cols).map(|_| rng.f()).collect();
        let mut base = vec![0f32; rows];
        matvec(&m, &x, &mut base, 1);
        for t in [2, 3, 4, 7] {
            let mut y = vec![0f32; rows];
            matvec(&m, &x, &mut y, t);
            assert!(base.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()), "{ty:?} threads {t}");
        }
    }
}

#[test]
fn ggml_fa_attention_close_to_reference() {
    use crate::ops::{attention, attention_ggml_fa, KvLayer};
    let mut rng = Rng(7);
    let (n_head, n_kv, hd, n_pos) = (4, 2, 64, 37);
    let mut kv = KvLayer::new(n_pos, n_kv * hd);
    for p in 0..n_pos {
        let k: Vec<f32> = (0..n_kv * hd).map(|_| rng.f()).collect();
        let v: Vec<f32> = (0..n_kv * hd).map(|_| rng.f()).collect();
        kv.store(p, &k, &v);
    }
    let q: Vec<f32> = (0..n_head * hd).map(|_| rng.f()).collect();
    let (mut a, mut b) = (vec![0f32; n_head * hd], vec![0f32; n_head * hd]);
    attention(&q, &kv, n_pos - 1, n_head, n_kv, hd, &mut a);
    attention_ggml_fa(&q, &kv, n_pos - 1, n_head, n_kv, hd, &mut b);
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 2e-3, "{x} vs {y}");
    }
}
