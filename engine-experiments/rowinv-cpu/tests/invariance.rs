use rowinv_cpu::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// (n rows, K) shapes. Odd block counts exercise the Q8_0 tail; n not a multiple of 4 or of
// the thread split exercises row-tile remainders.
const Q8_SHAPES: &[(usize, usize)] = &[(37, 32 * 7), (64, 32 * 128), (61, 32 * 4), (8, 32)];
const Q4_SHAPES: &[(usize, usize)] = &[(37, 256 * 3), (64, 256 * 16), (61, 256), (6, 256 * 19)];

fn q8_run(kind: Kind, w: &q8_0::W, a: &q8_0::A, nt: usize) -> Vec<f32> {
    let mut out = vec![0f32; a.m * w.n];
    if nt > 1 {
        let pool = Pool::new(nt);
        q8_0::matmul(kind, w, a, &mut out, Some(&pool));
    } else {
        q8_0::matmul(kind, w, a, &mut out, None);
    }
    out
}
fn q4_run(kind: Kind, w: &q4_k::W, a: &q4_k::A, nt: usize) -> Vec<f32> {
    let mut out = vec![0f32; a.m * w.n];
    if nt > 1 {
        let pool = Pool::new(nt);
        q4_k::matmul(kind, w, a, &mut out, Some(&pool));
    } else {
        q4_k::matmul(kind, w, a, &mut out, None);
    }
    out
}
fn act_row_q8(a: &q8_0::A, mi: usize) -> q8_0::A {
    q8_0::A { m: 1, nb: a.nb, data: a.data[mi * a.nb..(mi + 1) * a.nb].to_vec() }
}
fn act_row_q4(a: &q4_k::A, mi: usize) -> q4_k::A {
    q4_k::A { m: 1, nb: a.nb, data: a.data[mi * a.nb..(mi + 1) * a.nb].to_vec() }
}

#[test]
fn q8_0_single_matches_scalar_replica_and_f64() {
    for &(n, k) in Q8_SHAPES {
        let w = data::random_q8_0_weights(n, k / 32, 1);
        let a = data::random_acts_q8_0(1, k, 2);
        let out = q8_run(Kind::Single, &w, &a, 1);
        for r in 0..n {
            let row = &w.data[r * w.nb..(r + 1) * w.nb];
            assert_eq!(out[r].to_bits(), refs::q8_0_replica(row, &a.data).to_bits(), "replica n={n} k={k} r={r}");
            let (s, abs) = refs::q8_0_f64(row, &a.data);
            assert!(((out[r] as f64) - s).abs() <= 1e-5 * abs.max(1e-9), "f64 ref");
        }
    }
}

#[test]
fn q4k_single_matches_scalar_replica_and_f64() {
    for &(n, k) in Q4_SHAPES {
        let w = data::random_q4k_weights(n, k / 256, 3);
        let a = data::random_acts_q8_k(1, k, 4);
        let out = q4_run(Kind::Single, &w, &a, 1);
        for r in 0..n {
            let row = &w.data[r * w.nb..(r + 1) * w.nb];
            assert_eq!(out[r].to_bits(), refs::q4k_replica(row, &a.data).to_bits(), "replica n={n} k={k} r={r}");
            let (s, abs) = refs::q4k_f64(row, &a.data);
            assert!(((out[r] as f64) - s).abs() <= 1e-5 * abs.max(1e-9), "f64 ref n={n} r={r}: {} vs {}", out[r], s);
        }
    }
}

#[test]
fn q8_0_batched_invariant_is_bit_identical_to_single() {
    for &(n, k) in Q8_SHAPES {
        let w = data::random_q8_0_weights(n, k / 32, 5);
        for m in 1..=8 {
            let a = data::random_acts_q8_0(m, k, 100 + m as u64);
            for nt in [1, 4] {
                let inv = q8_run(Kind::Inv, &w, &a, nt);
                let single = q8_run(Kind::Single, &w, &a, nt);
                assert_eq!(bits(&inv), bits(&single), "Inv != Single n={n} k={k} m={m} nt={nt}");
                // and equal to the M=1 single-thread result of each row alone
                for mi in 0..m {
                    let one = q8_run(Kind::Single, &w, &act_row_q8(&a, mi), 1);
                    assert_eq!(bits(&inv[mi * n..(mi + 1) * n]), bits(&one), "row alone m={m} mi={mi}");
                }
            }
        }
    }
}

#[test]
fn q4k_batched_invariant_is_bit_identical_to_single() {
    for &(n, k) in Q4_SHAPES {
        let w = data::random_q4k_weights(n, k / 256, 6);
        for m in 1..=8 {
            let a = data::random_acts_q8_k(m, k, 200 + m as u64);
            for nt in [1, 4] {
                let single = q4_run(Kind::Single, &w, &a, nt);
                for kind in [Kind::Inv, Kind::InvOpt] {
                    let got = q4_run(kind, &w, &a, nt);
                    assert_eq!(bits(&got), bits(&single), "{kind:?} != Single n={n} k={k} m={m} nt={nt}");
                }
                for mi in 0..m {
                    let one = q4_run(Kind::Single, &w, &act_row_q4(&a, mi), 1);
                    assert_eq!(bits(&single[mi * n..(mi + 1) * n]), bits(&one), "row alone m={m} mi={mi}");
                }
            }
        }
    }
}

#[test]
fn fast_is_accurate_and_thread_invariant() {
    for &(n, k) in Q8_SHAPES {
        let w = data::random_q8_0_weights(n, k / 32, 7);
        for m in 1..=8 {
            let a = data::random_acts_q8_0(m, k, 300 + m as u64);
            let f1 = q8_run(Kind::Fast, &w, &a, 1);
            let f4 = q8_run(Kind::Fast, &w, &a, 4);
            assert_eq!(bits(&f1), bits(&f4), "Q8_0 Fast thread-dependent");
            for mi in 0..m {
                for r in 0..n {
                    let row = &w.data[r * w.nb..(r + 1) * w.nb];
                    let (s, abs) = refs::q8_0_f64(row, &a.data[mi * a.nb..(mi + 1) * a.nb]);
                    assert!(((f1[mi * n + r] as f64) - s).abs() <= 1e-5 * abs.max(1e-9));
                }
            }
        }
    }
    for &(n, k) in Q4_SHAPES {
        let w = data::random_q4k_weights(n, k / 256, 8);
        for m in 1..=8 {
            let a = data::random_acts_q8_k(m, k, 400 + m as u64);
            let f1 = q4_run(Kind::Fast, &w, &a, 1);
            let f4 = q4_run(Kind::Fast, &w, &a, 4);
            assert_eq!(bits(&f1), bits(&f4), "Q4_K Fast thread-dependent");
            for mi in 0..m {
                for r in 0..n {
                    let row = &w.data[r * w.nb..(r + 1) * w.nb];
                    let (s, abs) = refs::q4k_f64(row, &a.data[mi * a.nb..(mi + 1) * a.nb]);
                    assert!(((f1[mi * n + r] as f64) - s).abs() <= 1e-5 * abs.max(1e-9));
                }
            }
        }
    }
}

/// Informational (asserted): the Fast kernels are row-invariant among themselves, i.e. row i
/// of an M-row Fast call equals the M=1 Fast call for that row, for every M and tile position.
/// They are NOT bit-equal to ggml's `Single` numerics (the test records how many differ).
#[test]
fn fast_is_self_row_invariant() {
    let mut diff = 0usize;
    let mut tot = 0usize;
    for &(n, k) in Q8_SHAPES {
        let w = data::random_q8_0_weights(n, k / 32, 9);
        for m in 1..=8 {
            let a = data::random_acts_q8_0(m, k, 500 + m as u64);
            let f = q8_run(Kind::Fast, &w, &a, 1);
            let s = q8_run(Kind::Single, &w, &a, 1);
            for mi in 0..m {
                let one = q8_run(Kind::Fast, &w, &act_row_q8(&a, mi), 1);
                assert_eq!(bits(&f[mi * n..(mi + 1) * n]), bits(&one), "Q8_0 Fast not row-invariant");
            }
            diff += f.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            tot += f.len();
        }
    }
    for &(n, k) in Q4_SHAPES {
        let w = data::random_q4k_weights(n, k / 256, 10);
        for m in 1..=8 {
            let a = data::random_acts_q8_k(m, k, 600 + m as u64);
            let f = q4_run(Kind::Fast, &w, &a, 1);
            let s = q4_run(Kind::Single, &w, &a, 1);
            for mi in 0..m {
                let one = q4_run(Kind::Fast, &w, &act_row_q4(&a, mi), 1);
                assert_eq!(bits(&f[mi * n..(mi + 1) * n]), bits(&one), "Q4_K Fast not row-invariant");
            }
            diff += f.iter().zip(&s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            tot += f.len();
        }
    }
    println!("Fast differs from Single bitwise in {diff} of {tot} outputs");
}
