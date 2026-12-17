# What does row-invariance cost on CPU? NEON Q8_0 and Q4_K, M = 1..8

Date: 2026-12-17. Code: `engine-experiments/rowinv-cpu/` (standalone crate, Rust, `core::arch::aarch64`, no dependencies). Raw data: `engine-experiments/rowinv-cpu/results/*.csv`.

Labels: **measured here** (our runs), **derived** (from the code), **hypothesis**.

## Conclusion

1. **Row-invariance costs nothing against the baseline you would otherwise have, and little against the fastest unconstrained kernel.** Measured on an Apple M2 (4 P-cores used, DRAM-streaming weights, best of 3 runs x 15 reps):
   - `b` (batched, bit-identical to M separate matvecs) is **1.5x to 2.8x faster than `a`** (M separate matvecs) for M = 4 at 4 threads on Q8_0 (time ratio 0.36 to 0.66 depending on shape and best-case or median), and about 1.4x faster for Q4_K (0.69 to 0.77). It reads the weights once instead of M times.
   - `b` vs `c` (the fastest batched kernel I wrote, free to reorder float accumulation): **equal at M <= 2** (b/c time ratio 0.99 to 1.05 on Q8_0 at 4 threads, best case; both stream at the machine's ~64 GB/s). Then it opens: **1.15 to 1.17 at M = 4, 1.3 to 1.5 at M = 8** (Q8_0 4096x4096, 4 threads, best case: 790 us vs 516 us at M = 8; medians over runs give 1.1 to 1.4). Beyond M ~ 3 the work is no longer weight-bandwidth bound on this CPU: it is dot-product and accumulate bound, so the "b approaches c because bandwidth bound" story holds only for M <= 2 to 3.
   - The gap is not caused by invariance as such. It comes from **how much float work the reference accumulation order forces**. On Q4_K the integer part is exact, so reordering it is free: `b+` (same float ops as `single`, integer part reduced once per super-block, still **bit-identical** to `single`) closes most of the gap to `c`: at M = 5 b/c is 1.43 and b+/c 1.12, at M = 8 b+ equals `c` (Q4_K 4096x4096, 4 threads, best case at M = 8: b 869 us, b+ 661 us, c 691 us). On Q8_0 the ggml order accumulates float per lane per block, which leaves no such room: b/c is 1.3 to 1.5 at M = 8.
2. **The better contract is to define the numerics ourselves, not to copy `single`'s.** `c` is itself row-invariant: row i of an M-row call is bit-identical to the same kernel called with M = 1, for every M = 1..8, every tile position and every thread count (tested; section 4). So if the engine uses `c`'s accumulation order for **every** M including the decode (M = 1) path, invariance is free: there is no separate fast path whose bits differ. What you give up is bit-equality with llama.cpp's own M = 1 numerics (`c` differs from ggml-structured `single` in the last bits in 58 percent of outputs; both are within 1e-5 relative to sum|terms| of an f64 reference). At M = 1 `c` is as fast as `single` when bandwidth bound (65 vs 63 GB/s at 4 threads) and 10 to 20 percent faster when compute bound (Q4_K, 1 thread).
3. **Threads: split output rows only, never K.** With that rule thread counts 1 and 4 give bit-identical output for all kernels and M (tested). Cost: none visible; the pool dispatch is a few microseconds on 60 to 800 us calls.
4. **Why llama.cpp CPU is not invariant** (see `verify-exactness.md`): the M >= 2 path is a different kernel (tinyBLAS) than M = 1 (`vec_dot`). Here the same per-row operation sequence is used at every M, which is exactly what `b` does. Nothing in `b` is hard: it is one loop nest with `for m in 0..M` inside the weight-block loop.

What to take into the engine design: (a) write the CPU matmul as "one pass over weights, M rows inside" with a fixed per-row float order that does not depend on M, tile shape or thread count; (b) pick that order for speed (c-like) rather than for ggml compatibility; (c) keep a ggml-order `single` only as a test oracle. (d) For Q4_K-like formats with exact integer sub-sums, spend the effort on the integer path, it is free.

## 1. Setup

| Item | Value |
|---|---|
| CPU | Apple M2, 4 P + 4 E cores, NEON + dotprod; threads request `QOS_CLASS_USER_INTERACTIVE` to land on P-cores. `FEAT_I8MM` reports 1 on this machine (the task said not); **not used** here. |
| Build | rustc 1.100.1, `-C target-cpu=apple-m2`, opt-level 3, LTO, codegen-units 1 |
| Formats | Q8_0 weights x Q8_0 activations (block 32, f16 scale); Q4_K weights x Q8_K activations (super-block 256, ggml layout: 144-byte weight block, 292-byte activation block). Activations quantized per row with ports of ggml's `quantize_row_q8_0` / `quantize_row_q8_K` (setup, not timed). |
| Shapes (n rows x K) | `sq4096` 4096x4096; `ffn_up_4864x896` (Q8_0 only: K = 896 is not a multiple of 256, so Q4_K cannot hold it; llama.cpp falls back to another quant there); `ffn_down_896x4864` (both formats; Qwen2.5-0.5B FFN shape, 896 rows, K = 4864) |
| Weight data | random bytes with valid scales; timing is data independent |
| M | 1..8 activation rows, output `out[m*n + row]` |
| Threads | 1 and 4, spin pool, rows split on multiples of 4 |
| Cold mode (main tables) | 256 MB or more of distinct weight copies are cycled, one copy per call, so every call streams weights from DRAM like successive layers do |
| Hot mode (appendix) | one copy repeated (fits L2/SLC for the small shapes) |
| Repetition | per cell 15 timed sweeps (a sweep = one call per weight copy), kernels interleaved inside each sweep so load drift hits all kernels alike; whole benchmark run 3 times (hot: once). Tables show the median of per-run medians, or the best (min) where marked |
| Machine state | the Mac was in daily use (its LLM server running, `uptime` load average 4.0 to 5.7 on 8 cores for every run). I did not touch that server. Load figures per table below. |

Effective weight GB/s = bytes of one weight matrix / ns per call. For `a` the real DRAM traffic is M times that, so its "effective" figure falls with M by construction; read the ns columns.

## 2. Kernels

| Name | What it does |
|---|---|
| `a` single | The ggml `vec_dot` structure ported to Rust intrinsics: Q8_0: 2 blocks per iteration, two f32x4 accumulators with lane-wise `vfmaq_n_f32`, horizontal add at the end, scalar tail. Q4_K: per super-block 8 `vaddvq_s32` reductions, scalar f32 sum `sumf -= dmin*mins; sumf += d*dot`. Called M times (each call threaded by rows). |
| `b` batched_invariant | One pass over each weight row. The weight block is loaded and unpacked once, then used for all M activation rows. For each activation row the sequence of float operations is exactly `a`'s (same accumulators, same fused ops, same reduction tree). Const generic M, accumulators live in registers. |
| `b+` (Q4_K only) | Like `b`, but the 8 scaled integer sub-dots of a super-block are accumulated in an int32x4 and reduced once. Integer addition is exact, so the result is bit-identical to `a`; only the float ops must (and do) match. |
| `c` batched_fast | No constraint on float order. Q8_0: R weight rows x M activation rows per tile (R = 2 for M <= 5, 4 above; chosen from the cold measurements), integer dots reduced across lanes with a `vpaddq` tree so the R rows land in lanes, one f32 FMA per block, 128-byte-line software prefetch. Q4_K: R rows (2 for M <= 4, else 1) x M, int32x4 accumulators per super-block converted and fused into f32x4 lane accumulators, one horizontal add per output. |

## 3. Results (cold, DRAM-streaming)

### 3.1 Best case per cell (minimum over 3 runs x 15 sweeps), M = 1, 2, 4, 8

This view removes most of the interference from the other work on the machine. ns per call; GB/s = effective weight bandwidth; b/c and b/a are time ratios (b/c > 1 means b is slower than c; b/a < 1 means b is faster than a).

| fmt | shape | thr | M | a ns | b ns | c ns | b+ ns | a GB/s | b GB/s | c GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q8_0 | ffn_down_896x4864 | 1 | 1 | 129,172 | 129,738 | 129,997 | - | 35.8 | 35.7 | 35.6 | 1.00 | 1.00 |
| q8_0 | ffn_down_896x4864 | 1 | 2 | 260,892 | 180,370 | 170,681 | - | 17.7 | 25.7 | 27.1 | 1.06 | 0.69 |
| q8_0 | ffn_down_896x4864 | 1 | 4 | 459,790 | 294,361 | 249,029 | - | 10.1 | 15.7 | 18.6 | 1.18 | 0.64 |
| q8_0 | ffn_down_896x4864 | 1 | 8 | 881,845 | 522,784 | 406,536 | - | 5.3 | 8.9 | 11.4 | 1.29 | 0.59 |
| q8_0 | ffn_down_896x4864 | 4 | 1 | 71,124 | 70,745 | 70,616 | - | 65.1 | 65.5 | 65.6 | 1.00 | 0.99 |
| q8_0 | ffn_down_896x4864 | 4 | 2 | 103,162 | 71,218 | 71,377 | - | 44.9 | 65.0 | 64.9 | 1.00 | 0.69 |
| q8_0 | ffn_down_896x4864 | 4 | 4 | 192,353 | 98,971 | 85,545 | - | 24.1 | 46.8 | 54.1 | 1.16 | 0.51 |
| q8_0 | ffn_down_896x4864 | 4 | 8 | 344,364 | 188,531 | 143,322 | - | 13.4 | 24.6 | 32.3 | 1.32 | 0.55 |
| q8_0 | ffn_up_4864x896 | 1 | 1 | 135,138 | 142,946 | 124,973 | - | 34.3 | 32.4 | 37.1 | 1.14 | 1.06 |
| q8_0 | ffn_up_4864x896 | 1 | 2 | 256,664 | 192,357 | 163,645 | - | 18.0 | 24.1 | 28.3 | 1.18 | 0.75 |
| q8_0 | ffn_up_4864x896 | 1 | 4 | 506,979 | 334,932 | 265,728 | - | 9.1 | 13.8 | 17.4 | 1.26 | 0.66 |
| q8_0 | ffn_up_4864x896 | 1 | 8 | 968,525 | 594,933 | 372,124 | - | 4.8 | 7.8 | 12.4 | 1.60 | 0.61 |
| q8_0 | ffn_up_4864x896 | 4 | 1 | 75,253 | 74,699 | 75,329 | - | 61.5 | 62.0 | 61.5 | 0.99 | 0.99 |
| q8_0 | ffn_up_4864x896 | 4 | 2 | 105,888 | 71,070 | 71,675 | - | 43.7 | 65.2 | 64.6 | 0.99 | 0.67 |
| q8_0 | ffn_up_4864x896 | 4 | 4 | 169,469 | 85,207 | 72,878 | - | 27.3 | 54.3 | 63.5 | 1.17 | 0.50 |
| q8_0 | ffn_up_4864x896 | 4 | 8 | 439,638 | 161,420 | 184,634 | - | 10.5 | 28.7 | 25.1 | 0.87 | 0.37 |
| q8_0 | sq4096 | 1 | 1 | 448,466 | 448,935 | 497,784 | - | 39.7 | 39.7 | 35.8 | 0.90 | 1.00 |
| q8_0 | sq4096 | 1 | 2 | 930,458 | 629,591 | 633,745 | - | 19.2 | 28.3 | 28.1 | 0.99 | 0.68 |
| q8_0 | sq4096 | 1 | 4 | 2,145,974 | 1,307,674 | 1,102,643 | - | 8.3 | 13.6 | 16.2 | 1.19 | 0.61 |
| q8_0 | sq4096 | 1 | 8 | 4,380,633 | 2,485,609 | 1,869,932 | - | 4.1 | 7.2 | 9.5 | 1.33 | 0.57 |
| q8_0 | sq4096 | 4 | 1 | 282,872 | 287,815 | 272,940 | - | 63.0 | 61.9 | 65.3 | 1.05 | 1.02 |
| q8_0 | sq4096 | 4 | 2 | 470,898 | 277,453 | 276,872 | - | 37.9 | 64.2 | 64.4 | 1.00 | 0.59 |
| q8_0 | sq4096 | 4 | 4 | 1,008,771 | 358,659 | 311,940 | - | 17.7 | 49.7 | 57.1 | 1.15 | 0.36 |
| q8_0 | sq4096 | 4 | 8 | 1,888,982 | 789,635 | 515,576 | - | 9.4 | 22.6 | 34.6 | 1.53 | 0.42 |
| q4_k | ffn_down_896x4864 | 1 | 1 | 98,604 | 97,950 | 89,759 | 98,895 | 24.9 | 25.0 | 27.3 | 1.09 | 0.99 |
| q4_k | ffn_down_896x4864 | 1 | 2 | 192,916 | 151,035 | 133,818 | 141,648 | 12.7 | 16.2 | 18.3 | 1.13 | 0.78 |
| q4_k | ffn_down_896x4864 | 1 | 4 | 394,941 | 281,553 | 219,114 | 243,811 | 6.2 | 8.7 | 11.2 | 1.28 | 0.71 |
| q4_k | ffn_down_896x4864 | 1 | 8 | 888,905 | 700,557 | 520,202 | 521,555 | 2.8 | 3.5 | 4.7 | 1.35 | 0.79 |
| q4_k | ffn_down_896x4864 | 4 | 1 | 39,939 | 40,407 | 39,879 | 40,562 | 61.4 | 60.7 | 61.5 | 1.01 | 1.01 |
| q4_k | ffn_down_896x4864 | 4 | 2 | 87,261 | 74,300 | 64,616 | 69,797 | 28.1 | 33.0 | 37.9 | 1.15 | 0.85 |
| q4_k | ffn_down_896x4864 | 4 | 4 | 246,041 | 170,139 | 126,350 | 147,019 | 10.0 | 14.4 | 19.4 | 1.35 | 0.69 |
| q4_k | ffn_down_896x4864 | 4 | 8 | 500,861 | 370,853 | 280,689 | 272,540 | 4.9 | 6.6 | 8.7 | 1.32 | 0.74 |
| q4_k | sq4096 | 1 | 1 | 379,405 | 377,329 | 336,162 | 380,592 | 24.9 | 25.0 | 28.1 | 1.12 | 0.99 |
| q4_k | sq4096 | 1 | 2 | 762,496 | 592,869 | 486,137 | 544,158 | 12.4 | 15.9 | 19.4 | 1.22 | 0.78 |
| q4_k | sq4096 | 1 | 4 | 1,689,601 | 1,142,145 | 860,839 | 993,106 | 5.6 | 8.3 | 11.0 | 1.33 | 0.68 |
| q4_k | sq4096 | 1 | 8 | 3,534,809 | 2,709,944 | 2,043,286 | 2,046,467 | 2.7 | 3.5 | 4.6 | 1.33 | 0.77 |
| q4_k | sq4096 | 4 | 1 | 144,635 | 145,320 | 146,210 | 148,628 | 65.2 | 64.9 | 64.5 | 0.99 | 1.00 |
| q4_k | sq4096 | 4 | 2 | 320,228 | 249,635 | 210,019 | 231,657 | 29.5 | 37.8 | 44.9 | 1.19 | 0.78 |
| q4_k | sq4096 | 4 | 4 | 734,795 | 524,425 | 397,231 | 456,582 | 12.8 | 18.0 | 23.8 | 1.32 | 0.71 |
| q4_k | sq4096 | 4 | 8 | 1,138,993 | 869,188 | 690,565 | 661,214 | 8.3 | 10.9 | 13.7 | 1.26 | 0.76 |

Reading the table:
- **4 threads, M = 1 and 2:** all of `a` (M = 1 only), `b`, `c` sit at 61 to 65 GB/s, the DRAM limit seen by 4 P-cores here. `b` = `c`. This is the "bandwidth bound, invariance is free" regime.
- **M = 4, 4 threads:** b/c 1.15 to 1.17 on Q8_0, 1.32 to 1.35 on Q4_K; b is still 1.4x to 2.8x faster than a.
- **M = 8, 4 threads:** `b` is slower than `c` by 1.3 to 1.5 on Q8_0 (one cell, ffn_up, shows 0.87: noise, the median tables show 1.2). On Q4_K `b+` closes the gap.
- Single thread, Q4_K: even M = 1 is compute bound (25 GB/s, far below the ~40 GB/s single-core DRAM stream seen for Q8_0), so `c` leads at every M there.

Median-over-runs tables for every shape, thread count and M = 1..8 are in Appendix B.

## 4. Correctness (measured here, `cargo test --release`, 6 tests, all pass)

| Test | Result |
|---|---|
| `single` equals a scalar bit-exact replica of the NEON op sequence (lane-wise FMA accumulators, reduction tree; Q4_K integer-exact + same float sequence), n = 6..64 rows, nb = 1..128 (odd block counts exercise the Q8_0 tail) | bit-identical |
| `single` vs f64 dequantize-then-dot reference (Q4_K reference uses an independent `get_scale_min_k4` decode, so the scale/min unpack and nibble layout are checked) | within 1e-5 of sum of |terms| |
| `b` (and `b+`) vs `a` for M = 1..8, 4 shapes per format, threads 1 and 4 | **bit-identical in every output** |
| `b` row i of an M-row call vs the M = 1 `single` call on row i alone, M = 1..8 | **bit-identical** |
| `c` result independent of thread count (1 vs 4), all M | bit-identical |
| `c` row i of an M-row call vs `c` called with M = 1, M = 1..8, including the R = 2 vs R = 4 tile switch and the single-row remainder tiles (n = 61, 37) | **bit-identical** (so `c` is row-invariant on its own) |
| `c` vs `a` | differs in the last bits in 7022 of 12168 outputs (58 percent) over the test set; both within 1e-5 of the f64 reference. This is the negative control that shows the bit-equality tests can fail. |

Not covered: other ops of a model (attention, norms, MoE routing), M > 8, the quantization of activations (it is per row, so row-invariant by construction here), and numerics of weights repacked into interleaved layouts.

## 5. Caveats

- **Noisy machine.** Absolute numbers moved by 30 percent between runs (median spread over cells; up to 100 percent in the worst cell) because the owner's server was working during all runs. The ratios inside a cell are more reliable than the absolute figures since kernels are interleaved in time; the best-case table is the cleanest view. A quiet-machine rerun would tighten the absolute numbers but I do not expect the story to change.
- **`c` is not the fastest possible.** It has no i8mm, no repacked weights (ggml repacks Q4_0/Q8_0 into interleaved 4-row or 8-row layouts for exactly this reason), and only two tile shapes tuned by a few experiments. A better `c` would raise the b/c ratios at M >= 4; a better `b` shares the same weight loads, so b would gain too, but `b` is bound to `a`'s float order.
- **M = 1, `c` vs `a`:** when bandwidth bound there is no gain (best-case ratio 0.90 to 1.14 in both directions depending on shape and noise, same as b/c at M = 1); `c` wins at M = 1 only through compute (Q4_K, 1 thread).
- **Q4_K with K = 896 does not exist** in ggml format (not a multiple of 256), so the 4864x896 shape is Q8_0 only; Q4_K uses 896x4864 (the down projection).
- **One chip.** M2 P-cores, 16 MB L2, ~65 GB/s for 4 threads; with a different bandwidth to compute ratio (M3 Max, server cores with 8+ channels) the crossover M where `b` and `c` separate moves.
- Spinning worker threads burn their cores between calls; fine for a benchmark, not for an engine.
- Prior art for the ggml NEON port: the earlier kernel-port experiment (Rust intrinsics within 0 to 3 percent of C once fused multiply-add is matched). I used `vfmaq` throughout.

## 6. Reproduce

```
cd engine-experiments/rowinv-cpu
cargo test --release                                  # correctness, 6 tests
cargo run --release -- bench --reps 15 --threads 1,4 --out results/cold_N.csv
cargo run --release -- bench --hot --reps 11 --threads 1,4 --out results/hot_1.csv
```

## Appendix A. Hot mode (single weight copy, repeated), Q8_0 ffn_down 896x4864 and Q4_K sq4096, 4 threads, M = 1, 4, 8

Weights stay in L2/SLC, so this isolates compute from DRAM. b/c is 1.06, 1.20, 1.54 (Q8_0 ffn_down) and 1.16, 1.32, 1.23 (Q4_K sq4096); `b+` on Q4_K is within 0.98 to 0.99 of `c` at M = 8. So when no DRAM stream hides the work, the `b` penalty shows from M = 2 on. Full hot tables are in `results/hot_1.csv`.

## Appendix B. Median over 3 cold runs, all shapes, M = 1..8

**q8_0 ffn_down_896x4864, 1 thread(s)** (weights 4.63 MB; load1 over runs 3.9-5.7)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 153,519 | 30.2 | 154,208 | 30.0 | 152,369 | 30.4 | 1.01 | 1.00 |
| 2 | 301,090 | 15.4 | 216,042 | 21.4 | 199,524 | 23.2 | 1.08 | 0.72 |
| 3 | 407,677 | 11.4 | 262,311 | 17.7 | 230,315 | 20.1 | 1.14 | 0.64 |
| 4 | 533,302 | 8.7 | 336,853 | 13.7 | 281,511 | 16.4 | 1.20 | 0.63 |
| 5 | 653,265 | 7.1 | 399,860 | 11.6 | 337,338 | 13.7 | 1.19 | 0.61 |
| 6 | 853,636 | 5.4 | 520,855 | 8.9 | 416,020 | 11.1 | 1.25 | 0.61 |
| 7 | 961,677 | 4.8 | 565,285 | 8.2 | 449,216 | 10.3 | 1.26 | 0.59 |
| 8 | 1,132,779 | 4.1 | 638,864 | 7.2 | 501,103 | 9.2 | 1.27 | 0.56 |

**q8_0 ffn_down_896x4864, 4 thread(s)** (weights 4.63 MB; load1 over runs 3.9-5.7)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 78,706 | 58.8 | 80,297 | 57.7 | 88,667 | 52.2 | 0.91 | 1.02 |
| 2 | 140,257 | 33.0 | 91,065 | 50.8 | 91,446 | 50.6 | 1.00 | 0.65 |
| 3 | 197,622 | 23.4 | 108,473 | 42.7 | 99,878 | 46.4 | 1.09 | 0.55 |
| 4 | 323,629 | 14.3 | 212,152 | 21.8 | 199,764 | 23.2 | 1.06 | 0.66 |
| 5 | 400,688 | 11.6 | 250,114 | 18.5 | 243,907 | 19.0 | 1.03 | 0.62 |
| 6 | 470,208 | 9.8 | 302,220 | 15.3 | 223,086 | 20.8 | 1.35 | 0.64 |
| 7 | 458,501 | 10.1 | 269,524 | 17.2 | 198,839 | 23.3 | 1.36 | 0.59 |
| 8 | 458,162 | 10.1 | 276,933 | 16.7 | 192,055 | 24.1 | 1.44 | 0.60 |

**q8_0 ffn_up_4864x896, 1 thread(s)** (weights 4.63 MB; load1 over runs 3.8-5.5)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 215,106 | 21.5 | 215,865 | 21.5 | 195,235 | 23.7 | 1.11 | 1.00 |
| 2 | 311,818 | 14.9 | 227,245 | 20.4 | 197,513 | 23.4 | 1.15 | 0.73 |
| 3 | 433,789 | 10.7 | 321,422 | 14.4 | 265,862 | 17.4 | 1.21 | 0.74 |
| 4 | 554,369 | 8.4 | 362,801 | 12.8 | 293,017 | 15.8 | 1.24 | 0.65 |
| 5 | 703,974 | 6.6 | 448,202 | 10.3 | 364,364 | 12.7 | 1.23 | 0.64 |
| 6 | 852,511 | 5.4 | 533,212 | 8.7 | 350,376 | 13.2 | 1.52 | 0.63 |
| 7 | 1,065,893 | 4.3 | 655,810 | 7.1 | 428,837 | 10.8 | 1.53 | 0.62 |
| 8 | 1,153,182 | 4.0 | 697,716 | 6.6 | 445,579 | 10.4 | 1.57 | 0.61 |

**q8_0 ffn_up_4864x896, 4 thread(s)** (weights 4.63 MB; load1 over runs 3.8-5.5)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 82,429 | 56.2 | 81,887 | 56.5 | 94,593 | 49.0 | 0.87 | 0.99 |
| 2 | 155,040 | 29.9 | 118,758 | 39.0 | 115,594 | 40.1 | 1.03 | 0.77 |
| 3 | 234,308 | 19.8 | 164,204 | 28.2 | 147,795 | 31.3 | 1.11 | 0.70 |
| 4 | 334,568 | 13.8 | 216,665 | 21.4 | 186,880 | 24.8 | 1.16 | 0.65 |
| 5 | 435,246 | 10.6 | 264,917 | 17.5 | 229,603 | 20.2 | 1.15 | 0.61 |
| 6 | 477,376 | 9.7 | 307,569 | 15.1 | 286,275 | 16.2 | 1.07 | 0.64 |
| 7 | 560,328 | 8.3 | 356,830 | 13.0 | 314,499 | 14.7 | 1.13 | 0.64 |
| 8 | 637,705 | 7.3 | 394,505 | 11.7 | 327,344 | 14.1 | 1.21 | 0.62 |

**q8_0 sq4096, 1 thread(s)** (weights 17.83 MB; load1 over runs 4.0-5.2)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 815,354 | 21.9 | 823,943 | 21.6 | 797,930 | 22.3 | 1.03 | 1.01 |
| 2 | 1,313,151 | 13.6 | 925,456 | 19.3 | 858,625 | 20.8 | 1.08 | 0.70 |
| 3 | 1,728,156 | 10.3 | 1,198,604 | 14.9 | 1,127,292 | 15.8 | 1.06 | 0.69 |
| 4 | 2,500,938 | 7.1 | 1,603,815 | 11.1 | 1,337,917 | 13.3 | 1.20 | 0.64 |
| 5 | 3,226,789 | 5.5 | 1,932,146 | 9.2 | 1,648,591 | 10.8 | 1.17 | 0.60 |
| 6 | 3,866,586 | 4.6 | 2,289,302 | 7.8 | 1,789,630 | 10.0 | 1.28 | 0.59 |
| 7 | 4,575,878 | 3.9 | 2,677,148 | 6.7 | 2,019,091 | 8.8 | 1.33 | 0.59 |
| 8 | 4,815,474 | 3.7 | 2,754,458 | 6.5 | 2,108,654 | 8.5 | 1.31 | 0.57 |

**q8_0 sq4096, 4 thread(s)** (weights 17.83 MB; load1 over runs 4.0-5.2)

| M | a single ns | GB/s | b inv ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|
| 1 | 326,081 | 54.7 | 335,003 | 53.2 | 427,432 | 41.7 | 0.78 | 1.03 |
| 2 | 670,331 | 26.6 | 470,680 | 37.9 | 582,391 | 30.6 | 0.81 | 0.70 |
| 3 | 1,015,573 | 17.6 | 662,383 | 26.9 | 682,497 | 26.1 | 0.97 | 0.65 |
| 4 | 1,762,406 | 10.1 | 816,544 | 21.8 | 721,076 | 24.7 | 1.13 | 0.46 |
| 5 | 1,884,648 | 9.5 | 1,084,276 | 16.4 | 1,025,508 | 17.4 | 1.06 | 0.58 |
| 6 | 2,157,971 | 8.3 | 1,279,214 | 13.9 | 940,305 | 19.0 | 1.36 | 0.59 |
| 7 | 2,213,727 | 8.1 | 1,386,065 | 12.9 | 996,753 | 17.9 | 1.39 | 0.63 |
| 8 | 2,483,820 | 7.2 | 1,511,380 | 11.8 | 1,070,703 | 16.6 | 1.41 | 0.61 |

**q4_k ffn_down_896x4864, 1 thread(s)** (weights 2.45 MB; load1 over runs 3.8-5.0)

| M | a single ns | GB/s | b inv ns | GB/s | b+ inv-opt ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 143,193 | 17.1 | 142,058 | 17.3 | 143,447 | 17.1 | 126,742 | 19.3 | 1.12 | 0.99 |
| 2 | 231,548 | 10.6 | 184,520 | 13.3 | 172,466 | 14.2 | 157,371 | 15.6 | 1.17 | 0.80 |
| 3 | 357,047 | 6.9 | 260,036 | 9.4 | 237,757 | 10.3 | 212,933 | 11.5 | 1.22 | 0.73 |
| 4 | 478,274 | 5.1 | 346,316 | 7.1 | 306,058 | 8.0 | 265,037 | 9.2 | 1.31 | 0.72 |
| 5 | 621,487 | 3.9 | 490,822 | 5.0 | 385,056 | 6.4 | 377,113 | 6.5 | 1.30 | 0.79 |
| 6 | 740,350 | 3.3 | 556,886 | 4.4 | 441,145 | 5.6 | 431,677 | 5.7 | 1.29 | 0.75 |
| 7 | 931,067 | 2.6 | 708,607 | 3.5 | 570,495 | 4.3 | 550,225 | 4.5 | 1.29 | 0.76 |
| 8 | 938,706 | 2.6 | 741,575 | 3.3 | 551,052 | 4.4 | 550,055 | 4.5 | 1.35 | 0.79 |

**q4_k ffn_down_896x4864, 4 thread(s)** (weights 2.45 MB; load1 over runs 3.8-5.0)

| M | a single ns | GB/s | b inv ns | GB/s | b+ inv-opt ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 46,833 | 52.3 | 46,265 | 53.0 | 46,317 | 52.9 | 46,673 | 52.5 | 0.99 | 0.99 |
| 2 | 97,812 | 25.1 | 76,622 | 32.0 | 71,666 | 34.2 | 66,447 | 36.9 | 1.15 | 0.78 |
| 3 | 207,155 | 11.8 | 151,263 | 16.2 | 138,389 | 17.7 | 122,461 | 20.0 | 1.24 | 0.73 |
| 4 | 275,056 | 8.9 | 195,159 | 12.6 | 171,648 | 14.3 | 150,818 | 16.3 | 1.29 | 0.71 |
| 5 | 342,240 | 7.2 | 268,170 | 9.1 | 211,293 | 11.6 | 206,113 | 11.9 | 1.30 | 0.78 |
| 6 | 392,370 | 6.2 | 293,280 | 8.4 | 239,413 | 10.2 | 223,992 | 10.9 | 1.31 | 0.75 |
| 7 | 500,439 | 4.9 | 376,098 | 6.5 | 301,656 | 8.1 | 280,945 | 8.7 | 1.34 | 0.75 |
| 8 | 570,020 | 4.3 | 443,433 | 5.5 | 317,640 | 7.7 | 321,896 | 7.6 | 1.38 | 0.78 |

**q4_k sq4096, 1 thread(s)** (weights 9.44 MB; load1 over runs 4.0-5.4)

| M | a single ns | GB/s | b inv ns | GB/s | b+ inv-opt ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 472,888 | 20.0 | 452,776 | 20.8 | 449,205 | 21.0 | 393,195 | 24.0 | 1.15 | 0.96 |
| 2 | 811,805 | 11.6 | 627,180 | 15.0 | 585,218 | 16.1 | 525,214 | 18.0 | 1.19 | 0.77 |
| 3 | 1,247,635 | 7.6 | 881,945 | 10.7 | 816,158 | 11.6 | 726,818 | 13.0 | 1.21 | 0.71 |
| 4 | 1,827,210 | 5.2 | 1,270,997 | 7.4 | 1,119,491 | 8.4 | 971,082 | 9.7 | 1.31 | 0.70 |
| 5 | 2,512,374 | 3.8 | 1,922,944 | 4.9 | 1,509,198 | 6.3 | 1,465,376 | 6.4 | 1.31 | 0.77 |
| 6 | 2,975,556 | 3.2 | 2,205,496 | 4.3 | 1,789,738 | 5.3 | 1,709,310 | 5.5 | 1.29 | 0.74 |
| 7 | 3,278,437 | 2.9 | 2,401,003 | 3.9 | 1,925,670 | 4.9 | 1,851,022 | 5.1 | 1.30 | 0.73 |
| 8 | 3,803,511 | 2.5 | 2,823,297 | 3.3 | 2,179,447 | 4.3 | 2,096,734 | 4.5 | 1.35 | 0.74 |

**q4_k sq4096, 4 thread(s)** (weights 9.44 MB; load1 over runs 4.0-5.4)

| M | a single ns | GB/s | b inv ns | GB/s | b+ inv-opt ns | GB/s | c fast ns | GB/s | b/c | b/a |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 275,885 | 34.2 | 313,221 | 30.1 | 320,843 | 29.4 | 333,761 | 28.3 | 0.94 | 1.14 |
| 2 | 580,879 | 16.2 | 444,501 | 21.2 | 433,945 | 21.7 | 437,263 | 21.6 | 1.02 | 0.77 |
| 3 | 865,944 | 10.9 | 614,506 | 15.4 | 579,601 | 16.3 | 540,221 | 17.5 | 1.14 | 0.71 |
| 4 | 1,152,466 | 8.2 | 846,750 | 11.1 | 704,211 | 13.4 | 637,506 | 14.8 | 1.33 | 0.73 |
| 5 | 1,443,533 | 6.5 | 1,112,677 | 8.5 | 873,849 | 10.8 | 778,122 | 12.1 | 1.43 | 0.77 |
| 6 | 1,708,137 | 5.5 | 1,279,714 | 7.4 | 980,112 | 9.6 | 910,481 | 10.4 | 1.41 | 0.75 |
| 7 | 1,890,626 | 5.0 | 1,426,119 | 6.6 | 1,109,300 | 8.5 | 1,017,790 | 9.3 | 1.40 | 0.75 |
| 8 | 1,885,368 | 5.0 | 1,455,381 | 6.5 | 1,116,323 | 8.5 | 1,122,697 | 8.4 | 1.30 | 0.77 |
