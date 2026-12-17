# Experiments: llama.cpp vs Rust on an Apple M2

Machine: Apple M2 (4P+4E), 24 GB, macOS (Darwin 27.2). Date 2026-12-17.
All code, logs and scripts: `~/git/llama-rust-research/experiments/`.

## Conclusion

1. **The CPU kernel experiment says language is not the bottleneck.** A Rust port of ggml's NEON `q4_0 x q8_0` and `q8_0 x q8_0` dot products, using `core::arch::aarch64` intrinsics, runs within 0-3% of the C kernel once one detail is matched (fused multiply-add, see below). Rust is unsafe in that code just as C is. Safe, idiomatic Rust without intrinsics is about 11x slower on Q4_0 and 2.3x slower on Q8_0. `std::simd` (nightly) is about 2.5x slower than hand NEON because LLVM does not map portable SIMD to the `sdot` instruction.
2. **Bounds checks cost little.** Checked indexing vs `get_unchecked` in scalar code: 6-7% on Q4_0, 0% on Q8_0 (LLVM vectorises and hoists the check). The big gap is `sdot`, not bounds checks.
3. **The end-to-end engine numbers favour llama.cpp, but for kernel-maturity reasons, not language reasons.** On Metal, llama.cpp prompt processing is about 2.7x faster than candle (2.7-3.2k vs 1.0-1.1k tok/s). Decode is 1.2x faster on Q4_K_M and equal on Q8_0. On CPU, llama.cpp's Q4_K_M path is 7x (prompt) and 2.4x (decode) faster than candle and mistral.rs. On CPU Q8_0, candle is on par with llama.cpp for prompt (476 vs 415 tok/s best) and 1.25x slower for decode.
4. **mistral.rs could not be built with Metal on this Mac**: the Metal build needs `xcrun metal` (full Xcode or the Metal Toolchain component), and only Command Line Tools are installed. I measured mistral.rs on CPU only.
5. **Measurement quality is poor.** The Mac was shared with other agent sessions (load average 6 to 100 during runs, plus a resident 5.8 GB `llama-server`). CPU numbers vary 2-10x between runs. I report both the median of all runs and the best run (best is the closest to an uncontended machine). Treat Metal numbers as roughly reliable and multi-thread CPU numbers as indicative only. The single-thread kernel numbers were stable (see below).

## Experiment A: end-to-end engines

### Setup

| Item | Value |
|---|---|
| Models | `Qwen2.5-0.5B-Instruct` GGUF `q4_k_m` (491 MB) and `q8_0` (676 MB) from `Qwen/Qwen2.5-0.5B-Instruct-GGUF` |
| llama.cpp | Homebrew `llama-bench` 1.1.1, build 12977, commit `1579b0254`, Metal + BLAS backends |
| candle | `huggingface/candle` @ `e3e84bd` (2026-12-12), `cargo build --release --features metal --example quantized-qwen2-instruct` (4m12s) |
| mistral.rs | `EricLBuehler/mistral.rs` @ `3de766d` v0.10.0, `cargo build --release -p mistralrs-cli` (CPU only, 6m13s) |
| Rust | rustc 1.100.1 stable |
| Workload | prompt 512 tokens, generate 128 tokens, greedy |

Commands (scripts in `experiments/scripts/`):

```
llama-bench -m MODEL -p 512 -n 128 -r 3 -ngl 99 -o json            # Metal
llama-bench -m MODEL -p 512 -n 128 -r 3 -dev none -ngl 0 -t 4      # CPU only, 4 threads
llama-bench -m MODEL -p 512 -n 128 -r 3 -ngl 0 -t 4                # "ngl 0" with devices still registered (BLAS/Accelerate may help prompt)
quantized-qwen2-instruct [--cpu] --model GGUF --tokenizer tokenizer.json --prompt <512-token prompt> -n 2   --temperature 0 --repeat-penalty 1   # pp512
quantized-qwen2-instruct [--cpu] --model GGUF --tokenizer tokenizer.json --prompt "<short>"  -n 128 --temperature 0 --repeat-penalty 1   # tg128
mistralrs bench --cpu -f GGUF --iterations 1 --warmup 1            # defaults: prompt 512, gen 128, depth 4
```

Method notes:
- The candle example prints prompt tok/s and generation tok/s. I used a 512-token prompt (including chat template) with `-n 2` for pp512, and a 17-token prompt with `-n 128` for tg128 (generated 127 timed tokens; never hit EOS). That mimics llama-bench, where tg runs on an empty context.
- candle has no warm-up, so its first forward pass includes Metal kernel setup. mistral.rs was run with 1 warm-up.
- mistral.rs `bench` reports TTFT for 512 tokens and decode at context depth 4. I ran 3 separate processes per config per round with 1 iteration.
- Rounds: llama.cpp 2 rounds x 3 reps (r2, r3), candle 2 rounds x 3 runs (r1, r3), mistral.rs 2 rounds x 3 runs. A first llama-bench round (r1, files `llamabench_*.json`) was taken at load 30-40 and is not in the tables.
- Threads: llama-bench 4 (also tried 8, which was far worse and erratic, because E-cores and other load interfere). candle and mistral.rs use their default thread pool (all 8 logical cores), not tunable by me in the quick test.
- Load average was 6 to 100 during runs (`uptime` recorded in `logs/*.load` and in the result files).

### Results (tokens/s; "median all" = median of all runs over all rounds, "best" = fastest run)

**Metal (GPU), M2**

| Engine | Quant | pp512 median / best | tg128 median / best |
|---|---|---|---|
| llama.cpp | Q4_K_M | 2695 / 2812 | 130 / 138 |
| candle | Q4_K_M | 1008 / 1047 | 107 / 116 |
| llama.cpp | Q8_0 | 2948 / 3178 | 78 / 99 |
| candle | Q8_0 | 1097 / 1103 | 105 / 106 |
| mistral.rs | both | not measured: Metal build needs `xcrun metal` (not installed) | |

llama.cpp Q8_0 decode samples ranged 40.8 to 99, so its median is depressed by GPU/CPU contention; candle's range was 104-106. Read Q8_0 decode as parity.

**CPU only**

| Engine | Quant | pp512 median / best | tg128 median / best |
|---|---|---|---|
| llama.cpp (`-dev none`, 4 thr) | Q4_K_M | 394 / 514 | 92 / 120 |
| llama.cpp (`-ngl 0`, auto devices, 4 thr) | Q4_K_M | 292 / 320 | 69 / 81 |
| candle | Q4_K_M | 56 / 72 | 38 / 51 |
| mistral.rs | Q4_K_M | 41 / 52 | 22 / 40 |
| llama.cpp (`-dev none`, 4 thr) | Q8_0 | 234 / 387 | 67 / 106 |
| llama.cpp (`-ngl 0`, auto devices, 4 thr) | Q8_0 | 400 / 416 | 96 / 105 |
| candle | Q8_0 | 402 / 476 | 72 / 84 |
| mistral.rs | Q8_0 | 250 / 360 | 32 / 73 |

Full per-round table: run `python3 -I experiments/scripts/summarize.py`. Raw: `experiments/logs/lb_r*`, `candle_results*.txt`, `mistralrs_results*.txt`.

### Reading the numbers

- The gap on Metal prompt processing (2.7x) is a matter of GPU kernels: llama.cpp ships tuned simdgroup-matrix GEMM kernels. This is a kernel-engineering gap, and candle's Metal kernels are also C++-like MSL source, not Rust. A Rust rewrite would still write the same Metal shaders.
- The 7x gap on CPU Q4_K_M prompt processing between llama.cpp and the Rust engines is the Q4_K kernel (llama.cpp has `i8mm`/dotprod repacked paths). Rust engines are fast on Q8_0 CPU, where candle matches llama.cpp, which is consistent with kernel maturity, not language.
- mistral.rs was not tuned and has the noisiest results (decode 13-73 tok/s across runs of the same config).
- Not tested: larger models, long contexts, flash attention, batching, continuous batching, memory use, startup time.

## Experiment B: kernel port (Q4_0/Q8_0 dot product)

### What was done

- C source: `ggml_vec_dot_q4_0_q8_0` and `ggml_vec_dot_q8_0_q8_0` from llama.cpp commit `1579b0254`, `ggml/src/ggml-cpu/arch/arm/quants.c`. NEON (non-SVE, nrc=1) bodies copied verbatim into `kernel-port/c/ggml_kernels.c`, with a scalar C reference. Compiled via the `cc` crate with Apple clang `-O3 -mcpu=apple-m2`.
- Rust crate `kernel-port/` (rustc 1.100.1, `-C target-cpu=apple-m2`, `lto=fat`, `codegen-units=1`). Block layout identical (`#[repr(C)]`, QK=32, f16 scale as u16: 18 and 34 bytes).
- Variants: scalar indexed (bounds-checked), scalar `get_unchecked`, scalar iterator/zip, NEON intrinsics with `vmlaq_n_f32` (line-for-line port), NEON with `vfmaq_n_f32`, and `std::simd` (nightly 1.102, `portable_simd`).
- f16 to f32: scalar variants use software conversion (stable Rust has no `f16`); NEON variants use inline asm `ldr h; fcvt s, h`, same instructions clang emits for `__fp16`.
- Correctness: 1800 random rows (lengths of 1, 2, 3, 7, 16, 127, 128, 129, 1000 blocks, which exercises the odd-block tail). Worst error versus an f64 reference, relative to the sum of |terms|: all variants <= 5.2e-6 (C NEON itself has 5.2e-6 on Q8_0; Rust NEON gives identical error). PASS at tolerance 1e-5.
- Timing: simple timed loop (300k calls hot, 20 passes streaming), 9 repetitions, median and min. `black_box` on inputs. Single thread, macOS gives no core pinning. Three full runs on stable (`logs/kernel_run{1,2,3}.txt`); run 1 shown (runs 2 and 3 within about 2%).

### Results: one 4096-long row, L1-resident (ns/call, lower is better)

GB/s = bytes of x+y read per call / time (Q4_0 row pair 6656 B, Q8_0 8704 B).

| Variant | Q4_0 x Q8_0 ns | GB/s | Q8_0 x Q8_0 ns | GB/s |
|---|---|---|---|---|
| C ggml NEON (clang -O3) | 112 (run2: 106) | 59 | 86 (run2: 83) | 101 |
| Rust NEON, `vmlaq_n_f32` (verbatim port) | 124 (117) | 54 | 89.5 (89.7) | 97 |
| Rust NEON, `vfmaq_n_f32` | 128 (107) | 52 | 85 (86) | 102 |
| Rust scalar, iterator/zip (safe) | 1217 | 5.5 | 198 | 44 |
| Rust scalar, `get_unchecked` | 1240 | 5.4 | 199 | 44 |
| Rust scalar, indexed (bounds-checked) | 1336 | 5.0 | 197 | 44 |
| C scalar (autovec disabled) | 1428 | 4.7 | n/a | n/a |
| Rust `std::simd` (nightly) | 454 | 14.7 | 218 | 40 |

Run-to-run: the Q4_0 `vfmaq` number was 128/107/108 ns across three runs (the first median was a noisy sample; min 107). Treat C NEON vs Rust `vfmaq` as a tie (within 1-2%). `std::simd` was measured in a separate nightly binary; its ratio to C NEON in the same run was 2.6x (Q4_0) and 2.4x (Q8_0), and 2.7x / 2.0x in a second, slower run.

### Results: streaming matrix-vector, 16384 rows x 4096 (matrix 37.7 MB Q4_0 / 71.3 MB Q8_0)

| Variant | Q4_0 ms/pass | GB/s | Q8_0 ms/pass | GB/s |
|---|---|---|---|---|
| C ggml NEON | 1.79 | 21.1 | 1.74 | 41.0 |
| Rust NEON (`vfmaq`) | 1.82 | 20.8 | 1.75 | 40.8 |
| Rust scalar iter (safe) | 20.1 | 1.9 | 3.35 | 21.3 |

Q8_0 is memory-bandwidth-limited at about 41 GB/s single thread, so any decent vectorised code ties; Q4_0 is compute-limited (the 4-bit unpack costs instructions), and there the kernel quality matters.

### Why the gaps (assembly, `logs/asm_*.txt`)

- **C NEON vs Rust NEON, `vmlaq_n_f32`: 7-10% slower in Rust on Q4_0, about 4% on Q8_0.** The inner loops are otherwise the same: same `sdot`, same loads, same `fcvt`. The difference is that clang contracts `vmlaq_n_f32` into one `fmla.4s`, while Rust's `vmlaq_n_f32` lowers to `fmul.4s` plus `fadd.4s` (no contraction). Switching to `vfmaq_n_f32` removes the gap. It also changes rounding slightly, so a port should pick the fused form deliberately to match ggml's numbers.
- **Safe scalar Rust is 11x slower than NEON on Q4_0.** LLVM does not turn the nibble-unpack-and-multiply loop into `sdot` (no `sdot` in the Q4_0 scalar asm, 0 of 800-3800 instructions). It does vectorise the Q8_0 scalar loop (2 `sdot` in a 56-instruction function), which is why Q8_0 scalar is only 2.3x behind: it processes one block per iteration with a serial f32 accumulate and software f16 conversion, while the NEON version does two blocks with two accumulators and `fcvt`.
- **Bounds checks:** the indexed Q4_0 function has one panic call and the loop body is not otherwise longer, costing 6-7% (1336 vs 1240 ns). In Q8_0 the check was hoisted and costs nothing measurable. Iterator/zip code has no checks and is as fast as `get_unchecked`.
- **`std::simd`:** the portable form (`i8` to `i32` widen, multiply, `reduce_sum`) does not become `sdot`; it needs widening multiplies and a horizontal reduction per block (about 2.5x slower). Getting `sdot` from portable SIMD would need either a dedicated intrinsic or an `i8x16 dot` operation, which `std::simd` does not have. I could not check the asm of the simd functions because they were inlined into `main`.
- Code size: the Rust Q4_0 NEON function was about 3700 instructions against 138 for C, because LLVM fully unrolls and vectorises the tail loops with the software f16 conversion. The hot loop is unaffected; this only costs I-cache and binary size and is easy to avoid by writing the tail differently.

### Caveats for experiment B

- One CPU, one kernel family, single-thread, L1/L2 and DRAM streaming. Production ggml also has an `i8mm` (`vmmlaq_s32`) path for `nrc == 2` that I did not port; the M2 supports `i8mm`, so llama.cpp uses a faster path for prompt processing that this test does not cover.
- Intrinsic ports needed `unsafe` and `#[target_feature]`. It is the same low-level code as C; Rust added no speed and no memory-safety benefit inside the kernel itself. The safe code that surrounds kernels (tensor graph, scheduling, GGUF parsing) is where Rust's safety could matter, and this experiment does not measure that.
- No SVE (M2 has none), no x86 (AVX2/AVX-512 need separate ports).

## Caveats (all experiments)

- Shared, loaded machine; absolute CPU numbers are unreliable. Metal numbers were more stable.
- Engines were not tuned (thread counts, batch sizes, flash attention). candle and mistral.rs defaults vs llama-bench defaults.
- Different metrics definitions: llama-bench measures pp and tg separately on a clean context; candle's tg here uses a 17-token prompt; mistral.rs measures decode at context depth 4.
- Small model (0.5B) is dominated by launch and memory overheads; larger models may rank differently.
- mistral.rs Metal not measured (no Metal Toolchain).
- Qwen2.5 tokenization: candle with `Qwen/Qwen2.5-0.5B-Instruct` `tokenizer.json`; mistral.rs builds its tokenizer from GGUF metadata (passing the HF tokenizer failed with a vocabulary-size mismatch of 151665 vs 151936).

## Files

- `experiments/kernel-port/` (crate; `c/ggml_kernels.c`, `src/lib.rs`, `src/simd.rs`, `src/main.rs`; run `cargo run --release`; nightly: `CARGO_TARGET_DIR=target-nightly cargo +nightly run --release --features simd`)
- `experiments/ggml-src/quants.c` (upstream source at the pinned commit)
- `experiments/scripts/` (runners and `summarize.py`), `experiments/logs/` (raw outputs, asm)
- `experiments/models/` (1.1 GB, gitignored). Clones: `~/git/candle`, `~/git/mistral.rs`.
