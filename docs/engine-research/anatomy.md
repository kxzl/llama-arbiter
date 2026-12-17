# llama.cpp anatomy: what a Rust rewrite would involve

Snapshot: `ggml-org/llama.cpp` master `ce045362e` (2026-12-18), blobless clone at `~/git/llama.cpp`. Nothing was built. Line counts are physical lines (`wc -l`) of tracked files, no cloc/tokei on the machine; counting script was a small Python over `git ls-files`.

## Conclusion

1. A full rewrite is a bad trade. About 330k lines of host-side C/C++ would be ported by hand, while 170k+ lines of GPU shader/kernel code stay in CUDA/Metal/GLSL/WGSL/OpenCL anyway. The project then has to keep up with roughly 500 commits/month from 1,200 contributors a year.
2. Rust's strongest benefit is real but narrow: it would have prevented memory corruption in the code that parses untrusted input (GGUF loader, vocab/tokenizer, RPC, server). All 13 published GHSA advisories sit there. I rate 8 as "yes, safe Rust prevents it" and 5 as "partly", none as "no". But "prevented" mostly means "panics instead of corrupts", which is still a remote crash.
3. Rust would not make it faster. The hot paths are SIMD kernels and GPU kernels. Same LLVM backend, same intrinsics. Worse, Rust's stable `core::arch` lacks SVE, i8mm (`vmmla`), AMX tiles, RISC-V vector, LoongArch, s390x and POWER intrinsics (all nightly-only today), and llama.cpp ships hand-tuned kernels for all of those (about 38.7k lines in `ggml-cpu/arch`).
4. The core data model (`ggml_tensor` with `void *data`, byte strides, bump-allocated `ggml_context`, a graph of raw pointers, function-pointer backend vtables) maps to `unsafe` Rust. You get the syntax of Rust and few of the guarantees in the 100k-line compute core.
5. The C ABI (`llama.h`, `ggml.h`, `gguf.h`) is the natural seam for incremental adoption. It is wrapped today by `llama-cpp-2` (about 1.1M recent downloads) via cmake + bindgen. But the ABI is not stable: `llama.h` changed in 82 commits and `ggml.h` in 55 in the last 12 months.
6. Best targets, in order: (a) GGUF parser + tensor size math (1.7k lines, 5 of 13 advisories), (b) the RPC server (5k lines, 4 of 13, plus a stated "do not use RPC" policy), (c) HTTP server/glue, (d) vocab/tokenizer loading. Keep ggml compute, kernels and model graphs in C/C++.
7. If the goal is "an inference engine in Rust" rather than "llama.cpp in Rust", that already exists as separate projects (candle, mistral.rs, burn); they started from a different data model instead of porting.

## 1. Code by area

Counted source lines at `ce045362e`. "Rust changes it?" is my judgment.

| Area | Language | Lines (files) | Would Rust change this? |
|---|---|---:|---|
| ggml core (`ggml.c`, `ggml-quants.c`, backend sched/meta, alloc, opt, headers) | C/C++ | 31,693 (40) | Rewrite possible; tensor/graph/allocator core stays pointer-and-stride code, so mostly `unsafe` |
| GGUF parser `ggml/src/gguf.cpp` | C++ | 1,752 (1) | **Yes, best candidate.** Parsing untrusted bytes is where safe Rust pays off |
| ggml CPU backend (`ggml-cpu`) | C/C++ | 99,244 (69) | Partly. `ops.cpp` 13k, `repack.cpp` 5k, `ggml-cpu.c` 4k (threadpool); all raw-pointer loops over tensor memory |
| of which arch SIMD (`ggml-cpu/arch`: x86, arm, riscv, loongarch, powerpc, s390, wasm) | C intrinsics | 38,705 | Becomes `unsafe` `core::arch`; many ISAs nightly-only in Rust (see section 5) |
| of which SpacemiT IME, KleidiAI, AMX, llamafile, tiled | C/C++ | about 29,400 | Vendor kernels/libs, mostly via FFI either way |
| CUDA/HIP/MUSA backend | CUDA `.cu`/`.cuh` + C++ | 61,323 (345) | **No.** Kernels stay CUDA. Host glue could be Rust via FFI |
| Metal backend | Metal 16,373, ObjC/C++ about 21,200 | 37,599 (59) | Kernels stay MSL. Host glue could use `metal`/`objc2` crates |
| Vulkan backend | GLSL `.comp` 21,804 + C++ about 38,900 | 60,712 (224) | Shaders stay GLSL. Host C++ could be `ash`/`vulkano` |
| OpenCL backend | OpenCL C 63,486 + C++ 46,100 | 109,629 (369) | Kernels stay OpenCL C |
| SYCL backend | C++ (SYCL kernels in C++) | 60,575 (188) | No practical Rust equivalent |
| WebGPU backend | WGSL 8,182 + C++ | 18,812 (58) | Shaders stay WGSL |
| Other accelerators (Hexagon 107k, CANN, OpenVINO, ET, zDNN, virtgpu, HRX, BLAS) | C/C++ | 182,250 (419) | No. Vendor SDK dependent |
| RPC backend `ggml-rpc` | C++ | 5,132 (7) | **Yes.** Network-facing, 4 of 13 advisories |
| llama lib: loader, vocab, kv-cache, sampler, grammar, context, graph (`src/*`) | C++ | 66,571 (65) | Rewrite possible. Loader/vocab/grammar are the safe-Rust wins; kv-cache/graph code talks to ggml raw pointers |
| llama per-arch graph builders `src/models/*` | C++ | 56,361 (196) | Port is mechanical (calls `ggml_*` ops) but 196 files in churn |
| Unicode tables `unicode-data.cpp` | generated C++ | 12,253 (2) | Regenerate |
| `common/` (args, chat, jinja, peg-parser, download, sampling glue) | C++ | 49,674 (101) | Rust has clap, minijinja, reqwest; easy but large |
| `tools/server` (HTTP server, slots, router, tools) | C++ | 35,089 (37) | **Yes, natural.** axum/hyper + serde; server logic 7.4k-line `server-context.cpp` |
| `tools/mtmd` (multimodal) | C++ | 52,562 (101) | Rewrite possible; image/audio decoding of untrusted input is safety-relevant |
| other tools (cli, bench, quantize, imatrix, perplexity...) | C++ | 14,963 (35) | Easy, low value |
| Public C API headers (`llama.h` 1.8k, `ggml.h` etc. 4.8k) | C | 6,592 | Stay as the ABI boundary |
| Tests (C++) | C++ | 88,986 (89) | Would need porting too; `test-backend-ops.cpp` is the most-touched file (484 touches/yr) and compares backends against CPU |
| Python (`conversion/`, `gguf-py/`, `scripts/`) | Python | 104,783 (285) | **No.** Model conversion stays Python |
| Web UI (`ui/`) | TS/Svelte | 212,354 (1,538) | No |
| Vendored third-party (httplib, nlohmann json, miniaudio, wuffs, ...) | C/C++ | 215,897 (33) | Replaced by crates (but wuffs/miniaudio are already memory-safe by design or media codecs) |

Rollups (my arithmetic from the table):

- Host-side C/C++ that a rewrite must port: about 327k lines (ggml core 31.7k + gguf 1.8k + CPU 99.2k + llama 66.6k + models 56.4k + unicode 12.3k + common 49.7k + server 35.1k + mtmd 52.6k + tools 15.0k + RPC 5.1k + C API 1.8k). Add the GPU/accelerator host code (several tens of thousands more, depends on how many backends you keep).
- Kernel/shader code that does not change language: CUDA about 60.7k, OpenCL C 63.5k, GLSL 21.8k, MSL 16.4k, WGSL 8.2k = about 170k.
- GitHub's language stats for the repo: C++ 30.7 MB, C 9.7 MB, Python 4.2 MB, TypeScript 3.5 MB, CUDA 2.8 MB, Svelte 1.9 MB, Metal 0.8 MB, GLSL 0.3 MB. No Rust in the tree (`git ls-files '*.rs'` is empty).

SIMD intrinsic density in `ggml-cpu` + `ggml-quants.c` (grep occurrences, rough): `_mm256_` 5,187; `_mm512_` 3,100; `_mm_*` 1,942; NEON (`vld1q/vdotq/vmull/vfmaq/vmlaq`) 989; SVE (`svld/svmla/svdot`) 644; RISC-V (`__riscv*`, `vle8`) 4,976; POWER (`vec_xl/vec_ld/vec_madd`) 516; LoongArch (`__lsx/__lasx`) 798; WASM SIMD 171. Hexagon and ET backends add inline asm.

## 2. Memory-safety history

GHSA advisories (`gh api repos/ggml-org/llama.cpp/security-advisories`): 13 published, 2024-04 to 2026-03. Classification question: would idiomatic safe Rust (no `unsafe` in that layer) have prevented the memory corruption?

| GHSA / CVE | Component | Bug | Sev | Fix | Safe Rust? |
|---|---|---|---|---|---|
| GHSA-p5mv-gjc5-mwqv / CVE-2024-32878 | gguf.cpp | Uninitialized pointer freed (array alloc) | high | before b2740 | **Yes.** No uninit memory or manual free |
| GHSA-49q7-2jmh-92fp / CVE-2024-41130 | gguf.cpp | NULL deref on failed name read | med | `07283b1a9` | **Yes.** `Option`/`Result`; failure is an error, not a null |
| GHSA-mqp6-7pv6-fqjf / CVE-2024-42477 | ggml-rpc | Network `type` indexes `type_traits[]` out of bounds | med | `b72942fac` (b3561) | **Yes.** `TryFrom` on enum or bounds-checked index (panic if unwrapped, so DoS) |
| GHSA-5vm9-p64x-gqw9 / CVE-2024-42478 | ggml-rpc | Wire struct carries a raw `data` pointer, arbitrary read | med | b3561 | **Partly.** Protocol design flaw. Safe Rust cannot dereference a `u64` without `unsafe`, but a port that kept the pointer-on-the-wire design would need exactly that `unsafe` |
| GHSA-wcr5-566p-9cwj / CVE-2024-42479 | ggml-rpc | Same pointer, arbitrary write | crit | b3561 | **Partly.** Same |
| GHSA-8wwf-w4qm-gpqr / CVE-2025-49847 | llama-vocab | `size_t` to `int32_t` cast defeats length check, then `memcpy` | high | `3cfbbdb44` (b5662) | **Yes.** Slice copy is length-checked; `as` cast alone does not corrupt memory |
| GHSA-g4cc-763q-h9h6 | llama-vocab | Over-read: `special_bos_id` indexes small vocab | med | `c33fe8b8c` | **Yes** (becomes a panic at `vec[i]`, still a crash unless `.get()` is used) |
| GHSA-7rxv-5jhh-j6xx / CVE-2025-52566 | llama-vocab | Signed vs unsigned compare in `tokenize`, heap overflow | high | `dd6e6d0b6` (b5721) | **Yes** |
| GHSA-vgg9-87g3-85w8 / CVE-2025-53630 | gguf.cpp | Tensor size accumulation overflows, undersized alloc, OOB | high | `26a48ad69` | **Yes** for corruption (Vec writes are bounds-checked). Release builds wrap on overflow by default, so wrong size still possible without `checked_mul` |
| GHSA-3p4r-fq3f-q74v / CVE-2026-27940 | gguf.cpp | `mem_size` overflow, bypass of the fix above, full RCE PoC | high | `418dea39c` (b8146) | **Yes**, same caveat |
| GHSA-96jg-mvhq-q7q7 / CVE-2026-33298 | ggml.c `ggml_nbytes` | Overflow of stride math, 4 MB vs exabytes | high | `4e5b83b22` (b7824) | **Partly.** The overflow is arithmetic; the damage happens later in raw-pointer tensor kernels that a port would also write as `unsafe` |
| GHSA-8947-pfff-2f3c / CVE-2026-21869 | tools/server | Client `n_discard` negative, KV cache OOB write | low | `c78fb909b` | **Partly.** Missing input validation is a logic bug; `usize` plus checked indexing would turn the corruption into a panic, but KV memory is also touched by GPU code |
| GHSA-j8rj-fmpv-wcxw / CVE-2026-34159 | ggml-rpc | Unauthenticated RCE: `buffer=0` skips bounds validation | crit (9.8) | no patch listed; `03813c56e` (2026-11-23) reworked RPC validation | **Partly.** Logic hole plus unauthenticated network service; pointers on the wire again |

Tally: 8 yes, 5 partly, 0 no. By component: GGUF 5, RPC 4, vocab 3, server 1. Zero advisories in SIMD or GPU kernels, but kernel-level fixes exist in plain commits (examples below), so "no advisory" is not "no bug".

Caveats worth stating plainly:

- Of the "yes" cases, most would still be a **remote crash** (panic = abort), not clean error handling, unless the port also uses `Result` and `.get()`. llama.cpp already has this behavior in C: `GGML_ASSERT` appears about 7,200 times and `GGML_ABORT` about 830 times across `ggml/src`, `src`, `common`, `tools`.
- The project's own policy limits what counts: `SECURITY.md` says "Do not use the RPC backend" (quoted in GHSA-j8rj), DoS bugs are "generally not treated as vulnerabilities", and untrusted models should be run in a sandbox. There is also a periodic AI security scan (`ggml-org/security-scan-prompt`). The private disclosure program is currently disabled (fixes go in as public PRs).
- Safe Rust mostly fixes the bug classes the C code keeps re-fixing: integer overflow before allocation (three separate GHSAs, one a bypass of an earlier fix), signed/unsigned and narrowing casts (two), unchecked index from untrusted data (three).

Other recent memory-safety fixes found by `git log --grep` (none have a GHSA in the list above), all C/C++:

| Commit | Date | What |
|---|---|---|
| `8ae386707` | 2026-10-09 | OOB write in `ggml_acc`, `size_t` narrowed to `int32_t` (#30135). Core op, unsafe in Rust too, but the narrowing would need an explicit checked conversion |
| `4a7ee3126` | 2026-07-08 | OOB reads in UGM tokenizer `precompiled_charsmap` (#18750). Safe Rust: yes |
| `2149c00f4` | 2026-09-30 | Integer overflow in tensor element count, `ggml.c`/`gguf.cpp` (#29384) |
| `a6ea155d3` | 2026-09-30 | `gguf`: reject tensor size that wraps after padding (#26979) |
| `dd3417bdc` | 2026-12-07 | `int32` overflow of detokenized length, OOB read/write (#33802). Safe Rust: yes |
| `fa9704152` | 2026-05-21 | `ggml-alloc` OOB read in `ggml_dyn_tallocr_remove_block` (one-line index fix). Allocator internals; safe Rust: yes if on slices |
| `0978a6e90` | 2026-11-03 | Signed overflow in `ggml_roll` bounds check |
| `2bcdddd5e` | 2026-03-21 | RPC divide-by-zero in `deserialize_tensor` |
| `60f17f56d` | 2025-12-28 | RPC segfault on invalid endpoint string |
| `1d20e53c4` | 2025-02-06 | "fix known RCE in rpc-server", `copy_tensor` bounds check |
| `43ddab6ee` | 2025-04-28 | RPC input validation, replace aborts with errors |
| `03813c56e` | 2026-11-23 | RPC rework: typed request helpers, a bounds-checked `rpc_reader`, one validation step. The upstream project is itself moving toward "parse into typed structures", which is the Rust style, in C++ |
| `b3fa69955` | 2026-10-25 | chat: reject JSON nested more than 128 levels (stack exhaustion) |

Existing mitigation in C++: sanitizer CMake flags (`4dd34ff83`, 2025-01-18), `tests/test-gguf.cpp`, tokenizer tests; there is no fuzzing harness in the tree (`git ls-files | grep -i fuzz` finds only unrelated commits). A cheaper route to most of the same benefit would be a libFuzzer/AFL harness on `gguf_init_from_file`, vocab load and RPC deserialize, plus `__builtin_mul_overflow` helpers. I did not measure how much that would catch.

## 3. Churn

Commits per month (all branches merged to master, `git log --since`):

| Month | Commits | Month | Commits |
|---|---:|---|---:|
| 2025-12 | 381 | 2026-07 | 364 |
| 2026-01 | 301 | 2026-08 | 512 |
| 2026-02 | 283 | 2026-09 | 583 |
| 2026-03 | 425 | 2026-10 | 717 |
| 2026-04 | 385 | 2026-11 | 854 |
| 2026-05 | 451 | 2026-12 (to 12-17) | 556 |
| 2026-06 | 409 | | |

- 5,983 commits in the last 12 months (since 2025-12-17); 13,438 total since 2023-03-10. Rate is accelerating: the last 4 months average about 680/month versus about 360 in the first half of the year.
- Distinct author emails in the last 12 months: 1,213 (2,493 all time). Top by commits: Georgi Gerganov 614, Xuan-Son Nguyen 406, Aleksander Grygier 271, Pascal 246, Sigbjørn Skjæret 235, Aman Gupta 213, Adrien Gallouët 178, Jeff Bolz 124. Most contributors are one-off.
- Files touched per directory (last 12 months, file-touch counts, not lines; `numstat` was too slow on the blobless clone): web UI about 9,600 (tools/ui + ui/apps + ui/lib), `tools/server` 2,936, `src/models` 2,425, `src/` 2,209, `ggml-cuda` 1,720, `common` 1,699, `ggml-hexagon` 1,622, tests 1,416, `tools/mtmd` 1,354, `ggml-vulkan` 1,219, `ggml-opencl` 944, `ggml-sycl` 867, `ggml-metal` 818, `ggml-cpu` 560, ggml core (`ggml/src/*.c`) 303.
- Most-touched files: `tests/test-backend-ops.cpp` 484, `ggml-vulkan.cpp` 345, `src/llama-model.cpp` 271, `tools/server/server-context.cpp` 261, `ggml-cuda.cu` 226, `ggml-opencl.cpp` 221, `gguf-py/gguf/constants.py` 217, `common/arg.cpp` 209.

Reading: the churn is in GPU backends, model graphs, server and UI. The ggml core and CPU kernels are comparatively stable (303 and 560 touches), which is exactly where a rewrite would give the least safety benefit and the most unsafe code. The code that moves fastest (model graphs, backends) would be the code a rewrite has to chase.

### How fast new architectures land

Typical new-model PR size: 6 to 16 files, 90 to 900 added lines, touching `src/llama-arch.{h,cpp}`, `src/llama-model.cpp`, one new `src/models/<arch>.cpp`, `gguf-py/gguf/constants.py` and a Python converter in `conversion/`. Examples (PR dates from `gh pr view`; model release dates for the 2026 models not verified, so I report PR create-to-merge):

| PR | Arch | Created | Merged | Size |
|---|---|---|---|---|
| #14939 | GLM-4.5 family | 2025-07-29 | 2025-08-04 | +594, 15 files. Model released 2025-07-28, about 7 days |
| #15091 | gpt-oss | 2025-08-05 | 2025-08-05 | +2,943, 83 files. Day-0 support: new MXFP4 type, new `ggml_add_id` op, attention sinks; touched CPU x86/arm kernels, CANN and more in one PR |
| #16095 | Qwen3-Next | 2025-09-18 | 2025-11-28 | +1,345, 16 files. Model released about 2025-09-11. About 11 weeks because it needed new ggml attention ops (correctness first, speed later) |
| #31779 | Kimi-K3.1-Pro | 2026-11-06 | 2026-11-06 | +919, 15 files, same-day |
| #32301 | MiniMax-M3.1 | 2026-11-15 | 2026-11-15 | +88, 6 files, reuses existing pieces |
| #33485 | Amazon-FMR/Ergo | 2026-12-01 | 2026-12-02 | +431, 13 files |
| #34205 | Aion Instruct | 2026-12-09 | 2026-12-17 | +125, 12 files, reuses Qwen3 graph |

Takeaway: a new architecture is usually a day to a week of work by someone outside the core team, written against the C++ `llm_graph` builder and a Python converter. Architectures needing new ggml ops are slow (Qwen3-Next) and then touch every backend. A Rust rewrite would raise the barrier for that contributor base and fork the ecosystem away from the Python converters and `gguf-py` constants unless those stay as the shared spec.

## 4. How the C patterns map to Rust

| Pattern in llama.cpp | Evidence | Rust fit |
|---|---|---|
| Bump arena `ggml_context` (`mem_buffer`, `ggml_object` list with `offs`/`size`, `no_alloc` flag) | `ggml/src/ggml.c:983-1012` | Fits `bumpalo`-style arenas, but tensors and graph nodes hold raw pointers into the arena and into each other. Lifetimes would be `'arena` everywhere, or index handles (the style candle avoids with `Arc<Tensor>`) |
| `void * data` plus byte strides `nb[4]` over quantized block layouts | `struct ggml_tensor` at `ggml/include/ggml.h:521-553`; `ops.cpp` has about 600 pointer casts and about 400 `nb*` stride uses | Inherently `unsafe` pointer arithmetic. Typed strided views help in float kernels, much less in block-quantized types and views (`view_src`, `view_offs`) |
| Tensor graph as pointers (`src[GGML_MAX_SRC]`, `view_src`), cyclic via views | same struct | Doable with arena + indices, a different design from ggml |
| Function-pointer backend vtables (`ggml_backend_i`, `ggml_backend_buffer_i`, `..._device_i`, `..._reg_i`; about 30 callbacks per buffer type/buffer) | `ggml/src/ggml-backend-impl.h` | Maps well to traits (`dyn Backend`), except that every backend is a C++/CUDA/ObjC library with its own lifetime rules; they would sit behind FFI |
| Backend registry with `dlopen` / `LoadLibraryW` for dynamically loaded backends | `ggml-backend-dl.cpp`, `ggml-backend-reg.cpp` (a 3-line wrapper) | `libloading` crate, fine. But Rust has no stable ABI, so loaded backends must expose a C ABI anyway |
| Hand-rolled threadpool: `atomic_int` barriers/chunk counters, condvar, polling with `cpu_relax`, optional OpenMP, cpumask pinning, priorities | `ggml-cpu.c:496-532` (46 `atomic_` uses, 31 `ggml_barrier` calls) | Doable (`std::sync::atomic`, `core::hint::spin_loop`), but all workers write disjoint rows of one tensor buffer through raw pointers, which the borrow checker cannot express. `rayon` would change the scheduling model; the custom pool exists for latency |
| mmap model loading with `madvise`, prefetch ranges, lazy ranges, NUMA, mlock; Win32 equivalents | `src/llama-mmap.cpp` (about 1.1k lines) | `memmap2` covers the basics; the tuned parts need `libc`/`unsafe`. Tensor data points into the map for the model's lifetime, so tensors borrow from the model |
| Global state: `g_abort_callback`, `g_logger_state`, timer statics, `ggml_critical_section`, backend registry singleton | `ggml/src/ggml.c:246, 287, 540, 1657, 8319, 8337` | Small; `OnceLock`/`static Mutex` |
| Mixed ownership: about 372 raw `new`/`delete` and 462 `unique_ptr`/`shared_ptr` mentions in `src/` | grep | The C++ side is already partly RAII; most of its remaining raw `new/delete` is the sort of thing a port would clean up. Exceptions (`throw` appears 563 times in `src/`) become `Result` |
| C++ exceptions crossing the C ABI | issue #26047 (2026-07): `mtmd_bitmap_init` etc. can throw `std::bad_alloc` through `extern "C"`, UB for Rust callers | An argument for Rust bindings being careful, and for an `extern "C"` shim that catches everything |
| `GGML_ASSERT` as input validation (about 7,200 uses) | grep | Rust equivalent is `assert!`/`Result`; same crash semantics unless each is turned into an error path, which is real work |
| Compile-time dispatch by `#if defined(__AVX2__)` etc. in 100+ places, runtime CPU feature detection in `arch/*/cpu-feats.cpp`, `GGML_CPU_ALL_VARIANTS` | `ggml-cpu/arch*`, `arch-fallback.h` | `#[target_feature]` + `is_x86_feature_detected!` works for x86/ARM; the other ISAs lack stable detection/intrinsics (next section) |
| C++ templates for type-specialised kernels (`ggml_compute_forward_dup_flt<src_t,dst_t>`, tinyBLAS in `llamafile/`) | `ops.cpp` | Generics and const generics cover this; some SFINAE-style code needs redesign |

## 5. Rust SIMD availability (checked against doc.rust-lang.org on 2026-12-17)

| Feature used by llama.cpp kernels | Rust `core::arch` status |
|---|---|
| AVX/AVX2/FMA (`_mm256_fmadd_ps`) | Stable since 1.27 |
| AVX-512 (`_mm512_dpbusd_epi32`, `_mm512_fmadd_ps`) | Stable since 1.89 |
| AMX tiles (`_tile_dpbssd`) | Nightly-only |
| NEON (`vld1q_f32`) | Stable since 1.59 |
| NEON dot product (`vdotq_s32`) | Stable only since 1.98 |
| ARM i8mm (`vmmlaq_s32`) | Nightly-only |
| ARM SVE (`svld1_f32`) | Nightly-only |
| WASM SIMD128 (`f32x4_add`) | Stable since 1.54 |
| RISC-V (module page marked "Experimental") | Nightly-only |
| LoongArch64, s390x, POWER (module pages "Experimental") | Nightly-only |

The RISC-V file alone is 6.6k lines (`arch/riscv/quants.c`) plus 1.7k repack; LoongArch 2.3k; POWER 2.3k; s390x 1.5k. A Rust port either needs nightly, or `asm!`, or FFI to the existing C for those targets. Because llama.cpp is used on those targets (and on x86/ARM with i8mm/SVE/AMX for speed), "keep the C kernels and link them" becomes the pragmatic answer, which defeats the point of a rewrite for about a quarter of the CPU backend.

## 6. C ABI and incremental adoption

- Public surface: `llama.h` (246 `LLAMA_API` functions, 9 `DEPRECATED` marks), `ggml.h` (384 `GGML_API`), `gguf.h` (61), plus per-backend headers; all wrapped in `extern "C"`.
- Stability is weak. In the last 12 months: `llama.h` 82 commits, `ggml.h` 55, `ggml-backend.h` 22, `gguf.h` 4. Structs are passed by value with new fields added over time (`llama_context_params` gained `n_rs_seq`, `ctx_type`, `n_outputs_max_per_seq`...). The build tag is `bNNNNN` (latest `b13432`), 9,203 tags; there is no semver for the ABI.
- Existing Rust bindings (`utilityai/llama-cpp-rs`, crates `llama-cpp-2` and `llama-cpp-sys-2`, 0.1.161, about 2.4M total downloads, about 1.08M recent): `llama-cpp-sys-2` vendors llama.cpp as a git submodule and builds it with `cmake` via `build.rs`, generating bindings with bindgen; it carries Android NDK, Emscripten and aarch64 feature workarounds. `llama-cpp-2` wraps context, model, batch, sampling, GGUF, grammar, speculative decoding, `mtmd` and a llguidance sampler. Repo pushed 2026-12-16. This shows Rust can consume llama.cpp; it shows nothing about replacing it.
- Rust-native alternatives exist and are active: candle (21.6k stars, pushed 2026-12-17; has its own GGUF reader and quantized kernels), mistral.rs (7.9k stars, built on candle), burn. `rustformers/llm` (ggml bindings plus Rust model code) was archived in 2024 (last push 2024-06-24). So prior art on "Rust around ggml" died on maintenance burden, while "Rust, new tensor stack" lives.
- Upstream sentiment: the only "Rewrite in Rust" issue (#23283, 2026-05-18) was closed within the day as a joke ("Good God no"). Downstream demand is about the C API instead (#34044 zero-copy batch/logits boundary for Rust/Go/Python; #27469 expose speculative decoding in `llama.h` for downstream bindings, closed).

Incremental path, if the goal were to bring Rust in:

1. Extract the GGUF reader as a standalone safe Rust crate that exposes the existing `gguf.h` C ABI (`gguf_init_from_file`, `gguf_get_*`), then link it in place of `gguf.cpp`. Interface is narrow (61 functions), 1.7k lines, 5 of 13 advisories, and `test-gguf.cpp` already exists as a conformance test. Cargo in CMake is the cost.
2. Same for the RPC server and wire protocol (5.1k lines; wire format is documented by the typed table in `03813c56e`).
3. Put the HTTP server (35k lines) in Rust around `libllama` via `llama-cpp-2`-style bindings.
4. Stop there. Leave ggml core, kernels, backends and `src/models` in C/C++.

Costs of that path: a second toolchain in CMake and CI (the repo's CI matrix includes s390x, ppc64le, Android, Hexagon, WASM, many more), build-time and binary size, an ABI that moves weekly, and no Rust in the platforms where only vendor C compilers exist (Hexagon, CANN, ET).

## 7. Where Rust would and would not help

| Helps | Does not help |
|---|---|
| Untrusted-input parsing: GGUF, vocab/tokenizer (including UGM charsmap), chat JSON, RPC, HTTP, multimodal image/audio decoders. This is where all 13 GHSAs live | GPU kernels (CUDA, Metal, Vulkan, OpenCL, SYCL, WGSL): about 170k lines, own languages |
| Integer overflow before allocation and narrowing casts, when combined with `checked_*`/`TryFrom` discipline | SIMD kernels: need `unsafe`; several ISAs not stable in Rust |
| Null/uninitialized pointer bugs; use of freed objects in server slot/queue code | Tensor and graph core: raw pointers and strides remain, so `unsafe` stays |
| Concurrency in server/router code (Send/Sync) | Performance; compute is bound by kernels and memory bandwidth |
| Error handling instead of 7k+ `GGML_ASSERT` aborts (if someone does the work) | The model-architecture contribution flow (C++ graph builders + Python converters by 1,200 contributors a year) |
| Packaging for crates users (but `llama-cpp-2` already exists) | Backends that exist only as vendor C/C++ SDKs |

## Method and limits

- Clone: `git clone --filter=blob:none`; line counts via a Python script over `git ls-files` (file extensions mapped to language); intrinsic counts by `grep -o`, so they count tokens, not distinct kernels.
- Advisories from `gh api repos/ggml-org/llama.cpp/security-advisories` (13 entries; response saved only in scratch). Safe-Rust classification is my reading of each advisory text and fix commit, not a reproduction.
- Churn: `git log --since=2025-12-17`; file-touch counts rather than added/deleted lines because `--numstat` on a blobless clone stalled fetching blobs (I stopped that job).
- 2026 model release dates were not verified; for those I give PR create-to-merge only. GLM-4.5, gpt-oss and Qwen3-Next release dates are from memory and the PR bodies.
- Rust stability data fetched from doc.rust-lang.org on 2026-12-17; the stable release current at that date was not checked, so "1.98" for NEON dot may already be stable for you.
- No build, no benchmarks (another agent owns that). A claim that Rust is equally fast as C++ here rests on the shared LLVM backend and on the hot loops being intrinsics/GPU kernels, not on a measurement.
