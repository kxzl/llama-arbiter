# Design survey: a fresh local LLM engine for GGUF, inspired by llama.cpp

Date: 2026-12-17. Companion to `landscape.md` and `anatomy.md` in the same folder.
Labels: **UNVERIFIED** = I could not confirm from a primary source. **Self-reported** = vendor or author numbers nobody independent reproduced. **Third-party** = measured by someone other than the project. **My judgment** = inference, not a cited fact.
No benchmarks were run for this survey (another agent is using the machine). Every number below is from a cited source.

## Conclusion

**Where the speed is.** Single-user decode is memory-bandwidth bound. llama.cpp already reaches 57 to 89% of nominal bandwidth on Apple chips (derived, [lithos-metal research doc](https://github.com/lithos-ai/lithos-metal/blob/46b2bc4cda57826c072d94afe90a58633aaeb6d9/docs/research/apple-inference-systems.md)). The same doc estimates remaining headroom for an overhead-free engine at only 1.15 to 1.35x for dense models of 7B and up, and 1.5 to 2.5x for small and MoE models (derived, not measured). Better kernels cannot give 2x on the models people run. **Algorithms that read the weights fewer times per token can**: speculative decoding gives 1.9 to 6x on the right workloads (section 3).

**Where the simplicity is.** The size of llama.cpp comes from kernels times formats times backends, not from the engine idea. A 3,000-line engine (calm) reaches 85 to 92% of bandwidth on one GPU at batch 1. A tinygrad-style pure-tensor GGUF reader covers about 25 ggml types in 321 lines. The honest design is therefore: **a small IR with a slow, obviously correct reference for every op, plus optional fast kernels that are tested against the reference**. A pure compiler with no hand kernels is not competitive today (10x slower than llama.cpp on Apple Silicon, third-party, April 2026).

**Where the safety is.** All 13 llama.cpp GHSAs sit in untrusted-input code (`anatomy.md`), and three of the GGUF ones are the same bug class (size arithmetic overflow, one a bypass of the previous fix). A single validated GGUF view that does all size math once, in checked arithmetic, removes the class. This is cheap (about 2k lines) and independent of how fast the kernels are.

### Ranked list of ideas to adopt

| # | Idea | Expected gain | Cost | Evidence strength |
|---|---|---|---|---|
| 1 | Speculative decoding as a first-class, default-on path: n-gram lookup (free) plus MTP heads and block drafters (DFlash-style) when the GGUF provides them; later tree verification | 1.9x (MTP, third-party, RTX 4090), up to 6x on file edits (n-gram, third-party), 4.2x self-reported on Apple M5 (tree) | Medium. Needs multi-token verify attention with a mask, rejection sampling, drafter loading | Strong for coding and edit workloads. Weak for prose (DFlash 0.69x on an essay) |
| 2 | Validated zero-copy GGUF view: one parser, all offsets and sizes checked once with checked integer math, hands out typed slices. Plus fuzz targets from day one | Removes the dominant CVE class (size overflow in the loader). No speed change | Low (about 2k lines) | Strong (llama.cpp GHSAs, safetensors design, existing Rust GGUF parsers) |
| 3 | Small op IR where every op has a reference implementation, and fast kernels are optional overrides keyed by (op, dtype, device), differential-tested against the reference | Maintainability, not speed. Halide-style codec research got 3.7x less code than GGML and at least 95% of its speed in 91% of cases (Apple M3 Max) | Medium | Medium. Pattern is live in tinygrad (`SLOP=0` falls back to pure ops). The Halide numbers are one research paper |
| 4 | Record-once, replay-many decode: plan and allocate everything at load, zero allocation in the loop, one command buffer or graph per token (or per N tokens), GPU-resident sampling | 1.04 to 1.56x on small and MoE models vs llama.cpp (self-reported, M4 Pro, BaseRT). 1.10 to 1.17x for one llama.cpp dispatch change (merged PR #15929). Little for dense 7B+ | High for the Metal/CUDA specifics, low if designed in from the start | Medium. Mostly vendor numbers |
| 5 | Models as data: per-architecture table of config keys plus a small library of block types (attention variants, gated FFN, MoE FFN, SSM/linear attention), not one C++ file per architecture | Cuts per-model work from 6 to 16 files (llama.cpp) toward one table row plus a test | Medium. Exotic blocks still need code | Medium. tinygrad's `TransformerConfig` and mlx-lm show the pattern; no one has done it for the whole zoo |
| 6 | Prefix cache (radix tree over token blocks) with block-table KV, spill to SSD | Skips prefill for repeated prefixes. Matters for agent and chat loops. SGLang reports up to 6.4x (whole system, server workload) | Low to medium | Medium for local use (strong for servers) |
| 7 | Asymmetric KV quantization (keys 8-bit, values 4-bit) with dequant fused into the attention kernel | 47 to 72% KV memory saved. Without fusion llama.cpp loses up to 45% decode speed at 64K | Medium | Medium. Key quality finding is consistent across sources; speed finding is one A100 test |
| 8 | Weight residency manager for MoE: experts as separately mapped units, streamed from SSD on demand | Makes models larger than RAM run: 4.4 tok/s for a 397B MoE on a 48 GB MacBook (project README, UNVERIFIED independently) | Medium | Medium. Several independent projects converge on it |
| 9 | Load-time repack of GGUF blocks into a device-friendly layout, cached on disk | Part of kernel speed (llama.cpp already repacks on CPU). Lets you keep GGUF as the interchange format | Low to medium | Medium |

### Not worth adopting now

- **Search or auto-schedule compilers as the only source of kernels.** No published number shows one matching llama.cpp decode on Apple Silicon or consumer GPUs. See section 1.
- **Megakernels in the core.** Gains are real on H100 (1.58x vs vLLM at batch 1, self-reported) but MLX maintainers declined one over per-architecture maintenance cost, and some fusion experiments were slower.
- **A new quantization format.** uzu and BaseRT both did it for speed. It splits you from the GGUF ecosystem. Repack at load (idea 9) gets part of the benefit.
- **Full continuous batching and PagedAttention scheduling.** Built for many users. A block table (idea 6) is the cheap part worth keeping.
- **Wasm for the GGUF parser.** A parser written in safe Rust does not need it, and the Wasm tools have their own escapes (section 4).

### Recommended shape (My judgment)

```
gguf-view     safe, no deps, fuzzed. mmap + validated table. The only code that sees raw file bytes.
ir            ~25 ops, static shapes, validated once at load. Closed set (a file cannot add ops).
models        arch table: GGUF keys -> block list. Blocks build IR. Data first, code only for new blocks.
ref           reference executor for every op (plain Rust, slow). The test oracle and the first backend.
kernels-*     one crate per backend. `unsafe` lives only here. Each kernel: safe signature, shapes checked by the plan.
runtime       plan + arena allocator, KV block table, prefix cache, speculative driver, record/replay decode.
server        local-only by default, no RPC, no tool execution, request caps, runs under a sandbox profile.
```

Acceptance test borrowed from calm and zeux: report achieved GB/s over peak GB/s per model. Fast enough means 80%+ on dense decode ([LLM inference speed of light](https://zeux.io/2024/03/15/llm-inference-sol)).

---

## 1. Compiler and search approaches

### How close do they get to llama.cpp? (published numbers only)

| Project | Number | Hardware and model | Source and label |
|---|---|---|---|
| tinygrad | 4.29 tok/s vs llama.cpp about 74 (about 17x slower) | M4 Pro Metal, Qwen3-4B Q4 | [Lucebox](https://lucebox.com/blog/egpu-myth), citing Alex Ziskind tests, 2026-04-14. Third-party. Article says tinygrad's NVIDIA backend was "months old" |
| tinygrad | 3.84 tok/s vs llama.cpp 110 to 130 | NVIDIA card, Qwen3.6-35B-A3B IQ3_XXS | [tinygrad issue #17316](https://github.com/tinygrad/tinygrad/issues/17316), 2026-07-31 (read from search snippet; the issue page returned 404 to my fetcher, UNVERIFIED beyond the snippet). Reads about 83 GB per token: the MoE expert gather did not stay sparse |
| Luminal (CUDA) | 36k tok/s vs vLLM 26k, TensorRT-LLM 28k | 8x H100, GPT-OSS 120B, aggregate throughput | Luminal homepage chart via [explainx](https://explainx.ai/blog/luminal-25m-series-a-inference-compiler-multi-chip-2026). Self-reported, "not independently reproduced" |
| Luminal (CUDA) | "about 80% of theoretical max" | H100, Q8 Llama 3 8B | [README](https://github.com/luminal-ai/luminal#readme). Self-reported |
| Luminal (Metal) | 15 to 25 tok/s | M-series, Q8 Llama 3 8B | Old README text in the [kvark fork](https://github.com/kvark/luminal). Q8, not comparable to Q4 numbers; current README has no Apple number. UNVERIFIED for today's code |
| Halide codec scheduling | median 1.13x vs GGML kernels; at least 95% of GGML speed in 91.0% of cases with a format-specific kernel | Apple M3 Max CPU and GPU, 347 kernels for 31 formats | [arXiv 2611.17526](https://arxiv.org/abs/2611.17526). One research paper, microbenchmark level, not an end-to-end engine |
| IREE | 23,000 ms/token raw, 421 ms with paged KV, vs llama.cpp 84 ms | CPU, LLVM dev meeting quick talk | [slides](https://llvm.org/devmtg/2025-10/slides/quick_talks/eom.pdf). A hobbyist debugging story, not a benchmark. Shows how far a compiler-only path starts from |
| IREE RISC-V | 0.02 to 0.99 tok/s decode after adding hand-tuned microkernels (50x) | RISC-V, Llama 3.2 1B | [arXiv 2508.14899](https://ar5iv.labs.arxiv.org/html/2508.14899). Lesson: even a compiler needs hand microkernels for quantized matmul |
| MLC-LLM | "MLX and MLC-LLM lead overall performance"; MLC lowest TTFT on moderate prompts; llama.cpp "highly efficient for lightweight single-stream use" | M2 Ultra, Qwen2.5 | [arXiv 2511.05502](https://arxiv.org/abs/2511.05502). I could not extract the tables (PDF text not readable by my fetcher), so no numbers. Published Oct 2025, old builds |
| MAX / Mojo | M5 decode kernel measured at about 540 GB/s, 88% of 614 GB/s peak (bf16 Llama-8B) | Apple M5 | [MAX kernel docs](https://max.modular.com/api/mojo/linalg/matmul/gpu/apple/fp4_gemv). Kernel-level, hand-written Mojo, no head-to-head vs llama.cpp found |
| MAX 24.4 | "7x lower latency than llama.cpp context encoding" | macOS | [Modular blog](https://modular.com/blog/max-24-4-introducing-quantization-apis-and-max-on-macos). Vendor claim from a 2024 release (page date shows 2026-01-07, UNVERIFIED), old |
| Triton on Apple | Proofs of concept only | | [triton-metal](https://github.com/mocusez/triton-metal) ("Proof of Concept"), [triton-msl](https://github.com/bledden/triton-msl) ("alpha"). No LLM decode numbers |

**What to take from it.**
- Every compiler path ends up with hand-written inner kernels for quantized matvec (tinygrad ships `slopkernels`, 4,263 lines of templated AMD kernels for its LLM module, with `SLOP=0` falling back to pure ops; IREE needed microkernels; Halide needed a hand-authored schedule library).
- The compiler's value is fusion of the many small ops, correctness against a reference, and portability across targets, not replacing the matvec kernel.
- Where compilers do win is at data-center scale with batching (Luminal, TensorRT-LLM style). That is not the local single-user case.

### Notes per project

**tinygrad** ([repo](https://github.com/tinygrad/tinygrad), 34.3k stars, MIT, last push today). Lazy tensor graph, kernel fusion, BEAM search over kernel options. Hard line cap: CI step "Repo line count <= 26000 lines" (`MAX_LINE_COUNT=26500 python sz.py` in `.github/workflows/test.yml`). My count of non-blank, non-comment Python in `tinygrad/` excluding autogen: 27,114 (includes viz and runtimes). The UOp IR enum has 74 members (`grep -c "= auto()"` in `tinygrad/uop/__init__.py`), so "about 25 primitive ops" describes the user-facing elementwise, reduce and movement ops, not the full IR. The LLM module `tinygrad/llm/` is 2,663 lines (model.py 1,754, gguf.py 321, serve.py 253). `gguf.py` dequantizes Q4_0 through Q6_K, all IQ types, MXFP4, NVFP4 and Q1_0 as plain tensor expressions, which the compiler fuses. That is the strongest evidence that "quant formats as data and expressions" is workable. Weakness: speed (table above), long JIT warm-up (about 5 s TTFT in the Lucebox test).

**Luminal** ([repo](https://github.com/luminal-ai/luminal), Rust, 3.1k stars, Apache-2.0 per GitHub). Current README: "Everything in Luminal boils down to 15 primitive ops" (Log2, Exp2, Sin, Sqrt, Recip, Add, Mul, Mod, LessThan, SumReduce, MaxReduce, Iota, Gather, Scatter, Cast). Uses equality saturation (egglog) plus search to pick fusion and tiling, says it rediscovers Flash Attention. "Model semantics are immutable": the compiler may not change precision. Size by my count: `src/` 32.7k Rust lines, plus `luminal_cuda_lite` 41.3k, `luminal_metal` 12.1k (non-blank, non-`//`, includes tests). Commercial company ($25M raise per explainx, UNVERIFIED) with a hosted service, so the open core's direction follows their cloud. The README also warns that the crates.io version is out of date.

**MLC-LLM / TVM** ([mlc-llm](https://github.com/mlc-ai/mlc-llm) 23.5k stars, [tvm](https://github.com/apache/tvm) 14.0k). Python-heavy compiler stack, paged KV and batching built in. One data point on dispatch overhead: TVM PR #18877 took a 0.5B model from 238 to 466 tok/s by sharing a Metal encoder (cited in the lithos doc). Heavy toolchain, not simple.

**IREE** ([repo](https://github.com/iree-org/iree), C++, 4.1k stars). MLIR compiler and small runtime. See table: compiler-only decode is far behind.

**Triton**. CUDA and ROCm first. Apple is community PoCs only. Not usable as a base for a Mac-first engine.

**Mojo / MAX** ([modular](https://github.com/modular/modular), 30.3k stars, license shown as NOASSERTION). Has Apple GPU kernels with decode GEMV tuned for bandwidth. Closed-ish toolchain and language, so it contradicts "simple and maintainable by us".

**ThunderKittens** ([repo](https://github.com/HazyResearch/ThunderKittens), CUDA, last push 2026-09-12). Tile primitives for CUDA. Its Llama-1B megakernel ([Megakernels](https://github.com/HazyResearch/Megakernels)) is the reference for megakernel decode on H100. A third-party study ([arXiv 2611.00495](https://arxiv.org/pdf/2611.00495)) says residency can mislead: splitting it back into separate kernels with programmatic dependent launch cost only 5.7% decode latency. Cohere's [megakernel](https://github.com/cohere-ai/cohere-megakernel) reports 62% of H100 speed of light at batch 1 and 1.58x vLLM (self-reported). Not for Apple. A Metal tile port (ThunderMittens) exists from my memory, UNVERIFIED, not checked.

**Halide-style scheduling.** The one idea here I would copy (My judgment): write the dequantizer for each format once, as a `decode_block` function, and derive every matvec and matmul variant from it by generic instantiation (Rust generics on CPU, templated source for MSL/CUDA, as tinygrad's slopkernels does). The paper's measurement is that this removes most of the hand-written format-times-activation matrix: GGML has a tiled kernel for only 8 of 54 weight-activation pairs on the authors' Arm CPU.

---

## 2. Minimal engines: lines of code vs speed

Line counts are my own shallow-clone counts of non-blank, non-comment lines (`//` for C-family; `#` for Python). Whole-repo counts include tests and vendored code, so treat them as upper bounds.

| Engine | Code | Speed evidence | Notes |
|---|---|---|---|
| [llama2.c](https://github.com/karpathy/llama2.c) | `run.c` 672 lines | Educational, CPU, fp32 | No quantized GPU path. Last push 2024-08 |
| [calm](https://github.com/zeux/calm) (zeux) | 3,036 lines of C, CUDA, Metal, headers (`src/`) | RTX 4090: Mistral 7B fp16 65 tok/s at 925 GB/s, Llama3 8B fp8 120 tok/s, gf4 225 tok/s ([README](https://github.com/zeux/calm#readme), self-reported). Independent author comparison: Mistral-7B fp16, 4090: calm 66.0, llama.cpp 61.0, yalm 63.8 ([yalm](https://github.com/andrewkchan/yalm), single-author test). Apple: M1 Max Llama3 8B fp8 44 tok/s, 332 of 400 GB/s | Archived 2025-05. Own safetensors-based format, one sequence, serial prefill, no GGUF. Proof that bandwidth-limited decode is a few thousand lines |
| tinygrad LLM | 2.7k lines (llm module) on a 27k-line framework, plus 4.3k lines optional AMD kernels | Table in section 1 | Slow on Apple and NVIDIA, best on AMD paths per its own kernel set |
| [ZML](https://github.com/zml/zml) | 147k Zig lines in the whole repo (includes vendored and tooling, UNVERIFIED split) | LLMD alpha, 5 hardware targets. M3 Max: Gemma-4-26B-A4B bs=16 110 tok/s aggregate. No llama.cpp comparison on its page ([post](https://zml.ai/posts/llmd)) | Zig + MLIR + OpenXLA + Bazel. Ahead-of-time compile into one hermetic artifact. DFlash built in. Alpha. Heavy build system |
| [uzu](https://github.com/trymirai/uzu) | 129k Rust lines in the whole repo | See section 3: 92.1 vs 22.0 tok/s on M5 with speculative decoding (self-reported) | Rust + Slang/Metal shaders, own Mirai format, Apple-only, now brew-installable app |
| [BaseRT](https://github.com/basecompute/baseRT) | GitHub shows about 2.9 MB Rust, 326 KB C (the paper calls it C++; I did not resolve the mismatch) | M4 Pro decode vs llama.cpp: 1.56x (Qwen3 0.6B Q4), 1.28x (Llama 3.2 1B Q4), 1.15x (3B Q4), 1.07x (Gemma 4 26B-A4B), 1.04x (Qwen3 30B-A3B). MLX is faster than BaseRT on Gemma 4 26B-A4B (0.90x). Gains shrink as models get bandwidth-bound ([arXiv 2607.00501](https://arxiv.org/html/2607.00501), self-reported, two devices) | Hand-written Metal kernels, fused dequant in matmul, no allocation after load, amortized CPU-GPU sync. Own `.base` quantized format. Single device, no continuous batching in the paper |
| [lithos-metal](https://github.com/lithos-ai/lithos-metal) | Python generator, 363 stars | Generates Metal megakernels, DSpark speculative decoding | Young. Its research doc is the best Apple overhead survey I found |
| [minfer](https://github.com/yusiwen/minfer) | Rust, 0 stars | None found | Design is the closest to what this document recommends: declarative compute graph, CPU and Metal backends, "inspired by llama.cpp". Single-author toy |
| [oxillama-gguf](https://docs.rs/crate/oxillama-gguf/latest), [anamnesis](https://docs.rs/anamnesis/latest/anamnesis/parse/gguf) | GGUF parsers | n/a | Bounds-checked cursor over `&[u8]` plus memmap2; zero-copy tensor slices. Useful as prior art for idea 2 |

**MLX and mlx-lm** ([mlx](https://github.com/ml-explore/mlx) 29.5k stars, [mlx-lm](https://github.com/ml-explore/mlx-lm) 8.0k). Lazy graph recorded until `eval()` ([docs](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)); docs say MLX does not yet compile and rerun graphs. Unified memory: arrays live in one pool, device is chosen per operation ([docs](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)). mlx-lm has 130 entries in `mlx_lm/models/` (each architecture is a Python file), while llama.cpp has 196 in `src/models/`. Decode speed vs llama.cpp is a wash, in both directions, depending on who measures:

| Source | Hardware | Result |
|---|---|---|
| [BillyMRX1/apple-silicon-llm-bench](https://github.com/BillyMRX1/apple-silicon-llm-bench) | M5 Max | MLX-LM decode faster in 8 of 8 configs, +1.9% to +11.5%. Different quant formats (MLX 4-bit vs Q4_K_M) |
| [bluehawana eval](https://github.com/bluehawana/qwen4-35b-a3b-m5max-eval) | M5 Max | Qwen4-35B-A3B: MLX decodes slower than llama.cpp, reads prompts about 2x faster |
| [contracollective](https://contracollective.com/blog/llama-cpp-metal-vs-mlx-backend-apple-silicon-2026) | M4 Max | Llama 3 8B Q4_K_M: llama.cpp 71.3 vs MLX 65.8 decode (+8%). Old builds (b3950) |
| [local-llm.net](https://local-llm.net/compare/llama-cpp-vs-mlx) | M4 Max | MLX 5 to 25% faster depending on size. Low-quality source, UNVERIFIED |
| [vllm-mlx paper](https://arxiv.org/pdf/2601.19139v1.pdf) | M4 Max | 21 to 87% higher throughput than llama.cpp, with continuous batching scaling to 4.3x at 16 concurrent requests |

Reading: single-stream, the two are within about plus or minus 15%. Throughput under concurrency is where llama.cpp-style single-sequence engines lose. The "MLX 3x faster" headlines trace to Ollama's MLX backend on M5 using Neural Accelerators (prefill 1,154 to 1,810, decode 58 to 112 tok/s, [Ollama release numbers quoted here](https://medium.com/@michael.hannecke/choosing-an-on-device-llm-runtime-on-apple-silicon-a-decision-framework-beyond-benchmarks-2449067b8b67)) and compare different quants and model versions.

**Apple overhead numbers worth knowing** (from the [lithos research doc](https://github.com/lithos-ai/lithos-metal/blob/46b2bc4cda57826c072d94afe90a58633aaeb6d9/docs/research/apple-inference-systems.md), derived or cited by it):
- Per-token time is about fixed cost plus bytes divided by 0.85 times bandwidth. Fixed cost is dispatch count times 2.5 to 5 microseconds, plus submits and syncs.
- MLX on M3 Ultra: about 2.75 microseconds per tiny dependent kernel, about 20 microseconds per command-buffer boundary, a decode step spans 45 to 90 buffers. CPU-GPU sync is about 181 microseconds per crossing.
- Measured wins: concurrent dispatch in llama.cpp 1.10 to 1.17x (PR #15929), MoE routing and reduce fusion 1.12 to 1.16x on Qwen3.5-35B-A3B (PR #28948). Cumulative overhead-only wins so far about 1.25 to 1.3x.
- Fusions that did not help: a fully fused kernel 8% slower, a fused cast+norm+projection prologue 22x slower, dependent GEMVs showing no gain from fusion.
- llama.cpp bandwidth use for LLaMA-7B (derived): M4 Max 40c Q4_0 57%, M3 Max 62%, M5 Max Q4_0 73%, M5 Pro 80 to 89%.
- No surveyed open engine ships a whole-decode-loop indirect command buffer. gpt-oss's Metal code encodes N decode tokens into one command buffer with GPU sampling and is "the closest open prior art".

---

## 3. Serving-side ideas that matter for local use

| Idea | Local relevance | Evidence |
|---|---|---|
| **Speculative decoding** | **High.** Batch-1 decode wastes compute; verifying k tokens costs about the same weight reads as one | See below |
| Prefix caching (RadixAttention) | High for agents and chat (long shared system prompt, tool schemas, history) | [SGLang, arXiv 2312.07104](https://arxiv.org/abs/2312.07104): up to 6.4x throughput for the whole system (not RadixAttention alone). Splash ships prefix cache plus optional SSD cache ([doc](https://github.com/incoai/splash/blob/main/docs/performance.md)) |
| PagedAttention | Low as a throughput tool. Medium as a data structure (blocks make prefix sharing and cache eviction simple) | [vLLM, arXiv 2309.06180](https://arxiv.org/abs/2309.06180): 2 to 4x throughput over FasterTransformer and Orca at same latency, on multi-user serving |
| Continuous batching | Low unless several agents or tools hit the engine at once | vllm-mlx: 4.3x aggregate at 16 concurrent. Inertia Labs found llama.cpp 2.5x faster than a candle server at 8 concurrent, mostly because of batching (`landscape.md`) |
| FlashAttention and Flash-Decoding | Medium. Long context (64K+) is where attention dominates; short context is weight-bound | [FlashAttention](https://github.com/Dao-AILab/flash-attention) 25.4k stars. I did not re-verify Flash-Decoding numbers, UNVERIFIED |
| KV cache quantization | Medium to high for long contexts on 16 to 48 GB machines | See below |
| MoE expert offload and SSD streaming | High for people with models larger than RAM | See below |

### Speculative decoding in detail

Facts:
- llama.cpp already supports draft model, EAGLE-3, MTP, DFlash, DFlash2, DSpark, LiliCorr and five n-gram variants ([docs/speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)). Default `--spec-draft-n-max` is 3, speculation is off unless `--spec-type` or `--spec-default` is given, and the doc does not mention tree drafting or tree verification. (A 2023 tree-based example exists: [PR #3624](https://github.com/ggml-org/llama.cpp/pull/3624).)
- MTP, RTX 4090, Qwen3.8-27B Q4_K_M: 43.06 to 84.51 tok/s (1.96x); prefill dropped 428.6 to 299.3 tok/s ([llm-speed.com](https://llm-speed.com/blog/mtp-speculative-decoding-rtx-4090), third-party, 2026-10-14).
- MTP, Qwen4-35B-A3B, one llama.cpp flag pair: RTX 3090 122.3 to 177.7 tok/s (+45%), Strix Halo Vulkan 45.4 to 77.6 (+71%) ([sudoingX](https://github.com/sudoingX/qwen4-35b-mtp), third-party).
- Workload dependence on one A100, Qwen3.5-9B: file rewrite 6.2x with n-gram, 3.2x with DFlash; 500-word essay MTP +4%, n-gram slightly slower, DFlash 0.69x. DFlash output diverged from plain decoding on 3 of 4 tasks at temperature 0 ([sotaaz](https://sotaaz.com/post/spec-decode-by-task-en), third-party).
- Output drift: MTP in llama.cpp is "faster but not identical" ([mauriziofonte](https://mauriziofonte.it/blog/post/mtp-speculative-decoding-llama-cpp-speedup-output-drift-qwen3-8-27b.html)). Likely numerics of batched vs single-token paths; the cause is not established in the source.
- Agent tool-call text defeats n-gram: acceptance fell from 79% to 10.9% when code was wrapped in JSON escapes ([llama.cpp #33299](https://github.com/ggml-org/llama.cpp/issues/33299)).
- uzu, base M5 MacBook, Qwen3.5 9B: 92.1 tok/s vs llama.cpp 22.0 vs MLX 25.1 ([announcement thread](https://x.com/_avichawla/status/2115010493899502058)). A [write-up](https://thakicloud.com/tech-blog/en/dev/mirai-uzu-apple-silicon-inference) says the driver is tree speculative decoding (DFlash drafter, 16 to 32 token verification tree, 7.5 accepted tokens per pass on average). Self-reported, one short coding prompt, one run, different checkpoints and quants per engine (llama.cpp used Q4_K_S with MTP draft 3). The write-up's author could not reproduce it. Treat 4x as an upper bound for coding prompts.
- EAGLE-3 reports up to 6.5x in the paper ([arXiv 2503.01840](https://arxiv.org/html/2503.01840)); production-style measurements land at 1.2 to 2.5x and shrink with concurrency ([llm.co](https://llm.co/blog/speculative-decoding-eagle3-mtp-draft-models), 2026-12-03). DFlash: up to 4.4x at concurrency 1 on Qwen3.5-9B ([model card](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash)), 4.3x on a 397B MoE in SGLang ([LMSYS](https://lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2)).
- Splash (Apple, M5 Pro) reports 2.5 to 4.6x over llama.cpp decode, 2.7x against llama.cpp with MTP for Qwen3.8-27B (74 vs 27 tok/s); its page does not say which mechanisms produce this ([doc](https://github.com/incoai/splash/blob/main/docs/performance.md)). Self-reported.

Design consequence (My judgment): make "verify a block of k candidate tokens with a tree mask" a core runtime primitive, not an add-on. Drafters then become plug-ins: n-gram (free, default on), MTP head (when in GGUF), block drafter. Switch off per request when acceptance drops (the essay case). Define exactness: greedy output should match plain decoding token for token, with a test.

### KV cache quantization

- Keys are sensitive, values are not. Perplexity on Qwen2.5-1.5B Q4_K_M: K q8_0 with V q4_0 about 7.14 to 7.15 (same as f16 7.15), K q4_0 gives 1,519 to 1,623 ([v-code01/kvbits](https://github.com/v-code01/kvbits)). Separate report: mean perplexity 7.99 to 1,589.95 when only K goes to q4_0, and 8.007 with K q8_0, V q4_0 (cited from llama.cpp Discussion #23470 via a [dev.to post](https://dev.to/woojinlim530/kv-cache-quantization-in-llamacpp-ctk-ctv-why-q4-keys-collapse-the-64k-speed-paradox--3i4j), second-hand).
- Speed: on an A100 with Qwen3-8B, q8_0 KV decode at 64K depth fell to 55% of f16 and q4_0 to 50%; at short context the cost is 3 to 6% ([sotaaz](https://sotaaz.com/post/llamacpp-kv-cache-quantization-bench-en)). Two other settings silently ran prefill on the CPU. Lesson: the type matrix needs a fused kernel for every allowed pair, or must refuse the pair.
- Error grows with context: q8_0 at 64K (KLD 0.0207) was worse than q4_0 at 32K (0.0186) on a 4B model ([Andrew Rose](https://andrewroseit.com/posts/e21y-kv-cache-error-curve-16k-32k-64k-4b)).
- Memory: q8_0 uses 8.5 bits per value (53% of f16), q4_0 4.5 bits (28%) ([modelvram](https://modelvram.com/llm-vram-calculator/kv-cache-quantization)).

### Weight streaming and expert offload

- "LLM in a Flash" (Apple): 4 to 5x faster on CPU and 20 to 25x on GPU than naive loading, models up to 2x DRAM, via windowing and row-column bundling ([arXiv 2312.11514](https://arxiv.org/abs/2312.11514)).
- [Air-crypto/moe-ssd-streaming](https://github.com/Air-crypto/moe-ssd-streaming): 650 GB MoE on a 128 GB M5 Max, "about 10x faster than stock llama.cpp" (self-reported, a patch to llama.cpp).
- [SSD-LLaMA](https://arxiv.org/html/2609.18110v1): trillion-parameter MoE at over 1 tok/s on a consumer PC (paper claim).
- [flash-moe](https://github.com/danveloper/flash-moe) as described in another repo: Qwen3.5-397B at 4.4 tok/s on a 48 GB MacBook. UNVERIFIED, not opened.
- llama.cpp discussion [#27149](https://github.com/ggml-org/llama.cpp/discussions/27149) proposes expert-aware streaming for no-GPU machines; still a proposal in what I read.
- The tinygrad issue above shows the trap: a MoE path that reads all experts per token instead of the routed ones is 30x slower. The IR needs a first-class "gather experts by index" op that kernels must honor.

Design consequence (My judgment): treat each expert tensor as its own mapped region with an explicit residency state, rather than depending on the OS page cache over one big mmap. It is a loader and scheduler feature, not a kernel feature.

---

## 4. Safety design

### What the evidence says about the bug class

From the 13 GHSAs summarized in `anatomy.md`, the GGUF loader ones are size-arithmetic bugs:
- [GHSA-vgg9-87g3-85w8](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-vgg9-87g3-85w8) (CVE-2025-53630): cumulative tensor size overflows in `gguf_init_from_file_impl`, heap OOB read/write.
- [GHSA-3p4r-fq3f-q74v](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v): bypass of that fix, via `mem_size` overflow. Patching one site left the other.
- [CVE-2026-33298](https://nvd.nist.gov/vuln/detail/CVE-2026-33298): overflow in `ggml_nbytes` returns 4 MB instead of exabytes, fixed in b7824.
- [Issue #26978](https://github.com/ggml-org/llama.cpp/issues/26978) (2026-08-12): padded tensor size wraps to 0 in the loader. The reporter says it has been there "for a long time".
- `tests/test-gguf.cpp` exists as a conformance test. At the checkout in `~/git/llama.cpp` no tracked file has "fuzz" in its path (`git ls-files | grep -i fuzz` returned nothing), so I found no fuzz targets for the loader. That is a result of that one check, not a claim about oss-fuzz.

### Design: validated zero-copy GGUF view

1. **One entry point.** `GgufView::open(file, limits)` reads the header in a bounds-checked cursor. No other code touches raw file bytes. (Pattern as in [oxillama-gguf](https://docs.rs/crate/oxillama-gguf/latest) and [anamnesis](https://docs.rs/anamnesis/latest/anamnesis/parse/gguf): bounds-checked reader over `&[u8]`.)
2. **Limits before allocation.** Caps on key-value count, tensor count, string length, array length and nesting, dimension count, name length. Allocation sizes come from validated values only.
3. **One size type.** `ByteLen(u64)` with only checked `mul`, `add`, `align_up`. Tensor bytes = f(type, dims) computed once with checked ops and block-size divisibility checked. Rust release builds wrap on overflow by default, so this must be explicit (`anatomy.md` makes the same point).
4. **Offsets checked once.** For every tensor: aligned, `offset + len <= data_region_len`, optional overlap check. After this, handing out `&[u8]` needs no further checks, and typed views use `zerocopy` or `bytemuck` on block structs where every bit pattern is valid.
5. **Mapping hazard** (My judgment, from how `memmap2` documents its `unsafe` constructor): a file changed or truncated while mapped breaks Rust's slice guarantees and can SIGBUS. Read the small metadata section into owned memory; map only the tensor data region read-only; keep tensor payloads as plain integers and floats so concurrent change gives wrong numbers, not memory unsafety. Truncation can still kill the process, so run loading under the worker process (below).
6. **Data-dependent indices at runtime.** Token ids, expert ids and merge tables come from untrusted data and index into tensors on the GPU. The plan must bound-check them at the gather kernels, since Rust cannot protect GPU code. The tokenizer and vocabulary loader are also in the CVE list (`anatomy.md`).
7. **Fuzzing from day one.** `cargo-fuzz` targets for header parse, tokenizer load, chat-template parse. A Rust project, [voxtral-mini-realtime-rs](https://github.com/TrevorS/voxtral-mini-realtime-rs/commit/9976a517218c526b34f60459aa2486acfd18766b), added a hardened GGUF reader with fuzz targets in March 2026 with the rule "must not panic or OOM". Add the llama.cpp advisory files as regression corpus.
8. **Chat templates are code-like.** GGUF files carry a Jinja chat template in metadata (my knowledge of the format, UNVERIFIED here). A template engine is an interpreter run on untrusted input. Use a restricted evaluator with step and output limits. This is where a Wasm or process sandbox would help most, if anywhere.

Safe Rust turns these bugs into panics. A panic in a server is a remote crash. So: one worker process per loaded model, `catch_unwind` at request level, bounded generation length. Rust does not fix logic bugs: mistral.rs's 6 advisories are all logic-level (SSRF, path traversal, unbounded decode) per `landscape.md`.

### Sandboxing options, ranked

| Option | Verdict | Evidence |
|---|---|---|
| Safe-Rust parser with checked math and fuzzing | Do first. Cheap | above |
| Drop privileges after model load: seccomp and Landlock on Linux, Seatbelt on macOS | Do second. Server then cannot read files or exec after load | llamafile does this: pledge/seccomp on by default, unveil/Landlock opt-in. Limitation stated in its docs: sandboxing supported on Linux and OpenBSD "on systems without GPUs" ([docs](https://mozilla-ai.github.io/llamafile/security), [reference](https://docs.mozilla.ai/llamafile/reference/security)). GPU drivers need device access, so GPU mode needs a looser profile. macOS Seatbelt is from my knowledge, UNVERIFIED here |
| Parser in a separate process (parse, validate, hand over an fd plus a verified table) | Worth it only if the parser is not safe Rust, or for the tokenizer and template interpreter | My judgment |
| Wasm (RLBox with wasm2c) | Skip for a safe-Rust parser. Useful for sandboxing C libraries | [RLBox](https://rlbox.dev) is used by Firefox for decoders. wasm2c itself had a sandbox escape: [CVE-2026-90648](https://nvd.nist.gov/vuln/detail/CVE-2026-90648) (table allocation failure, mainly 32-bit), and the sandbox boundary (callbacks, return values) stays an attack surface ([write-up](https://davi-1337.github.io/posts/attacking-firefox-wasm2c-sandbox.html)) |
| No RPC server by default; localhost bind, token auth, request size and token caps; tools disabled | Do | llama.cpp documents RPC as unsafe (`anatomy.md`). llamafile ships built-in tools off by default and says enabled tools are "not a separate security boundary" ([docs](https://docs.mozilla.ai/llamafile/using-llamafile/built-in-tools)) |

**Why safetensors is the right precedent.** It is 8 bytes of header length, a capped JSON header with `data_offsets` relative to the data buffer, then raw bytes: nothing in it can execute ([spec](https://github.com/safetensors/safetensors/blob/main/README.md)). A 2023 Trail of Bits audit found no critical flaw leading to code execution but found missing validation that allowed polyglot files, which was fixed ([summary](https://welldefined.org/t/safetensors), second-hand, UNVERIFIED against the audit report). Even the "safe" format needed an audit. Plan one for the GGUF view.

**Where `unsafe` must remain:** SIMD intrinsics, GPU FFI, mmap. Keep it in `kernels-*` crates and one `mmap` module. Everything else `#![forbid(unsafe_code)]`. The earlier finding that stable Rust lacks several ISA intrinsics (`anatomy.md`) argues for starting with the ISAs that are stable (NEON, AVX2) and shipping only Metal and one more GPU backend first.

---

## 5. Modularity: smallest core and models as data

### Op sets in the wild

| System | Primitives | Level |
|---|---|---|
| Luminal | 15: Log2, Exp2, Sin, Sqrt, Recip, Add, Mul, Mod, LessThan, SumReduce, MaxReduce, Iota, Gather, Scatter, Cast | Lowest. Everything else (matmul, softmax, attention) is a composite, search finds fusions |
| tinygrad | User-facing: elementwise, reduce, movement (reshape, permute, expand, pad, shrink). Full UOp IR: 74 enum members including control flow, buffers, WMMA | Low, plus a large lowering stack |
| ggml | About 100 ops (`enum ggml_op` in `ggml/include/ggml.h`, lines 326 to 440 of the local checkout: 102 distinct `GGML_OP_*` names including NONE and COUNT) with a hand kernel per op per backend | High. Fast to run, expensive to port |
| Task-level proposal below | About 25 | Middle |

The task prompt mentioned luminal's roughly 12 ops; the current README says 15.

### Proposal (My judgment)

Two tiers:
- **Tier A, semantics.** Fewer than 25 LLM-level ops, each defined by a reference implementation in plain Rust: `embed_gather`, `rmsnorm`, `layernorm`, `qmatmul` (weight any block format, activation f16/f32/q8), `rope` (variants as parameters), `attention` (KV block table, causal, sliding window, sink, GQA), `gated_mlp` (silu, gelu, swiglu), `add`, `mul`, `softmax`, `topk`, `expert_gather_matmul` (indexed), `ssm_scan`, `conv1d_short`, `sample_*`, `cast`, `reshape/view`. Shapes are static except sequence length, which is a plan parameter.
- **Tier B, speed.** For each (op, dtype, device) an optional kernel. The planner picks the best available and falls back to the reference. A test harness runs every kernel against the reference on random and adversarial inputs. This is the tinygrad `SLOP` pattern ([README](https://github.com/tinygrad/tinygrad/blob/master/slopkernels/README.md)) with the rule that fast kernels live outside the core.

Closed op set also matters for safety: a model file selects among known ops by architecture name; it cannot define new compute. That keeps "model as data" from becoming "model as code".

### Models as data

- llama.cpp today: each new architecture touches `constants.py`, a Python converter, `llama-arch`, `llama-model.cpp`, and a new `src/models/<arch>.cpp`; typical PR 6 to 16 files, 90 to 900 added lines (`anatomy.md`). Official [HOWTO-add-model](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md) lists the same four steps.
- tinygrad `TransformerConfig` (in `tinygrad/llm/model.py`) already carries optional features as config structs: SSM, hyper-connections, per-layer embeddings, indexer attention, relative attention, loop blocks, DFlash drafting. One 1,754-line file serves many architectures. That shows a config-driven block library scales further than one might expect, and also that exotic families keep adding config surface (My judgment).
- mlx-lm: one Python file per architecture, 130 entries; short because the framework supplies fused ops, but still code per model.

Recommendation: arch table in data (a Rust `static` table or a TOML next to the code, not inside the GGUF) mapping GGUF `general.architecture` to a block list and tensor-name map. New block types are Rust functions that emit IR using only Tier A ops. Target: most new releases (same family, different sizes and norms) need a table row and a test.

---

## 6. Open questions and gaps

- No published number for Luminal, MLC-LLM, TVM, IREE or MAX decode vs llama.cpp on Apple Silicon or consumer NVIDIA that I could verify. MLC's M2 Ultra tables exist in arXiv 2511.05502 but I could not extract them.
- Almost every number that beats llama.cpp by more than 20% (BaseRT, uzu, Splash, MetalRT, Luminal) is self-reported. Where independent numbers exist (MLX vs llama.cpp), the gap is within about plus or minus 15% at batch 1.
- The model names in many results (Qwen3.6, 3.8, 4; Gemma 4) are as given by the sources. I did not check them against model hubs.
- Spec-decoding exactness: reports of output drift (MTP, DFlash) need a clear policy. The cause (numerics vs method) is not established in the sources I read.
- First experiments I would run when the machine is free, none run now: (1) bandwidth utilization of llama.cpp on the target Mac for a Q4_K_M 8B and a small MoE, to see the real headroom; (2) n-gram speculation on a real agent trace (JSON-wrapped tool calls were the failure case); (3) a 300-line Rust GGUF view plus a `cargo-fuzz` target against the four advisory files.

## Source index (main primaries)

- llama.cpp speculative docs: <https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md>
- llama.cpp advisories: <https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-vgg9-87g3-85w8>, <https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v>, <https://nvd.nist.gov/vuln/detail/CVE-2026-33298>
- tinygrad: <https://github.com/tinygrad/tinygrad> (files `tinygrad/llm/gguf.py`, `tinygrad/llm/model.py`, `slopkernels/README.md`, `sz.py`, `.github/workflows/test.yml`)
- Luminal: <https://github.com/luminal-ai/luminal>
- calm: <https://github.com/zeux/calm>, speed of light post <https://zeux.io/2024/03/15/llm-inference-sol>
- BaseRT paper: <https://arxiv.org/html/2607.00501>, repo <https://github.com/basecompute/baseRT>
- uzu: <https://github.com/trymirai/uzu>; Splash: <https://github.com/incoai/splash>; lithos-metal: <https://github.com/lithos-ai/lithos-metal>
- Halide approximations: <https://arxiv.org/abs/2611.17526>
- DFlash: <https://arxiv.org/html/2602.06036v1>; EAGLE-3: <https://arxiv.org/html/2503.01840>; PagedAttention: <https://arxiv.org/abs/2309.06180>; SGLang: <https://arxiv.org/abs/2312.07104>; LLM in a Flash: <https://arxiv.org/abs/2312.11514>
- llamafile security: <https://mozilla-ai.github.io/llamafile/security>; RLBox: <https://rlbox.dev>; safetensors: <https://github.com/safetensors/safetensors>
- Repo stats (stars, push dates) from `gh api repos/<owner>/<repo>` on 2026-12-17. Local line counts from shallow clones in the session scratchpad; counting method is `grep -v` of blank and comment-only lines, so approximate.
