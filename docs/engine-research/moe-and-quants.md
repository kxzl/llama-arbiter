# MoE on small memory, and which quant formats to support

Date: 2026-12-17. Companion to `design-survey.md`, `anatomy.md`, `landscape.md` in the same folder.
Labels: **UNVERIFIED** = not confirmed from a primary source or not measured. **Self-reported** = author numbers nobody reproduced. **Third-party** = measured by someone other than the project. **Derived** = my arithmetic from stated inputs. **My judgment** = inference.
No model was loaded and no GPU benchmark was run. The only local work was reading GGUF headers (tensor names, shapes, types, sizes) with a small parser and counting lines in a llama.cpp checkout (commit `ce045362e`, 2026-12-17).

## Conclusion

1. **For the target file, MoE streaming is not the main problem.** Qwen4-35B-A3B UD-IQ3_XXS is 26.75 GiB on disk, but 10.7 GiB of that is one lookup table (per-layer n-gram embedding, "PLE") that is read as 16 rows of 72 bytes per token. Everything else is 16.0 GiB (13.2 GiB routed experts, 2.4 GiB always-active weights, 0.45 GiB MTP block). That fits a 24 GB Mac if the GPU wired limit is raised to about 20 GiB, with 2 to 4 GiB left for KV, state and the OS. So: **v1 = all hot weights resident, PLE paged from disk.** Expert streaming is a second tier that matters for bigger quants (Q4_K_XL class), 16 GB Macs, and bigger models.
2. **This model is not "all experts, tiny active set".** Per token it reads about 2.5 GiB (derived): only 16% is routed experts (422 MiB of 8 of 256 experts per layer). 84% is always-active (attention/SSM, hyper-connection projections, shared expert, 398 MiB output matrix). Speed here depends first on the always-active kernels, second on experts. At 100 GB/s nominal (base M2) the ceiling is about 37 tok/s, about 26 at 70% efficiency (derived).
3. **Expert cache policy: let recency win, do not pin by frequency, do not build a learned prefetcher in v1.** Evidence: routing is skewed but the hot set depends on the domain (code vs prose overlap is Jaccard 0.11 to 0.16 on Qwen3-30B-A3B), pinned tables lose to LRU off-domain (21 to 34% vs 70% hit), recency of the last tokens predicts the next ones well (95% of selections repeat within 64 tokens), and four independent projects found predictive prefetch gave no gain or a loss at batch 1.
4. **Streaming mechanism: explicit `pread` of per-expert slabs into resident slots, not mmap.** flash-moe measured mmap of expert files at 5x slower than `pread` on cold data. On Apple, SSD DMA and GPU compete for one memory controller, so overlap does not pay (flash-moe: background reads slowed the GPU by 73%). On discrete GPUs the opposite holds: PCIe copies overlap with compute, and a GPU-side LRU slot cache gives +31% (llama.cpp PR #27861, open) to 5.8x vs CPU-run experts (a Rust engine, one run).
5. **Quant formats: the target file needs 7 quant types plus 3 float types. A minimal first set of 8 quants covers every Unsloth UD file seen.** Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, plus F32/F16/BF16. Drop for now: IQ2_*, IQ1_*, TQ*, Q2_K/Q3_K, legacy Q4_0/Q4_1/Q5_x, MXFP4/NVFP4 (add later; MXFP4 is cheap). Cost of dropping: no 1 to 2 bit files (needed for 16 GB machines with big models) and no gpt-oss as shipped.
6. **Repack at load: lossless re-arrangement, same bits, per-backend tile layout, cached on disk as an optional second file.** Do not transcode IQ codebook formats to a "friendlier" wider format by default: IQ3_XXS in a 4-bit form costs +30% bytes in a bandwidth-bound loop. Per-expert contiguous slabs (gate|up|down) are the one repack that matters for streaming.
7. **Biggest open gap: no routing statistics exist for Qwen4-35B-A3B (`qwen4exp`).** All locality numbers below come from Qwen3-30B-A3B (128 experts), Qwen3.8-Flash-Next (512 experts), DeepSeek-V3, and a production 896-expert model. First PoC should be a routing trace tool (see 3.6).

---

## 1. The real tensor list (Part A, item 1)

Source: header parse of the two-part Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS` GGUF (912 tensors, read-only, no weights loaded). Architecture string `qwen4exp`.

### 1.1 Hyperparameters (from GGUF keys)

| Key | Value | Note |
|---|---|---|
| `block_count` | 41 | 40 main layers (0 to 39) plus 1 next-token-prediction (MTP) block (layer 40) |
| `embedding_length` | 2048 | |
| `expert_count` / `expert_used_count` | 256 / 8 | 3.125% of experts active |
| `expert_feed_forward_length` | 512 | per-expert FFN width |
| `expert_shared_feed_forward_length` | 512 | one always-on shared expert per layer |
| attention | 16 heads, 2 KV heads, key/value length 256 | full attention in 10 of 40 main layers (every 4th: layers 3, 7, ..., 39) plus the MTP block |
| SSM / linear attention | state 128, inner size 4096, conv kernel 4 | the other 30 main layers |
| `hyper_connection.count` 4, `low_rank` 256 | per-layer hyper-connection projections (`hc_*`), 8192-wide residual | extra always-active matmuls |
| attention indexer | 4 heads, key length 128, `top_k` 2048, plus `compress_ratios` | sparse attention over a top-k pool (llama.cpp `qwen4exp.cpp`, 1830 lines) |
| PLE | n-gram size 3, 8 heads per n-gram, so 16 table rows per token, row = 128 elements | table has 160,003,584 rows |
| context length | 1,048,576 | |

Cross-check: total 56.4 B parameters in the file; PLE alone is 20.5 B (128 x 160,003,584), leaving 35.9 B, which matches the "35B" name.

### 1.2 Bytes by role (derived from header sizes)

| Role | Tensors | Size | Resident? |
|---|---|---|---|
| Routed experts, layers 0 to 39 (`ffn_{gate,up,down}_exps`) | 120 | 13.2 GiB (13,520 MiB) | hot set, see section 3 |
| MTP block (layer 40, experts Q4_K, plus attention, hc, `eh_proj`) | 30+ | 0.45 GiB (464 MiB) | only if speculative decoding is on |
| Always-active per block: attention q/k/v/o, SSM qkv-gate and out, hc up/down, router (F32), indexer, norms | many | 1,624 MiB | always |
| Shared expert (gate, up, down, 40 layers) | 120 | 128 MiB | always |
| `output.weight` (Q6_K, 2048 x 248,320) | 1 | 398 MiB | always (read every step) |
| `token_embd.weight` (IQ4_NL) | 1 | 273 MiB | row gather only, mmap is fine |
| `per_layer_token_embd.weight` (PLE, IQ4_NL, 128 x 160,003,584) | 1 | 10,987 MiB (10.7 GiB) | **no**: 16 random 72-byte row reads per token |

Per-expert size by layer group (one expert = gate + up + down, three separate contiguous slices):

| Layers | gate / up / down types | One expert | 8 experts per token per layer |
|---|---|---|---|
| 0 to 23 | IQ3_XXS / IQ3_XXS / IQ3_S | 1.20 MiB | 9.6 MiB |
| 24 to 31 | IQ4_XS / IQ4_XS / Q4_K | 1.63 MiB | 13.0 MiB |
| 32 to 39 | IQ3_S / IQ3_S / IQ4_XS | 1.39 MiB | 11.1 MiB |
| 40 (MTP) | Q4_K / Q4_K / Q4_K | 1.69 MiB | 13.5 MiB |

Experts are laid out expert-major inside each tensor (GGUF dims `[2048, 512, 256]`, experts last, so one expert is one contiguous slice per tensor, each 0.39 to 0.56 MiB). So the GGUF is already expert-addressable; what is missing is one read per expert (gate|up|down contiguous).

### 1.3 Active bytes per token (derived)

| Part | MiB per token | Share |
|---|---|---|
| Routed experts (8 of 256, 40 layers) | 422.5 | 16% |
| Always-active block weights | 1,624 | 63% |
| Shared experts | 128 | 5% |
| Output matrix | 398 | 15% |
| **Total** | **2,572 MiB = 2.51 GiB = 2.70 GB** | |

Consequence (My judgment): the always-active path (SSM/attention kernels, hc projections, Q8_0 and Q4_K small matrices, the 398 MiB logits matmul) matters as much as expert handling. The hc matrices alone are about 346 MiB (4 tensors x 41 layers). Quantizing or fusing those is a bigger lever than any expert trick for this model.

### 1.4 Memory plan on a 24 GB M2 (derived)

| Item | GiB |
|---|---|
| Hot weights (everything except PLE) | 16.0 |
| MTP block (optional) | 0.45 |
| KV cache f16, 10 full-attention layers x 2 KV heads x 256: 20 KiB/token | 0.6 at 32k, 2.5 at 128k, 5.0 at 256k |
| SSM states, activations, hc buffers | small, not computed (UNVERIFIED) |
| Sum at 32k to 128k | about 17.1 to 19.0 |

The default macOS GPU wired cap is about two thirds to three quarters of RAM; `sudo sysctl iogpu.wired_limit_mb` raises it until reboot ([modelvram](https://modelvram.com/llm-vram-calculator/mac-unified-memory), [openclawdc](https://openclawdc.com/mac-gpu-memory-limit); third-party tables, the 24 GB row says 16 to 18 GiB default, 20 GiB with the sysctl). At about 20 GiB wired it fits with 1 to 3 GiB spare. The `compress_ratios` and indexer pool may change KV size (UNVERIFIED, not modeled). With the default cap (16 to 18 GiB) it does not fit with 128k context, which is when expert streaming starts to matter.

For llama.cpp, `per_layer_token_embd` is a `get_rows` op on the input layer and is created `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp`, `src/llama-arch.cpp`), and the loader accepts a PLE-only separate GGUF file (`src/llama-model-loader.cpp`). So "PLE on disk, lazily paged" is already the intended design upstream. Nobody has published the real cost of the random page faults (UNVERIFIED): worst case 16 faults of one 16 KiB page per token, about 256 KiB per token, but hot n-grams should stay in the page cache.

---

## 2. Expert usage locality (Part A, item 2)

### 2.1 Skew and temporal locality: published numbers

| Source | Model | Finding |
|---|---|---|
| [Who Should Own the Expert Cache?](https://arxiv.org/html/2608.12103v1) (arXiv 2608.12103, paper replay and trace study) | Qwen3-30B-A3B (128 experts, top 8), DeepSeek-V3 (256), a 896-expert production model | Zipf slope alpha 1.10 to 1.26 for Qwen3-30B, 0.86 to 0.93 for DeepSeek-V3. Top-8 experts per layer carry 34 to 42% of selections at 128 experts, 13 to 16% at 896. Share of selections that repeat an expert seen in the last W tokens: Qwen3-30B 38 to 45% (W=1), 95 to 96% (W=64); DeepSeek-V3 26 to 31% (W=1), 83 to 85% (W=64). LRU vs frequency pinning: equal at 128 experts and B=32 (73% vs 75%); off-domain the pinned oracle drops to 21 to 34% while LRU holds 70 to 71%. Kernel page cache served 75.3% from memory vs 74.6% for a same-domain frequency oracle. Conclusion: "let it [the kernel] own eviction, and spend model knowledge on admission and advice." Router lookahead recall 64.7% gave only 0.3% as readahead hints. |
| [Cacheable by Design?](https://arxiv.org/html/2608.18261v2) (arXiv 2608.18261, negative-result paper) | Qwen3-30B-A3B | Adjacent-token expert reuse 0.444 vs 0.223 chance (2.0x). 95% of traffic goes through 52.5% of experts. Code routing is nearly orthogonal to prose, math, medical (Jaccard 0.11 to 0.16 vs code; 0.33 to 0.42 among the others). At a 13.4% cache budget: LRU 65.9%, LFU 60.1%, static pin 59.2%, oracle 79.1%. Training routers for locality costs perplexity (all configs fail the 1% gate). |
| [llama.cpp PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861) (open draft, author-measured, Self-reported) | Qwen3.8-Flash-Next, 512 experts, 10 per token | A top-32 static "hot list" learned on half the data covered about 10% on the other half (6.2% for uniform): static pinning rejected. Per-layer LRU of 64 slots (12.5% of experts) hit 67%, 128 slots (25%) hit 81%. 2x RTX 3090: decode 18.4 to 24.2 tok/s (+31%) with 48 slots per layer (4.1 GiB VRAM). Synchronous uploads ate the entire gain; async, throttled inserts were needed. |
| [moe-working-set-16gb](https://github.com/zhaoyilun/moe-working-set-16gb) (Self-reported) | Qwen3.8-Flash-Next (177 B) and Qwen3.6-35B-A3B on RTX 4080 SUPER 16 GB, DDR5-4000, PCIe 4.0 | Coarse layer offload 6.5 tok/s; keeping routed experts in RAM and the rest on the GPU 15 to 16; plus a fixed 8 GiB GPU expert cache 18.75 (+23.9% over native at 16K, +4.6% at 262K where KV competes for VRAM). Adjacent-token selective copies raised hit rate but lowered throughput. Prefill: larger ubatch means fewer transfers (287 to 524 tok/s at 16K for 2K to 8K ubatch). Qwen3.6-35B-A3B with `--n-cpu-moe 24`: 58 tok/s decode at 2.4K, 34 at 260K. |

Reading across (My judgment):
- Skew exists but flattens as expert count grows, and it is domain-specific. A static "hot expert" table shipped with the model is the wrong tool. Recency (LRU or the OS page cache) is the robust one.
- For 256 experts, a cache of 25% of experts per layer (64 slots) plausibly gives about 75 to 85% hits in decode (interpolated from the 128 and 512 expert data, UNVERIFIED for Qwen4).
- The numbers are from single-user decode. With speculative decoding the verify batch touches the union of experts of 3 to 4 tokens; hit rate and I/O per step get worse while dense reads stay constant.
- **Prefill is different**: a 512-token ubatch touches nearly every expert in every layer, so prefill reads the whole expert set once per ubatch. Stream layer by layer with big sequential reads, and use large ubatches (2K or more).

### 2.2 Systems that stream or offload experts, with speeds on small machines

| System | Hardware | Model | Decode | How |
|---|---|---|---|---|
| [flash-moe (danveloper)](https://github.com/danveloper/flash-moe) (Self-reported, C and Metal) | MacBook Pro M3 Max 48 GB, SSD 17.5 GB/s sequential | Qwen3.5-397B-A17B, 4-bit, 209 GB, K=4 experts | 4.4 tok/s | `pread` of 6.75 MB experts, OS page cache (about 35 GB, about 71% hit), no custom cache. 2-bit 5.7 to 7 tok/s but breaks tool calling. |
| [flash-moe fork (tayoun)](https://github.com/tayoun/flash-moe) (Self-reported) | Mac mini M4 16 GB (about $600) | Qwen3.5-35B-A3B 4-bit | 11.5 tok/s | K=6 active experts instead of 8 (this changes the model); different hardware and code from the 4.4 row, so the "2.6x" in its README is not attributable. |
| [streamlx](https://github.com/srcterm/streamlx) (Self-reported, MLX) | MacBook Air M4 32 GB, experts on USB4 SSD (about 3 GB/s) | Qwen3.8-Flash-Next 99 GB oQ4e; 16-18 GiB expert pools | 5.8 to 7.7 tok/s (peak mem 23.7 GiB) | Dense part resident, misses read straight into pool slots by parallel threads, rank-based eviction (5.5% fewer bytes, 6% faster than LRU on one model), MTP head to overlap reads. "A model larger than RAM is bound by the drive." |
| [blackmlx](https://github.com/lBroth/blackmlx) (Self-reported, MLX) | MacBook Pro M5 Pro 48 GB | Qwen3-Coder-Next-80B-A3B Q4: about 30 tok/s at 97% hit with 28 GB of cache; GPT-OSS-120B MXFP4: 25 tok/s at 95%; Qwen3-235B-A22B: 2 to 3 tok/s at about 80% | as listed | Fixed per-layer slots with LRU. Predictive prefetch built then removed: no batch-1 gain. "More cache (more RAM) is the one lever that reliably raises speed." |
| [Vates](https://github.com/AMOS144/Vates) (Self-reported, MLX) | Apple Silicon, RAM not stated, MLX active about 11 GiB | Qwen3-Next-80B-A3B 4-bit (512 experts, 10 per token) | 31 to 37 tok/s with MTP K=3 | `preadv` demand reads plus cross-layer predictive prefetch in decode; prefill stays synchronous. Rejected: tree verification, sliding-window pools, async event-gated loading. |
| [llama.cpp discussion #27149](https://github.com/ggml-org/llama.cpp/discussions/27149) (proposal, not merged) | M1 MacBook Pro 16 GB, SSD 2.97 GB/s sequential | Qwen3-30B-A3B | prototype with fake compute: 0.9 to 4.7 tok/s; 3.8 to 4.5 pipelined | Expert-aware byte-range reads. Claims "111x page amplification" for mmap in an interleaved layout; this does not match the stock GGUF layout (see 1.2) and was not reproduced (UNVERIFIED). |
| llama.cpp `--n-cpu-moe` ([tinker-ai guide](https://tinker-ai.com/guides/llama-cpp-n-cpu-moe-hybrid-offload-16gb-24gb-vram-ddr5-vs-rtx-5080-super-24gb-5070-super-18gb), Third-party) | Ryzen 9 9900X, DDR5-6400 (about 84 GB/s) + discrete GPU | Qwen3-30B-A3B Q4_K_M | 34.8 tok/s (4070 12 GB), 46.2 (5060 Ti 16 GB), 54.6 (5070 Ti 16 GB); Qwen3-Next-80B: 26 to 33 | Experts of the first N layers stay in host RAM and are computed on the CPU; attention and KV on the GPU. Plain layer offload on the 4070: 14.2. |
| [llm-rs](https://mohankku.github.io/2026/11/22/llm-rs-qwen3-moe-vs-llama-cpp.html) (Self-reported blog, one run per config, Rust plus hand-written CUDA) | RTX A5000 24 GB, 50 GB host RAM | Qwen3-30B-A3B | all on GPU: 126.8 vs llama.cpp 134.8. A quarter of experts on GPU, rest in pinned host memory paged into GPU slots: 40.7 vs 7.0 (5.8x) | Per-expert paging vs llama.cpp's per-layer CPU compute. Different quant (4.5 vs 4.9 bpw). Relevant as the only Rust engine data point: roughly parity with llama.cpp on the all-GPU path. |
| [KTransformers](https://lmsys.org/blog/2025-10-22-KTransformers) (SGLang integration, SOSP paper) | Servers: dual Xeon with AMX, 1 TB DRAM, 1 to 8 GPUs | DeepSeek V3/R1 | decode up to 4x vs baseline, prefill up to 20x (relative only; absolute values in charts I could not read) | Attention and shared experts on GPU, routed experts on CPU with AMX (prefill) and AVX-512 (decode), NUMA-aware, "Expert Deferral" overlaps CPU expert work with GPU attention (up to 1.45x decode, under 0.5% accuracy change). Server-class, not directly a 16 to 32 GB target. |
| [PowerInfer-2](https://powerinfer.ai/v2) (paper claims) | Smartphone, flash storage | TurboSparse-Mixtral-47B | 11.68 tok/s | Neuron-cluster granularity, DRAM cache, I/O pipelined with compute. Needs sparsified (ReLU-style) models; page gives no cluster or read sizes (the PDF could not be read by my fetch tool). |
| [LLM in a Flash](https://arxiv.org/abs/2312.11514) (Apple, 2023) | Apple devices | dense OPT/Falcon class | 4 to 5x (CPU), 20 to 25x (GPU) vs naive loading | Windowing (reuse recently active neurons) and row-column bundling (bigger flash reads). Dense FFN sparsity, not MoE. I could not confirm the model list from the abstract page. The transferable ideas are bundling (read gate|up|down together) and recency windows. |

Lessons that repeat across these projects:
- **Trust the page cache or keep a simple slot cache; custom clever caches lost.** flash-moe: removing its Metal LRU alone gave +38%; LZ4-compressed cache -13%; "temporal expert prediction" -18%; speculative early routing -38%; MLP routing predictor only 31% accurate; `F_RDADVISE` prefetch net 0%; `dispatch_io` -70%; mmap of expert files -5x. The kernel-cache paper reaches the same conclusion on servers.
- **Prefetch**: flash-moe, blackmlx and the kernel-cache paper all found it useless at batch 1; Vates and streamlx use it with MTP. Treat as an experiment gated on a trace, not a v1 feature.
- **SSD speed is the whole game when cold**: 3 GB/s (M1 laptop, USB4 drive) to 17.5 GB/s (M3 Max).
- **Exactness**: chunked prefill and cache pressure change GEMM shapes and can flip near-tie tokens (blackmlx, streamlx). Fix reduction order in the kernels if bit-exactness between modes is a goal.

---

## 3. Design for our engine (Part A, item 3)

### 3.1 What stays resident

Always resident (about 2.4 GiB for this model): all attention, SSM, hc, router, shared-expert and output weights; KV cache and SSM state; norms; token embedding (mmap, row gather). Router weights must never be paged: they gate every layer.

Hot tier (default, 13.2 GiB): routed experts, as per-expert slabs in one wired region. If the machine can hold them, this is the whole story and expert handling is just "`gather experts by index`" in the kernels.

Cold tier (only when the hot tier does not fit): a per-layer slot pool filled by `pread` on a miss. Slot count per layer chosen from free memory at load.

Never resident: PLE table (page cache, `madvise(MADV_RANDOM)` or the equivalent, so a 72-byte row does not trigger readahead); MTP block unless speculative decoding is on.

### 3.2 Policy (My judgment, from section 2)

| Decision | Choice | Why |
|---|---|---|
| Eviction | LRU per layer (or the OS page cache), with an eviction-rank hook for later | Pinning fails off-domain; LRU, LFU and static are within a few points at 25% capacity; streamlx rank-eviction gain is 6% on one model |
| Prefetch in decode | none in v1 | Four negative reports; router lookahead recall 64.7% |
| Prefetch in prefill | layer N+1 reads overlap layer N compute; stream the full expert set per ubatch | Prefill is compute-bound and touches nearly all experts |
| Ubatch | 2048 or more when experts stream | Fewer repeated transfers (7.9x prefill gain at 63K with ubatch 128 to 2048, moe-working-set) |
| Admission | on a miss, load and insert; cap inserts per layer per step on discrete GPUs | PR #27861: unthrottled synchronous uploads removed the gain |
| Speculative decoding while streaming | allowed, but count the union of experts in the verify batch when sizing pools | Verify batch widens the expert set |
| Cold start | no warm-up file in v1; optional "recent experts" list saved on exit (hint only, never a pin) | Domain-primed prefetch showed no measured benefit |

### 3.3 Repack at load (experts)

- Rewrite each expert as one contiguous, 16 KiB-aligned slab: `gate | up | down`, in the quant types the GGUF used (lossless). Slab size 1.2 to 1.7 MiB in this model. One `pread` per miss instead of three.
- Slabs for all experts of a layer are adjacent, so prefill can read a layer with one large sequential read (the pattern SSDs are best at).
- The repacked file doubles as the on-disk cache (section 6.4). It is validated before use like any other untrusted file.

### 3.4 Unified memory (Apple) vs discrete GPU over PCIe

| | Apple Silicon (unified) | NVIDIA / AMD (discrete) |
|---|---|---|
| Where the cold tier lives | SSD only; RAM is the GPU memory | host RAM (fast) and SSD (slow) |
| Miss path | SSD to wired buffer by `pread`, GPU reads in place, no copy | host RAM to VRAM over PCIe (about 25 to 32 GB/s on PCIe 4.0 x16, spec-level, UNVERIFIED in practice) |
| Overlap of I/O and compute | **does not pay**: SSD DMA and GPU share the memory controller; flash-moe saw GPU slowdowns up to 73% with background reads | **pays**: copy engines run beside compute; throttle uploads, use async |
| Experts when they do not fit | stream from SSD, serial with compute | either compute experts on the CPU from host RAM (llama.cpp `--n-cpu-moe`, KTransformers) or page them to GPU slots (llm-rs, PR #27861); the second wins on single-request decode where reuse is high |
| What limits you | SSD GB/s and wired limit | PCIe GB/s, host RAM bandwidth (84 GB/s DDR5 gave 35 to 55 tok/s on a 30B-A3B), VRAM for KV |
| Safe default | all-resident; if not, SSD slots with LRU | experts in pinned host RAM, GPU slot cache sized after KV, CPU fallback for the misses |

Apple specifics worth building in (My judgment unless stated):
- Slot pool and weights in page-aligned allocations wrapped with `newBufferWithBytesNoCopy` so GPU and CPU see the same pages.
- Do not mmap expert files for the cold tier: per-page faults on cold data were measured at 5x slower (flash-moe). mmap is fine for a fully warm file and for PLE rows.
- Do not issue background SSD reads while a GPU command buffer for the dense part is running unless a trace shows it helps.

### 3.5 Expected speed (Derived model, UNVERIFIED against hardware)

Model: time per token = always-active bytes / 70 GB/s (70% of the base M2's 100 GB/s) + expert bytes x (hit/70 GB/s + miss/SSD). Serial, no overlap, no MTP. Dense 1,650 MiB + shared 128 MiB + output 398 MiB; experts 422 MiB.

| SSD read speed | hit 0% | 50% | 70% | 80% | 90% | 95% | 100% |
|---|---|---|---|---|---|---|---|
| 3 GB/s (M1 laptop level) | 5.6 | 9.2 | 12.4 | 15.0 | 19.0 | 21.9 | 26.0 tok/s |
| 6 GB/s | 9.4 | 13.8 | 17.0 | 19.2 | 22.1 | 23.9 | 26.0 |
| 15 GB/s (M3 Max level) | 16.2 | 19.9 | 22.0 | 23.2 | 24.5 | 25.2 | 26.0 |

Reading it: on this model even the fully cold case is 5.6 to 16 tok/s because only 16% of bytes are experts. A 16 GB Mac (wired about 12 GiB) with 2.4 GiB always-resident, 1 GiB KV and about 7 GiB of expert slots (about 5,000 slots, about 125 per layer, about 49% of experts) would, by the interpolation in 2.1, sit near 85 to 90% hits: 17 to 22 tok/s at 6 GB/s SSD. This ignores MTP, prefill, page-cache contention with PLE, thermal limits, and kernel efficiency; do not quote it as a result.

### 3.6 First experiments (no GPU load needed for the first two)

1. **Routing trace tool**: run the model once on a CPU-only, short, mixed prompt set (code, prose, chat, tool calls) and log expert ids per layer per token. Gives real skew, reuse at W=1/8/64, and an LRU hit-rate curve by slots per layer for Qwen4. This closes the biggest gap. Needs the owner's OK to load the model at all.
2. **Offline cache simulator** on those traces (blackmlx ships `e1_cache_sim.py` as a model): LRU vs LFU vs rank, 16 to 128 slots per layer, with and without MTP verify batches.
3. **PLE cost**: measure random-row page-fault time for 16 rows per token from a cold file (a file-level microbenchmark, no GPU).
4. **`pread` slab microbenchmark** on the target Mac: 1.2 MiB aligned reads at queue depth 1, 4, 8 to find real SSD throughput for this access pattern.

---

## 4. Quant types in llama.cpp and which ones matter (Part B, item 4)

### 4.1 Types defined (`ggml.h` in the checked-out llama.cpp)

Float: F32, F16, BF16, F64, plus ints. Legacy blocks of 32: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 (Q8_1 is internal). K-quants (256-weight superblocks): Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K (Q8_K is the internal activation type). Codebook "I-quants": IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS. Ternary: TQ1_0, TQ2_0, PTQ1_0. 4-bit float: MXFP4, NVFP4. Others in this checkout: Q1_0, Q2_0, F8_E4M3. About 40 type ids. Removed ids stay reserved (Q4_2, Q4_3, Q4_0_4_4 and others).

### 4.2 What popular GGUFs contain

| Source | Types in a typical file | Evidence |
|---|---|---|
| Unsloth UD (the target) | **Mixes 7 to 9 quant types per file**: UD-IQ3_XXS here = IQ3_XXS 4.6 GiB, IQ3_S 4.3, IQ4_XS 3.2, Q4_K 1.6, Q8_0 1.0, Q6_K 1.0, IQ4_NL 0.27 (+ PLE IQ4_NL 10.7), plus F32/BF16/F16. UD-Q4_K_XL v3: Q5_K, IQ4_XS, Q4_K, Q6_K, IQ4_NL, Q3_K, Q8_0, IQ3_S (8 types; v2 had 4). UD-Q4_K_M: IQ4_XS, Q5_K, Q4_K, Q6_K, Q8_0, IQ4_NL, Q3_K, IQ3_S. | local header parse; [srmiles benchmark note](https://github.com/srmiles/local-llm-benchmarks/blob/main/models/tested/2026-08-27-unsloth-dynamic-3-vs-2.md) (Third-party); [probackend](https://probackend.com/developer-platforms-tooling/whats-inside-unsloth-dynamic-quants) (Third-party) |
| Unsloth low-bit | UD-IQ2_M: IQ3_XXS 6.9 GiB, IQ3_S 3.4, IQ2_S 1.3, Q4_K, Q8_0, Q5_K, Q6_K, IQ4_NL | local header parse |
| Community research quants (candidates seen locally) | IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, IQ3_XXS plus Q4_K/Q5_K/Q6_K/Q8_0 and BF16 | local header parse of two experimental 2 to 3-bit files |
| bartowski | 27 files per model: BF16, Q8_0, Q6_K(_L), Q5_K_{L,M,S}, Q4_1, Q4_K_{L,M,S}, Q4_0, IQ4_NL, IQ4_XS, Q3_K_{XL,L,M,S}, IQ3_{M,XS,XXS}, Q2_K(_L), IQ2_{M,S,XS,XXS}. Marked "recommended": Q6_K(_L), Q5_K_*, Q4_K_*, IQ4_XS | [bartowski Qwen3-30B-A3B card](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF) |
| Official Qwen repo | Q4_K_M, Q5_0, Q5_K_M, Q6_K, Q8_0 | [Qwen3-30B-A3B-GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) |
| gpt-oss | MXFP4 (native, ships that way) | [llama.cpp PR #15091](https://github.com/ggml-org/llama.cpp/pull/15091) |

I did not find download counts per quant type (UNVERIFIED which is most downloaded). Q4_K_M, Q8_0 and Unsloth UD files are the ones named most.

### 4.3 Kernel cost in llama.cpp, by type

Measured on the checked-out tree (commit `ce045362e`). Line counts include `#if` variants for other instruction sets inside the same function (ARM figures include SVE/i8mm branches). "Metal inst." counts `host_name` / template instantiations that mention the type (legacy types also count flash-attention KV variants, so Q4_0/Q8_0 are inflated).

| Type | x86 dot (lines) | ARM dot | generic dot | dequant row | quantize code (not needed for inference) | Metal mat-vec impl | Metal dequant | Metal inst. | lookup table (lines in `ggml-common.h`) |
|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | 67 | 246 | 29 | 15 | 30 | 101 | 12 | 115 | none |
| Q4_0 | 157 | 292 | 35 | 19 | 77 | in shared path | 17 | 114 | none |
| Q4_K | 177 | 531 | 74 | 23 | 158 | 121 | 17 | 20 | none |
| Q5_K | 209 | 99 | 79 | 26 | 193 | 130 | 21 | 26 | none |
| Q6_K | 196 | 627 | 54 | 30 | 167 | 106 | 31 | 20 | none |
| IQ4_NL | 83 | 59 | 28 | 17 | 146 | 99 | 13 | 23 | 16 entries (3 lines) |
| IQ4_XS | 105 | 63 | 45 | 22 | 23 | 98 | 18 | 16 | shares the IQ4_NL table |
| IQ3_XXS | 123 | 61 | 43 | 29 | 228 | 108 | 25 | 16 | 256 x u32 grid (34 lines) + 128 sign bytes (shared with IQ2_XS) |
| IQ3_S | 209 | 109 | 55 | 40 | 207 | 108 | 23 | 16 | 512 x u32 grid (66 lines) |
| IQ2_XXS | 117 | 61 | 41 | 25 | 196 | 105 | 23 | 16 | 256 x u64 grid (66 lines) + signs |
| IQ2_XS | n/a | n/a | n/a | 19 | n/a | 115 | 19 | 16 | 512 x u64 grid (130 lines) |
| IQ2_S | n/a | n/a | n/a | 17 | n/a | 109 | 17 | 16 | 1024 x u64 grid (257 lines) |
| IQ1_S | 118 | 65 | 42 | 24 | 182 | 96 | 19 | 16 | 2048 x u64 grid (513 lines) + a separate GPU variant (258 lines) |
| MXFP4 | 85 | 60 | 30 | 19 | 38 | 104 | 17 | 22 | 16 entries (3 lines) |

Other facts from the tree:
- The CUDA backend has one `mmq-instance-<type>.cu` per type (22 files; IQ1_M and the TQ types have none), plus type branches in `mmq.cuh` (1,289 lines), `mmvq.cu` (1,834), `vecdotq.cuh` (1,461), `dequantize.cuh` (460), `convert.cu` (799) and `mmvf.cu` (1,159).
- The Vulkan backend has one `dequant_<type>.comp` per type (about 20) plus per-type branches in `mul_mm*.comp` / `mul_mmq*.comp`; a recent release notes that IQ1/IQ2 had to be added separately to the integer-dot path ([b13391](https://github.com/ggml-org/llama.cpp/releases/tag/b13391)). The Metal kernel directory is 17.7k lines (`mul_mv.metal` 3,667, `mul_mm.metal` 960, `dequantize.h` 811, `mul_mv_mma.metal` 776).
- The CPU backend repeats each dot product per architecture: `arch/{x86,arm,riscv,powerpc,loongarch,s390,wasm}/quants.c` are 4.2k, 4.6k, 6.6k, 2.3k, 2.3k, 1.5k, 1.5k lines; `repack.cpp` is 5.3k; `ggml-quants.c` is 5.9k, most of it quantization (encoding) code that an inference-only engine does not need.
- Rule of thumb from the table (My judgment): **each added type costs about 100 to 150 lines of mat-vec code per backend plus 20 to 40 lines of dequant plus 15 to 25 template instantiations, plus a lookup table for codebook types.** A new type touches at least 4 backends and about 5 files each. The cost is multiplicative (types x backends x {decode, prefill, expert-by-id}), which is the design-survey conclusion again.
- Performance by family on Apple GPUs ([arXiv 2508.08531](https://arxiv.org/html/2508.08531v1), Llama-70B on M2 Ultra, Third-party): codebook formats are slower: IQ1_M is 1.36x slower than Q2_K despite being 1.58x smaller; IQ2_M 1.45x slower; the paper blames codebook lookup and bit unpacking, not table size. Q6_K runs 1.22x slower than Q8_0 despite less data. Legacy Q4_0/Q8_0 are recommended when the model fits. On CUDA, IQ matvec reaches 450 to 550 GB/s on a 3090 versus higher for K-quants ([lxe notes](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-weights/ggml-iq-codebook-expert-kernels.md), a search snippet, UNVERIFIED). On the same Unsloth model family a move from 4 to 8 quant types per file slowed decode by 9.5% on one SYCL GPU, cause unproven ([srmiles](https://github.com/srmiles/local-llm-benchmarks/blob/main/models/tested/2026-08-27-unsloth-dynamic-3-vs-2.md)). So mixed-type files have a real cost in kernel switching and tuning, not only in code size.
- One published route to cut the multiplicative cost: [User-Schedulable Approximations for Quantized Tensor Programs](https://arxiv.org/pdf/2611.17526v1) (search snippet only, I did not read it): one matmul algorithm plus one schedule library generated 347 kernels for 31 GGML and KleidiAI formats with 3.7x less code than GGML. UNVERIFIED beyond the abstract; matches idea 3 in the design survey.

---

## 5. Minimal first set and what we lose (Part B, item 5)

### 5.1 Recommendation

| Tier | Types | Reason |
|---|---|---|
| **Must (v1)** | F32, F16, BF16, Q8_0, Q4_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL | The target file needs exactly these. IQ4_NL is needed only for row gathers (token and PLE embeddings), so it needs a dequant-rows kernel, not a mat-vec kernel |
| **Must for the common Q4 family** | Q5_K | UD-Q4_K_XL/M and all Q5_K_M files; v2 UD-Q4_K_XL is dominated by it (325 tensors) |
| **Add on request (cheap)** | Q3_K, Q2_K, Q4_0, Q4_1, Q5_0, MXFP4 | Arithmetic or 16-entry LUT decoders, no big grid. MXFP4 is a 4-bit LUT with an 8-bit exponent scale per 32 weights (4.25 bpw), simpler than any IQ type; needed for gpt-oss |
| **Defer** | IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M | Each needs its own 66 to 513-line grid and ~100-line kernels per backend, and runs slower on Apple (see 4.3) |
| **Drop** | TQ1_0, TQ2_0, PTQ1_0, Q1_0, Q2_0, F8_E4M3, I8..I64, F64, Q8_K, Q8_1 | Niche, or internal-only activation types (our engine chooses its own activation format) |
| **Later** | NVFP4 | Scale per 16, 4.5 bpw; has been added to llama.cpp for CUDA, SYCL, Vulkan and (per a third-party note, 2026-11-23) Metal ([insiderllm](https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4)); ecosystem still thin |

So **10 types for the target, 11 to cover Q4_K_M/XL files**, versus about 40 ids in ggml. The loader still has to parse every type id correctly (block size and byte size table) and **reject with a clear error** a type that has no kernel, instead of silently falling back.

### 5.2 What we lose by dropping the rest

- **1 to 2.5-bit files** (IQ1_*, IQ2_*): the files that make 30B+ models fit 12 to 16 GB machines. This matters for the project's own candidate research (two local experimental quants use IQ1/IQ2 types). Mitigation: add IQ2_XS/IQ2_S first when needed; the decoders are about the same size as IQ3_S.
- **gpt-oss as shipped** (MXFP4) until MXFP4 is added; low cost to add.
- **Ternary/BitNet-style models** (TQ*): no loss for typical users.
- **Q8_K/Q8_1 and ggml's CPU int8-dot pipeline**: we pick our own activation quantization per backend (int8 with dp4a on CUDA, f16 FMA after in-register dequant on Apple GPU).
- **Quantizing inside the engine**: not needed; use llama.cpp's `llama-quantize` for producing files. This removes 1,000+ lines of encoder code per family from our scope (the quantize column in 4.3).

### 5.3 What to keep from the design survey idea 9 (My judgment)

Idea 9 (load-time repack, cached on disk) holds for K-quants and legacy types. For the IQ types, treat repack as re-arrangement only.

### 5.4 Repack strategy

1. **Lossless first.** Output bits decode to identical floats as ggml's reference dequantizer, so every kernel can be differential-tested against a plain Rust reference of the GGML decoder (the GGUF is the spec, keep one slow reference per type).
2. **One internal layout per format family, three tile variants** (CPU NEON/AVX2, CUDA/HIP, Metal): rows grouped in panels of 4 or 8; scales and mins split from the quant bits (SoA) so the main loop does wide aligned loads. This is the pattern in llama.cpp's `repack.cpp` (Q4_0 4x4, 4x8, 8x8 and similar for IQ4_NL) applied to all supported types.
3. **Do not transcode codebook types to a wider uniform format by default.** IQ3_XXS stores a 256-entry grid index plus sign bits: the grid's values take only 8 magnitudes (4, 12, ..., 62), so a lossless "3-bit magnitude plus sign" layout is 4 bits per weight versus about 3.06 (+30% bytes). In a bandwidth-bound loop that is about a 30% cost on those tensors, in exchange for removing the LUT lookup that the Apple paper blames for the IQ slowdown. Unknown which wins on M2; this is a micro-benchmark to run on one tensor (UNVERIFIED), not a design decision. IQ3_S grid values are the 8 odd numbers 1 to 15, same story.
4. **Keep the LUT in the fastest memory**: constant or threadgroup memory on Metal (llama.cpp copies the grid into threadgroup memory per threadgroup, see `mul_mv.metal` IQ3_XXS kernel), registers for 16-entry tables.
5. **Expert slabs** as in 3.3.
6. **Cache file**: `<model>.<layout-version>.rpk` beside the GGUF or in a cache dir. Header: engine layout version, GGUF size + mtime + a hash of the header, per-tensor offsets. Page-aligned so it can be mapped straight into a Metal no-copy buffer or used for `pread` slabs. On a mismatch, rebuild silently. Cost of a rebuild is read + write of the file at memory speed on top of the first read (rough: a few seconds for 16 GiB when the GGUF is already in page cache, SSD-bound otherwise; UNVERIFIED). Costs disk space of about one more copy of the hot tier (16 GiB here); make it opt-out, and skip it on machines where the rebuild takes under a few seconds.
7. **Safety**: the cache file is as untrusted as the GGUF (someone can swap it). Same validated view, checked offsets and sizes (`ne / block_elems * block_bytes` in checked arithmetic, as design-survey section 4), and no execution of anything read from it.

---

## 6. Open items and unverified claims

- No routing statistics for `qwen4exp`. All locality numbers are from other models. (3.6, experiment 1)
- Real cost of PLE random reads on a cold page cache: unmeasured. If it is high, a fallback is to hold PLE in RAM on 32 GB+ machines and quantize hot rows only; do not do that before measuring.
- I did not read the MoE-specific sections of PowerInfer-2 or the KTransformers SOSP paper in full (PDF fetch failed; blog and landing page only).
- Kernel line counts are from the current tree and include per-ISA branches; they show relative cost, not effort estimates.
- The "70% of nominal bandwidth" and SSD-speed assumptions in 3.5 are inputs, not measurements for this machine.
- The `hc_*` hyper-connection, indexer and compress-ratio parts of `qwen4exp` are new compared to Qwen3-Next. I did not read their kernels beyond sizes; their cost may shift the 84% always-active figure.
- Whether vendors' MXFP4/NVFP4 tensor-core paths matter for our NVIDIA/AMD targets was not researched.
- The `mojeek` search engine was down for every query (SearXNG warning), so results leaned on one engine family. Several cited pages (arXiv 26xx ids, GitHub READMEs) are recent and I read them through a summarizing fetch tool, so exact figures are as extracted, not re-checked against the page text.

## Sources

- Local: header parse of the Unsloth Qwen4-35B-A3B UD-IQ3_XXS GGUF (both parts) and other local candidate quants; llama.cpp checkout at commit `ce045362e` (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml-cpu/arch/*/quants.c`, `ggml-metal/kernels/*`, `ggml-cuda/*`, `ggml-vulkan/vulkan-shaders/*`, `src/models/qwen4exp.cpp`, `src/llama-model-loader.cpp`); the llama-arbiter README sections on `--n-cpu-moe` and the wired-limit sysctl; the MTP README shipped with the model files.
- [LLM in a Flash](https://arxiv.org/abs/2312.11514)
- [flash-moe (danveloper)](https://github.com/danveloper/flash-moe), [CLAUDE.md](https://raw.githubusercontent.com/danveloper/flash-moe/master/CLAUDE.md), [tayoun fork](https://github.com/tayoun/flash-moe)
- [streamlx](https://github.com/srcterm/streamlx), [blackmlx](https://github.com/lBroth/blackmlx), [Vates](https://github.com/AMOS144/Vates)
- [Who Should Own the Expert Cache?](https://arxiv.org/html/2608.12103v1), [Cacheable by Design?](https://arxiv.org/html/2608.18261v2)
- [llama.cpp PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861), [discussion #27149](https://github.com/ggml-org/llama.cpp/discussions/27149), [PR #15091 (gpt-oss, MXFP4)](https://github.com/ggml-org/llama.cpp/pull/15091), [release b13391](https://github.com/ggml-org/llama.cpp/releases/tag/b13391)
- [moe-working-set-16gb](https://github.com/zhaoyilun/moe-working-set-16gb), [tinker-ai n-cpu-moe guide](https://tinker-ai.com/guides/llama-cpp-n-cpu-moe-hybrid-offload-16gb-24gb-vram-ddr5-vs-rtx-5080-super-24gb-5070-super-18gb), [llm-rs vs llama.cpp](https://mohankku.github.io/2026/11/22/llm-rs-qwen3-moe-vs-llama-cpp.html)
- [KTransformers on SGLang (LMSYS)](https://lmsys.org/blog/2025-10-22-KTransformers), [PowerInfer-2](https://powerinfer.ai/v2)
- [Profiling LLM inference on Apple Silicon: a quantization perspective](https://arxiv.org/html/2508.08531v1), [User-Schedulable Approximations for Quantized Tensor Programs](https://arxiv.org/pdf/2611.17526v1)
- [bartowski Qwen3-30B-A3B GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF), [Qwen3-30B-A3B-GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF), [probackend: inside a dynamic quant](https://probackend.com/developer-platforms-tooling/whats-inside-unsloth-dynamic-quants), [srmiles Unsloth v3 vs v2](https://github.com/srmiles/local-llm-benchmarks/blob/main/models/tested/2026-08-27-unsloth-dynamic-3-vs-2.md), [insiderllm FP4](https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4)
- [modelvram: Mac GPU memory](https://modelvram.com/llm-vram-calculator/mac-unified-memory), [openclawdc: Mac GPU memory limit](https://openclawdc.com/mac-gpu-memory-limit)
