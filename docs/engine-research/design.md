# Design: a small, safe, fast GGUF engine in Rust

Date: 2026-12-17. Status: design v1, written next to the Phase 1 PoC in `engine/`.
Each decision names the report it rests on, like "(rests on: spec-decoding.md)". All reports are in this folder.

## 1. Conclusion

1. Build a new engine, not a Rust port of llama.cpp. The port would be about 330k lines of host code that stays `unsafe` in the compute core, and Rust adds no kernel speed (rests on: anatomy.md, experiments.md).
2. The core is a closed set of about 25 ops, each with a slow, plain-Rust reference. Fast kernels are optional overrides keyed by (op, dtype, shape class, device) and are differential-tested against the reference (rests on: design-survey.md).
3. Kernels come from one shared C++-dialect source per kernel family plus small per-vendor headers, compiled on the user's machine at first model load (Metal, NVRTC, hipRTC, shaderc) and cached on disk. Vulkan GLSL is the portable fallback and the first AMD path (rests on: kernel-languages.md, hw-desktop.md).
4. Exactness is a design rule: the forward pass is row-invariant for 1 to 8 rows, so speculative output equals plain greedy output bit for bit. It is reachable (one dispatch rule removed made llama.cpp CPU exact for M = 2 to 7) and it is tested in CI (rests on: verify-exactness.md, spec-decoding.md).
5. The speed lever is fewer weight reads per token: MTP from the GGUF first, n-gram as fallback, DFlash2 later, chain verify only. Decode kernels are already near the bandwidth limit (rests on: design-survey.md, workload.md, quickwins-mac.md).
6. The prefix cache matters more than any drafter for the real workload (95% of prompt tokens reused). The arbiter's park, recall, openings and `/v1/systemone` become properties of one paged, hash-addressed store with a disk tier (rests on: workload.md, arbiter-tricks-and-kv.md).
7. Safety comes from one validated GGUF view with checked size math, fuzzing from day one, no RPC, a restricted chat-template renderer and local-only server defaults. All 13 llama.cpp GHSAs sit in that input-handling code (rests on: anatomy.md).

## 2. Module map

Cargo workspace in `engine/`. Phase 1 crates exist now (marked PoC). The PoC names the core crate `engine-core`, because `core` is the name of Rust's built-in crate and shadows it in `use` paths. `unsafe` column: where it is allowed. Every other crate has `#![forbid(unsafe_code)]`.

| Crate | Contract (one line) | `unsafe` |
|---|---|---|
| `mapped` (PoC) | Read-only map of a whole file, about 30 lines. The one `unsafe` block on the load path. | yes, one block |
| `gguf` (PoC) | Parse a byte slice, validate every key, offset and size once with checked math, then hand out typed borrowed views (`Tensor<'a>`); reject, never panic. No dependencies. | no (`forbid`) |
| `engine-core` (PoC): `ir` | Closed op enum, dtypes, static shapes, a `Plan` (ordered op list over buffer ids) validated once at build. A model file cannot add ops. PoC: only the `Op` enum; the model calls ops directly. | no |
| `engine-core` (PoC): `ref` | Reference executor for every op in plain Rust: fixed summation order, f32 accumulate, row-invariant by construction. The test oracle and the first backend. | no |
| `kernels-cpu` | NEON and AVX2 overrides of hot ops (quant matvec, attention), same signatures as `ref`. | yes (SIMD intrinsics) |
| `kernels-metal` | Metal backend: device, buffers (no-copy on unified memory), runtime MSL compile, record and replay of the decode step. | yes (objc FFI) |
| `kernels-cuda` | CUDA backend via the driver API and NVRTC, from the shared kernel source. | yes (FFI) |
| `kernels-hip` | HIP backend via hipRTC, same source as CUDA plus a prims header. Later phase. | yes (FFI) |
| `kernels-vulkan` | Vulkan compute (ash), GLSL compiled by shaderc at first use; fallback for every GPU without the native stack, first AMD path. | yes (FFI) |
| `kernel-cache` | Instance list per model, cache key, compile thread pool, on-disk artifacts with checksums, generic-kernel fallback. | no (backends compile; it stores bytes) |
| `model` (PoC) | Arch table (GGUF keys to config) plus block library that emits IR. Phase 1: Qwen2 dense. | no |
| `tokenizer` (PoC) | BPE and SentencePiece from GGUF metadata with size caps; ids range-checked against the vocab. | no |
| `runtime` | Planner (device per op by data location), arena allocator, paged KV and recurrent-state slots, prefix cache with tiers, expert residency, speculative driver (verify, drafters, controller), sampler. | no |
| `server` | HTTP (OpenAI, Anthropic, `/v1/systemone`), canonical message model, template renderer, limits, typed cache events. | no |
| `cli` (PoC) | `run` (greedy in Phase 1), `warmup <model>` (pre-compile kernels), `bench`, `inspect <gguf>`. | no |

Rule: fast kernels live outside `engine-core`. A crate that needs `unsafe` gets a safe public signature whose shapes the planner has already checked (rests on: design-survey.md section 4).

## 3. Core op set

The reference defines the semantics and the bits for row-invariance. Fast overrides are keyed by `(op, dtype set, shape class, device)`. Shape classes: `decode` (M = 1 to 8 rows, the decode and verify family), `prefill` (M in buckets up to the ubatch), exact K and N per model.

| # | Op | Inputs / dtypes | CPU reference note |
|---|---|---|---|
| 1 | `embed_gather` | ids u32, table any v1 quant | Dequant one row per id; id bound-checked, out of range is an error. |
| 2 | `hashed_gather` | ids u32 window, table (PLE) | n-gram hash then gather; used by Qwen4 per-layer embeddings. |
| 3 | `rmsnorm` | x f32, weight f32, eps | Sum of squares in index order, f32. Also per-head (q/k norm). |
| 4 | `l2norm` | x f32 | Same order rule; GDN q/k. |
| 5 | `qmatmul` | W in {F32, F16, BF16, v1 quants}, X f32 [M, K] | Per row: dequant blocks in K order, f32 accumulate per block, blocks summed in order. Never chooses a path by M. |
| 6 | `expert_matmul` | W [E, N, K], X f32, ids [M, k] | Same as `qmatmul` per (row, expert); reads only routed experts. |
| 7 | `add`, `mul` | f32, broadcast | Elementwise. |
| 8 | `bias_add` | f32 | Qwen2 qkv bias. |
| 9 | `unary` | f32; silu, gelu, sigmoid, softplus, exp | One libm-free implementation per function, same for body and tail. |
| 10 | `glu` | gate, up f32; swiglu, geglu | Elementwise, fused form of 9 and 7. |
| 11 | `rope` | x f32, positions, params (neox or normal, base, rotary dims, M-RoPE sections) | Angles from f64 table built once at load. |
| 12 | `kv_write` | K, V f32 rows, page table, K and V types | Quantize per row; bytes equal for any M. |
| 13 | `attention` | Q f32, K/V pages (f16, q8), block table, mask from parents | Causal, GQA, sliding window, sink, scale, optional softcap. Fixed KV-block order per row, no split-KV chosen by length. |
| 14 | `attention_sparse` | as 13 plus an index list | Top-k pool attention (Qwen4 indexer). Same order rule. |
| 15 | `softmax` | f32 | Max then exp-sum in index order. |
| 16 | `topk` | f32 scores, k | Partial top-k, ties go to the lowest id. |
| 17 | `moe_combine` | expert outputs, weights | Weighted sum in a fixed expert order (by slot, not by id arrival). |
| 18 | `conv1d_causal` | x f32, conv state, kernel 4 | Short causal conv with state slot. |
| 19 | `gdn_step` | q, k, v, gates f32, state f32 | Sequential recurrence, one token at a time, also inside verify. Writes per-row state snapshots. |
| 20 | `gdn_chunk` | as 19 | Chunked scan for prefill only. |
| 21 | `act_quant` | f32 rows to q8 | Per-row blocks; the block sums are the same for any M. |
| 22 | `cast`, `copy`, `view` | any float | Free or trivial. |
| 23 | `logits_tail` | hidden f32, output W | `qmatmul` plus optional row subset (draft vocab, `d2t` map). |
| 24 | `sample` | logits f32; greedy, top-k, top-p, temp, Gumbel | Counter-based Gumbel noise keyed on (seed, accepted count, token id). |
| 25 | `choice_probs` | logits f32, allowed id set | Softmax over the allowed set plus `mass` before renormalisation (systemone). |
| 26 | `hidden_tap` | layer outputs | Export hidden rows for MTP and DFlash drafters. |

Whose numerics (rests on: rowinv-cpu.md, metal-verify.md, PoC in section 13). The engine defines its own fixed per-row float order and uses it for every M, decode included. A kernel whose order depends only on K (never on M, tile position or thread count) is row-invariant for free: on CPU the tuned batched kernel was bit-identical across M = 1 to 8 and 1 or 4 threads, and an M-row call that reads weights once was 1.4 to 2.8x faster than M separate calls at M = 4. On Metal one kernel structure gave 0 mismatches in 2.8M outputs for M = 1 to 8. The price: our M = 1 bits differ from llama.cpp's in the last bits (within 1e-5 of an f64 sum). A ggml-order kernel stays in the tree only as a test oracle for token comparisons with llama.cpp. Threads split output rows only, never K.

Matching llama.cpp is a test, not a contract. The PoC found that llama.cpp disagrees with itself on near-ties: on the same Q4_K_M file and prompt, its default ARM path (weight repacking on) and `-nr` give different greedy text from token 8, and flash attention on vs off on Q8_0 differ from token 11. So "same tokens as llama.cpp" only holds against one named llama.cpp configuration, and only for prompts without near-ties.

Differential tests, per override: random and adversarial inputs (NaN-free extremes, zero scales, max dims). Tolerances: CPU SIMD with f32 accumulate, relative error at most 1e-5 of sum |w_i x_i| (measured worst 5.2e-6 for ggml NEON, rests on: experiments.md); GPU f16 paths 1e-3 of the same; attention with f16 KV 2e-3 absolute on outputs; end-to-end KLD against the reference under 1e-4 per token on a fixed prompt. Separate from tolerance: every override must be bitwise row-invariant against itself (M-row call vs M one-row calls, M = 1 to 16). That is the L1 op test in section 6.

## 4. Backend trait and kernel cache

```rust
pub trait Backend: Send {
    fn caps(&self) -> &DeviceCaps;               // arch id, memory, unified?, simd width, matrix unit
    fn alloc(&self, len: ByteLen, kind: MemKind) -> Result<BufId>;
    fn wrap_host(&self, r: &MappedRegion) -> Result<BufId>;        // no-copy where memory is unified
    fn write(&self, dst: BufId, off: ByteLen, src: &[u8]) -> Result<()>;
    fn read(&self, src: BufId, off: ByteLen, dst: &mut [u8]) -> Result<()>;
    fn kernel(&self, req: &KernelReq, cache: &KernelCache) -> Result<KernelHandle>; // may be Generic
    fn record(&self, step: &Plan) -> Result<Recording>;           // once per shape bucket
    fn replay(&self, rec: &Recording, args: &StepArgs) -> Result<Fence>; // no allocation
    fn wait(&self, f: Fence) -> Result<()>;
}
pub struct KernelReq { op: Op, dtypes: DtypeSet, class: ShapeClass, spec: SpecConsts }
```

`BufId` and `KernelHandle` are indices, not pointers, so `runtime` stays safe Rust. CPU (`ref` and `kernels-cpu`) implements the same trait with `record` as a plain op list. Decode is recorded once per shape bucket and replayed every token: zero allocation in the loop, GPU-side sampling where the backend has it (rests on: design-survey.md rank 4). Host overhead is only about 2% of a Mac decode step, so record and replay is about dispatch count and sync, not host speed (rests on: workload.md).

Kernel sources: `kernels/shared/*.gpu` (one algorithm per family in the C++ subset common to MSL, CUDA and HIP), `kernels/prims/{metal,cuda,hip}.h` (about 300 lines each: simd reduce, shared memory, matrix tiles), `kernels/<vendor>/<name>` overrides, `kernels/vulkan/*.comp` (rests on: kernel-languages.md 6.1). One `decode_block<Q>` per quant type is the only per-format code; matvec and matmul are instantiated from it (rests on: design-survey.md section 1).

Cache key, hashed with a fixed hash (BLAKE3), and stored inside each artifact so a mismatch is detected on read:

| Field | Example |
|---|---|
| engine version and kernel ABI version | `0.3.0`, `kabi 7` |
| backend | metal, cuda, hip, vulkan |
| device id / arch | Apple8 + core count; `sm_86`; `gfx1030` + wave size; Vulkan vendor, device and driver ids plus caps |
| driver and compiler version | macOS build; NVRTC + driver; comgr + ROCm; shaderc + driver build |
| source hash | shared source + prims header + override, after preprocessing |
| op and dtypes | `qmatmul`, `IQ3_XXS x f32 -> f32` |
| specialization constants | K, N, head dim, group size, rows-per-group, tile choice, page size |
| flags | fast-math off, row-invariant on |

When compile happens (rests on: kernel-languages.md 6.2):
- Install: nothing model-specific. Optional `cli warmup <model.gguf>` lets an installer pre-build.
- First load of a model on a device: build the instance list (30 to 80 instances expected), compile misses on a pool of min(cores, 8) threads. Measured on the M2: 14 to 57 ms per Metal pipeline cold, 0.2 ms for 8 pipelines from a `MTLBinaryArchive`. Second measurement (rests on: metal-verify.md): 56 pipelines (M = 1 to 8, 7 shape and quant pairs) took 1.19 s cold, 0.27 s from a binary archive with the OS shader cache off, 2 ms with it warm; the archive was 1.4 MB. What an archive cannot skip is runtime library compile plus specialisation (about 51 ms plus 4.7 ms per variant). Metal key in that PoC: device, OS build, source hash, which is a subset of the table above.
- M is a specialisation constant (Metal function constant) in the decode shape class, so the 8 verify widths are 8 cheap variants of one kernel, not 8 kernels.
- Background: a generic kernel (runtime shape arguments) runs until the specialised one is ready; autotune 2 to 4 tile candidates once per (device, quant, shape class) and store the winner.
- Never after the first token: every batch and context bucket is enumerated up front (the DeepGEMM and Triton stall reports).
- Generated source is built from enums and integers only. No model string ever reaches a compiler. A failed compile logs the key and falls back to the generic kernel.

## 5. Models as config plus block library

`general.architecture` selects one row of a static Rust table. The row maps GGUF keys to a config struct and lists blocks. Blocks are Rust functions that emit IR using only the ops in section 3. Exotic blocks (Qwen4 hyper-connections, indexer, PLE) are code in the block library, not data (rests on: design-survey.md section 5, moe-and-quants.md 1.1).

| Config field | GGUF key (prefix `{arch}.`) | qwen2 | qwen3moe | qwen4exp |
|---|---|---|---|---|
| layers | `block_count` | yes | yes | 41 (40 + 1 MTP layer) |
| width | `embedding_length` | yes | yes | 2048 |
| dense FFN | `feed_forward_length` | yes | no | no |
| heads, KV heads | `attention.head_count`, `attention.head_count_kv` | yes | yes | 16, 2 |
| head dim | `attention.key_length`, `attention.value_length` | derived | yes | 256 |
| norm eps | `attention.layer_norm_rms_epsilon` | yes | yes | yes |
| rope | `rope.freq_base`, `rope.dimension_count`, sections | yes | yes | yes |
| experts | `expert_count`, `expert_used_count` | no | 128 / 8 | 256 / 8 |
| expert width, shared | `expert_feed_forward_length`, `expert_shared_feed_forward_length` | no | yes, none | 512, 512 |
| SSM | `ssm.state_size`, `ssm.inner_size`, `ssm.conv_kernel` | no | no | 128, 4096, 4 |
| layer pattern | full-attention interval key | no | no | every 4th layer is attention |
| hyper-connections | `hyper_connection.count`, `.low_rank` | no | no | 4, 256 |
| indexer, PLE, MTP | indexer keys, PLE n-gram keys, nextn layer count | no | no | yes |

Exact qwen4exp key spellings are taken from the header dump in moe-and-quants.md and must be checked against `src/llama-arch.cpp` when the row is written.

Block lists:

```
qwen2     : embed_gather -> L x [ rmsnorm -> attn(gqa, qkv_bias, rope) -> add
                                  rmsnorm -> mlp(swiglu) -> add ] -> rmsnorm -> logits
qwen3moe  : embed_gather -> L x [ rmsnorm -> attn(gqa, qk_norm, rope) -> add
                                  rmsnorm -> moe(router softmax, topk 8, renorm) -> add ] -> ...
qwen4exp  : embed_gather + hashed_gather(PLE)
            -> 40 x hc_wrap(4 streams)[ mixer(i): if i % 4 == 3 { attn_sparse(indexer) } else { gdn(conv1d, gdn_step) }
                                        moe(256 experts, top 8, shared expert) ]
            -> rmsnorm -> logits ;  nextn block (layer 40) as the MTP drafter
```

Target: a new size or minor variant of a known family is one table row plus a test. A new mixer type is a block function plus op tests (rests on: anatomy.md section 3, where llama.cpp PRs needing new ops took weeks).

## 6. Row-invariance contract and the verify primitive

Contract (L1): for every op, the bits of output row i depend only on row i's inputs and the weights, never on M, row position or neighbours, for M = 1 to 8. K/V bytes and recurrent state written by a verify pass equal what M one-token decodes write. Rules: one reduction order fixed by K, never by M; no atomics; no split-K or split-KV chosen by M or by length; the same attention kernel for decode and verify; per-row activation quantization; GDN verify runs the sequential recurrence with a state snapshot per row; MoE router in f32, lowest-id tie break, fixed combine order. Prefill may use tile kernels, because both runs share the prompt state (rests on: spec-decoding.md section 3).

Why it is worth it: llama.cpp CPU fails it on Qwen4 (0 of 32 verify rows bit-equal, greedy text departs at near-ties), and passes it for M = 2 to 7 once the `llamafile_sgemm` "one column goes elsewhere" rule is off, with MTP and DFlash2 text then identical to plain on 4 of 4 prompts (rests on: verify-exactness.md). Cost of retrofits elsewhere: about 12% at long context, 0.68 to 0.94x for chunked MMVQ (rests on: spec-decoding.md). Our cost is the Phase 1 `rowinv-cpu` and `metal-verify` measurement (rests on: plan.md).

Verify cost model (rests on: metal-verify.md, rowinv-cpu.md). Per matvec, relative to one row, on the M2 GPU: Q8_0 4096x4096 costs 1.00x at M = 2, 1.08x at 3, 1.31x at 4, 2.27x at 8 (M = 1 runs at 84.7 GB/s, 94% of the ceiling). Q4_K costs 1.5x at 2, 2.4x at 4, 4.1x at 8, and M = 1 reaches only 60 GB/s; llama.cpp's Q4_K kernel scales the same way, so this is ALU per weight per row, not bandwidth. MoE: rows that share experts cost like dense rows; rows with distinct experts cost linearly in bytes (8 rows, all distinct: 7.6x). The controller uses these per-device numbers as t(n). Open item: Q4_K and IQ per-row cost (ideas: precomputed activation block sums, simdgroup matrix at M = 8; threadgroup staging of activations was slower). This is likely a large part of the MoE verify gap.

Verify primitive:

```rust
pub struct Row { token: u32, parent: Option<u16> }   // chain: parent = i - 1
fn verify(seq: &mut SeqState, rows: &[Row]) -> Result<Logits>;   // one logits row per input row
fn commit(seq: &mut SeqState, accepted: &[u16]) -> Result<()>;   // KV tail trim, state slot pick
```

The attention mask is built from parents, so trees need no API change. v1 kernels accept chains only. Trees wait until L1 is green for chains and our own agent traces show more than 10% from a sibling row; evidence today is +2 to 10% with tool-agent regressions, and GDN needs per-branch state (rests on: spec-decoding.md section 5). Max rows 8. Rollback is a pointer move to the snapshot of the last accepted row, never a replay. Draft state (MTP carry, DFlash KV) is rebuilt from the target's committed positions by construction (the arbiter core/0049 lesson).

Drafter plug-ins (`trait Proposer`):

| Drafter | Needs from the engine | Status |
|---|---|---|
| n-gram / suffix lookup | Token history incl. tool results; nothing else | v1 fallback; 1.45 to 1.6 tokens per step on agent turns, 2.5 to 3.6 on tool arguments (rests on: workload.md) |
| MTP head | nextn layer from the same GGUF, target hidden row per verify row (`hidden_tap`), its own KV namespace | v1 first real drafter; +45 to 60% on code and JSON on the M2, about 0 on prose (rests on: quickwins-mac.md) |
| DFlash-style block drafter | Separate GGUF (`dflash.block_size`, tap layer list), 5 tapped hidden rows per target row, small own KV, optional selector walk | Phase after MTP; +8 to 10% over MTP on Strix Halo, -9 to -11% on the arbiter's CUDA box (rests on: spec-decoding.md) |
| Draft model | Second GGUF with the same vocab, own KV namespace and plan | Later, low priority |

Controller: pick one drafter per step by recent tokens per ms (no fixed chain; n-gram ahead of MTP cost -1.4 to -4.8%). Extend the draft from n to n+1 only while `a(n+1) / (t(n+1) - t(n)) > R(n)` with `R(n) = (1 + sum a_i) / t(n)`, measured per device at load. Start at 2 (the M2 measured n = 2 as good as 3 on code and 17% faster on prose; a verify step costs 125 ms at n = 2 against 65 ms plain), cap 3 by default, hard cap 8. Switch speculation off when the best R is under 1.05 times plain, probe every 32 steps (rests on: spec-decoding.md section 5, quickwins-mac.md B). Sampling: accept-if-equal for greedy, min(1, p/q) with residual resampling when q exists, Gumbel-coupled drafts for seeded sampling (credit: arbiter core/0031 to 0035, 0047).

Exactness levels and tests (rests on: spec-decoding.md section 3, verify-exactness.md):
- L0 distribution-exact accept rule: always.
- L1 row-invariant, greedy token-exact against our own plain decode: CI gate on every backend.
- L2 invariant to ubatch and cache hit or miss: not promised.
- Test (a) op: column j of an M-column call equals the 1-column call bitwise, M = 1 to 16, every op, dtype, backend.
- Test (b) model: tiny random-weight MoE + GDN config and one real small model; logits of each verify row and KV/state bytes after commit equal sequential decode; forced rejection at row r restores the single-step state.
- Test (c) end to end: greedy, k = 0 to 8, drafters oracle (must accept 100%), anti-oracle (every step rolls back), random, real; compare token ids.
- Sampling test: same seed with and without speculation gives the same tokens under Gumbel coupling; otherwise chi-square on first-token histograms.
- Triage: log top-1 minus top-2 at the first divergence; in an L1 engine any divergence is a bug.

## 7. KV and prefix cache

Data model, index-based, safe Rust (rests on: arbiter-tricks-and-kv.md B4):

```
PageId(u32)                                   // 64 tokens per page in v1
PageKey  = hash(parent_key, token_ids[page], namespace)
namespace = hash(weights id, arch, K type, V type, rotation, page size, layout version, drafter id)
Payload  = Full{pages} | Window{pages, first_live} | State{checkpoint}
RadixNode { span, children, payloads, refs, last_used, retain_until, stats }
```

- Block table per sequence; attention reads through it. Forks (shared system prompt, `/v1/systemone` questions) are copy-on-write page references.
- Radix tree over page-aligned spans, hash-addressed pages. A match walk stops at the deepest node every payload kind accepts: attention pages at any depth, recurrent layers only where a checkpoint exists. Tokens after that are prefilled.
- Hybrid checkpoints only at page boundaries: end of each prompt before decode, end of generation, shared-prefix ends and fork points, plus a coarse grid of 4,096 to 8,192 tokens. Not every 2,048: a checkpoint (113 MiB on the arbiter's model, about 305 MB fixed per parked state on the Mac) costs more than the KV it protects at that spacing (rests on: arbiter-tricks-and-kv.md B2, workload.md 3).
- Tiers: device, host, disk. A disk object is a run of pages of several MiB, page-first layout equal to the in-memory stored format, header with namespace and checksum, 4 KiB aligned, published by write-then-rename, deleted on any read failure. It is validated like an untrusted file.
- Write-behind: a full page is immutable and queued for disk when (reuse probability x tokens saved) / bytes clears a threshold. At turn end only the tail page and one checkpoint are written. This is the arbiter's park, without a park event; recall is an ordinary match walk that hits disk. Eviction: same utility, leaves first, a checkpoint lives while a child page needs it.
- Retention: `retain(node, ttl, priority)` replaces the arbiter's conversation pin. Client ids are hints, never keys, so rewritten histories still hit a prefix.
- KV types per tensor, K and V independent: default f16; q8/q8 with rotation as a tier; K8/V4 experimental. Recurrent state stays f16/f32 (rests on: arbiter-tricks-and-kv.md B3.4).
- `/v1/systemone`: `classify(prefix, questions) -> [{distribution, mass}]`. The state is read once into a node; each question forks it, runs its 4 to 42 tokens and `choice_probs`, and drops the fork. No grammar patch needed (rests on: arbiter-tricks-and-kv.md A1 T8).
- Events: typed hit, miss, write, evict, restore events replace the arbiter's log scraping.

Targets from measurements: resuming a displaced 8k conversation costs 0.15 s from RAM and 0.52 s from disk after restart, against 46 to 85 s cold on the M2. The store must match those numbers without holding about 350 MB per conversation in RAM on a 24 GB machine (rests on: quickwins-mac.md C).

## 8. MoE expert residency

Facts for Qwen4-35B-A3B UD-IQ3_XXS: 16.0 GiB hot weights (13.2 GiB routed experts, 2.4 GiB always active), 10.7 GiB PLE table read as 16 small rows per token, 0.45 GiB MTP block. Per token about 2.5 GiB is read and only 16% of it is routed experts (rests on: moe-and-quants.md 1).

Policy:
1. v1 default: all hot weights resident, PLE paged from the file with random-access advice, MTP block resident only when speculation is on.
2. When experts do not fit: a per-layer slot pool with LRU, filled by `pread` of one expert slab per miss. No pinned "hot list" and no prefetch in decode.
3. Slot count is per layer, not one global fraction. Measured per-layer LRU hit rates on the M2 (decode, one prompt each): code 66% / 81% / 93% and prose 77% / 90% / 98% at 12.5% / 25% / 50% of experts resident; the worst layer was 30% at 12.5% (rests on: quickwins-mac.md D). LRU matched or beat the hindsight-best fixed set. Size the pool so the median layer sits near 25% and give weak layers more slots.
4. Verify batches touch the union of their rows' experts: count the union when sizing pools, keep the verify width at 4 rows or fewer on bandwidth-bound devices (rests on: spec-decoding.md section 4).
5. Prefill streams whole layers with large sequential reads and a ubatch of 512 or more (512 beat 256 by 29 to 51% on the M2, rests on: quickwins-mac.md A).
6. Apple: no I/O overlap with GPU work (shared memory controller). Discrete GPUs: experts in pinned host RAM, GPU slot cache sized after KV, async throttled inserts (rests on: moe-and-quants.md 3.4).

Repack at load: lossless re-arrangement only (same bits). Each expert becomes one 16 KiB-aligned `gate | up | down` slab; slabs of a layer are adjacent; dense tensors get a per-backend panel layout with scales split from quant bits. Codebook types are not widened by default. The result is cached on disk as `<model>.<layout-version>.rpk` with the GGUF size, mtime and header hash; it is re-validated like a GGUF and rebuilt on mismatch (rests on: moe-and-quants.md 3.3, 5.4).

## 9. Safety model

1. One entry point, `Gguf::parse(bytes)`. The PoC parses directly over the read-only map: keys, strings and tensor data are borrowed slices, and every size is checked before a slice is taken. The only allocations are bounded by the bytes actually present (a count larger than the remaining bytes can hold is rejected before any `Vec` is reserved). No other code sees raw file bytes (rests on: design-survey.md section 4, PoC).
2. Limits before allocation: key count, tensor count, string and name length, array length and nesting, dims at most 4, file size.
3. One size type, `ByteLen(u64)`, with only checked `add`, `mul`, `align_up`. Tensor bytes = f(type, dims) computed once, block divisibility checked, offsets aligned and inside the data region, optional overlap check. This removes the bug class behind 3 GGUF GHSAs, one of which bypassed the previous fix (rests on: anatomy.md section 2).
4. After validation, views are typed and borrowed; block structs are plain data where every bit pattern is valid. A file changed while mapped can give wrong numbers or a SIGBUS, never memory unsafety in safe code; the server can run loading in a worker process.
5. Untrusted indices: token ids, expert ids, page ids and positions are bound-checked on the host and clamped plus flagged inside GPU gather kernels.
6. Fuzzing in CI: `cargo-fuzz` targets for the GGUF view, tokenizer load, template render and the repack and KV object readers; llama.cpp advisory files as regression corpus; rule "no panic, no OOM".
7. Chat templates: native Rust renderers for known families (ChatML for Qwen first), selected by a fingerprint of the GGUF template string. Unknown templates are rejected with a clear message unless the user opts in to a sandboxed Jinja subset (no filesystem, no imports, step, depth and output caps). Rendering is never on a privileged path.
8. Server defaults: bind to localhost; a token is required to bind elsewhere; no RPC backend; no tool execution in the engine process; caps on body size, JSON depth (128), prompt and output tokens, concurrent requests; slow-body timeout; `catch_unwind` per request (rests on: anatomy.md, arbiter-tricks-and-kv.md T15).
9. Later: drop privileges after load (Seatbelt on macOS, Landlock and seccomp on Linux, with a looser profile for GPU device access) and an external audit of the GGUF view.

## 10. Quant set v1

| Tier | Types | Note |
|---|---|---|
| v1 | F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S | Covers every Unsloth UD file seen, the Qwen4 target and Q4_K_M/XL files |
| v1, rows only | IQ4_NL | Token and PLE embeddings need dequant-rows, not matvec |
| On request (cheap) | Q3_K, Q2_K, Q4_0, Q4_1, Q5_0, MXFP4 | Arithmetic or 16-entry LUT decoders; MXFP4 for gpt-oss |
| Deferred | IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, NVFP4 | Large grids, slower on Apple; 1 to 2 bit files for 16 GB machines wait |
| Not supported | TQ1_0, TQ2_0, PTQ1_0, Q1_0, Q2_0, F8_E4M3, F64, integer types, Q8_K, Q8_1 | Niche or internal activation types |

The loader knows block and byte sizes for every type id and rejects a type without a kernel with a clear error, never a silent fallback. The engine has no quantizer; files come from `llama-quantize`. Each type costs about 100 to 150 lines of matvec per backend plus a decoder, so additions need a user (rests on: moe-and-quants.md 4 and 5). The PoC covers F32, F16, Q8_0, Q5_0, Q4_K and Q6_K (Q5_0 because Q4_K_M files use it for rows of 896, which are not a multiple of 256).

## 11. Out of scope

- Training, fine-tuning, quantizing, HF-to-GGUF conversion.
- Multi-GPU, tensor or pipeline parallel, RPC and any network backend.
- Many-user continuous batching and paged scheduling for throughput (a few lanes in one process only).
- Multimodal input in v1.
- Intel GPUs, SYCL, OpenCL, WebGPU, Hexagon and other NPUs; CPU ISAs beyond NEON and AVX2 (nightly-only intrinsics in Rust, rests on: anatomy.md section 5).
- Tree verification, megakernels, compiler-only kernel generation, a new weight format.
- General grammar-constrained decoding (only choice sets for systemone in v1).
- NUMA mirroring, CPU-expert hybrid offload tuning for multi-socket servers.
- Tool execution, web UI.

## 12. Phased roadmap

| Phase | Content | Done when |
|---|---|---|
| 1 (done, see 13) | `gguf`, `engine-core` (op enum + ref ops, Q8_0/Q5_0/Q4_K/Q6_K), `model` (Qwen2 dense), `tokenizer`, `cli` greedy on CPU. Side experiments `rowinv-cpu`, `metal-verify`. | Greedy tokens match llama.cpp on Qwen2.5-0.5B Q8_0 for a fixed prompt; 10-minute fuzz run with no crash; op tests green; row-invariant matvec cost measured for M = 1 to 8. |
| 2 | Metal backend from the `metal-verify` kernels, `kernel-cache`, record and replay decode, `kernels-cpu` NEON. | Tokens match the CPU reference path; decode at least 90% of llama-bench tg on Qwen2.5-0.5B and on a 7 to 8B Q4_K_M on the M2; second load compiles nothing; L1 op test green on Metal. |
| 3 | Verify primitive, n-gram + oracle and anti-oracle drafters, paged KV, radix prefix cache (RAM), OpenAI route in `server`. | L1 tests (b) and (c) green on CPU and Metal; prefix hit resumes an 8k prompt in under 0.2 s. |
| 4 | Qwen3 MoE, then Qwen4 (GDN, hyper-connections, indexer, PLE, MTP), v1 quant set, repack cache, expert residency. | Qwen4-35B-A3B UD-IQ3_XXS runs on the 24 GB M2; decode with MTP at least equal to llama.cpp on the same flags; L1 test (c) green with MTP. |
| 5 | Disk tier, write-behind, checkpoints, `/v1/systemone`, Anthropic route, typed events, chat-template renderers. | Arbiter's live "beliefs" and replay bench ported and passing; resume after restart within 0.6 s for 8k; systemone answers match the patched llama.cpp on a test set. |
| 6 | CUDA (NVRTC) and Vulkan (RDNA2 on the desktop: Mesa RADV, no ROCm userspace there); HIP after. DFlash2 drafter. | Differential op tests and L1 tests green per backend; decode at least 90% of llama.cpp on the same box and model. |
| 7 | Hardening and reach: post-load sandbox, GGUF view audit, SSD expert streaming tier, more architectures and quant types on request. | Fuzz corpus stable for 30 days; Qwen4 runs on a 16 GB machine via streaming with a measured tok/s. |

NVIDIA and AMD stay design-only until Phase 6 because the Mac has no such GPU (rests on: plan.md, hw-desktop.md).

## 13. PoC status

Measured 2026-12-17 on the M2 (load average 1.7 to 2.8, the owner's daily server idle on the GPU). Code in `engine/`, details in `engine/README.md`.

| Item | Result |
|---|---|
| Token match vs llama.cpp, Q8_0 | 40 of 40 greedy tokens equal on 2 prompts (prose and code), against llama-server `-ngl 0`, default flags (flash attention auto = on). Needs the ggml-order attention path (f16 Q, f16 dot in NEON lane order, online softmax). With our plain f32 reference attention the prose prompt departs at token 13, where llama.cpp itself departs at token 11 between `-fa on` and `-fa off`. |
| Token match vs llama.cpp, Q4_K_M | Code prompt: 40 of 40 against llama.cpp `-nr` (no ARM weight repacking). Prose prompt: 28 of 40 against default llama.cpp; llama.cpp's own repack and no-repack paths differ from token 8 on that prompt. |
| Tokenizer | 7 of 7 strings (ASCII, Norwegian, CJK, emoji, code, special tokens) give the same ids as `llama-tokenize`; hand-written Qwen2 pre-tokenizer, no regex crate. |
| CPU decode, Q8_0 | Ours 5.9 tok/s (1 thread), 14 to 17 (4 threads). llama-bench `-ngl 0 -dev none` tg64: 96.6 (1 thread), 110.8 (4). About 16x slower single-threaded. |
| CPU decode, Q4_K_M | Ours 5.8 (1 thread), 16.3 (4). llama-bench: 53.9 (1), 126.0 (4). |
| Why slow | Scalar block loops (no explicit NEON, no `sdot`), threads spawned per matvec, no repack. 99% of samples are in `vec_dot`. Speed was not the goal of Phase 1; the `rowinv-cpu` kernels show the path. |
| CPU prefill | Not compared: the PoC feeds the prompt one token at a time. |
| Fuzz run (`gguf` target) | 601 s, 58,968,594 execs (98k/s), 0 crashes, corpus 12 seeds to 360 units, coverage 658 edges. Peak RSS 599 MB. |
| GHSA class unit tests | 15 tests: n_dims too large, element count and byte size overflow, offset + size overflow, out of bounds, misaligned offset, bad alignment key, overlap, string and name length overflow, array count overflow, nested arrays, huge counts, duplicates, bad type ids, truncation at every byte. All pass. |
| Row-invariance (CPU matvec) | Bit-identical output for 1, 2, 3, 4, 7 threads on Q8_0, Q4_K, Q6_K (rows-only split). M-row matvec is not in the PoC yet (see rowinv-cpu.md). |
| Size and `unsafe` | About 2,450 lines of Rust in 6 crates (gguf 800 incl. tests, engine-core 790, model 330, tokenizer 280, cli 80, mapped 30). One `unsafe` block (the mmap); every other crate has `#![forbid(unsafe_code)]`. Dependencies: memmap2 (runtime), libfuzzer-sys (fuzz only). |

## 14. Open questions for the owner

1. Is Windows a target for v1? It changes the server sandbox, the file mapping code and the CUDA/Vulkan install story.
2. AMD: is Vulkan acceptable as the only AMD path until Phase 6 ends? The desktop has no ROCm userspace, and Vulkan already beats HIP on decode in llama.cpp tests, but loses on prefill.
3. Exactness: should L1 (speculative output bit-equal to plain greedy) be a hard gate on every backend, accepting that some verify and prefill kernels may be a few percent slower?
4. Repack cache: on by default (about one more copy of the hot weights on disk, 16 GiB for Qwen4) or opt-in?
5. Chat templates: reject unknown templates by default, or allow the sandboxed Jinja subset by default for wider model reach?
6. Home and license: keep `engine/` in the arbiter fork branch, or a separate repo; license to match the arbiter's; how much to involve Vortiago before Phase 2.
7. Router: should the Python router shrink to a thin front over this engine, or should protocols and `/v1/systemone` move fully into the Rust `server`?
8. Model priority after Qwen: Llama, Gemma, or gpt-oss (needs MXFP4)?
9. The Mac installer may raise the GPU wired-memory limit (needs sudo, resets at reboot) so Qwen4 fits with long context. Allowed, or document it only?
10. Token match target: which llama.cpp configuration is "the" reference for CI (default flags, or `-nr` and `-fa off`, which are simpler to emulate)? The PoC shows the answer changes the expected tokens on near-tie prompts.
11. The CPU backend: is it a real target (NEON and AVX2 fast paths, Phase 2) or only the reference and test oracle? A fast CPU path costs about 1k lines per quant family.
