# Hardware ground truth and prefill/decode profile: Mac M2 24 GB

Date: 2026-12-17. Machine: Mac M2 24 GB (Apple M2, 4P+4E CPU, 10-core GPU, 24 GB unified memory).
Model in daily use: Qwen4-35B-A3B, UD-IQ3_XXS, llama.cpp build 13400 (Metal, MTP drafting, 4 threads, ubatch 256, KV q8_0).

## Conclusion

1. **Prefill is the biggest gap, decode is not.** Real prefill runs at about 115 tok/s (median; 78 to 167 for agent turns). The compute ceiling for this model on this GPU is about 400 to 500 tok/s. That is 3.5 to 4.5x of headroom. Decode runs at about 22 tok/s against a bandwidth ceiling of about 33 tok/s without drafting: 1.5x of headroom.
2. **The Metal peak itself is not the limit.** The same llama.cpp reaches about 2.8 TFLOPS (80% of the 3.4 TFLOPS matrix peak I measured) on a small dense Q4_K model. So the slow prefill comes from this model's shape: MoE with only about 8 tokens per expert per ubatch, IQ3 dequantisation, the linear-recurrent (delta-net style) layers, hyper-connections, and a 256-token ubatch. Those are where a purpose-built engine could win, not the dense matmul.
3. **Prefill is only 13 to 19% of wall time per agent turn, because the cache works.** For the opencode client: 95% of prompt tokens are reused, a median turn reads 189 new tokens (1.7 s) and generates 265 tokens (11 s). Without reuse the same traffic would be about 82% prefill (532k tokens at 120 tok/s = 4400 s vs 942 s of generation). The cost shows up on a cache miss: a cold 9 to 11k token prompt took 84 to 130 s.
4. **Restoring a saved slot is 100x cheaper than recomputing it.** About 400 to 580 MB restored in 0.2 to 0.3 s (1.1 to 2.9 GB/s) vs 44 s to rebuild an 8k prompt. State is roughly 45 to 70 KB per token for this hybrid model. Slot save/restore should be a first-class feature of any new engine.
5. **MTP drafting gives almost nothing on this machine.** Median decode with MTP is 21.7 tok/s (118 requests). Two requests without drafting gave 20.2 tok/s. MTP accepts about 3 tokens per step, but a verify step costs about 2.3x a plain step (139 ms vs about 50 ms). Only n=2 for the no-draft side, so this needs a controlled A/B before anyone relies on it. See "Decode" below.
6. **Memory is tight.** The 26.75 GiB file does not fit: 16.1 GB sits on the GPU, an 11 GB per-layer embedding table is mmapped on the CPU side and read lazily. GPU working-set limit is 21.5 GB. Swap was 3.5 of 5 GB used during my tests. Page-ins of that table under pressure are one unmeasured suspect for the slow decode steps.

## 1. Hardware ground truth

| Item | Spec / value | Source |
|---|---|---|
| Chip | Apple M2, 4 performance + 4 efficiency cores, 10-core GPU | `sysctl`, `system_profiler` (this machine) |
| Memory | 24 GB LPDDR5 unified, 128-bit | Apple M2 press release (June 2022), from memory, not re-fetched |
| Memory bandwidth, spec | 100 GB/s | Apple M2 press release, same caveat |
| Caches | P-cluster L2 16 MB, E-cluster L2 4 MB, L1D 64 KB | `sysctl hw.perflevel*` |
| CPU ISA | NEON, FP16, dotprod (sdot), i8mm (smmla), bf16. No SME. | `sysctl hw.optional.arm.*` |
| Metal | GPU family Apple8 + Metal4, simdgroup reduction and simdgroup matrix: yes, bfloat: yes, tensor API: **no** ("tensor API disabled for pre-M5 and pre-A19 devices") | llama-server log |
| GPU working set | 21.5 GB recommended max, max single buffer 14.3 GB | `MTLDevice`, measured |
| GPU FP32 peak (theory) | 10 cores x 128 lanes x 2 x ~1.4 GHz = about 3.6 TFLOPS | Apple's quoted figure; arithmetic mine |
| GPU FP16 | same rate as FP32 on M2 (no 2x packed rate in my test) | measured below |
| GPU int8 | no dedicated int8 matrix path on M2; quantised weights are dequantised to fp16/fp32 first | no int8 path exists in the Metal feature set the log reports; inferred |
| CPU peak per P-core (theory) | about 3.5 GHz: fp32 NEON 32 FLOP/cycle = about 110 GFLOPS, fp16 about 220, int8 sdot 128 ops/cycle = about 450 GOPS | microarchitecture estimates (4 NEON pipes), not vendor-published |

### Measured (all with other sessions running; load average recorded per test)

Raw outputs and the C and Swift sources are kept outside the repo (scratch folder of this session).

| Test | Result | Load avg (1 min) |
|---|---|---|
| CPU read bandwidth (NEON sum, 512 MB), 1 / 2 / 4 / 8 threads | 38.7 / 48.6 / 51.7 / 53.6 GB/s (best 56.7 at 6 threads) | 11.7 |
| CPU memcpy (read+write counted), 1 / 4 / 8 threads | 61 / 66 / 70 GB/s | 11.7 |
| **GPU read bandwidth** (float4 sum, 512 MB) | **87.6 to 91.5 GB/s** (about 91% of spec) | 8.8 |
| GPU copy (read+write counted) | 88.6 GB/s | 8.8 |
| GPU FP32 FMA (ALU) | 2.54 TFLOPS | 8.8 |
| GPU FP16 FMA (ALU) | 3.03 TFLOPS | 8.8 |
| **GPU simdgroup_matrix half MMA** | **3.43 TFLOPS** | 8.8 |
| GPU simdgroup_matrix float MMA | 3.17 TFLOPS | 8.8 |
| CPU fp32 FMA, 1 / 4 P-cores | 68 / 234 GFLOPS (noisy; loaded machine) | 10.7 |
| CPU fp16 FMA, 1 / 4 P-cores | 190 / 462 GFLOPS | 10.7 |
| CPU int8 sdot, 1 / 4 P-cores | 290 / 1268 GOPS | 10.7 |
| CPU int8 smmla (i8mm), 1 / 4 P-cores | 346 / 927 GOPS (not faster than sdot in this loop) | 10.7 |

Reading this:
- The GPU reads memory at about 90 GB/s, the CPU cluster only at about 55 GB/s. Decode that must hit memory belongs on the GPU. The CPU gets 60% of the bandwidth and about 1/3 to 1/2 of the compute (best case 4 P-cores int8 at 1.3 TOPS vs GPU 3.4 TFLOPS fp16).
- The GPU's matrix unit (3.43 TFLOPS) beats plain FMA (2.5 to 3.0 TFLOPS). A prefill kernel must use simdgroup_matrix to reach peak.
- On M2 the whole compute budget is about 3.4 TFLOPS, with no int8 or fp8 speed-up. An M5-class chip with the Metal 4 tensor API is a different target (the llama.cpp log shows that path gated off here). The engine design should keep that as a separate backend.
- CPU numbers are lower bounds: the machine had load 10 to 12 during those tests.

## 2. What the server did in real use

`/metrics` (GET only) is **useless for history here**: the server was restarted about an hour before I looked, so the counters held 33 prompt tokens and 15 generated tokens. The server log at verbosity 4 also only covered a handful of requests.

The useful source is the arbiter's own per-request event log (`cache-events-*.jsonl`, `request` events). It holds counts and timings per request, and I used only numeric fields, never prompt text. Window: 2026-12-16 22:24 to 2026-12-17 18:18, 134 requests, all this model, three llama.cpp builds (13135, 13400, 13456; decode medians 22.9, 21.6, 21.7, so no build effect).

Clients: opencode 44 (real agent use), python-urllib 53 and qwen4-speed-bench 20 (our own probes and benchmarks), openai 14 (a library client), curl 3. **Treat opencode as the real-use set; the rest are test traffic** and are shown separately where it matters.

### Prefill (prompt processing)

New (uncached) prompt tokens divided by `pre_ms`, per request, by size bucket. All clients except where noted.

| New prompt tokens | n | tok/s: p25 / median / p75 / max |
|---|---|---|
| 50 to 500 | 48 | 96 / 112 / 129 / 188 |
| 500 to 2000 | 19 | 93 / 122 / 147 / 182 |
| 2000 to 5000 | 6 | 129 / 141 / 151 / 163 |
| 5000 to 10000 | 3 | 75 / 88 / 93 / 93 |
| 10000+ | 2 | 84 / 129 |

opencode only: 15 / 10 / 5 requests in the first three buckets, medians 112 / 114 / 129 tok/s.

- Prefill speed is nearly flat from 100 tokens to 5000, about 110 to 140 tok/s. It is not limited by launch overhead on short prompts. It is the steady kernel speed: one 256-token ubatch takes about 2.2 s.
- The slowest requests: 11,012 new tokens in 130 s (84 tok/s), 9,474 in 126 s (75 tok/s), 4,690 in 31 s (151 tok/s).

### Decode

| Metric | opencode | all clients |
|---|---|---|
| Decode tok/s, requests with 20+ tokens (median; p25 to p75) | 23.4 (18.4 to 27.6), n=39 | 21.7 (15.9 to 24.7), n=124 |
| Tokens generated per request, median | 208 | 254 |
| MTP acceptance, median (p25 to p75) | 80% (68 to 89) | 66% (56 to 78) |
| Tokens produced per decode step | 3.4 | 3.0 |

Decode speed does not fall with context in the data (22.1, 15.7, 21.7, 23.5 tok/s median for contexts of 0 to 2k, 2k to 8k, 8k to 14k, 14k+). Only 10 of 40 layers use full attention, the rest are recurrent, so context cost is small.

Per decode step with MTP (median over 126 requests): MTP draft 25 ms, graph build/submit 8 ms, GPU wait (sync) 105 ms, speculative bookkeeping 1 ms. About 139 ms per step, 3.0 tokens per step = 46 ms per token.

Per decode step without drafting (only 2 requests, one build): GPU wait 45 ms + 5 ms CPU = 50 ms per token = 20.2 tok/s.

### Cache reuse

| Client | Tokens read (new) | Tokens served from cache | Reuse |
|---|---|---|---|
| opencode | 26,474 | 505,558 | 95.0% |
| python-urllib probes | 55,987 | 278,748 | 83.3% |
| openai | 12,586 | 20,064 | 61.5% |
| qwen4-speed-bench | 6,124 | 0 | 0% (by design) |
| all | 101,262 | 804,383 | 88.8% |

Slot state moves (arbiter events): park (save) 37 of 37 ok, 0.2 to 0.4 s for 500 to 770 MB (1.5 to 2.9 GB/s). Recall (restore) 5 of 5 ok, 0.2 to 0.3 s for 330 to 520 MB (1.1 to 2.0 GB/s). Rebuilding the same 8,140-token prompt from scratch: 40 to 46 s typical (up to 70 s). Restore is about 150x faster than recompute.

## 3. Roofline

Model facts, read from the GGUF headers (script in the scratch folder): 56.38 B parameters, 40 layers (30 recurrent + 10 full attention), 256 experts with 8 used per token plus a shared expert, expert width 512, 4 hyper-connection streams, one MTP layer. File 26.75 GiB. Of that, 10.7 GiB is a per-layer token embedding table that is looked up by row (not streamed), and 13.6 GiB are routed expert weights.

| Quantity | Value |
|---|---|
| Dense (always used) weights, excl. embedding tables | 2.37 B params, 2.29 GB |
| Routed expert weights, all 256 | 33.0 B params, 14.6 GB |
| Active per token (dense + 8/256 experts) | 3.40 B params, **2.75 GB read**, 6.8 GFLOP |
| Bytes read by a verify step of T tokens (random routing, union of experts) | T=1: 2.75 GB, T=2: 3.19, T=3: 3.62, T=4: 4.03, T=16: 8.1, T=64: 15.0, T=256: 16.9 GB |

### Decode ceiling

| Case | Ceiling (at 91 GB/s measured) | Measured | Efficiency |
|---|---|---|---|
| Plain decode, 1 token | 2.75 GB / 91 = 30 ms, **33 tok/s** | 50 ms, 20 tok/s (n=2) | 60% |
| MTP verify step (4 tokens) + 3 drafts | verify 44 ms + drafts about 16 ms = about 60 ms for 3 tokens, **about 50 tok/s** | 139 ms for 3 tokens, 21.7 tok/s | 43% |

The drafts are not free: each MTP draft reads the output head (0.4 GB) plus one layer, and the three drafts run in series (25 ms measured). The verify step reads 1.5x the bytes of a plain step (4.03 vs 2.75 GB) but measured GPU wait is 2.3x (105 vs 45 ms). The extra is not explained by bandwidth. Candidates, all unmeasured: expert gather with tiny token counts per expert, recurrent-state rollback bookkeeping for rejected tokens, page-ins of the mmapped embedding table under memory pressure, GPU contention from other sessions.

### Prefill ceiling

| Case | tok/s |
|---|---|
| Compute peak: 3.43 TFLOPS / 6.8 GFLOP per token | 504 |
| Realistic: 80% of peak (what llama.cpp reaches on dense Q4_K, see section 4) | about 400 |
| Memory floor for a 256-token ubatch (all 16.9 GB of weights read once, 186 ms) | about 1,380 |
| **Measured, real use, median** | **about 115** (78 to 167) |

Prefill is about 29% of the realistic ceiling, so 3.5x of headroom, and about 12x slower than the memory floor. The weights are read once per ubatch, which is not the bottleneck (186 ms of a 2,200 ms ubatch). Attention cost at 20k context is extra (about 3 GFLOP/token worst case, less with the sparse indexer) and I did not model it.

### Where is the gap biggest?

| Phase | Measured vs realistic ceiling | Headroom |
|---|---|---|
| Prefill | 115 vs about 400 tok/s | **3.5x** |
| Decode with MTP | 21.7 vs about 50 tok/s | 2.3x |
| Decode, plain | 20 vs 33 tok/s | 1.5x |

### Time split for a typical agent turn (opencode, 38 turns with 2k+ context)

| | Median turn | Aggregate |
|---|---|---|
| New prompt tokens | 189 | |
| Prefill time | 1.7 s | 219 s total |
| Generation time | 11.1 s | 942 s total |
| **Prefill share of prefill+decode time** | **13%** (p25 8.5%, p75 22.8%, p90 57%) | **17%** (19% incl. short requests) |

The tail matters: 10% of turns need 2,400+ new tokens, costing 19 s of prefill each, and a cache miss costs 80 to 130 s for 9 to 11k tokens. All test clients together: 23% prefill share (python-urllib probes alone 36%, because they replay 8k prompts after cache moves).

If the cache were off, the opencode traffic would be 532k tokens to read: at 120 tok/s that is 4,400 s against 942 s of generation, about 82% prefill. The arbiter's cache reuse is what turns a prefill-bound workload into a decode-bound one. A faster engine would help most (a) on the cache-miss tail and (b) on first load of a long project, not on the median turn.

## 4. Controlled bench: prefill scaling on a small dense model

Qwen2.5-0.5B Q4_K_M (463 MiB), llama-bench 1.1.1 build 12977, `-ngl 99 -r 1`, Metal + BLAS, 4 threads. One run only. Load average 7.66 at start (waited until it fell below 8). The live server was idle (0.1% CPU); I did not touch it.

| Test | tok/s |
|---|---|
| pp512 | 2,791 |
| pp4096 | 2,171 (78% of pp512) |
| tg128 | 140 |

- pp512 at about 1 GFLOP per token (494 M non-embedding params) is about 2.8 TFLOPS, **80% of the 3.43 TFLOPS matrix peak**. Dense prefill on Metal is already close to the hardware limit in llama.cpp.
- Prefill falls 22% from 512 to 4096 tokens on this small model, where attention is a large share. The 35B model's real-use data shows no such drop (mostly recurrent layers).
- Decode 140 tok/s x 0.49 GB = 68 GB/s, about 75% of the measured 91 GB/s.

## 5. What this means for the engine plan

1. **Decode is within 1.5x of the hardware on this chip.** A new engine will not win much by rewriting decode kernels. It can win by not wasting the verify step (see 3).
2. **Prefill for MoE plus linear-recurrent models is where the headroom is (3.5x).** The target is an expert-grouped GEMM (sort tokens by expert, tile with simdgroup_matrix, dequantise IQ3 into threadgroup memory) and a chunked scan for the recurrent layers. The dense baseline (80% of peak) shows the ceiling is reachable. Raising ubatch past 256 would also give each expert more tokens per tile; test that first, it is a flag, not code.
3. **State persistence beats compute.** Restore at 1 to 3 GB/s vs about 115 tok/s prefill means the engine should expose slot save/restore as an operation with a stable on-disk format, with state at 45 to 70 KB per token for this hybrid architecture.
4. **Re-test MTP.** A clean A/B (same prompt, MTP on/off, idle GPU) is the cheapest next experiment. If the 20 vs 21.7 tok/s result holds, drafting is worth little for this model on this chip, and the 25 ms of serial drafts is the first thing to remove or replace.
5. **Memory pressure is part of the design.** 16.1 GB GPU-resident plus an 11 GB lazy table on a 24 GB machine with swap in use: the engine should treat the per-layer embedding table as a paged, row-addressed store and avoid touching it with the GPU working set.

## Caveats

- The Mac was shared with other agent sessions throughout (load average 6 to 12 during my tests, higher earlier in the day). Real-use throughput is therefore a floor, and some of the decode gap may be contention. Compute and bandwidth peaks are best-of-5 runs.
- Request data covers 16 to 17 December only; opencode is 44 requests. Percentiles on the small buckets (n=2 to 6) are indicative.
- The no-MTP decode baseline is n=2 on one build.
- `pre_ms` is the server's own prompt timer. It may include checkpoint creation and MTP head prompt handling; I could not split those out.
- Apple spec figures (100 GB/s, 3.6 TFLOPS) and CPU per-cycle peaks are from memory, not re-fetched this session. Everything else is measured here or read from this machine's own files and logs.
