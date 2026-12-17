# Hardware ground truth: the desktop (Ryzen 5 5600X + RX 6800 XT)

Date: 2026-12-17. Companion to `design-survey.md` and `experiments.md`.
Labels: **Measured now** = I ran it for this report. **Measured before** = from the arbiter repo's own notes or the router's event logs on this machine (not re-run). **Spec** = vendor figure. **Derived** = my arithmetic.
Machine is called "desktop". No hostnames, users or IPs are in this file.

## Conclusion

1. **On this machine prefill is compute bound on the GPU, decode is bandwidth bound on the GPU, and the CPU is almost irrelevant for dense models.** GPU: 512 GB/s memory, 20.7 TFLOPS FP32, 41.5 TFLOPS FP16 (spec). CPU: about 30 GB/s read bandwidth (measured now) and about 0.85 TFLOPS FP32 (derived).
2. **Decode of the 27B ternary model (7.9 GB file) runs at about 62% of the bandwidth ceiling** (41.5 tok/s without MTP vs a 65 to 68 tok/s ceiling, derived). Headroom from better kernels is about 1.3x at most. Speculative decoding (MTP) already gives 1.3x to 1.8x on top (54 and 75 tok/s, measured before).
3. **Prefill of the same model reaches about 420 tok/s, which is 22.7 TFLOPS of useful work (derived).** That is above the FP32 peak, so llama.cpp's Vulkan path already uses packed FP16 or integer dot products. It sits at about 55% of the FP16 peak and about 27% of the INT8 dot-product peak (INT8 peak is my arithmetic, UNVERIFIED as a vendor number). RDNA2 has no matrix units, so there is no big hardware jump to claim. The gap that remains is kernel quality (tiling, dequant cost, occupancy), not language.
4. **Prefill vs decode matters because of cache reuse.** In the router's real-use logs, 82.5% of prompt tokens came from cache. Time spent was 92% decode, 8% prefill (small sample, includes benchmark traffic, see section 3). A cold 128k prompt at about 400 tok/s is about 5 to 6 minutes on this GPU (derived, ignores the slowdown from attention at depth), against about an hour on the CPU-only EPYC machine the README quotes. So warm caches turn prefill from the dominant cost into a rare event, and a new engine should treat "prefix cache hit rate" as a first-class metric next to tok/s.
5. **The controlled llama-bench run was skipped.** The GPU was idle (0% use) but the live server holds about 12.7 GiB of the 16 GiB VRAM, a watchdog on the machine kills llama.cpp processes on VRAM pressure, no `llama-bench` binary and no small model exist on the host. I used the arbiter repo's own measurements of 2026-12-09 on this exact machine instead (section 4).
6. **DRAM bandwidth is lower than the spec ceiling.** Read-only 29 to 31 GB/s with 2 to 12 threads (measured now) against 51.2 GB/s for dual-channel DDR4-3200 (derived). I could not read the DIMM speed (needs root), so I cannot say whether memory runs below 3200 MT/s, or a channel is missing. One thread already reaches 24 GB/s, and more than 2 threads add nothing, so CPU-side expert decode is bandwidth bound with few threads.

## 1. Hardware

| Part | Value | Source |
|---|---|---|
| CPU | AMD Ryzen 5 5600X, Zen 3, 6 cores / 12 threads, boost up to 4.65 GHz (kernel reports 4654 MHz max), 32 MiB L3, 3 MiB L2 | measured now (`lscpu`); [AMD](https://www.amd.com/en/products/processors/desktops/ryzen/5000-series/amd-ryzen-5-5600x.html), [Tom's Hardware](https://www.tomshardware.com/reviews/amd-ryzen-5-5600x-zen-3-review) |
| CPU ISA | AVX2, FMA, BMI2, F16C, VAES; no AVX-512, no AVX-VNNI. One NUMA node | measured now |
| CPU governor | `powersave` with amd-pstate active, energy preference `balance_performance` | measured now |
| Board | ASUS ROG Strix X570-F Gaming | measured now (DMI id) |
| RAM | 62 GiB usable (64 GiB class). 8 GiB swap, 6.6 GiB of it in use. Page cache holds 49 GiB | measured now (`free`) |
| RAM type, speed, channels | **not read** (`dmidecode` needs root). Plan notes in the arbiter repo assume 2-channel DDR4 | gap |
| GPU | AMD Radeon RX 6800 XT (Navi 21, RDNA2, gfx1030), 16 GiB GDDR6, PCIe 4.0 x16 link (16 GT/s x16 reported) | measured now (`lspci`, `rocm-smi`) |
| GPU driver | Mesa RADV 26.2.8, Vulkan 1.4. No ROCm userspace beyond `rocm-smi`, no CUDA | measured now (`vulkaninfo`) |
| Desktop sharing | The same GPU drives the KDE desktop (Firefox, Discord run on it) | measured now |

### Spec ceilings

| Resource | Peak | Source |
|---|---|---|
| GPU memory bandwidth | 512 GB/s (256-bit GDDR6 at 16 Gbps) | [KitGuru spec table](https://www.kitguru.net/components/graphic-cards/dominic-moass/amd-rx-6800-xt-review/) |
| GPU Infinity Cache | 128 MB, AMD's claimed effective bandwidth up to 1.66 TB/s on cache hits | [AMD](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6800-xt.html), [Wccftech](https://wccftech.com/review/sapphire-nitro-radeon-rx-6800-xt-review-light-and-bright/) |
| GPU FP32 vector | 20.74 TFLOPS | AMD product page |
| GPU FP16 (packed) | 41.47 TFLOPS | AMD product page |
| GPU INT8 dot product (`V_DOT4_I32_I8`) | about 83 TOPS | **Derived, UNVERIFIED**: 4608 lanes x 2.25 GHz x 4 MACs x 2 |
| GPU matrix units | none (RDNA2 has no WMMA) | my knowledge, not re-checked this session |
| PCIe 4.0 x16 | 31.5 GB/s per direction (theory), roughly 25 GB/s in practice | Derived from the PCIe spec rate |
| CPU DRAM, if dual-channel DDR4-3200 | 51.2 GB/s | Derived (3200 MT/s x 8 B x 2) |
| CPU FP32 | about 0.85 TFLOPS: 6 cores x 32 FLOP/cycle (2 x 256-bit FMA) x about 4.4 GHz all-core | Derived |

### State at the time of the survey

- GPU use 0%, 24 to 28 C, 8 W package power, VRAM 12.65 GiB used of 16.0 GiB (about 3.3 GiB free). The server below holds about 12.1 GiB of that.
- CPU load average 0.1 to 0.3. The memory test below moved it to about 1.5 for a few seconds.
- No swap pressure signal (PSI memory avg 0), even though swap is in use.

## 2. CPU memory bandwidth (measured now)

Two tiny C programs, `gcc -O3 -march=native -fopenmp`, arrays of 0.5 to 1 GiB (far above the 32 MiB L3), best of 7 timed passes after one warm-up, run at nice 19, host load below 0.3. Source and raw output are in the scratchpad, not in the repo.

| Threads | STREAM triad (counted GB/s) | STREAM copy (counted GB/s) | Read-only sum (GB/s) |
|---|---|---|---|
| 1 | 20.8 | 16.9 | 24.4 |
| 2 | 21.5 | 19.0 | 30.6 |
| 4 | 20.7 | 18.5 | 29.8 |
| 6 | 20.1 | 18.1 | 29.1 |
| 12 | 19.7 | 17.6 | 28.1 |

- "Counted" means STREAM's own byte count. Real DRAM traffic is higher because plain stores read the line first (write-allocate): triad moves about 32 B per element where 24 B is counted, so real triad traffic is about 27 to 29 GB/s. Both views agree on roughly 28 to 30 GB/s.
- **Weight streaming reads only, so 29 to 31 GB/s is the number that matters.** It is about 58% of the 51.2 GB/s dual-channel DDR4-3200 ceiling. A typical Zen 3 desktop on DDR4-3200 gets higher read numbers, so the memory may run at a lower speed or without XMP/DOCP. This needs a root read of the DIMM data to settle (not done).
- The earlier plan notes in the arbiter repo estimated about 22 GB/s observed on the CPU expert path while assuming about 45 to 50 GB/s peak. The measurement here says the ceiling is about 30, so the CPU expert path was already at roughly 70% of what the memory gives.

## 3. What the arbiter and llama.cpp do on this machine

### Install

- One live backend: `llama-server` from the arbiter repo's `llama.cpp-verify` tree, upstream commit `a97b37999` (build 13037) plus the arbiter server patches and CPU patches. A router sits in front of it. It runs from a user systemd unit with a 50 GB memory cap.
- Build backend: **Vulkan + CPU** (`GGML_VULKAN=ON`, `GGML_NATIVE=ON`, OpenMP, Release, no CUDA, no HIP). Runtime CPU features reported: AVX2, FMA, BMI2, F16C, LLAMAFILE, REPACK. Only `llama-server` is built in that tree: there is no `llama-bench` binary on the host.
- Other trees in the repo (`llama.cpp-mtp`, `-qwen4`, `-f4`, `-ncols`, `-rebase`) are source checkouts for patch work, not running.
- Currently serving: Ternary Bonsai 2.5 27B (Q2_0, 7.9 GB, with an MTP head), all 66 layers on the GPU, 64k context, q8_0 KV cache, one slot, `--spec-type draft-mtp --spec-draft-n-max 3`, batch 2048, ubatch 512. Buffers from the load log: weights 7.0 GiB, KV 2.1 GiB, recurrent state 0.16 GiB, compute 0.2 GiB.
- A second profile (Qwen4-35B-A3B Q4_K_M, 28 expert layers on the CPU, `GGML_OP_OFFLOAD_MIN_BATCH=32`) was the production setup until about 2026-12-11.
- A watchdog service (`llm-guard`) kills llama.cpp processes when VRAM free drops below 600 MiB together with host memory pressure.

### Real-use data from logs

- Source: the router's 60-second `/metrics` samples (cumulative counters from `llama-server`), 2026-12-06 to 2026-12-17. A live `GET /metrics` now shows all counters at 0: the server has served nothing since it started at 01:23 today, and was idle in the log when I looked. No prompt text was read or recorded.
- Only 18 one-minute intervals in 12 days carried traffic. Those that did are a mix of agent work and benchmark runs (several 8192-token generations hit the cap, so they are almost surely benchmark or runaway turns). All of it ran on the Qwen4-35B-A3B profile, not the current Bonsai model.

| Quantity | Value |
|---|---|
| Prompt tokens processed (not cached) | 47,954 over 230.7 s busy: **208 tok/s average**, 290 to 342 tok/s on the intervals with 8k to 13k tokens, 10 to 55 tok/s on intervals with a few hundred tokens |
| Prompt tokens reused from cache | 226,683, which is **82.5% of all prompt tokens** |
| Generated tokens | 48,906 over 2,759 s: **17.7 tok/s average** (12 to 47 per interval; the slow ones include the 8192-token runs) |
| Draft acceptance (MTP, n-max 3) | 44% (27,755 of 62,523 draft tokens) |
| Longest context seen | 13,392 tokens (`n_tokens_max`) |
| Time split | decode 92%, prefill 8% of busy time |

Reading: the per-interval rates are noisy (a minute boundary can cut a request in two) and the tok/s are lower than the clean probes below because the intervals mix short prompts, cache restores and long generations. The reliable points are the cache reuse fraction, the order of magnitude of prompt size (a few hundred to 13k tokens, not 100k), and the large-chunk prefill rate of about 300 tok/s on the Qwen4 profile. The router README's one-hour read of a long prompt belongs to the CPU-only EPYC machine, not this one.

## 4. Controlled benchmark: skipped, and what stands in for it

Skip conditions, all true at the time:
- The live server holds about 12.1 GiB VRAM. A 27B-class model cannot be loaded beside it. Only 3.3 GiB is free, and the watchdog kills llama.cpp processes that push VRAM free below 600 MiB. A bench process could take the live server down with it.
- There is no `llama-bench` binary on the host, and no model below 7 GB (the smallest GGUF files are a 1.1 GB speculative drafter and a 0.3 GB LoRA, neither benchable).
- Sending my own prompts to the idle server would overwrite its single slot and cache, so I did not.

Stand-in: the arbiter repo's own day test of 2026-12-09 on this machine (same GPU, same binary, one seed, probe prompt about 2,000 tokens, 256 generated). Measured before, not re-run:

| Model and split | Prefill tok/s | Generate tok/s | Notes |
|---|---|---|---|
| Ternary Bonsai 2.5 27B Q2_0-mtp, all layers on GPU, ctx 32k | **420** | **41.5** without MTP, **54.1** with MTP | MTP acceptance 66 to 85%. In the agent runs the server averaged 74.7 tok/s |
| Qwen4-35B-A3B Q4_K_M, 28 expert layers on CPU, ctx 64k | about 370 (about 300 on the 12k-token sweep) | 30 to 39 | experts uploaded to the GPU for batches of 32+ tokens |
| Ornith-1.5-35B Q4_K_M, 25 expert layers on CPU, MTP | 290 | 42.2 with MTP (34.6 without) | |
| Flint v1.1 UD-Q4_K_XL, 36 expert layers on CPU | 257 | 30.0 | |
| Inkling 2 Mini UD-Q3_K_XL | 152 | 25.4 | |

Earlier sweep (2026-12-06, 12,490-token prompt, Qwen4 profile): moving from 40 to 26 expert layers on CPU raised prefill from 155 to 389 tok/s and generate from 32 to 40 tok/s. Letting the GPU take over expert matmuls for batches of 32+ tokens roughly doubled prefill (155 to 303 tok/s at 40 CPU layers), with no gain in decode.

## 5. Roofline: measured vs ceiling

### Decode (memory bound)

Ternary Bonsai 27B, 7.9 GB file, about 7.5 to 7.9 GB of weights read per token (the embedding table is read one row per token, so the exact figure is a little below the file size).

| | tok/s | GB/s effective | Share of 512 GB/s |
|---|---|---|---|
| Ceiling: 512 GB/s / 7.9 GB (7.5 GB gives 68) | 65 to 68 | 512 | 100% |
| Measured, no MTP | 41.5 | 328 | **about 62 to 64%** |
| Measured, MTP (probe) | 54.1 | n/a | 1.30x over no MTP |
| Measured, MTP (agent runs) | 74.7 | n/a | 1.8x over no MTP, passes the plain ceiling |

Where the 36% gap likely sits (Derived and My judgment, not profiled in this session):
- Vulkan on RDNA2 rarely reaches the full GDDR6 rate on streaming reads. I did not run a GPU bandwidth test, so the achievable ceiling is unknown. Usually it is 80 to 90% of peak.
- 2-bit and ternary weights cost ALU on dequantisation, and the model has recurrent state layers (a linear-attention style) next to attention layers, which add small kernels and state copies.
- Per-token launch and sync overhead: about 65 layers of several kernels each, plus sampling. The server enables backend sampling already.
- KV reads grow with context (2.1 GiB KV at 64k with q8_0), so 41.5 at 32k context is already a little below the empty-context figure.

Realistic headroom from a better engine: 1.2x to 1.3x. MTP (and any other way of reading the weights fewer times per generated token) is worth more. This agrees with the 1.15 to 1.35x estimate for dense 7B+ models in `design-survey.md`.

### Prefill (compute bound)

Dense 27B: about 2 x 27 G = 54 GFLOP per token (embedding lookup excluded would give about 52). Attention at depth adds more, so the figure below is a floor on work done.

| | tok/s | Useful TFLOPS | Share |
|---|---|---|---|
| Ceiling at FP32 peak (20.74 TFLOPS) | 384 | 20.7 | 100% |
| Ceiling at FP16 peak (41.47 TFLOPS) | 768 | 41.5 | 100% |
| Ceiling at INT8 dot peak (about 83 TOPS, Derived) | about 1,500 | 83 | 100% |
| Measured | 420 | 22.7 | 109% of FP32, **55% of FP16, 27% of INT8** |

- Weight reads are not the limit in prefill: one 512-token ubatch reads the 7.9 GB once, which is about 15 ms at 512 GB/s, against about 1 s of compute.
- 420 tok/s is above the FP32 peak, so the Vulkan kernels are not plain FP32. Which of packed FP16 or int8 dot products llama.cpp uses for Q2_0 here I did not check.
- With no matrix units, the way up is better tiling and fewer dequant instructions per MAC. A hand-tuned kernel might reach 65 to 75% of the FP16 peak, which is 1.2x to 1.4x. That is a guess, not a measured number.
- The probe prompt is about 2,000 tokens. At 32k to 128k depth attention takes a larger share and the rate falls. This was not measured here.

### Prefill on the offloaded MoE profile (Qwen4-35B-A3B, 28 expert layers in RAM)

- Active parameters are about 3B, so compute needs only about 6 GFLOP per token. A 512-token ubatch is about 3 TFLOP: about 0.15 to 0.3 s on the GPU.
- The ubatch has to stage the CPU-resident experts into VRAM over PCIe. About 12 GiB for 28 layers (arithmetic from the arbiter plan notes), at about 25 GB/s practical is about 0.5 s per ubatch, if nothing overlaps. That gives a ceiling near 650 to 1,000 tok/s (Derived), against 300 to 390 measured. So **the gap is PCIe staging and its lack of overlap with compute**, not the GPU arithmetic.
- Decode on this profile runs the CPU-side experts from RAM at the CPU read bandwidth (about 30 GB/s, measured now). The staging path over PCIe has about the same bandwidth as the CPU's own memory (about 25 to 31 GB/s), which is why staging only pays off for batches of 32+ tokens.

### The CPU

- FP32 peak about 0.85 TFLOPS, so a dense 27B prefill on the CPU tops out near 16 tok/s (Derived), about 25 times below the GPU. The CPU matters here as memory capacity (62 GiB for MoE experts) and as a second memory system for decode, not as a prefill engine.
- The CPU read bandwidth is about 6% of the GPU's.

## 6. What this means for the engine (My judgment)

1. **Speed is a kernel and algorithm problem on this box, not a host-language problem.** Decode is 62% of the bandwidth roofline and prefill is 55% of the FP16 roofline. A Rust host with the same shaders cannot move either number. This matches `experiments.md` (Rust within 0 to 3% of C in kernels).
2. **Vulkan matters.** The AMD target here runs on Vulkan/RADV, not ROCm: `rocm-smi` is present but no HIP runtime is in use, and the whole stack the owner runs today is Vulkan. A design with only HIP or CUDA backends would not run on this machine as installed. A Vulkan backend with shaders compiled from a small source at install time, specialised to the GPU and quantisation, is the closest match to "compile for the hardware that installs the engine".
3. **Offload scheduling is where this machine loses most.** The MoE-on-16-GiB case is limited by PCIe staging and by overlap, which is an engine scheduling problem (what to cache in VRAM, when to upload, overlap upload with compute). llama.cpp already has an expert cache option; the notes say it is untested on Vulkan. A new engine with a residency manager designed in (idea 8 in `design-survey.md`) has room to beat the generic path here.
4. **Cache reuse and prefix caching count as much as tok/s.** 82.5% of prompt tokens in the real-use logs were served from cache, and a cold read of 100k tokens takes about 4 minutes on the GPU. The engine should expose slot save/restore and prefix reuse cheaply, since the arbiter router depends on them (it uses llama.cpp's slot files).
5. **Measure achieved GB/s and TFLOPS per run as the acceptance test**, as `design-survey.md` proposes. Here: decode >= 80% of 512 GB/s and prefill >= 70% of the FP16 peak would be a good bar, and both are open.

## 7. Open gaps

- DIMM type, speed and channel count (needs root). It explains whether 30 GB/s is the memory's limit or a setup issue (XMP/DOCP off).
- GPU achieved bandwidth and FP16/INT8 throughput on RADV with a microbenchmark. Needs the GPU to be free, so run it when the live server is stopped or from the night rig.
- A controlled `llama-bench` run (pp512, pp4096, tg128, and at depth 8k, 32k) on the current Bonsai model. Needs a `llama-bench` build (the repo's build tree only has `llama-server`) and a stopped server, or a model under 3 GB.
- Which Vulkan matmul shader (FP16 or integer dot) handles Q2_0 prefill, and what attention costs at 32k to 128k depth on this GPU.
- Real-use logs cover only a few busy minutes on a different model. A longer capture on the Bonsai profile would give real prompt-size and reuse distributions.
