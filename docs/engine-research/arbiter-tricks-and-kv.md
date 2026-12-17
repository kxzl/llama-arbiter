# llama-arbiter tricks, and a KV/cache design for a native engine

Date: 2026-12-17. Written for the own-engine research branch. Sources are linked at the end and in the text.
Basis: this repo at the pin `e14727229` (llama.cpp master of 16 Dec 2026), PR descriptions on GitHub (#3 to #19), upstream llama.cpp source at `ce045362e`, and papers and docs listed under Sources.
How to read the labels: **measured** means a number from this repo's docs or PRs. **reported** means a third party's number that I did not reproduce. **my inference** means my own arithmetic or judgment. Nothing here was run: no model was loaded and no server was touched.

## Conclusion

1. Arbiter's core idea is right and general: a conversation's cache must outlive its slot. But the idea is now being absorbed by llama.cpp itself. The pinned build already has a RAM prompt cache with longest-prefix matching and, since PR #32303 (merged 16 Dec 2026, in the pin), `--cache-disk`: one file per prompt, tokens compared in RAM, checkpoints included, a size budget, a lock so several servers share a directory. Arbiter runs with `--cache-ram 0` and its own park/recall, so it does not use this yet. First action for Vortiago and us: A/B the router's park/recall against `--cache-ram` plus `--cache-disk`.
2. What upstream does not do, and arbiter does: identity-based pinning of a conversation to a backend, shared system-prompt "openings" with deep forks, prefill on one backend and generate on another with a copy as transport, typed one-token questions with grammar-restricted probabilities (`/v1/systemone`), card sharing between models with measured swap times, and a bench and live-test method (replay of recorded agent sessions, "belief" tests). These are the parts worth carrying into a native engine.
3. Of the 79 patches the series can carry (5 server, 51 core, 2 I1, 2 Q1, 19 P1), only a minority are cache-related. About 26 of the 51 core patches are CPU-kernel or NUMA work for a machine that keeps MoE experts in host RAM. They do not transfer to an Apple silicon Mac (one memory, no NUMA) and only partly to NVIDIA or AMD cards that hold the whole model. They are valuable as a benchmark suite and as a catalogue of shapes and wins, not as code to port.
4. Patch upkeep is real and it is one person's time: each pin move needed ports with new code (8 core patches and 4 P1 patches at the last move, plus about a dozen moved hunks), and the series is only compiled, not run, on CUDA and HIP. At the same time the README records about 14 patches that upstream later merged (4 server patches and about 10 kernel or scheduler ones). The strategy of patching and upstreaming works; the cost is the pin moves.
5. The patches that exist only because llama.cpp lacks an API are a short, clear list (section A4): prompt size in `/slots`, the checkpoint trailer in slot files, `id_slot` on the Anthropic route, draft state in slot files, grammar-restricted probabilities, thinking-token counts, template rendering for Anthropic bodies, step timings, per-node weight placement. A native engine exposes all of these as typed in-process API, so these patches and the router code that works around them (log scraping in `store/backendlog.py`, the `n_written` cross-check, the opaque 400 on a refused restore) have no counterpart.
6. About half of the router's 8.4k lines of Python (pool, turn, store, identity, log parsing, polling, link: about 4.2k) exist to choreograph a cache that `llama-server` does not expose. With a native block store this shrinks to a policy module. Protocol adapters, `/v1/systemone`, effort mapping, card swapping and the dashboard stay and need about 3k lines (my estimate).
7. KV subsystem recommendation: fixed-size pages with a block table (allocation, copy-on-write forks, no whole-slot copies), a hash-addressed radix index over pages, three payload kinds per tree node (full-attention pages, sliding-window pages, recurrent checkpoints), a canonical page-first on-disk format that is the same object as the memory page, write-behind of immutable pages so "park" is no longer an event, and a checkpoint policy chosen by utility (tokens saved times reuse probability over bytes), not by a fixed grid.
8. Hybrid models decide the design. For the arbiter's model a recurrent checkpoint is about 113 MiB, equal to roughly 3,100 tokens of f16 KV (36.6 KiB a token). A checkpoint every 2,048 tokens therefore costs more than the KV it protects (113 MiB against 73 MiB). Arbiter measured this: 60 checkpoints made 6.8 GiB of a 12 GiB slot file. Upstream reached the same conclusion in #34101 (b13101). Checkpoint at turn boundaries, at shared-prefix ends and on a coarse grid, and score them by utility.
9. KV quantization: keep f16/bf16 as the default for hybrids, make K and V types independent per tensor, ship q8/q8 with a Hadamard rotation as the safe tier, and treat K8/V4 as experimental until measured with KLD on recorded agent sessions. Do not quantize the recurrent state below 8 bits (reported: a 4-bit state costs about one nat, an 8-bit state without error feedback drops GSM8K from 0.600 to 0.345). Disk pages should keep the same quantized format as memory so a restore is a byte copy.
10. With a shared in-process store and a token-level radix index, the router stops being a necessity for one machine: pin hints, TTLs and admission become scheduler policy. A thin router remains useful across processes or machines, and for protocols and model swapping.

---

# Part A: the arbiter trick inventory

## A0. The shape of the project

- A Python router (`bin/router/`, 8.4k lines, `pool/pool.py` alone 2.7k) in front of several `llama-server` processes ("backends"). One slot per backend on purpose: a slot reading a long prompt stalls every other slot on its instance (measured: the others fall to 0.02 to 0.06 tok/s for the 55 to 65 s a 2,040-token chunk takes).
- Bash launch scripts (`bin/*.sh`, 1.2k lines) with the flag tuning, and 1,276 offline tests plus a live suite (`tests/live/`) that starts real servers.
- A patch set against llama.cpp: 5 server patches, 51 core patches, optional sets I1, Q1, P1. Pin: `e14727229`.
- Measured headline (README, one machine): 4 slots serve 47 conversations, and the prefilling backends reuse 95.6% of prompt tokens.
- Credit: the router, the patch series, the benchmarks and the live tests are Vortiago's work (PRs #1 to #15, #17 and #18, plus the earlier closed ones). PR #16 (macOS support) and PR #19 (pin move to `e14727229`) came from another contributor, not Vortiago. Several patches are ports of other people's work and say so: U4 is a port of upstream #27478; the Gumbel-coupled drafts follow Strata PR #1281; P1 0001 is upstream PR #29676 (author bri-prism), P1 0017 is upstream PR #34808 by Chris Swenor, ported by Vortiago; core/0048 is upstream #33537 (LLLeix); core/0019 is upstream #29796 rebased.

Rating used below for "keep on llama.cpp" (patch upkeep):
- **Low**: already upstream, tests only, or a leaf file that moves only by context.
- **Medium**: kernel code in a hot upstream file; a port needs reading the new context.
- **High**: touches the scheduler, graph builder, sampler or server loop, where upstream moves weekly and a port needs new code.

Rating used for "native engine": **Built-in** (falls out of the design), **Simpler** (still needed, much less code), **Unnecessary** (the problem does not exist), **Must earn** (real work, the engine does not get it for free).

## A1. Router tricks

| # | Trick | What it does | Why, with measured gain | Upkeep on llama.cpp | Native engine | API gap? |
|---|---|---|---|---|---|---|
| T1 | Conversation pin | A conversation is named from `x-claude-code-session-id`, `prompt_cache_key`, or a hash of the prompt start. The pin ties it to one backend and slot; the next turn goes there. | Without it a turn on the wrong backend reads the whole prompt again: 150k tokens at 26.6 tok/s is 94 min. LRU eviction by other conversations has the same cost (README, LAYOUT.md). | Low: pure router code. But it only works because llama.cpp's slot cache is per slot and prefix-checked. | Unnecessary inside one process: a global radix index finds the best prefix wherever it lives. Keep the id as a retention hint (TTL, priority), because clients that rewrite history defeat pure prefix matching (see upstream issue #29678). | Yes: slots are the only cache unit |
| T2 | Park (copy slot to disk before anything displaces it) | `POST /slots/N?action=save` of each conversation's slot, with floor, budget and scoring. Parks at shutdown too (SIGTERM). | The built-in cache serves only as many conversations as slots. A copy is about 115 MiB plus 36.6 KiB per token, 0.2 to 5.4 GiB at ctx 150000. Saves ran at 0.35 to 0.43 GB/s while a buffered write reaches 1.2 GB/s (PR #18, measured), so the save path, not the disk, limits. Shutdown parks: median 11 s, p90 19 s, 77 of 952 over 20 s. | Medium: depends on slot save API semantics (checkpoints, draft state, kv-unified and FA layout compatibility). Three patches were needed over time, all upstreamed now. | Built-in: pages are immutable once full, so they are written behind the compute. Turn end writes only the tail page and one checkpoint. | Yes |
| T3 | Park floor and park budget | `PARK_MIN_TOKENS` 1024, `PARK_BUDGET_GB` 256, eviction by (tokens saved x turns that asked) / size, copy just written never dropped. | Over 3,806 turns a floor halved saves (496 to 229 a day) at a cost of 75 re-reads a day, median 2.4 s. The scoring form matches Marconi's utility (compute saved over memory used). | Low | Built-in as the eviction policy of the store (section B4). Same formula, applied per page and checkpoint, not per file. | No |
| T4 | Recall (restore) | `?action=restore` into the slot about to serve the turn. | Mac run: a recalled turn took 3.2 s against 13.6 s for the first read of 2.3k tokens, and after a restart 2,280 of 2,284 tokens were reused. | Medium (same as T2) | Built-in: lookup hits a page on disk, reads it. | Yes |
| T5 | Openings (shared system prompt, "cuts") | The router hashes each prompt at message boundaries ("cuts"), saves the deepest prefix shared by sessions as an "opening" (base shelf: system prompt and tools; deep shelf: fork points), and loads it into a free slot for a new conversation. A build lock stops two requests from reading the same opening. | A Claude Code system prompt of 6,100 characters (tools make most of the real prefix: 56,371 characters of tools against 6,111 of system prompt) takes about a minute to read and a fifth of a second to load. | Low: router code. Needs `/apply-template` and `/tokenize` on the backend to render the prefix exactly, hence a patch (A2). | Unnecessary: shared pages are shared by hash. A fork point is a node with two children. Keep one thing: a pin API so a system prompt is never evicted. | Yes: router works on text cuts because it cannot see the KV |
| T6 | Prefill/generate split and handoff | CPU backends read prompts (compute bound, tens of minutes); a GPU backend generates (memory bound, seconds). A turn is read on one backend, its slot is saved, restored on a generator, and generation runs there. Generate queue, `generate_patience` 30 min, 529 on timeout. | On the machine in the README the card prefilled no faster than a CPU socket but generated five times faster. Typed turns (one token) answer where they read: 0.8 s against 2.3 s migrating. | Medium: depends on T2/T4 plus a long list of belief tests. | Simpler: two lanes of one process read the same page store, so a handoff is passing a block list, not a copy. On a Mac there is one device and no handoff. Disaggregated prefill/decode across devices stays a scheduler feature. | Yes |
| T7 | Keep-alive during long reads | SSE comment (OpenAI) or `ping` event (Anthropic) every 15 s of quiet. | Clients drop a stream after 300 s of silence; reads run 30 to 40 min. | Low | Built-in to the HTTP layer. | No |
| T8 | `/v1/systemone` typed questions | One call carries a state and several typed questions (choice, score, noul). Each is answered with one token plus the probabilities over the allowed answers and `mass`, the share those answers held before renormalisation. The state is read once; each question costs its own 4 to 42 tokens. | Measured on a 348-token state: 351 tokens for the state, then 4, 42, 37 for the questions, against re-reading. A typed turn answers where it read. Field names follow TypeSafe's Jev API. | High: needs `grammar-probs.patch` (server-context, sampler) to report what the grammar allowed. | Built-in: `classify(prefix, choices) -> distribution` is a first-class engine call over a cached prefix. `mass` falls out of the logits. | Yes |
| T9 | Multi-model pools and card turns | One pool and one store folder per model; models take turns on one card; the router swaps on idle, on `SWAP_MAX_WAIT` or at turn end; `RUN/card-loaded` names the model. A retry keeps its place in the queue. | Swap to the other model: 159 to 195 s / 209 to 221 s down to 77 s / 88 s with RAM mirror copies and placed pages (PR #14); `--fit off` and tighter polling shave more (PR #18). | Low: scripts and router. Upstream router mode (`server-models-sched`) now does memory-based load and unload, so part of this is converging. | Simpler: the engine loads and unloads model weights in-process; mmap'd weights make the page cache the warm tier. Swap time is a load-path benchmark. | Partly |
| T10 | RAM mirror copies and NUMA placement | A copy of the weights per socket (`LLAMA_NUMA_MIRROR`), `place-pages.py`, `copy-pages.py`, prime. | Measured: a copy per node gained 14% on the GPU alone, 35% across three CPU streams, 25% for the whole machine; one instance spread across both nodes loses about 30% of generation speed. A stale page cache undoes it and says nothing. | High (core/0036 touches the loader; Linux only) | Does not apply to a Mac or a single-socket card box. For multi-socket servers: a loader that places pages per node is a module, not a patch. | Yes |
| T11 | Template and protocol work | `hoist_system`, `with_template_effort`, effort map, `/v1/messages` and OpenAI routes, thinking budget pass-through, tool-error handling, usage and cache-write fields spliced into replies. | Needed for Claude Code and OpenCode to run on a local model: the template writes the effort into the first system line, so sessions of different effort share no opening. | Low | Stays as protocol crates. Chat-template handling in Rust (minijinja) is part of the engine. | Partly |
| T12 | Pool bookkeeping and dashboard | Slot polling every 2 s, event log (`cache-events-*.jsonl`), flow view, stats, client config generator. | The cache-report tool answers why a turn read what it read. | Medium: scrapes `/slots`, `/props`, `/metrics` and the backend log (`store/backendlog.py`, 247 lines) to learn what the cache did. | Built-in: the engine emits typed events (hit, miss, park, evict) and the dashboard subscribes. | Yes |
| T13 | Replay bench, gencap, depth-bench, live tests | `replay-bench.py` replays a recorded agent session turn by turn; `depth-bench` and `gencap` measure generate speed at depth and with readers beside it; `tests/live` asserts nine "beliefs" about llama.cpp against real servers with small hybrid, plain and SWA models. | The offline suite passed on a day when four features were broken in production; every fault was a wrong belief. The nine beliefs include: a restored slot carries no checkpoints (was true), a repeat prompt costs one token's re-read, two instances must agree on kv-unified, FA and model (opaque 400). | Low | Reuse unchanged as the engine's acceptance tests. This is the most portable asset in the repo. | n/a |
| T14 | Flag tuning (the launch scripts) | `--ctx-checkpoints 8`, `--checkpoint-min-step 2048`, `--no-cache-idle-slots`, `--cache-ram 0`, `--parallel 1`, `--kv-unified` for generators, `--flash-attn auto`, `--fit off`, `-lv 4`; KV left at f16; MTP draft with n-max 3 (2 for Bonsai); thread counts (17 not 18: +76 to 80% generate while readers read). | Each has a measured reason in a comment. Examples: at the default 8192 spacing a 49,533-token prompt held four checkpoints, the lowest at 17,271, so a turn sharing 17,270 tokens re-read all of it; 23,713 restores in the logs: 99.6% took the third checkpoint or newer, deepest walk 2,552 tokens; `--no-cache-idle-slots` because llama.cpp otherwise clears a slot the router just restored (609 tokens re-read against 10). | High: flags change meaning between pins. | These become engine defaults with their reasons recorded. Many vanish (no slots to idle, no `--parallel`, no fit pass). | Yes |
| T15 | Safety stance | Backends bind to localhost because `--agent` gives clients shell and file access with no API key; the router is the only public port and refuses unlisted paths; body size and slow-body limits (408). | Needed because llama-server's `--agent` surface is wide. | Low | Built-in: no tool execution in the engine process; capability-based tool runner outside. | No |

## A2. The llama.cpp patches

Counts: 5 server patches, 51 core (`patches/cpu/core`), I1 (2), Q1 (2), P1 (19). Gains are the README's own, measured on the machines named there (a 32-core EPYC with no card, and a two-socket Xeon box with a 16 GiB card), unless marked.

### Server patches

| Patch | What and why | Gain | Upkeep | Native engine | API gap? |
|---|---|---|---|---|---|
| `slots-report-the-prompt-size` (required) | `/slots` `n_prompt_tokens` grows during the read and again with every generated token, so nothing outside the server could say how much was left to read. The patch adds `n_prompt_tokens_total`. | The dashboard's "still to read", and handoff decisions. | Low (small, leaf) | Unnecessary: progress is an engine event. | **Yes** |
| `anthropic-apply-template` | `/v1/messages/apply-template`: renders Anthropic-shaped bodies (with `tool_use` / `tool_result` blocks) through the template. Verified: the rendered prefix tokenizes to the same count the real call reports. | Lets the router cut and save an exact prefix for Anthropic clients. | Medium (server-context routes) | Built-in: one canonical message model; both wire formats convert into it, then one template call. | **Yes** |
| `anthropic-reports-generation` | Adds `usage.output_tokens_details.thinking_tokens` and `timings.reasoning_budget_hit`, counted in `process_token`. | Tells how much of a reply was thinking. | Medium | Built-in: the sampler loop knows tags and budget. | **Yes** |
| `grammar-probs` | `grammar_probs` and `grammar_mass`: the distribution over exactly the tokens the grammar allows, and the share they held before scaling. Measured on Qwen3-0.6B: same letter written, mass 0.000000 with thinking on and 0.999618 with it off. | Makes `/v1/systemone` honest. | High (sampler order, three `n_probs` gates) | Built-in (T8). | **Yes** |
| `moe-sum-where-the-experts-run` | The weighted sum of expert outputs has no weight, so the scheduler put it on the card and every layer copied all used experts' rows over PCIe (50 MB against 5 MB at 512 tokens). The patch places it where the experts' matmul runs. | Prompt +10.7% (8.38 to 7.48 ms/token); KLD 0.045, same order as any change of summation order here. | High (copies the scheduler's pass-1 rule: "if upstream changes that rule, this copy must follow") | Unnecessary: an own planner assigns every op a device by data location from the start. | Partly (a scheduler heuristic bug) |
| Removed: `slot-state-carries-checkpoints` | Wrote context checkpoints into the slot file (arbiter used a `QCKP` trailer; upstream #26004 by Tough-Respawn uses `SCKP`). | Without it a restored hybrid slot re-read everything: "1891 of 1891 tokens" in the belief test; upstream issue #25913 reports 0.12 s restore then a 75.9 s re-prefill on a 14.9k-token prefix. | Was High, now zero: upstream since 8 Oct 2026. | Built-in: the checkpoint is a node in the store. | **Yes** |
| Removed: `anthropic-pass-id-slot` | `id_slot` through `/v1/messages`. Upstream #28554. | | Zero | Unnecessary (no slots). | **Yes** |
| Removed: `sched-reserve-keeps-the-scheduler`, core/0042 old | Re-reserve on the existing scheduler. Upstream #32009, #32089. | About 300 ms a request (R1). | Zero | Unnecessary: no graph reserve per request. | Yes |
| Removed: `slot-state-carries-the-draft-kv` | Draft context state saved with the slot. Upstream #30574, #30141. | | Zero | Built-in: draft state is a page set in a separate namespace. | **Yes** |
| Removed: `mtp-fit-ctx-other` | Memory-fit pass for a draft that reads `token_embd` from the target. | | Zero (obsolete) | Unnecessary: one allocator, tied weights are one buffer. | Yes |

### Core CPU/GPU series (51 patches), grouped

| Patches | What and why | Gain (measured, source machine) | Upkeep | Native engine |
|---|---|---|---|---|
| X1 (0001-0002) Q8_0 MoE experts with 4+ rows through the sgemm kernel | ggml ran one dot product per output row for MoE. | pp512 +13.7%, 8k prefill +7.2%, bit-exact | Medium | Built-in: MoE is designed as sort tokens by expert, then grouped GEMM. Kernel tuning per ISA still Must earn. |
| X3, N2 (0003, 0018) small-batch expert work list, rows read once with prefetch | Decode gives each expert 1 to 4 rows. | generate +4 to +8% (X3); verify step 310.9 to 305.5 ms (N2) | Medium | Must earn: CPU MoE decode needs these tricks regardless of language. Port the perf cases as benchmarks. |
| I4A (0004) | `get_rows` and strided copy of the 3 MiB per-layer recurrent state used one or two threads. A profile put 16.4% of a decode step there. | tg128 +20.1% | Medium | Unnecessary: recurrent state is updated in place by slot index, never gathered and copied. |
| M3 (0005), W2 (0006-0007), K3 (0008) | Tiny row-wise ops run on thread 0 with one barrier; norms split over every dimension; MoE weighted reduction as one kernel. | generate +4.6 to +7.7% (M3); pp512 +7.3% (W2); pp2048 +3.2% (K3) | Medium | Unnecessary: an op fuser and an own thread pool decide this at plan time; the install-time compile specialises small ops. |
| U4 (0009-0011) batch-1 flash attention decode in blocks of 32 | Port of upstream #27478. | tg128 +1.7%; numerically close, not exact (4574 of 5317 cases differ) | Medium | Must earn: decode attention kernel; accept "numerically close" with a KLD gate. |
| K1 (0012-0015) honour the `n_kv_max` sparse hint on CPU | QSA sparse attention: CUDA, Vulkan and Metal skipped dead KV tiles; CPU read all. | 32k depth: 30.7 against 24.0 tok/s (+27.6%) | Medium | Built-in if sparse attention is part of the attention API from day one. |
| N0 (0016) NUMA split asks whether the process's own CPUs span nodes | `ggml_is_numa()` was true on any two-node machine and disabled work balancing for a backend bound to one node. | ~+5% generate (+9% busy) | Low | Unnecessary: topology is read once, per lane. |
| 0017, 0021, 0050 (test cases) | `test-backend-ops` perf cases at the model's shapes; `test-cpu-moe-ffn` bit-exactness. | | Low | Reuse: the shapes and thresholds are a ready benchmark list. |
| 0019, 0020, N3 sync and copy queueing | Skip a stream sync when nothing was submitted (#29796 rebased); queue device-to-host copies on the backend's own stream. | generate ~+2% | High (scheduler) | Unnecessary: own executor owns streams and events. |
| N4 (0022-0027) CUDA verify step | One MMVQ launch for several products of one input, 16-row MMF tiles, a warp per row pair, indexer keys read once, hyper-connection inject product built where it is made. | card kernel time 23.26 to 20.92 ms; verify 111.3 to 108.7 ms | High (CUDA hot files; #34725 split `common.cuh`) | Must earn: kernel work. Install-time specialisation to (shape, quant type, batch 1-4) is where this belongs. |
| N5 (0028-0030, 0051) spin barrier and fused small-batch MoE op | With `OMP_WAIT_POLICY=PASSIVE` every `omp barrier` slept in the kernel: 34% of a CPU verify step's thread time was barrier wait. Gate, up, SwiGLU, quantize, down as one op with 3 barriers instead of 7. 0051: each thread quantizes its own copy of the input. | CPU verify 313 to 261 ms (-15%); 0051: 37.69 to 30.03 ms (-20%, from commit message) | Medium | Built-in: own thread pool with spin-then-park, no OpenMP; the fused op is a design choice for CPU MoE. |
| G1, G2 (0031-0035) Gumbel-max sampler and coupled MTP drafts; no re-reserve on sampler change | Draft and target share the Gumbel noise, so acceptance rises when sampling; the sampler chain no longer forces a graph re-reserve. Follows Strata #1281. | temp 1.0: 20.61 to 22.10 tok/s (+7.2%), acceptance 0.555 to 0.611; TTFT -52 to -57 ms | High (sampler, `llama-context`) | Built-in: sampling is outside the compiled model graph; coupled draft sampling is a Proposer feature. |
| 0036 `LLAMA_NUMA_MIRROR` | Read each expert from a copy on its own socket. | GPU backend on both sockets: generate +10.9%, prompt +29% | High (loader) | Module for multi-socket only (T10). |
| 0037-0038 CUDA graph keyed by first and last node and their shapes | Upstream keys by first node only; the graph survives a prompt. | ~30 ms a request | Medium | Built-in: graphs are keyed by shape bucket by design. |
| 0039-0041, 0044-0045 host gate, `LLAMA_MOE_SPLIT` | CPU split computed behind the next GPU split; a prefill ubatch's routed experts split between card and CPU; a split with a custom op never runs behind a gate (a hang); fused MoE skips id -1. | GPU prompt +37% with split | High (scheduler) | Only matters for experts-in-RAM boxes. Must earn there, absent on Mac. |
| 0042, 0043 `GGML_OP_STATS`, step timings | Counters for splits, syncs, graph replays; per-step timings in `timings`. | | Medium | Built-in: tracing spans in the engine. |
| 0046 AVX-512 two Q8_0 rows per register | Port 5 use. | generate +8.7% | Medium | Must earn per ISA. |
| 0047-0049 DFlash2 fixes | Drafts picked with a copy of the target's sampler chain (+ at 127k: 25.7 to 27.8 tok/s); output rows sliced (#33537: 424 MiB more VRAM free); DFlash fills its draft cache up to the target position after an M-RoPE image (was HTTP 500, #27408). | see left | High | Unnecessary for 0049: positions are explicit data, no hole. Proposer trait covers 0047-0048. |

### Optional sets

| Set | What | Gain | Upkeep | Native engine |
|---|---|---|---|---|
| I1 | SIMD sigmoid for `dsv4_hc_pre`. | pp512 +2.4%, KLD 0.020 | Medium (needed new code at the last pin move) | Built-in (vectorised math library). |
| Q1 | `ggml_argsort_top_k` takes a k hint; the MoE router sorted 512 ids to read 10. | generate +0.9 to +3.2% | Low | Built-in: partial top-k is the obvious implementation. |
| P1 (19 patches) | CUDA for the PTQ1_0 format used by the smallest Bonsai 2.5 files, verify-step fusions (Hadamard folded into the transform launch, MMVF pairs, gate+up+SwiGLU at 2-4 columns, gated norm), a draft head cut to the 32k most used tokens (`d2t`). | 129k context: 77.9/81.8 to 80.4/84.3 tok/s (temp 0/1); draft head step 5.1 to 3.5 ms | High (four ports needed new code; 0011's reorder found by reading, no test reaches it) | Must earn: format-specific kernels. The d2t trick (shrink the draft head to the tokens actually used, `tools/slot-token-counts.py`) is portable and cheap. |

## A3. Speculative decoding in the series (DFlash2 or MTP?)

The series runs MTP by default (`--spec-type draft-mtp --spec-draft-n-max 3`) and supports DFlash2. Measured on the GPU box (experts in RAM): MTP is worth +49% (no draft 12.76/13.05 tok/s against 19.25/19.32 at n-max 3). Acceptance by draft position was 0.81, 0.63, 0.49, 0.34, so n-max 3 is the sweet spot (n2 18.2, n4 18.4 to 18.6, n5 17.9). DFlash2 reached 36 to 43% acceptance; with coupled sampling it did 27.8 tok/s at 127k context, where MTP in the same windows did about 29 to 30.6 tok/s (docs/GPU-FOLLOWUPS.md, patches/README.md). So on this model MTP is faster and cheaper (it reuses the target's own head: no second set of weights, no second KV). A native engine should treat both as implementations of one `Proposer` trait and keep the draft's state in the same page store under its own namespace. For recurrent layers every verify step needs state at each draft position: llama.cpp keeps in-graph snapshots (`n_rs_seq`), and #31669 replaced arbiter's own snapshot patch with GDN replay. The replay idea is the same one the 2026 prefix-caching papers use for checkpoints (section B3.5), which suggests designing the recurrent kernels with a state-only replay mode from the start (my inference).

## A4. What exists only because llama.cpp lacks an API

Strongest evidence is arbiter's own `tests/live/README.md` and `patches/README.md`.

1. Prompt size and "still to read" in `/slots` (patch, required).
2. Checkpoints in the slot file (patch, now upstream #26004), draft state in the slot file (patch, now upstream), `n_written` that did not count the checkpoint trailer (49 MB reported for a 107 MB file).
3. `id_slot` on the Anthropic route (patch, now upstream #28554), and the reply never names its slot.
4. Restore refusal gives the same opaque 400 whatever the cause (kv-unified, FA V-transposition, layer count); the reason is only in the target's log. The router therefore cannot tell "wrong model" from "wrong flags".
5. Cache decisions are visible only by scraping the log at trace level (`-lv 4`); `forcing full prompt re-processing` is logged at trace level and hidden at normal verbosity.
6. Grammar-restricted probabilities (patch).
7. Thinking-token counts and budget hits (patch).
8. Template rendering for Anthropic bodies (patch).
9. Step timings and scheduler counters (patches 0042, 0043).
10. Per-node weight placement (0036, `place-pages.py`, `copy-pages.py`) and RAM mirror lifetime: no loader API.
11. `n_predict: 0` as "prefill only" and the "one token must be evaluated" off-by-one: both are conventions the router relies on and tests (beliefs 3 and 5).
12. A prompt prefix that "exactly extends" a slot behaves differently from one that repeats it. A long, unexplained case: adding one message after a long state forced a 351-token re-read on production but not on two small models; the untested suspect is the MTP draft. A native engine with in-process cache semantics can test this in a unit test.

## A5. Honest limits of a native engine

- The kernel patches encode hard-won hardware knowledge (barrier behaviour, expert-row reuse, prefetch distance, AVX-512 register packing). A new engine must re-derive them. Rust does not help here: the same intrinsics, the same LLVM, and several instruction sets (SVE, i8mm, AMX) are nightly-only in Rust (see `anatomy.md`).
- About 26 of 51 core patches target a host-RAM MoE machine. For the Mac, NVIDIA and AMD targets the owner named, the relevant groups are N4 (CUDA verify fusions), the sampler and Proposer work (G1, G2, 0047), CUDA graph keying, and the P1 verify-step ideas.
- Several measured wins are small and noisy by the repo's own account: repeated runs of the base spread 3.0% on 8k prefill and 12.2% on tg128, so single-run gains below that are not results. Treat the table's small percentages as hypotheses until re-measured.
- Two details on upkeep worth knowing: P1 and the CUDA ports were compiled, not run, on a card at the last pin move (PR #19 "Open"); and the DFlash/MTP outputs after a pin move parted from the plain text at tokens 13 and 34, which the PR could not fully explain (a verify batch does not give batch-1 bits).

---

# Part B: KV cache design

## B1. What arbiter does today

- One slot per backend; the slot's KV is a contiguous cell range in llama.cpp's cache (`llama_kv_cache`, cells with positions, optional unified stream). No paging.
- State to cache for the arbiter's model (a hybrid with gated delta-net layers, attention layers and MoE), **measured**: KV 36.6 KiB per token at f16; one recurrent checkpoint about 113 MiB whatever it covers; a slot file is about 115 MiB plus 36.6 KiB a token, so 0.2 to 5.4 GiB at ctx 150000.
- The server keeps context checkpoints because recurrent state cannot be rewound: `--ctx-checkpoints 8 --checkpoint-min-step 2048`. Before tuning, 60 checkpoints made 6.8 GiB of a 12 GiB slot file.
- Persistence: the router asks the server to save and restore slot files; upstream now also has a RAM prompt cache and `--cache-disk`.
- Quantization: KV stays at f16 for the Qwen rows ("quantized KV hurt the Qwen models' answers", `bin/common.sh`). On the Mac run the pin used `KV_TYPE=q8_0` at ctx 24,576.
- Restore speed (**measured**): shutdown park median 11 s and p90 19 s per slot; Mac turn 3.2 s against 13.6 s read; opening of about 6,100 characters: a minute to read, a fifth of a second to load.

## B2. Two cost curves that set the design

Per token, for the arbiter's model (my arithmetic from the measured figures):

| | per token |
|---|---|
| KV f16 | 36.6 KiB |
| load from disk at 0.4 GB/s (the measured save rate; reads are not measured in the docs) | about 94 microseconds |
| recompute at 26.6 tok/s (CPU reader) | about 37.6 ms (about 400 times more) |
| recompute at 112 tok/s (GPU prompt read, GPU-FOLLOWUPS) | about 8.9 ms (about 95 times more) |

Fixed part: a checkpoint of 113 to 115 MiB is about 0.3 s at 0.4 GB/s. Restore therefore beats recompute from a few dozen tokens up; `PARK_MIN_TOKENS` 1024 is set by disk budget and noise, not by break-even. For dense 8B at f16 (128 KiB a token) one third-party run on llama.cpp reports 8K cold 19.0 s against 0.27 s restore and 64K cold 441.6 s against 2.2 s (reported, M3 Max).

For checkpoints, the ratio is the other way: at 2,048-token spacing, 113 MiB of state per 73 MiB of KV, 1.5 times the cache it protects. SGLang's default spacing of 8,192 tokens costs about 0.38 times (my arithmetic). Third-party numbers for other hybrids: Qwen3.5-4B checkpoint 49.1 MiB against 32 KiB a token of KV; Qwen3.5-27B 146.8 MiB; a 32 GiB pool holds only 105 to 208 checkpoints (reported, FrontierReplay, Table 1).

## B3. Options compared

### B3.1 PagedAttention and block tables

vLLM's PagedAttention cuts each request's KV into fixed blocks mapped through a block table, so memory is allocated on demand instead of reserved for the maximum length; the paper reports that before it only 20 to 38% of KV memory held real tokens (reported via secondary summaries; see the Sources). Automatic prefix caching sits on top: a block's identity is a hash of its tokens and its parent's hash, plus extra keys; blocks are reference counted and freed blocks stay reusable until evicted ([vLLM design doc](https://docs.vllm.ai/en/v0.10.0/design/automatic_prefix_caching.html)).
For arbiter's use (single user, `--parallel 1`) paging's first benefit is not packing many requests. It is that forks and shares become pointer operations: a second conversation that shares a system prompt does not copy 5 GiB, and a conversation moves between "memory" and "disk" at page granularity. Cost: attention kernels must read through the table (small, a known pattern), and pages must be sized for kernels (16 to 64 tokens) while disk objects want to be megabytes (B3.3).

### B3.2 RadixAttention and prefix trees

SGLang keeps a radix tree over token sequences with LRU eviction of leaves; each node carries a token span and where its KV lives; matching finds the longest cached prefix; scheduling favours requests with long matches ([paper](https://arxiv.org/html/2312.07104), up to 5x throughput on agent and multi-turn workloads in the authors' tests, reported). The 2026 generalisation, the unified radix cache, gives each node payload slots for FULL (attention KV along the path), SWA (a trailing window; older slots become tombstones) and MAMBA (one recurrent checkpoint at the node's end). A match walk asks every component whether it can accept a node and stops at the deepest node all accept ([LMSYS blog, 11 Aug 2026](https://lmsys.org/blog/2026-08-11-unified-radix-cache)). vLLM does the same job with a hash chain per block and a flat map, which is simpler but cannot as easily hang a checkpoint on a fork point or evict leaves first.
**Pick the radix form, with page-aligned nodes and hash-addressed pages**: it is the one design that already handles the hybrid case, and a fork point is just a node with two children (arbiter's "deep openings").

### B3.3 Disk persistence formats

| System | Unit | Format and path | Restore behaviour (reported unless noted) |
|---|---|---|---|
| arbiter (via llama-server slot files) | whole slot | `llama_state_seq` payload (token list, per-layer K rows then V rows, V transposed without FA) then an `SCKP` checkpoint trailer; one file per conversation, 0.2 to 5.4 GiB | Measured on a Mac: 3.2 s turn vs 13.6 s read. Save 0.35 to 0.43 GB/s. Refused if kv-unified, FA or model differ. |
| llama.cpp `--cache-disk` (upstream, 16 Dec 2026) | whole prompt | `{compat}-{sha256 of prompt}.cache`: header, tokens, state, draft state, checkpoints; compat id of model, mmproj, LoRA; directory lock; oldest-first eviction by mtime; keeps the last request's checkpoints and the last one at or before the first user message | 23k-token conversation after a restart: 5.6 s down to 0.46 s, identical output (reported in the PR). Needs `--cache-ram`; synchronous; shared prefixes across slots deferred to #32358; a prompt that is a prefix of the new one is removed on save. |
| LMCache | 256-token chunks | content-addressed objects; local-disk backend with O_DIRECT; a raw-block backend that bypasses the file system | 49K-token prefix on Llama-8B as 192 objects of 32 MiB: 21 GiB/s with 32 threads on two Gen5 SSDs, restore beats recompute more than 2 to 1. The same 6 GiB as 32 MiB objects ran 20 GiB/s, as 1 MiB objects 8 GiB/s: per-object CPU cost, not the disk (SNIA SDC26 talk). |
| SGLang HiCache | page | L1 GPU, L2 host, L3 storage; the radix tree is the page table; `page_first` layout makes one page one contiguous zero-copy object; write-through, write-through-selective or write-back; prefetch from L3 above 256 hit tokens with a timeout | Hybrid-model results in the blog: at 96.8% hit rate TTFT 1.23 s, 67.1K tok/s input against 15.5K for L1 only (8xH200, reported). The built-in file backend is demo-grade. |
| mlx-lm, oMLX | per layer / 256-token block | safetensors; oMLX has a GPU, RAM write-back and SSD tier, blocks restore after restart, a changed byte spoils only its block and later ones | M4 Pro: first turn after restart 0.27 s against 63 s cold on a 22.8k-token session (vendor/third-party, reported). mlx-lm's own prompt cache for Qwen3-Next was reported silently not persisting hybrid state (mlx-lm issue #1162). |

Findings that bind the design: (1) objects of at least several MiB, read in parallel; (2) layout where one page is one contiguous object; (3) a compat key in the object name or header; (4) atomic publish (write to temp, rename; delete on any read failure, as the vllm.cpp spec of LMCache does); (5) arbiter's measured finding that the save path, not the disk, is the bottleneck, which is a property of serialising through the server's state API.

### B3.4 KV quantization: K8/V4 against q8_0/q8_0

- llama.cpp merged a Hadamard rotation of Q, K and V for any quantized KV cache (PR #21038, 1 Apr 2026). Reported results in the PR: Qwen3 8B q4_0 PPL 7.6451 to 7.5012 against f16 7.3203; gpt-oss-20b AIME25 q4_0 2.0% to 21.7% and q8_0 31.7% to 37.1%; cost: token generation about 0.88 to 0.93 of master. It does not support MLA models, and DeepSeek-V4 with quantized K gave garbage on every backend until the sparse path was handled (issue #25382).
- Third-party summary on current upstream: q8_0/q8_0 halves KV memory with perplexity +0.002 to 0.05; q4_0/q4_0 quarters it at about +7.6% perplexity; keep K and V symmetric to stay on the fused flash-attention path (reported, model-card text).
- Which side matters: KIVI and KVTuner argue keys are more important than values (fixed outlier channels in K). But for a draft cache a controlled test found K8V4 beats K4V8 by 10.87 points of acceptance with a naive per-token quantizer, and that the gap goes to -0.25 with grouped per-channel keys (arXiv 2611.20565): the quantizer matters more than the bit split. PRO-KV (arXiv 2612.19709) reports that a large key offset shared by all tokens makes llama.cpp's q4_0 drop Qwen2.5-7B from 80% to 0% on GSM8K.
- Bits per value: q8_0 is 8.5, q4_0 4.5, so K8/V4 is about 6.5, a 24% saving against q8/q8, where q4/q4 saves 47%. Where memory is the constraint (a 24 GB Mac sharing weights and cache, or a 150k context), q8/q8 is nearly free and K8/V4 is a modest further step.
- Hybrids: only the attention layers have KV, and the recurrent state does not shrink with context, so KV quantization saves the most at long context and the least in short chats where checkpoints dominate.
- Interaction with persistence: a third-party wrapper reports restores of q4_0 KV diverging from a cold recompute in 5 of 5 repetitions, q8_0 in 1 of 5, f16 in none. Take it as a warning to treat quantized restore as "numerically close", never "identical".
- Recurrent state: a joint study on Qwen3.5 and Falcon-H1 (arXiv 2611.38968) reports 4-bit KV costs at most 0.03 nats while a 4-bit state costs about one nat; an 8-bit state without error feedback drops GSM8K from 0.600 to 0.345, with error feedback 8 bits is lossless and 4-bit KV plus 6-bit state is about 32% of bf16 cache. LeapQuant (arXiv 2609.38166) stores the state in INT8 and re-quantizes every 16 tokens.
- Arbiter's own finding is that quantized KV hurt the Qwen answers; the Mac run used q8_0 and works, but no quality number is recorded in the PR. It needs a measurement.

### B3.5 Hybrid models: recurrent state and prefix caching

The problem: a recurrent layer updates its state in place, so the state at position n cannot be recovered from the state at position m > n. Prefix reuse is possible only at saved positions. Everything below is about where to save and how to keep it small.

- llama.cpp: `--ctx-checkpoints N` and `--checkpoint-min-step`. Before upstream #34101 every user message kept one checkpoint, so a long agent session held 20 to 24 recurrent states; #34101 keeps the current task's checkpoints, the last min-step tokens and the oldest. Arbiter tuned the same thing by hand (8 checkpoints, 2,048 apart, spanning 16k).
- vLLM: `--mamba-cache-mode align`; state is stored only on a grid of Mamba blocks, so a hit resumes only at a block boundary. The grid is large for real models (528 tokens for Qwen3.5-9B, 1,568 for Falcon-H1-7B, 2,176 seen in an issue for a Qwen3-Next style model). `--enable-mamba-shared-prefix-checkpoint` adds a checkpoint at the shared-prefix junction, but only with EAGLE/MTP and a smaller `--prefix-match-unit`, and not with multi-module MTP ([docs](https://docs.vllm.ai/en/v0.31.0/features/automatic_prefix_caching)). Open bugs show how fiddly this is (a scheduler livelock when `prompt_len % block_size < num_speculative_tokens`, issue #61762).
- SGLang: `MambaRadixCache` (`no_buffer` and `extra_buffer`), a unified tree with a checkpoint at node ends; default grid 64 with spacing options. A reported failure: shared prefixes whose length is not a multiple of the grid (835 tokens, 835 mod 64 = 3) repeatedly fell to zero cached tokens on Qwen3.5-35B-A3B (PR #55741).
- Marconi (MLSys 2025): admission and eviction judged by forecast reuse and compute saved per byte, not recency alone; up to 34.4x token hit rate and 71.1% lower TTFT in the authors' tests (reported).
- FrontierReplay (arXiv 2611.26020): 79 to 100% of reusable tokens end at an earlier turn's boundary; it logs recurrent-layer inputs during an uncut prefill (window up to 1,024 tokens) and replays only the recurrence to build checkpoints at 16-token granularity, 6 to 37 times cheaper per token than prefill, bit-identical to an uninterrupted prefill. The log costs 363 KiB per token for Qwen3.5-9B against 32 KiB for KV, so it is bounded to a window. Median TTFT -16 to -89% against vLLM align mode (reported).
- SuffixReplay (arXiv 2609.33477): lets the state "forget the distant past": replays a recent suffix of hidden states instead of storing checkpoints; 91.4 to 100% of full-prefill quality, 0.36 to 0.51x the storage of SGLang's 8,192 spacing; approximate, so it can lose accuracy (RULER at 24K to 32K: -13 to -17% reported by FrontierReplay).
- PrefixChain (arXiv 2611.40264): chains of anchor states and low-rank residuals, checkpoints 31.3 to 55.7x smaller, TTFT up to 5.03x better than SGLang, vLLM and Marconi (abstract numbers).
- MLX: mlx-lm's prompt cache reportedly did not persist Qwen3-Next's hybrid state (issue #1162), and Rapid-MLX uses a RAM radix cache with state snapshots and saves to disk at shutdown only if the write fits a budget.
- Persistence of checkpoints: this is where llama.cpp broke (#25913: "restore reports success and the next request recomputes everything"). The state file must carry the checkpoints or the restore is worth nothing for a hybrid.

## B4. Recommendation: the engine's KV/cache subsystem

Goal: arbiter's park, recall, openings, pin and handoff become properties of one store, so the router can be thin.

### B4.1 Data model (all index-based, no pointers, so safe Rust, small `unsafe` only in kernels)

```
PageId(u32)                  // slot in a page arena; 16 to 64 tokens per page
PageKey = hash(parent_key, token_ids[page], namespace)   // content address
namespace = hash(weights id, arch, kv type K, kv type V, rotation id, block size, layout version, draft id, lora, mm hash)

enum Payload {
    Full   { pages: [PageId] },                    // attention KV, per layer group
    Window { pages: [PageId], first_live: u32 },   // SWA, older pages tombstoned
    State  { ckpt: CheckpointId },                 // recurrent state at the node end
}
RadixNode { span: tokens, children, payloads: SmallVec<Payload>, refs, last_used, pinned_until, stats }
```

- Tiers per page: device memory, host memory, disk object. One page is one object in one canonical layout (page-first, V not transposed, in the stored quantized format). The kernel's in-memory layout may differ per backend; the conversion happens once at load, not per restore. This removes the "incompatible V transposition" class of refusals (belief 8).
- Disk object = a run of consecutive pages of a conversation prefix, targeting several MiB (about 256 tokens for the arbiter's model, about 9 MiB), header with the namespace, a per-object checksum, 4 KiB aligned payload, atomic publish by rename. A conversation's "parked copy" is a manifest of object keys plus a checkpoint id: kilobytes, not gigabytes. Shared prefixes are stored once.
- Match walk: tokens in, longest path out, stop at the deepest node where every payload kind accepts (full attention: any depth; recurrent: only nodes with a checkpoint). The tokens between the chosen checkpoint and the divergence are prefilled.
- Keep the conversation id as a hint, not as the key: `retain(ttl, priority)` on a node, so a system prompt is never evicted and clients that rewrite history still get something.

### B4.2 Policies

- **Write-behind**: a page becomes immutable when full; it is queued to the disk tier when (reuse probability x tokens saved) over bytes clears a threshold (arbiter's park floor and scoring, T3). At turn end only the tail page and the checkpoint are written. Park-before-displace stops being an event; the "SIGTERM parks everything, median 11 s" shutdown goes with it.
- **Checkpoint admission** (hybrids): at the end of every prompt before decode, at the end of generation, at shared-prefix ends and fork points seen in the tree (speculative insertion, Marconi-style), plus a coarse grid (about 4,096 to 8,192) as a safety net. Reason: reuse almost always ends at an earlier turn's boundary (FrontierReplay: 79 to 100%), and arbiter's logs show 99.6% of restores took the third newest checkpoint or newer, deepest walk 2,552 tokens.
- **Eviction**: utility = tokens saved x predicted reuse / bytes, with leaves first and a checkpoint kept as long as a child page needs it (Marconi, and arbiter's own scoring). Per tier. Keep an "active session" protection like SGLang's session-aware eviction.
- **Template-aware cut**: record, per request, the token index where the previous assistant message starts. Some templates drop thinking text from earlier assistant turns; then the reusable prefix ends before the assistant reply, and a checkpoint there is the one that hits. Arbiter observed reply tokens are not re-prefilled in its setting (24 tokens for a 600-token reply), so check this per template (my inference; needs a test).
- **Lanes**: prefill and decode lanes in one process read and write the same store, with chunked prefill so a decode step can interleave between ubatches. This removes the reason for `--parallel 1` and for park-restore handoff on one machine. Across devices (CPU readers, GPU generator) the lane hands over a page list; the generator reads pages it does not yet hold.
- **Quantization**: per-tensor K type and V type; default f16/bf16; tier "q8/q8 + rotation"; tier "K8/V4" experimental with per-channel K scales; recurrent state kept at fp16/fp32 in memory, lossless compression only on disk until a measured error-feedback scheme exists. Install-time kernel generation specialises attention per (K type, V type, head dim), which removes llama.cpp's reason for requiring symmetric types.
- **Speculative decoding**: draft state is a second namespace in the same store; recurrent verify uses state replay (the same kernel as checkpoint replay), so no per-position snapshots are kept.

### B4.3 What this does to arbiter

| Router/script part today | In the engine |
|---|---|
| pin, `pick_slot`, slot polling | gone (global index); optional `retain` hint |
| park, recall, `park_budget`, park floor, scoring | store tiers and eviction policy |
| openings, cuts, `building` lock, `warm_prefix`, `/apply-template` rendering | gone (shared pages and fork nodes); keep `pin` API |
| prefill/generate handoff and generate queue | lanes with a shared store; queue stays in the scheduler |
| log scraping for cache events, `backendlog.py` | typed event stream |
| `--ctx-checkpoints`, `--checkpoint-min-step`, `--no-cache-idle-slots`, `--cache-ram`, `--kv-unified` tuning | policy defaults |
| `/v1/systemone`, effort mapping, OpenAI/Anthropic adapters, SSE keep-alive | stay, as protocol crates over an engine API |
| card swap and model pools | stay (weights load/unload plus scheduler); upstream router mode is converging here |
| dashboard, replay bench, tests/live beliefs | stay; beliefs become engine conformance tests |

### B4.4 Risks and honest unknowns

- Paged attention costs kernel complexity on each backend (Metal, CUDA, HIP). Mitigation: page size 64 for the first version, single-sequence kernels read through a block table; no cross-sequence batching needed at first.
- Radix plus three payload kinds is more code than a flat hash map. A flat hash chain (vLLM) with checkpoints in a side map is a smaller first step; move to the tree when fork-point checkpointing is needed.
- The disk write-behind policy needs real traces. Arbiter has them (cache events, captured sessions) but they hold prompt text and stay on the machine that made them. Only hashes and sizes should be shared.
- Read speeds were not measured in this repo's docs (only save rates). On a Mac, an unified-memory mmap of the page file may avoid a copy; this is untested here.
- Numerical identity after restore is not guaranteed across batch shapes, kernels or quantized formats (the pin-move test in PR #19 saw MTP and DFlash2 parting from plain greedy text). Gate with KLD and replay acceptance, not byte equality.
- Third-party numbers above come from different models and hardware and are not comparable to each other.

## B5. Suggested next experiments (no model load needed for the first two)

1. **Trace simulation.** Replay arbiter's cache-event log (hashes and sizes only) through: LRU radix, flat hash chain, Marconi-style utility, with checkpoint cost 113 MiB and KV 36.6 KiB a token. Output: token hit rate and disk bytes against the real router (95.6% reuse, 47 conversations in 4 slots). `tools/expert-cache-sim.py` and `tools/cache-report.py` are models for the harness. Needs an anonymised event log from Vortiago.
2. **Block store micro-bench in Rust.** Synthetic bytes: page-first objects of 1, 4, 9 and 32 MiB, buffered, O_DIRECT where available, mmap, 1 to 32 threads, on the Mac's SSD: write rate and restore rate, compared with the measured 0.35 to 0.43 GB/s of the slot save path. Output: the object size to choose.
3. **A/B on a real backend** (needs a running server, so owner's go): the router's park/recall against `--cache-ram` plus `--cache-disk` on the pinned build, on the replay of one recorded session. Tells whether the upstream path already covers most of T2 to T5.
4. **Quantization quality**: KLD and replay acceptance for f16, q8/q8 with rotation, K8/V4 on the same recorded sessions, hybrid model only.
5. **Checkpoint policy**: reproduce SGLang's "835 mod 64 = 3" failure mode on our policy with a synthetic trace to prove a boundary-based policy does not fall to zero.

---

## Sources

Repo (this branch, pin `e14727229`): `README.md`, `CONTEXT.md`, `patches/README.md`, `docs/LAYOUT.md`, `docs/PERF.md`, `docs/GPU-FOLLOWUPS.md`, `docs/RESEARCH-CANDIDATES.md`, `tests/live/README.md`, `bin/common.sh`, `bin/router/settings.py`, `bin/router/pool/pool.py`, `docs/engine-research/anatomy.md`.

Arbiter PRs: [#3 CPU patches](https://github.com/Vortiago/llama-arbiter/pull/3), [#14 card turns, NUMA placement](https://github.com/Vortiago/llama-arbiter/pull/14), [#15 deeper modules](https://github.com/Vortiago/llama-arbiter/pull/15), [#16 macOS](https://github.com/Vortiago/llama-arbiter/pull/16), [#17 Bonsai speed](https://github.com/Vortiago/llama-arbiter/pull/17), [#18 swap speed (open)](https://github.com/Vortiago/llama-arbiter/pull/18), [#19 pin e14727229](https://github.com/Vortiago/llama-arbiter/pull/19).

llama.cpp:
- [#32303 server: implement disk cache](https://github.com/ggml-org/llama.cpp/pull/32303) (merged 16 Dec 2026; commit `571cefad8`, ancestor of the pin) and source `tools/server/server-slot-sched.h` at `ce045362e`
- [#26004 preserve context checkpoints across slot save/restore](https://github.com/ggml-org/llama.cpp/pull/26004), [issue #25913](https://github.com/ggml-org/llama.cpp/issues/25913)
- [b13101 release notes, #34101 thinning checkpoints](https://github.com/ggml-org/llama.cpp/releases/tag/b13101)
- [#21038 rotate activations for better quantization](https://github.com/ggml-org/llama.cpp/pull/21038), [issue #25382 quantized K with DeepSeek-V4](https://github.com/ggml-org/llama.cpp/issues/25382)
- [issue #29678 session-id save/restore request](https://github.com/ggml-org/llama.cpp/issues/29678)

Prefix caching and hybrids:
- [vLLM automatic prefix caching design](https://docs.vllm.ai/en/v0.10.0/design/automatic_prefix_caching.html), [vLLM hybrid prefix caching and `--mamba-cache-mode align`](https://docs.vllm.ai/en/v0.31.0/features/automatic_prefix_caching), [vLLM hybrid KV cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager), [vLLM issue #61762](https://github.com/vllm-project/vllm/issues/61762)
- [SGLang unified radix cache](https://lmsys.org/blog/2026-08-11-unified-radix-cache), [HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design), [HiCache hybrid blog](https://sglang.io/blog/hicache), [SGLang PR #55741 (grid misses)](https://github.com/sgl-project/sglang/pull/55741), [RadixAttention / SGLang paper](https://arxiv.org/html/2312.07104)
- [Marconi, arXiv 2411.19379](https://arxiv.org/abs/2411.19379), [FrontierReplay, arXiv 2611.26020](https://arxiv.org/html/2611.26020v1), [SuffixReplay, arXiv 2609.33477](https://arxiv.org/html/2609.33477v2), [PrefixChain, arXiv 2611.40264](https://arxiv.org/abs/2611.40264v1)
- PagedAttention: Kwon et al., SOSP 2023, [arXiv 2309.06180](https://arxiv.org/abs/2309.06180) (figures via the secondary summary [meghraj.dev](https://meghraj.dev/posts/paged-attention-explained-kv-cache-blocks-vllm); not checked against the paper)

Disk persistence:
- [LMCache and GPU Direct Storage](https://blog.lmcache.ai/en/2026/11/09/lmcache-xpu-io-lmcache-meets-gpu-direct-storage), [LMCache raw block tier](https://blog.lmcache.ai/en/2026/09/22/raw-block-in-lmcache-building-a-fast-recoverable-nvme-tier-for-kv-cache), [SNIA SDC26 talk on KV restore throughput](https://snia.org/sites/default/files/snia-presentations/c5f6f6d8-0e6c-4b61-a87d-4b5b988b2a9d/SNIA-SDC26-Shi-Characterizing-Predictability-Throughput.pdf), [vllm.cpp LMCache persistence spec](https://github.com/localai-org/vllm.cpp/blob/main/.agents/specs/kv-persistence-lmcache.md)
- [Disk and SSD tiered KV cache servers (survey of oMLX, stillwarm, Rapid-MLX, llama.cpp wrappers; mixed vendor and third-party numbers)](https://llmsx.org/tree/disk-and-ssd-tiered-kv-cache-servers), [mlx-lm issue #1162](https://github.com/ml-explore/mlx-lm/issues/1162)

Quantization:
- [Joint KV and recurrent-state quantization, arXiv 2611.38968](https://arxiv.org/abs/2611.38968v1), [LeapQuant, arXiv 2609.38166](https://arxiv.org/abs/2609.38166), [PRO-KV, arXiv 2612.19709](https://arxiv.org/pdf/2612.19709), [quantized draft KV, arXiv 2611.20565](https://arxiv.org/pdf/2611.20565), [KVTuner, arXiv 2502.04420](https://arxiv.org/html/2502.04420v5), KIVI, [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)
