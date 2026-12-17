# Quick wins on the Mac daily stack: measured

Date: 2026-12-17. Machine: Apple M2, 24 GB. Server: the pinned llama.cpp build the daily stack uses (`llama.cpp-pin-1780efc`), model Qwen4-35B-A3B UD-IQ3_XXS, the daily flags (4 threads, flash-attn auto, KV q8_0, ctx 24576, batch 2048, MTP draft, backend sampling, `--cache-ram 0`). Every test ran on a separate server on a spare port with its own slot directory. The daily stack was stopped for the tests and started again at the end (check at the bottom). No daily file was edited.

## Conclusion

1. **Change ubatch from 256 to 512.** Prefill was 29 to 51% faster in the quiet re-run (2k prompt 127 to 193 tok/s, 8k prompt 113 to 146 tok/s) and 14 to 17% faster in the first, noisy run. The cost is 54 MiB more GPU compute buffer (80 to 134 MiB). 1024 and 2048 gave no clear further gain (8k: 146 and 142 tok/s against 146 at 512) and cost 171 and 420 MiB more. The comment in the config ("512 and up grew the compute buffer") is true but the growth is small at 512.
2. **Draft n-max 2 is at least as good as 3 on this Mac, and better on prose.** Code and JSON: 22 to 23 tok/s at n=2 against 23 to 24 at n=3 (a tie within noise). Prose: 14.4 against 12.3 tok/s (n=3 is slower than no drafting on prose). A step with n=3 costs about 150 ms, n=2 about 125 ms, no draft about 65 ms.
3. **MTP is a clear win on code and JSON, a wash on prose.** Against no drafting: code 15.2 to 22 to 24 tok/s (+45 to 60%), JSON 16.5 to 23 (+40%), prose 13.7 against 14.4 at n=2 (no gain). Acceptance: JSON 93%, code 83 to 90%, prose 32 to 45%. This differs from the earlier note in `hw-mac-m2.md` ("almost nothing", based on 2 no-draft requests). Here every cell has 6 requests. Greedy and temperature 1.0 gave the same speed within noise.
4. **Upstream's prompt cache matches the arbiter's park/recall on the cost of resuming a displaced 8k conversation.** Resume cost after the conversation was displaced by another one: arbiter slot save and restore 0.13 s plus 0.21 s plus 0.15 s to process the 4 new tokens (0.49 s). Upstream `--cache-ram` hit: 0.15 s. Upstream disk cache after a server restart: 0.52 s. Re-reading the 8k prompt from nothing: 46 to 85 s depending on load. The binary has `--cache-ram` and `--cache-disk`. The real difference is memory: the RAM cache keeps about 350 MB per 8k conversation in the same 24 GB that is already swapping. See section C.
5. **Expert routing is cacheable.** Per-layer LRU hit rates over 2000 generated tokens of code: 66% at 12.5% of the experts, 81% at 25%, 93% at 50%. Prose (1670 tokens): 77%, 90%, 98%. This is the first measured input for any "keep a subset of experts resident" design. See section D.
6. **Per-turn capture (`CAPTURE`) stores every request body as readable text, not the replies.** The next request carries the earlier replies, so the last body holds the whole conversation. It is off. Details and a recommendation in section E.
7. **Noise warning.** Another session on this Mac ran a CPU-heavy job (about 7 processes) during the first half of the run. Load average was 17 to 29 then, 2 to 7 later. The same 8k prefill took 85 s at load 11 and 46 s at load 3. Every table says which load it ran under. Treat differences below about 15% as noise. The ubatch and n-max findings above hold in both the noisy and the quiet pass, which is why they are listed.

### Recommended daily change (not applied)

```diff
--- a/config.local.sh
+++ b/config.local.sh
-UBATCH=256             # 512 and up grew the compute buffer; 2048 thrashed
+UBATCH=512             # +54 MiB compute buffer, prefill +15 to 50% (quickwins-mac.md); 2048 gave no more
+SPEC_N_MAX=2           # n=2 equals n=3 on code/JSON, +17% on prose (quickwins-mac.md)
--- a/bin/common.sh
+++ b/bin/common.sh
-  printf '%s\n' --spec-type "draft-$DRAFT_TYPE" --spec-draft-n-max 3
+  printf '%s\n' --spec-type "draft-$DRAFT_TYPE" --spec-draft-n-max "${SPEC_N_MAX:-3}"
```

The first hunk is the owner's untracked config. The second touches a tracked file, so it is a change for the repo (default stays 3). If the owner wants only the safe part, apply the `UBATCH` line alone. After applying: `./stop-all.sh && ./start-all.sh`, then watch swap for a day, because the machine is at 9 GB of 10 GB swap during these tests (mostly other programs).

## A. Prefill versus ubatch

Method: `/completion` with `cache_prompt: false`, 1 token out, synthetic prompt of Python standard-library source text (no private text), exact token counts 2000 and 8000. 3 repeats at 2k, 2 at 8k in the first pass, 3 and 1 in the re-run. MTP on (n=3), as the daily config. Median prompt tokens per second. "Load" is the 1-minute load average at the time.

| ubatch | 2k, first pass | 8k, first pass | 2k, quiet re-run | 8k, quiet re-run | GPU compute buffer |
|---|---|---|---|---|---|
| 256 | 108 (load 18 to 22) | 96.5 (load 18 to 23) | 127 (load 3 to 5) | 113 (load 3) | 80 MiB |
| 512 | 123 (load 15 to 19) | 113 (load 16 to 20) | 193 (load 4 to 7) | 146 (load 4) | 134 MiB |
| 1024 | 153 (load 5, falling) | 146 (load 3 to 5) | not re-run | not re-run | 251 MiB |
| 2048 | 193 (load 2) | 142 (load 2) | not re-run | not re-run | 500 MiB |

Reading it: the first pass ran 256, 512, 1024, 2048 in that order while load fell from about 20 to 2, so it flatters the later rows. The re-run alternated 256 and 512 under a similar load and is the fair comparison: 512 beats 256 by 51% (2k) and 29% (8k). 1024 and 2048 in the quiet first-pass tail are not better than 512 in the quiet re-run at 8k (146, 142, 146). I did not re-run 1024 and 2048 against 512 in the same window, so "no gain above 512" is likely, not proven.

Memory pressure: swap in use stayed at 8.3 to 9.6 GB of 9 to 10 GB total throughout (it was 3.5 of 5 GB before the tests, so other programs on the Mac pushed it up). Swap-outs per request, in 16 KiB pages: ubatch 256 up to 128k (2 GB) on 8k prompts, 512 mostly 0 with one request at 285k (4.5 GB), 1024 15k to 31k, 2048 1k to 43k. There is no trend with ubatch. The swap activity comes from the 11 GB per-layer embedding table and other programs, not from the compute buffer.

## B. MTP drafting: on or off, n-max 2 or 3

Method: `/v1/chat/completions`, 256 tokens out, thinking off (the daily default `reasoning_effort: low` conflicts with `enable_thinking: false` in this template, so the test sent `reasoning_effort: null`), 3 prompt types, greedy and temperature 1.0 (top-p 0.95, top-k 20), 3 repeats each, so 6 requests per cell. Step time is generation time divided by target steps (`tokens - accepted`). Acceptance is accepted over drafted.

| config | prompt | tok/s | acceptance | tokens per step | step ms | load |
|---|---|---|---|---|---|---|
| off | JSON | 16.5 | - | 1.00 | 61 | 3 to 9 |
| off | code | 15.2 | - | 1.00 | 66 | 3 to 9 |
| off | prose | 13.7 | - | 1.00 | 73 | 3 to 9 |
| n-max 2 | JSON | 23.1 | 94% | 2.84 | 122 | 2 to 7 |
| n-max 2 | code | 22.1 | 90% | 2.75 | 124 | 2 to 7 |
| n-max 2 | prose | 14.4 | 45% | 1.88 | 131 | 2 to 7 |
| n-max 3, run 2 | JSON | 22.6 | 93% | 3.74 | 156 | 3 to 7 |
| n-max 3, run 2 | code | 24.2 | 83% | 3.46 | 144 | 3 to 7 |
| n-max 3, run 2 | prose | 12.3 | 33% | 1.97 | 161 | 3 to 7 |
| n-max 3, run 1 | JSON / code / prose | 18.8 / 17.6 / 10.0 | 93 / 83 / 32% | 3.7 / 3.5 / 1.9 | 191 to 195 | 17 to 29 |
| n-max 3, run 3 | JSON / code / prose | 18.6 / 17.4 / 10.8 | same | same | 182 to 198 | 6 to 10 |

All three n-max 3 runs are listed because they differ by 30% from load alone. The step time per config is the stable signal: no draft about 65 ms, n=2 about 125 ms, n=3 about 150 to 190 ms. A verify step with 3 drafted tokens costs more than 2.3 plain steps, so the extra accepted token at n=3 (3.5 against 2.75 tokens per step on code) does not pay for itself. That matches the finding in `hw-mac-m2.md` that a verify step is slow on this GPU.

Greedy against temperature 1.0 (pooled): n=3 21.4 against 22.2, n=2 22.7 against 20.2, off 15.3 against 14.6. No difference beyond noise.

Caveats: 256-token outputs, one prompt per type, thinking off. With thinking on, the first hundreds of tokens are prose-like and would accept less. The "off" decode speed here (15 tok/s) is below the 20 to 22 tok/s seen in earlier daily use. I believe the load explains it, but I did not isolate that.

## C. Resuming a displaced 8k conversation

Method: conversation X (8000-token prompt, 24 tokens out), then a different 8000-token conversation Y, then X again with a follow-up (about 4 new tokens). One cycle per variant, so n=1 each. Resume cost is the time the server spent before the first generated token (`prompt_ms`) plus any restore step.

| variant | what happened | resume cost |
|---|---|---|
| no cache (`--cache-ram 0`), cold | re-read 8000 tokens | 46 to 85 s (load 3 to 11); 8k at 146 tok/s is 55 s |
| upstream RAM (`--cache-ram 4096`, idle-slot caching on) | 8023 tokens from cache, 4 processed | 0.145 s |
| upstream RAM plus `--cache-disk` (`--cache-ram 700`) | same: X and Y both fit in RAM, so this was a RAM hit | 0.152 s |
| same server restarted, disk cache only | 8023 tokens from cache, 5 processed | 0.52 s (disk read of about 350 MB) |
| arbiter-style: `--cache-ram 0`, slot save, other conversation, slot restore | save 0.13 s (350 MB written), restore 0.21 s | 0.21 s + 0.15 s = 0.36 s after the save was done |

Findings:
- The binary has `--cache-ram`, `--cache-disk`, `--cache-disk-max-size` and `--cache-disk-min-tokens`. It works as `arbiter-tricks-and-kv.md` described.
- The disk directory held 3 files of 277 to 351 MB after the run, one per prompt state, plus a lock file. It was written at the end of the run, and the restart read it back. I did not force the RAM-to-disk spill without a restart (that needs `--cache-ram` below 350 MB). So "spill on displacement" is untested here, "reload after restart" is tested.
- Speed is equal. The difference is where the bytes live. The RAM cache holds about 350 MB per 8k conversation in unified memory, on a machine already at 9 GB swap. Arbiter's park files live on disk and cost nothing until recalled. The disk-only upstream path needs `--cache-ram` above 0 as a staging area. A small value such as 700 MiB with `--cache-disk` is the upstream setting closest to the arbiter.
- Not measured: the router's own overhead (its copy worker, pins, policy). The direct slot API above is the floor under it.
- Not measured: draft (MTP) state in the saved file. The arbiter patches carry it, upstream's cache path was not checked for it. The resume had MTP on in all cases and answered normally.

## D. Expert routing trace

Method, no change to the llama.cpp tree: a 60-line C++ program in the scratch folder, linked against the pin's built shared libraries through the public API. It registers an eval callback, reads the `ffn_moe_topk` tensor of every layer on every decode step, and samples with the daily sampler (top-k 20, top-p 0.95, temperature 1.0). Model loaded with the same GPU offload and KV q8_0. No build of llama.cpp was needed, about 20 seconds to compile the tool. Prompts were chat-formatted, thinking off: a request for a thread-safe LRU cache module plus tests (code), and an essay on the printing press (prose). Source and raw traces are in the scratch folder.

Model shape from the log: 40 layers with experts, 256 experts per layer, 8 used per token. Cache hit rate is per layer: the share of the 8 chosen experts that were already in a per-layer LRU of the given size, counted before the current token's experts are inserted. Cache sizes: 12.5% = 32 experts, 25% = 64, 50% = 128. "Static best" is the hindsight upper bound for a fixed set of that size per layer.

| trace | tokens | cache size | LRU mean over layers | worst layer | best layer | static best (hindsight) |
|---|---|---|---|---|---|---|
| code | 2000 | 12.5% | 65.8% | 30.3% | 92.1% | 60.5% |
| code | 2000 | 25% | 81.0% | 55.6% | 97.2% | 77.2% |
| code | 2000 | 50% | 93.3% | 84.9% | 98.8% | 93.2% |
| prose | 1670 (ended on its own) | 12.5% | 76.9% | 35.1% | 96.7% | 76.6% |
| prose | 1670 | 25% | 90.0% | 60.9% | 98.8% | 91.6% |
| prose | 1670 | 50% | 97.7% | 90.6% | 99.2% | 99.0% |

Share of a token's 8 experts that the previous token also used: 39% (code), 49% (prose).

What it says:
- LRU reaches or beats the hindsight-best fixed set on code (65.8 against 60.5% at 12.5%). Routing has temporal locality that a static "hot expert" list does not capture. On prose they are about equal.
- A quarter of the experts resident gives 81 to 90% hits. The remaining 10 to 19% of the 320 expert reads per token (40 layers times 8) would stream from storage. My rough inference, not measured: with the 16 GB of GPU-side weights roughly 1.5 MB per expert at most, 19% misses is about 90 MB per token, or about 2 GB/s at 22 tok/s. At 50% resident the miss traffic drops to about 0.7 GB/s. Check that against the SSD's real random-read speed before any design relies on it.
- Layers differ a lot (30% to 92% at the smallest cache). A per-layer cache size, not one global fraction, is the right shape.
- Limits: one prompt per type, one seed, decode only (prompt-time routing is in the trace but not analysed, a batch touches far more experts), and the MTP draft path was off in this tool. A verify step with drafted tokens reads the union of several tokens' experts.
- The tool prints a crash trace at exit (teardown of the Metal backend). The trace file is complete before it. Harmless for this use.

## E. What the router's `CAPTURE` setting records

Read from `bin/router/__main__.py`, `bin/router/pool/turn.py`, `bin/router/settings.py`, `tools/README.md`. Not enabled.

- Switch: the environment variable `CAPTURE=<directory>`, read once when the router starts. Unset on this Mac, so nothing is written. `CACHE_LOG_DIR` and the always-on event log are a different thing (numbers only, no text).
- What is written: for every request the router handles, before it changes anything, one file `<time_ns>-<conversation tag>.json` holding the request body exactly as the client sent it (the original bytes, `ask.sent` or else `ask.body`). That is the whole chat: system prompt, tool definitions, every earlier user message, assistant reply and tool result (file contents the agent read, command output), plus sampling parameters.
- What is not written: the reply of the current request. But the next request from the same conversation contains it, so the newest file of a conversation holds the full dialogue so far.
- Retention: the last 24 bodies per conversation (`capture_keep`), older ones are deleted. There is no limit on the number of conversations and no age limit. Size: a coding-agent body is about 14k tokens, so roughly 50 to 100 KB, which gives up to 1.2 to 2.4 MB per conversation.
- Permissions: files and directory are created with the process's default umask, so on a normal setup readable by other local users (0644 and 0755). The code does no `chmod`.
- Where: wherever `CAPTURE` points. The replay tool (`tools/replay-bench.py list|run|prime`) reads it back. Failures to write only print a line and never block a request.
- Note: the parked slot files (`slots/`, 8 GB budget) already hold each conversation's token ids in their header, which is the same information in a form that needs the model's vocabulary to read. So capture adds ease of reading, not a new kind of exposure, but it makes the content greppable and copyable.

Recommendation, for the owner to decide: if captures are wanted for replay benchmarks, set `CAPTURE` to a directory under the router's run directory with mode 0700 (`mkdir -m 700`), start the router with `umask 077`, and run it for a bounded window, then delete the directory. Do not leave it on. For the workload questions in `workload.md` (section 6), the always-on numeric event log is already enough for sizes and speeds. Only the draft-acceptance by content type needs real text, and section B above answered that with synthetic prompts.

## Method notes and limits

- Repeats and medians: 2 to 3 repeats per cell (A: 3 at 2k, 1 to 2 at 8k), B 6 requests per cell, C and D one run each. Load average is recorded in the raw rows (`uptime` field).
- The first pass of A and B ran under heavy load from another session. The re-runs (n-max 3 twice, ubatch 256 and 512) ran at load 3 to 10. Conclusions 1 and 2 were checked against both.
- ubatch 1024 and 2048 were not repeated in the quiet window.
- The test server used its own port and its own slot directory. Raw logs, result rows, scripts, the routing tool and traces are in the scratch folder of this session (`quickwins/`).

## Restore check

The daily stack was stopped with `stop-all.sh` (idle: no busy slot, last request 75 minutes earlier) and started with `start-all.sh`. After restart: server health ok on :8080, router health ok on :8090, `/v1/models` answers on both, a 40-token chat through the router returned normally with 21 of 25 prompt tokens cached. The restarted server command line is identical to the recorded one except the process id. The two config files are byte-identical to the backups. The branch and tracked files in the arbiter checkout were not touched.
