# Is the greedy departure of MTP / DFlash2 caused by batch non-invariance? CPU measurements

Date: 2026-12-17. This answers the open question in llama-arbiter PR #19 (Vortiago): with `--spec-type draft-mtp` or `draft-dflash2` at temperature 0, the text leaves the plain-decode text on CPU. Is that numerics of the verify pass, and would CUDA diverge too?

Labels: **measured here** (our run, data in `verify-exactness-data/`), **derived** (reading source), **prediction** (not measured), **hypothesis**.

## Conclusion

1. **Yes, it is batch non-invariance of the forward pass, and nothing in the draft or accept logic is needed to explain it.** Measured here on CPU (Zen 3, AVX2, 6 threads, llama.cpp `e14727229`):
   - Row i of an M-token verify call is not bitwise the logits a one-token decode gives for the same token from the same state. On Qwen4-35B-A3B UD-IQ3_XXS, 0 of 32 rows are bit-equal for every M from 2 to 16, on all three trees tested (upstream plus server patches, plus core patches, plus I1/P1/Q1).
   - The state written by the verify call differs too: after a verify block, 58 to 70 percent of the bytes of the serialized state (KV plus recurrent) differ from the state of M one-token steps. Row 0 of the block already differs, so this is not only "later rows see earlier noisy rows".
   - Greedy departures happen only at near-ties. In all 6 (build, prompt) points where speculative text left plain text, the plain run's top-1 minus top-2 gap at that token was 0.001 to 0.105 in probability (0.005 to 0.30 in logit), and the speculative run took the plain run's runner-up (5 of 6; the sixth is a 0.168 against 0.167 tie where it took a third token). MTP and DFlash2 leave plain at the **same token**, with the same wrong pick, so the drafter does not matter, only the verify batch shape.
   - **Causal test:** build the same upstream tree with `-DGGML_LLAMAFILE=OFF` (no tinyBLAS `llamafile_sgemm` in the CPU backend). Then M = 2, 3, 4, 5, 6, 7 are **bit-identical** to one-token decode for logits (all rows), the KV state and the recurrent state, including after 32 positions of never restoring state. Only M = 8 and up still differ. Nothing else in the graph (flash attention, GDN conv and scan, MoE routing, hyper-connection ops, norms) changes bits between M = 1 and M = 2 to 7 on this CPU.
   - **End to end:** with that switch, `--spec-type draft-mtp` and `draft-dflash2` (n-max 3) give text identical to plain decode on all 4 prompts, 128 tokens each, where the default build left plain text at tokens 4, 20 and 22 (section 4).
   - **Control:** a dense Qwen3-0.6B Q8_0 is bit-identical for every M from 2 to 16 even with the default build, and n-gram speculation on it gives text identical to plain on 4 prompts (192 tokens each; two of them had 40 to 59 accepted drafts). So the accept/rollback code is exact when the forward pass is.
2. **The cause on CPU is not one bug but a dispatch rule:** `llamafile_sgemm` refuses a single column (`n < 2` returns false) and so decode (M = 1) goes through `ggml_vec_dot`, while any M >= 2 goes through tinyBLAS for the types it supports. Two different summation orders. The first graph node that differs at M = 2 to 4 is the F32 MoE router matmul (`ffn_moe_logits`, weights F32). A second, separate source exists at M = 8 and above (Q6_K `linear_attn_qkvz` and IQ3_XXS `ffn_moe_gate`/`ffn_moe_up`), which I did not isolate.
3. **One arbiter patch adds its own non-invariance:** I1/0002 (vectorised gated `dsv4_hc_pre`). With I1 applied, the first differing node at M = 2 and M = 4 is `hc_mixed` (DSV4_HC_PRE) in layer 0, before the router matmul. Reading the code: the SIMD body uses `ggml_v_sigmoid` and the scalar tail uses libm `expf`, and the thread split is by flat element index over `n_embd * n_tokens`, so which elements fall in the tail depends on M and on the thread count. The patch text already says it is not bit-exact; this shows it is also not row-invariant.
4. **CUDA: expect divergence too (prediction, no GPU run).** See the last section. Short version: MMVQ uses 4 warps for 1 to 4 columns, 2 for 5 to 8, 1 above, so a verify width up to 4 may stay exact in the matmuls, but flash attention picks a different kernel for 1 row than for several, and the F32/F16 matmul path changes with column count. Upstream issues #25618, #27407 and #28111 describe the same class on CUDA.
5. **How big the change is:** mean over rows of (max over vocabulary of |logit difference|) is about 0.8 to 1.1 on Qwen4 (up to 4.7 for one row), and about 0.4 on Qwen3.8-27B. Argmax disagrees on 0 to 17 percent of verify rows (varies by tree and M). That is large next to the 1e-6 size of the first rounding difference (Qwen3.8-27B first culprit: 1.9e-6 absolute), which is why a near-tie flips so easily. I did not test why the amplification is that large; likely the sum of discrete steps (top-8 of 256 expert routing, Q8_K re-quantization of activations in 40 layers).

What this means for the new engine: the L1 contract in `spec-decoding.md` (row-invariant forward pass) is both necessary (llama.cpp CPU fails it for hybrid MoE models) and reachable (one dispatch rule removed gives full bit equality for M up to 7 on a model with MoE, GDN, hyper-connections and IQ3 weights).

---

## 1. What was run

Host: 6 threads at nice 19, CPU only (`-DGGML_VULKAN=OFF`, `-ngl 0`, no GPU use), under a 29 GB memory cap. Source: llama.cpp `e14727229` with the arbiter patches applied exactly as `tools/get-llama.sh` does (server patches, `cpu/core`, optional `I1 P1 Q1` = tree `full`). Three trees:

| tree | patches |
|---|---|
| `base` | the 5 server patches only (upstream numerics) |
| `core` | server + 51 core CPU patches |
| `full` | core + I1 + P1 + Q1 (the PR's test tree) |
| `base`, llamafile off | `base` with `-DGGML_LLAMAFILE=OFF` |

Models: Qwen4-35B-A3B UD-IQ3_XXS (the PR's model; arch `qwen4exp`: 40 layers, 3:1 GDN to attention, 256 experts, hyper-connections; MTP head inside), Qwen3.8-27B IQ3_S (arch `qwen35`: hybrid GDN, dense, no hyper-connections), Qwen3-0.6B Q8_0 (dense control). DFlash2 drafter for Qwen4: a Q4_K_M GGUF.

Test program `verify-exactness-data/exact.cpp` (a 330-line C++ program on the public C API, links `libllama`):

- **Prefix** of 96 tokens as a prompt batch, then N = 16 to 48 teacher-forced tokens from a public-domain style prose text.
- **Plain:** one `llama_decode` per token, logits of every step stored.
- **Block (restored state):** at every step j that is a multiple of M, restore the plain state (`llama_state_seq_set_data`), decode the next M tokens as one call with logits for every row, compare row r with plain step j+r **bitwise** (`memcmp` of the fp32 logits), then compare the serialized state after the block with the plain state after M steps (full state and the recurrent-only part via `PARTIAL_ONLY`).
- **Drift:** same, but never restore (as when all drafts are accepted).
- **Controls, all passed in every run:** prefill in two contexts gives bit-equal state; plain run twice gives bit-equal logits; restore the state and decode one token gives bit-equal logits (so restore is lossless); callback on/off gives bit-equal logits.
- **Ops mode:** `cb_eval` copies every named node of the one-token graph and of the M-row graph (about 2900 nodes), pairs nodes by name (unnamed nodes by op and order), compares row 0 of the M-graph with the one-token node, and marks a node a **culprit** when its output differs and all its captured inputs are bit-equal. Row 0 is used because it has no earlier rows in the batch to inherit noise from.
- **Level 3:** `llama-server` on CPU, temperature 0, top-k 1, 4 prompts (a code completion, prose, a short explanation, a list), 128 new tokens, plain against `--spec-type draft-mtp --spec-draft-n-max 3` and `draft-dflash2` with the same cap.

## 2. Level 1 and 2: logits and state, Qwen4-35B-A3B IQ3_XXS

Per tree and verify width M. "bit-equal" counts verify rows whose fp32 logits equal the plain row exactly; "argmax" counts rows with the same top-1; "mean |d|" is the mean over rows of the largest absolute logit difference over the vocabulary. State columns: blocks (of all blocks) whose full state is bit-equal after the call.

| tree | M | bit-equal rows | argmax agree | mean \|d\| | max \|d\| | state bit-equal blocks | bytes differing |
|---|---|---|---|---|---|---|---|
| base | 2 | 0/32 | 29/32 | 0.95 | 4.2 | 0/16 | 58% |
| base | 4 | 0/32 | 29/32 | 1.06 | 4.7 | 0/8 | 65% |
| base | 8 | 0/32 | 28/32 | 1.04 | 2.6 | 0/4 | 68% |
| base | 16 | 0/32 | 29/32 | 1.15 | 2.8 | 0/2 | 70% |
| core | 2 | 0/32 | 32/32 | 0.93 | 3.0 | 0/16 | 59% |
| core | 4 | 0/32 | 29/32 | 1.04 | 3.9 | 0/8 | 65% |
| core | 8 | 0/32 | 29/32 | 1.00 | 3.0 | 0/4 | 68% |
| full | 2 | 0/48 | 47/48 | 0.90 | 1.9 | 0/24 | 60% |
| full | 4 | 0/48 | 45/48 | 0.88 | 1.6 | 0/12 | 64% |
| full | 8 | 0/48 | 41/48 | 1.07 | 2.7 | 0/6 | 68% |
| full, 1 thread | 2 | 0/16 | 14/16 | 0.95 | 1.7 | 0/8 | 61% |
| base, llamafile off | 2 | **32/32** | 32/32 | 0 | 0 | **16/16** | 0% |
| base, llamafile off | 3 | **24/24** | 24/24 | 0 | 0 | **8/8** | 0% |
| base, llamafile off | 4 | **32/32** | 32/32 | 0 | 0 | **8/8** | 0% |
| base, llamafile off | 5, 6, 7 | **all** | all | 0 | 0 | **all** | 0% |
| base, llamafile off | 8 | 0/32 | 29/32 | 1.06 | 2.1 | 0/4 | 68% |

Other models (default build):

| model | tree | M | bit-equal rows | argmax | mean \|d\| |
|---|---|---|---|---|---|
| Qwen3.8-27B IQ3_S (GDN, dense) | base | 2, 4, 8 | 0/24 each | 24/24 | 0.39, 0.41, 0.41 |
| Qwen3-0.6B Q8_0 (dense, full attention) | full | 2, 3, 4, 5, 8, 16 | **all** | all | 0 |

Drift (never restoring state): same picture. On Qwen4 `base` M = 2 argmax disagrees on 5 of 32 rows, and after 32 steps 70 percent of the state bytes differ; with llamafile off drift is exactly zero for M = 2 to 7.

Single-thread run (full tree, 1 thread, M = 2) behaves like 6 threads, so the Qwen4 non-invariance is not a thread-split effect. It is also not a restore artifact: restoring then decoding one token is bit-exact in every run.

Raw lines: `verify-exactness-data/r-q4-*-ctl*.txt`, `r-q38-*`, `r-q06b-*`.

## 3. Which ops differ (row 0, M = 2 to 16)

First culprit node per tree (output differs, all captured inputs bit-equal). All differences below that are propagation.

| tree | M | first culprit(s) |
|---|---|---|
| base | 2, 3, 4 | `ffn_moe_logits`, layer 0: MUL_MAT, F32 router weights |
| base | 8, 16 | the same, plus `linear_attn_qkvz` (MUL_MAT, Q6_K weights) and `ffn_moe_gate`, `ffn_moe_up` (MUL_MAT_ID, IQ3_XXS) |
| core | 2 to 16 | same as base |
| full (with I1) | 2, 4 | `hc_mixed`, layer 0: DSV4_HC_PRE (I1/0002), then the router matmul |
| full (with I1) | 3 | router matmul only (the vector/tail split happens to give equal bits) |
| full | 8, 16 | `linear_attn_qkvz` (and at M = 16 also `ffn_moe_gate`, `ffn_moe_up`; at M = 8 the router at one of two positions) |
| base, llamafile off | 2, 3 | none: 0 of 2866 compared nodes differ in row 0 |
| base, llamafile off | 4, 5 | none (the tool reports 11 unnamed GET_ROWS nodes, which are pairing artifacts: the logits at M = 4 and 5 are bit-equal, and unnamed nodes are paired by order, which shifts when the graph has extra nodes) |
| base, llamafile off | 8 | `linear_attn_qkvz` (Q6_K), `ffn_moe_gate`, `ffn_moe_up` (IQ3_XXS MUL_MAT_ID) |
| Qwen3.8-27B, base | 2 | two unnamed MUL_MAT nodes in layer 0 (max |d| 1.9e-6 and 1.4e-6) |
| Qwen3.8-27B, base | 8 | `z` (the `wqkv_gate` MUL_MAT) |

What did **not** show up as a culprit anywhere at M = 2 to 7 once the sgemm path is off: flash attention (the 10 attention layers, 100 to 150 KV cells), SSM conv and the gated delta net scan, RMS norm, MoE softmax / top-k / weighted sum, DSV4 hyper-connection ops in the unpatched tree, GET_ROWS. All 2866 comparable nodes of the M = 2 graph are bit-equal to the one-token graph. Caveats: this is the **upstream** attention path; arbiter core/0009 (batch-1 attention in blocks of 32) was in the `core` and `full` trees but its effect is hidden behind the earlier matmul difference there, and I did not repeat the llamafile-off test on `core`. The U4 note in PR #19 may well be right; this test cannot separate it.

Why `llamafile_sgemm` splits decode from verify (derived from `ggml-cpu/llamafile/sgemm.cpp`): on x86 the function opens with a gate "only enable sgemm for prompt processing": `if (n < 2) return false`. So one column falls back to `ggml_vec_dot`, and any M >= 2 goes to tinyBLAS for the weight types it covers (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K and others). The two kernels accumulate in different orders (tiles of FMA lanes against several accumulators, against a vector dot with its own horizontal sum), so the last bits differ. Q8_0 happens to give equal bits in the dense 0.6B control, but F32 does not, and the router matrix is F32.

Why M = 8 differs even with llamafile off: **not isolated.** The culprits are Q6_K MUL_MAT and IQ3_XXS MUL_MAT_ID, which do not go through sgemm or repack. I looked for an obvious `>= 8` rule in `ggml-cpu.c`, `ops.cpp` and `llama-graph.cpp` and found none. Treat as an open item.

## 4. Level 3: greedy text, plain against speculative, Qwen4-35B-A3B IQ3_XXS

128 new tokens, 4 prompts, CPU, n-max 3 (verify width up to 4). "first diff" is the token index of the first difference from the plain text of the same tree. Gap is the plain run's top-1 against top-2 probability at that token (plain re-run with `n_probs: 2`; the plain text was identical with and without probabilities).

| tree | prompt | MTP first diff | DFlash2 first diff | plain top-1 / top-2 at that token | spec took |
|---|---|---|---|---|---|
| full | code | none | none | | |
| full | prose | 53 | 53 | 0.403 / 0.299 | runner-up |
| full | explain | 55 | 55 | 0.491 / 0.405 | runner-up |
| full | list | 4 | 4 | 0.386 / 0.350 | runner-up |
| base | code | none | none | | |
| base | prose | 22 | 22 | 0.168 / 0.167 | a third token |
| base | explain | 4 | 4 | 0.246 / 0.230 | runner-up |
| base | list | 20 | 20 | 0.393 / 0.330 | runner-up |

- MTP and DFlash2 depart at the same token in all 6 cases, with the same token picked. This is what batch non-invariance predicts (the same verify width gives the same numerics), and not what a drafter-specific bug predicts.
- The code prompt stays identical (93 of 99 drafted tokens accepted). Highly predictable text has large gaps.
- The two trees give different plain text from each other (first diff 53, 5, 4 on prose, explain, list), as the core patch notes say ("numerically close, not bit-exact").
- Speed on this CPU, for context: 9.1 tok/s plain, 16.8 (MTP) to 19.3 (DFlash2) on the code prompt, no gain on prose (9.1 to 9.2).
- Dense control, Qwen3-0.6B Q8_0, `--spec-type ngram-simple` (draft cap 4): identical text to plain on all 4 prompts, 192 tokens each; 59 of 59 and 40 of 40 drafts accepted on two prompts, 6 of 48 on another, no draft on the fourth.

### Level 3 with the cause removed

Same `base` tree rebuilt with `-DGGML_LLAMAFILE=OFF`, same 4 prompts, same server flags:

| spec type | prompt | first diff from plain | drafted / accepted |
|---|---|---|---|
| draft-mtp | code, prose, explain, list | **none in all 4** (128 tokens each) | 99/93, 203/59, 134/82, 133/81 |
| draft-dflash2 | code, prose, explain, list | **none in all 4** | 99/93, 209/57, 149/77, 145/77 |

With the default build the same tree left plain text at tokens 22, 4 and 20 (prose, explain, list). So on CPU, MTP and DFlash2 are greedy-exact against plain decode at n-max 3 once the one dispatch rule is gone, for these 8 runs. Speed looks unchanged within the noise of single runs (plain 8.7 to 9.0 tok/s against 9.0 to 9.1; MTP on the code prompt 16.0 against 15.2 to 16.8; DFlash2 18.3 against 18.7 to 19.3). This is not a clean A/B, since the runs are one-off and sequential on a shared host. The test is on `base` numerics: the PR's `full` tree has more differences (I1/0002, core/0009), which this run does not cover.


## 5. CUDA: what I expect (prediction, nothing was run on a GPU)

Read from `ggml-cuda` at the same pin (MMVQ warp table and the flash-attention kernel selection were read; the rest is by name):

- **MMVQ** (quantized mat-vec, used for 1 to 8 columns): `calc_nwarps` gives 4 warps for 1 to 4 columns, 2 for 5 to 8, 1 for more, on the generic table (Pascal and GCN, RDNA4 have other tables). The number of warps sets the partial-sum tree. So columns 1 to 4 should agree bit for bit with each other, and 5 to 8 and 9 and above should not. That is the grouping seen in llama.cpp #27407 (first divergence by verify width in groups 3 to 4, then 5/6/8) and #28111 (n = 1 to 4 agree, n = 5 and 8 differ on SM120 IQ quants).
- **Flash attention:** `ggml_cuda_get_best_fattn_kernel` has vec-kernel conditions with `Q->ne[1] == 1`, and the MMA/tile cases are chosen by buckets of `Q->ne[1]` (at most 8, 16, 32 divided by `ncols2`). A different kernel means a different K-block order and a different softmax rescale order. This is the same shape rule as #25618. Expected to differ for any verify width of 2 or more.
- **F32 and F16 matmuls** (router, SSM projections, indexer): the dispatcher has separate MMVF and MMF paths (`ggml_cuda_should_use_mmvf` and friends) and cuBLAS above them, chosen by column count. I did not trace which one a 1-column and a 2-column call take for each shape; a column-count-dependent choice is the expected pattern (derived from the function names, not traced).
- **MoE:** `mul_mat_id` takes the MMVQ-id path for small batches and MMQ-id when the batch grows.
- **GDN scan:** one sequential kernel over the tokens; likely row-invariant, not checked.
- **Arbiter CUDA patches** core/0023 to 0025 change MMVQ launches and add 16-row MMF tiles at small column counts. They can move the thresholds, in either direction. Not tested.

Prediction: on CUDA the verify rows will **not** be bit-equal to decode for M >= 2 because of attention and the F32/F16 matmul path, so temperature-0 text will leave plain text at near-ties like on CPU. With n-max 3 the quantized matmuls alone may stay exact. The difference to CPU is the size of the first-order rounding, not the existence of divergence. The CPU result gives a cheap way to test this: `exact.cpp` runs unchanged against a CUDA build (use `-ngl 99`; `llama_state_seq_get_data` reads device buffers), and each op can be flipped off on its own to see which one restores bit equality. A fair CUDA ablation would pin `LLAMA_FLASH_ATTN` off, then `GGML_CUDA_FORCE_MMQ`/`GGML_CUDA_FORCE_CUBLAS` variants, then compare M = 1 to 4 against 5 to 8.

## 6. What to do with this

For the arbiter:

1. Add `exact.cpp` (or a port of it to `test-backend-ops`-style cases) as a gate: for each M in 2..8, `llama_decode` of M tokens against M single-token decodes must be bit-equal for logits and state. It fits in under 5 minutes on a 0.6B model and found a real result on the first run.
2. A runtime switch (an env var or context flag) that sends the CPU `mul_mat` and `mul_mat_id` of F32 weights and of M below 8 through `ggml_vec_dot` (skip `llamafile_sgemm` when `ne11 <= 7`) would give an exact verify path on CPU for the model tested, at some cost that I did not measure (the M-column block time with and without sgemm, for M = 2 to 4, is the number to get next).
3. I1/0002: make the tail of `ggml_vec_mad_sigmoid_f32` use the same vector code as the body (pad and mask), so the result does not depend on the thread split or on M.
4. Treat the near-tie flips as expected, not as a bug in MTP or DFlash2: the acceptance logic is exact in the dense control.

For the new engine: this is test (b) of section 3 of `spec-decoding.md` working against a real model, and it shows the contract is reachable with fixed per-row accumulation order, no kernel chosen by column count, and one code path for decode and verify. The cost side is still unmeasured for the CPU case; the PoC in `spec-decoding.md` section 5 is the way to get it.

## 7. Limits and open items

- One CPU (Zen 3, AVX2, no AVX-512). Hosts with AVX-512 or VNNI take other sgemm and quantized-dot branches (core/0046 uses 512-bit), so the thresholds may differ.
- One heavily tested model (Qwen4 IQ3_XXS), one text for Level 1 and 2 (N = 16 to 48 positions), 4 prompts for Level 3. The counts are small; the effect is not subtle (0 of 32 against 32 of 32).
- Op attribution uses row 0, pairing by name, and unnamed nodes paired by order. For M >= 4 the M-graph has about 150 nodes with no counterpart, so some unnamed nodes mispair (a known artifact: unnamed GET_ROWS nodes show as culprits at M >= 4 even when the logits are bit-equal). Named nodes are reliable. Per-instance size of the first Qwen4 culprit was not recorded; the table values aggregate over all 40 layers.
- The cause of the M = 8 difference with sgemm off is not found.
- Arbiter core/0009 (batch-1 flash attention in blocks of 32) was not isolated.
- No GPU of any kind was used. No CUDA result is claimed.
- Reasoning that rounding-level differences are amplified by routing and activation re-quantization is a hypothesis, not tested here.

## Reproduce

Build: `cmake -B build -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF` (add `-DGGML_LLAMAFILE=OFF` for the ablation), `cmake --build build --target llama llama-server`. Compile the test: `g++ -O2 -std=c++17 -Wno-deprecated-declarations -I include -I ggml/include exact.cpp -o exact -L build/bin -lllama -lggml -lggml-base`. Run: `./exact -m model.gguf --text prose.txt -P 96 -N 32 -t 6 -c 512 --Ms 2,3,4,5,8` for Level 1 and 2, and `--mode ops --Ms 2,4,8 --nops 2` for the op table.

Files in `verify-exactness-data/`: `exact.cpp`, `l3.py` (server driver), `l3gap.py` and `l3cmp.py` (analysis), `r-*.txt` (result lines; op logs trimmed to headers and culprit lines), `l3/*.json` (generated tokens per run).

Credit: the problem statement, the 64-token CPU observations (the 0.307/0.296 against 0.284/0.269 top-2 numbers), the patch series and the tooling this builds on are Vortiago's work in PR #19 and the llama-arbiter repository. The llama.cpp issues cited (#25618, #27407, #28111, #31472) are by their respective authors.
