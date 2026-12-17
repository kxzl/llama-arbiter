# Speculative decoding for the new engine: MTP, DFlash, DFlash2, exactness

Research date: 2026-12-17. Labels: **measured here** (our own run or file), **third-party**, **self-reported** (vendor or author of the method), **derived** (my arithmetic), **UNVERIFIED** (not opened or contradicted elsewhere), **My judgment**.

## Conclusion

1. **Start with MTP, not DFlash2.** For Qwen4-35B-A3B the MTP head is already inside the Unsloth GGUF (one nextn layer, 0.594 GB), so no extra file, no extra KV, and it holds up on agent tool-call text where n-gram lookup collapses. DFlash2 is a good second drafter: +8 to 10% over MTP on Strix Halo (third-party, one box), and 2.6 GiB less VRAM on the arbiter's CUDA box, but 3 to 10% slower there on a different model (measured, Vortiago's docs). Make both plug-ins behind one verify primitive and let a per-request controller pick.
2. **Chain first, tree-ready API.** No llama.cpp drafter produces a tree. DFlash2's "selector" scores a lattice but walks it into one chain. Tree gains in the evidence are +2 to 10% (Apple M6, MLX DDTree) and up to +27% in one vLLM study, and every one of them needed custom per-branch recurrent-state kernels. Qwen4 is MoE plus recurrent layers, the worst case for trees (expert union grows, state per branch). Define verify rows as `(token, parent_index)` so a chain is `parent = i-1`, and ship chains.
3. **Default draft length 3 as a cap, chosen per step by a break-even rule**, not a fixed number. Measured optimum is 2 on RTX 3090 and a 5090 laptop, 3 on Strix Halo and on the arbiter's hybrid CPU/GPU box, 3 on a 7900 XTX with a 27B model. Adaptive depth by itself bought only +0.1 to +0.9% on one box (measured, rejected by the arbiter). Adaptive **on/off** is what matters: DFlash ran at 0.69x on an essay.
4. **Exactness is the real design decision, not the drafter.** Greedy speculative output differs from plain decoding in every llama.cpp backend that was tested (CPU, CUDA, Vulkan) because the verify pass computes k+1 rows with different kernels, reduction orders and KV-write paths than a 1-row decode. Acceptance logic is not the cause. The fix is a **row-invariant forward pass**: every op gives the same bits for row i whatever the batch width M (1 to ~8), and the KV and recurrent state written by a verify pass are bitwise what single-token decode would have written. In the bandwidth-bound regime this costs little (weights are read once either way); the price shows up in prefill-style tile kernels, split-K and split-KV heuristics. Reported costs of retrofits: about 12% at long context (an unmerged CUDA patch), MMVQ chunking at 0.68 to 0.94x of the fast path. Designing for it from day one should be cheaper than retrofitting.
5. **The test:** (a) per-op bitwise test, column j of an M-column call equals the 1-column call, for M in 1..16; (b) per-model bitwise test, logits of every verify row equal sequential decode logits, plus KV and recurrent-state bytes equal; (c) end-to-end greedy token identity for k in 0..8 with three scripted drafters: oracle (100% accepted), anti-oracle (0% accepted) and random. In a row-invariant engine any divergence is a bug, with no "near-tie" excuse.

On the open question in arbiter PR #19 (CPU temp-0 departure, CUDA check pending): the evidence in that PR already points to numerics, because scoring the same prefix as one prompt batch versus as decode moves the top-2 probabilities (0.307/0.296 against 0.284/0.269). Issues #25618, #27407 and #28111 in llama.cpp reproduce the same class on CPU, Vulkan and CUDA. A CUDA run will most likely diverge too. The bit-compare in (b) answers it directly, with no GPU needed. See section 3.

---

## 1. What the methods are

| Method | Idea | Drafter training | Files / extra state | Source |
|---|---|---|---|---|
| **n-gram / prompt lookup / suffix** | Find the current suffix in the history, propose what followed | none | none (hash pool ~16 MB in llama.cpp `ngram-mod`) | [llama.cpp speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md); [SuffixDecoding, NeurIPS 2025](https://arxiv.org/abs/2411.04975): up to 5.3x on repetitive agent workloads (self-reported, server setting) |
| **Draft model** | Small LM of the same family proposes k tokens autoregressively | pretrained small model | second GGUF, own KV cache | Leviathan et al. 2022 (classic) |
| **MTP** (multi-token prediction) | An extra transformer layer ("nextn" head) trained with the main model to predict token t+2 (t+1 is the normal head) from the main model's hidden state at t. Used as a drafter by running the head repeatedly | trained **with the base model in pre-training**, no separate drafter step | a few hundred MB inside the main GGUF (Qwen4-35B-A3B: one nextn layer, 0.594 GB, [sudoingX](https://github.com/sudoingX/qwen4-35b-mtp)); needs the target's hidden state per row | [Gloeckle et al., arXiv 2404.19737](https://arxiv.org/abs/2404.19737); DeepSeek-V3 report (arXiv 2412.19437): 85 to 90% acceptance of the second token, 1.8x TPS (self-reported) |
| **EAGLE-3** | One-layer drafter that reads fused low, mid and high hidden states of the target, trained with "training-time test" (its own predictions fed back during training) | trained per target on target-generated text | separate small GGUF, optional reduced draft vocab with `d2t` map | [arXiv 2503.01840](https://arxiv.org/abs/2503.01840): up to 6.5x in paper (self-reported); 1.2 to 2.5x in production-style tests ([llm.co](https://llm.co/blog/speculative-decoding-eagle3-mtp-draft-models), third-party) |
| **DFlash** | Small **block-diffusion** drafter: fills `[anchor, mask x 15]` in **one forward pass**. Hidden states from 5 target layers (evenly spaced from layer 2 to third-last) are concatenated, projected, and **injected into the K and V of every draft layer** | 5 layers (8 for a coder model), embedding and LM head **shared with the target and frozen**, random anchors in target-generated responses (~800K), loss weighted by exp decay over block position (gamma 7 for block 16), 6 epochs | separate GGUF (`dflash.block_size`, `dflash.target_layers`), own small KV | [arXiv 2602.06036](https://arxiv.org/abs/2602.06036), ICML 2026. Paper: about 4.9x on Qwen3-4B and 8B (HF transformers, temp 0, self-reported); MoE Qwen3-Coder-30B-A3B 2.6 to 3.5x on SGLang, B200, concurrency 1; chat (MT-Bench) about 2.8x |
| **DFlash2** | DFlash plus (a) two-tap dynamic convolutions in the backbone against "suffix decay" (+16.5M params), (b) a **candidate selector**: keep top-16 tokens per position, score adjacent pairs `S(a,b) = U(b) + <A(a) * H(h), B(b)>`, walk one path. Still one backbone pass; only the walk is sequential | selector trained with an extra CE loss on the ground-truth predecessor | same as DFlash plus selector tensors | [Inco blog](https://inco.ai/blog/dflash2) (self-reported): mean accepted length +21% over DFlash on Qwen3.5-4B (5.97 vs 4.92, MTP 4.54, DSpark 5.49); Qwen3.8-27B 4.80 vs MTP 4.28; 2.7 to 3.4x on SGLang batch 1. Adds about 1.3% cycle latency |
| **DSpark** | DFlash backbone plus a semi-autoregressive **Markov head** (logit bias keyed on previous token) and confidence-scheduled verify length | per target | separate GGUF | [arXiv 2607.05147](https://arxiv.org/abs/2607.05147); llama.cpp docs name the Markov head. Paper claims +60 to 85% per-user speed over MTP-1 in a DeepSeek-V4 deployment (self-reported). Page did not give the method details; I did not read the full paper |
| **LiliCorr** | DFlash plus a candidate scorer conditioned on the last hidden state | per target | separate GGUF | [arXiv 2608.20530](https://arxiv.org/pdf/2608.20530), not read in detail |
| **DDTree** | Builds a draft **tree** from DFlash per-position distributions, verified in one pass with a tree mask | none beyond DFlash | custom tree-attention and recurrent kernels | [ddtree-mlx](https://github.com/humanrouter/ddtree-mlx): +10 to 15% over DFlash chain on code (M3 Ultra, Qwen3.5-27B 4-bit, third-party) |

Note on "DFlash2 or MTP" (the owner's question): they are different things. MTP is the model's own head. DFlash2 is a separate 395M-parameter drafter. Both are in llama.cpp today.

### Which Qwen4 files exist (as of 2026-12-17)

- **MTP head**: inside every Unsloth and ggml-org Qwen4-35B-A3B GGUF, loaded only when `--spec-type draft-mtp` is set ([sudoingX](https://github.com/sudoingX/qwen4-35b-mtp), [qwen435b.wiki](https://qwen435b.wiki/guides/qwen4-35b-a3b-llama-cpp), third-party). Unsloth's separate MTP Q8_0 file was no faster (176.9 vs 177.7 tok/s) and used more VRAM.
- **DFlash2 drafter**: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): 5 causal GQA layers, hidden 2048, 395,158,784 params, block width 8 (anchor + 7 proposals), taps `[19, 23, 27, 31, 35]` in the model card, selector rank 256, top-k 16, sliding window 2048. A GGUF page lists taps starting at 20 ([ponzles](https://huggingface.co/ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF)); the off-by-one is probably indexing, UNVERIFIED. GGUFs: Q8_0 431 MB ([agentionai](https://huggingface.co/agentionai/Qwen4-35B-A3B-DFlash2-GGUF)), Q8_0 and Q4_K_M under `MTP/` in the [unsloth repo](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/3260a77d6f04ad2a5b227b1915b6a1d148140fad) (Apache-2.0). The card reports acceptance length (AL) only: 4.35 at T=1 and 4.66 greedy pooled over six datasets (GSM8K 5.5 to 5.8, HumanEval 4.5 to 4.9, MT-Bench 2.8 to 3.0, SPEED-Bench coding 3.91), on a GB300 with an NVFP4 target at concurrency 64 (self-reported). No speedups, no lossless claim on the card. A Gufo model card says llama.cpp "does not run this drafter with the Qwen4 target" (Dec 7). Vortiago's PR #19 says upstream #33695 added DFlash2 for Qwen4-35B-A3B and ran it, so the Gufo note is probably stale (UNVERIFIED which is right for the pin we use).
- **EAGLE-3 for Qwen4**: none found. EAGLE-3 drafters exist for Qwen3-30B-A3B ([Tengyunw](https://huggingface.co/Tengyunw/qwen3_30b_moe_eagle3)) and others. Skip.
- **DSpark / LiliCorr for Qwen4**: none found.

---

## 2. How llama.cpp implements them, and what the arbiter patches change

Read from the local llama.cpp clone (read-only; HEAD at the time was an upstream commit of 2026-12-18) and the arbiter docs.

### Structure

- Drivers live in `common/speculative.cpp` (3.8k lines), one `common_speculative_impl_*` per method: `draft_simple`, `draft_eagle3`, `draft_dflash` (base class), `dspark`, `dflash2`, `lilicorr` (all subclass DFlash), `draft_mtp`, `ngram_simple/map_k/mod/cache`. `--spec-type` takes a comma-separated chain; draftless types win over draft-model types.
- Draft graphs: `src/models/dflash.cpp`, `dflash2.cpp`, `dspark.cpp`, `eagle3.cpp`, `lilicorr.cpp`; MTP is a nextn layer in the target arch graph (e.g. `qwen35moe.cpp`, `qwen4exp.cpp`).
- **MTP**: target is decoded with `llama_set_embeddings_nextn` so it also emits the hidden row `h` per token. The MTP context pairs `(h_p, x_{p+1})` at position p+1 (a carry-over `pending_h` stitches calls). Three modes: one trained head (Qwen3.5/4), `n_mtp_layers` chained heads (step35), or a head that shares the target's KV (gemma4). The draft is greedy top-k(10) sampled, optionally on the backend.
- **DFlash family**: draft context gets `[id_last, <mask> x (block_size-1)]` plus target features injected into its KV (`batch_inject`, device-side when possible, `LLAMA_DFLASH_DEV=0` disables). Block size comes from GGUF key `dflash.block_size`; `n-max` is clamped to block-1. **DFlash2** reads the selector lattice from the `h_nextn` output and does the argmax walk on the CPU: `score[pred][k]` per position; with `p-min` it stops at the first position whose softmax at the argmax is below p-min; with probabilistic sampling it samples the path and returns `q` for rejection sampling.
- **Chain, not tree.** Every driver returns a flat `llama_tokens` draft. `docs/speculative.md` does not mention trees.

### Verify path and rollback

1. Server (`tools/server/server-context.cpp`, around the speculative block) puts `[sampled, draft...]` in one batch; `spec_i_batch` holds the output row of each position.
2. Greedy or ordinary sampling: `common_sampler_sample_and_accept_n` (`common/sampling.cpp`) samples row i with the **request's own sampler chain** and accepts the draft token only if it equals the sampled token; the first mismatch's sampled token is kept, so one target token always comes free. A draft past an EOG is cut. Probabilistic drafts (DFlash2/DSpark with `--spec-draft-sampling probabilistic`): `..._rejection` accepts with min(1, p/q) and resamples from norm(max(0, p - q)); this preserves the target distribution.
3. Rollback `n_rollback = draft + 1 - accepted`. Attention-only KV: `seq_rm` of the tail. Recurrent layers (Qwen's gated delta net): **in-graph recurrent snapshots** (`n_rs_seq`, listed per arch by `llm_arch_supports_rs_rollback`, which includes `qwen4exp`) work for batches up to `n_rs_seq + 1` tokens; for longer drafts or archs without it the server saves a **context checkpoint** before the batch and on partial acceptance restores it, then **replays** the accepted tokens (`spec_is_replay`). That costs a second pass and is why MTP was slower on a Qwen3.5-27B hybrid in early #20700-era work ([NodeNestor](https://github.com/NodeNestor/qwen3.5-27b-mtp-llamacpp), third-party, old).
4. The draft context is kept in step: `common_speculative_accept(n_accepted)` trims the draft KV; DFlash fills missing positions (see arbiter core/0049 below).

### What the arbiter patches change (Vortiago/llama-arbiter, PR #17 merged, PR #19 merged; pin `e14727229`)

All measured by the project on its own machines unless marked. Numbers come from the PR bodies and `docs/PERF.md`, `docs/GPU-FOLLOWUPS.md`, `patches/README.md`.

| Change | What and why | Measured gain / finding |
|---|---|---|
| **P1 0005 to 0016, "verify step"** (PR #17) | The verify batch is 3 to 4 columns, so mat-vec kernels at 2 to 4 columns matter. For Bonsai 2.5 27B (ternary PTQ1_0): F32 MMVF for `ssm_alpha/beta`, Hadamard sign multiply folded into the FWHT, alpha/beta pair as one launch, gate+up+SwiGLU fused at 2 to 4 columns, q8_1 input written by the FWHT | 31.3 to 29.8 ms per step; gen 72.8/75.1 to 77.6/80.5 tok/s (temp 0/1); depth 4k/32k 73.9/62.5 to 77.3/64.3 |
| **P1 0017 to 0021** | GDN gated norm with SiLU gate (upstream #34808), sub-block sum fold, FFN-down mat-vec (K=17408) in waves. "All bit-identical" | 29.8 to 28.9 ms per step; gen 77.9/81.8 to 80.4/84.3 |
| **Trimmed draft head** (P1 0003 + `tools/gguf-add-d2t.py`) | Cut the MTP head's output matrix to the 32k most used token ids (counted from the router's saved slot files), with a `d2t` map back to full vocab, as EAGLE-3 does | Draft step 5.1 to 3.5 ms; +4 to 6% tok/s, same temp-0 replies. **Contrast:** an earlier "reduced draft vocabulary" test (S1) on the CPU box (Qwen3.8-Flash-Next) cost 1.9 to 18.1% acceptance and was dropped. Why one helps and one hurts is not established in the docs (UNVERIFIED; likely the head is a bigger share of a GPU draft step, and the vocabulary choice differs) |
| **Draft count per row** (`DRAFT_N_MAX`) | Each model row in the router sets its own n-max, default 3 | Bonsai at 2: 3-token verify 26 ms vs 30 ms at 4 tokens; gen 77.7/81.5 to 79.5/84.5, depth 77.0/64.1 to 84.3/67.6; n-max 4 was 42 ms a step. CPU Qwen3.8-Flash-Next: n-max 2 -4.1 to -13.3%, n-max 4 -6.2 to -11.5%, so 3 |
| **core 0023 to 0027, 0029/0030, 0046, 0051** | Verify-step kernels for the MoE target at 1 to 4 rows: several MMVQ products as one launch, 16-row MMF tiles, fused CPU MoE FFN (gate, up, SwiGLU, quantize, down in 3 barriers instead of 7) | core/0051 commit message: 4-token verify step 37.7 to 30.0 ms on Qwen4-35B-A3B (from commit text, not re-measured); core/0046 +8.7% generate |
| **core 0031 to 0035, 0047 (Gumbel coupling)** | At temperature > 0, the drafter picks with a **copy of the target's sampler chain**, and the Gumbel-max noise is a hash of (seed, accepted count, token id), so draft and target draw the same noise and agree whenever the target's pick is among the draft's candidates | MTP at temp 1.0: 20.61 to 22.10 tok/s (+7.2%); greedy and PPL identical. A seed-stable pick also makes sampled runs reproducible |
| **core 0049** | DFlash fills the draft cache up to the target's position with zero features. An M-RoPE image moves the target position, the draft skipped it, and every later batch failed (`failed to process speculative batch`) | correctness fix; the general lesson is that **the draft state must follow the target position by construction** |
| **U4 + exactness note** | U4 sums batch-1 decode attention in blocks of 32. "Every change in core gives the same bits as the base, except U4" | Mean acceptance unchanged (0.626 vs 0.619, +0.007 +- 0.016), but greedy text differs on 14 of 16 prompts with MTP. "MTP greedy is not no-MTP greedy, on the base too" |
| Dropped by the project | Adaptive MTP depth 1 to 5 (U5, H4): +0.1 to +0.9% (rejected); `--spec-draft-p-min 0.5`: mixed, -2 to -5% on GPU temp 1; n-gram chained with MTP: -1.4 to -4.8%; MTP `hnorm` over all four streams like vLLM: -3.5%; GPU MoE expert cache: -21 to -42% | Useful negatives: the simple fixed policy won each time on those boxes |
| DFlash2 vs MTP on the arbiter's CUDA box (Qwen3.8-Flash-Next, hybrid CPU experts) | n-max 3 both; depth 64k/127k | MTP 29.0 / 30.6 vs DFlash2 25.9 / 27.8 tok/s (-9 to -11%); accepted 49 to 55% vs 36 to 43%. DFlash2 saves 2.6 GiB VRAM, so ctx 230000 instead of 130000, and reads long prompts 3% faster on CPU. The owner chose the context over 3 tok/s. Alone, code/prose: -4.7% / -6.5% |

Per-position acceptance on the hybrid box (MTP, positions 1 to 4): 0.81 / 0.63 / 0.49 / 0.34; step cost 78 ms without draft and 116 / 137 / 156 / 179 / 201 ms at n-max 1 to 5. These reproduce the measured tok/s within 3% using `(1 + sum of accepted fractions) / step time` (derived), which gives the controller in section 5.

The #19 body also records that the author did **not** find a bug in the MTP/DFlash2 temp-0 divergence and "can not show all three are rounding"; a CUDA temp-0 run is requested. See section 3 for what would settle it.

---

## 3. Exactness: why greedy output differs, what an engine must guarantee, what it costs

### The claim to hold

In exact arithmetic, speculative decoding returns the target's greedy text and samples from its distribution (accept-if-equal for greedy; min(1,p/q) with residual resampling for sampling). Real engines do not compute in exact arithmetic, so "lossless" is only true if verify rows are bitwise what plain decode would have computed.

### Causes, ranked by how often they are the real one

1. **Batch non-invariance of the forward pass (M = 1 vs M = k+1).** Verify computes k+1 rows in one call; decode computes 1. Kernels choose different tile shapes, warp counts, split-K or split-KV by M, so each row sums in another order. One 1-ULP difference at a near-tie flips greedy argmax, and the trajectory then diverges for good.
   - Third-party measurement, Qwen3-0.6B bf16, 128 new tokens: verifying 4 guessed tokens per pass changes the greedy text on **60% of 150 prompts**; every first divergence had a top-1 minus top-2 logit gap of 0.375 or less ([Vega-Fafnir, arXiv 2611.27554](https://arxiv.org/abs/2611.27554), one GPU, small model; I read the abstract only).
   - llama.cpp: [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) (open): on Vulkan, CUDA and CPU, MMVQ uses different warp counts for 1 vs 8 tokens, flash attention switches VEC (f32 Q) to MMA (f16 Q); forcing matching kernels made logits bit-identical; changing `-ub` alone changes greedy output with speculation **off**. [#28111](https://github.com/ggml-org/llama.cpp/issues/28111): on SM120 IQ-quant `mul_mat` differs at n = 5 and 8 versus n = 1 (n = 1 to 4 agree); open, no fix. [#27407](https://github.com/ggml-org/llama.cpp/issues/27407) (closed stale): deterministic across reruns, and the first divergence depends on verify width in groups (3 to 4, then 5/6/8) that track the MMVQ warp-count table. [#31472](https://github.com/ggml-org/llama.cpp/issues/31472) (stale): DFlash/DSpark on qwen35moe differ even at **184/184 accepted drafts**, which rules out rollback and acceptance logic; the first verify row already differed by about 0.25 in logit.
   - vLLM measured 35 to 50% of prompts change between running alone and in a batch of 8 or 64 on Qwen3-8B greedy ([vLLM #70917](https://github.com/vllm-project/vllm/issues/70917)); an RFC on exactly this speculative case is [vLLM #54506](https://github.com/vllm-project/vllm/issues/54506). The framing of [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference): run-to-run nondeterminism from atomics is mostly not the cause; **lack of batch invariance** is.
2. **KV and state written by a different-shaped pass.** Accepted tokens keep the K/V (and GDN state) computed inside the verify pass. These bytes are as noisy relative to a 1-row decode as the verify logits are ("cache entries written during multi-token passes are about as noisy as the multi-token pass itself", Vega-Fafnir). So the error persists after rollback and shows up later. A prefix-cache hit versus recompute also changes output without any speculation (#25618, one commenter), and chunked prefill changes it too.
3. **Quantization amplifies it.** Q4/Q8 targets expose it more than bf16 (#25618; ngram on the same quantized target stayed lossless because it does not change the verify width in that test, per the issue). The Q8_1 activation block sums being stored differently in decode and batch kernels was one found cause (upstream #31247 reduced the divergence). KV quantization is a separate effect: FP8 KV flipped 3.91% of graded outcomes while every exact feature reproduced the reference text with batch-invariant kernels ([arXiv 2611.29663](https://arxiv.org/abs/2611.29663)).
4. **Discrete amplifiers.** MoE top-k routing and sparse-attention picks: a tiny change flips one expert and the hidden state takes another path. Arbiter measured U4 at NMSE <= 1e-4, KLD 0, yet every greedy reply changed.
5. **Recurrent layers.** GDN verify uses a chunked or tree scan whose rounding differs from the one-token recurrence. Tree verify adds a correctness trap: sibling branches sharing a packed recurrent accumulator condition on a history that never existed ([GDN Tree-Scan](https://arxiv.org/html/2609.23900v1)). That paper claims only "native numerical floor", not bit equality.
6. **Real bugs**, which look like numerics: stale draft cache, missed rollback, sampler state not restored, positions after an image (arbiter core/0049, upstream #27408), accepting drafts past EOG. The classifier is the 100%-acceptance case plus the oracle drafter below.
7. **Sampling.** Rejection sampling preserves the distribution but not a seeded sample path: the token drawn after a rejection depends on the draft. With batch-invariant ops, seeded temp 1.0 outputs survived turning speculation on in only 5 to 49 of 100 requests (eagle3 with sampled drafts 5, n-gram 49) in one vLLM study; a coupled verifier gave 100/100 in a prototype (vLLM #70917, a prototype, self-reported). That is the same idea as the arbiter's Gumbel coupling.

### What an engine must guarantee (My judgment, built from the above)

Three levels, in order of cost:

- **L0, distribution-exact.** Accept rule is correct. Cheap. Every engine has it.
- **L1, row-invariant (greedy token-exact against the same engine's plain decode).** For every op, the bits of output row i depend only on row i's inputs and the weights, not on M, row position, or neighbours. Plus: K/V and recurrent state written by any pass are bitwise what the 1-row path writes. Plus: sampler runs on fp32 logits through one path.
- **L2, run-to-run and prompt-chunking invariant.** Same output for different `-ub`, prefix-cache hit or miss. Stronger than needed; do not promise it.

How to get L1 in a new engine:

1. **One reduction order per op, fixed by (K dimension), never by M.** Fixed K-split, fixed warps per row, no atomics, no split-K chosen by M. For the 1 to 8 column regime, a column-invariant mat-vec reads each weight row once and runs M accumulators, each summing in the same order as the 1-column kernel. This is still bandwidth-bound, so it should cost about nothing on Apple, Strix Halo and consumer GPUs (derived, to be confirmed by the PoC below). Vega-Fafnir's "fixed-width decoding" result is the same idea at the scheduler level: decode with a constant width and the drafted and plain texts were identical (0 of 100 prompts differ) at 0.75 passes per token.
2. **Attention: the same kernel for decode and verify**, with a per-row fixed KV-block order and no length-dependent split-KV. The arbiter's U4 is the counter-example: a faster batch-1 path that is a different path from verify.
3. **Per-row activation quantization** (Q8_1 blocks per row, same block sums for any M).
4. **GDN: one decomposition for decode and verify** (sequential recurrence over the k+1 rows in the same order as k+1 decodes, state snapshots per row). Chunked scan for prefill is fine if prefill is the same for both runs (L1 is defined from a fixed prompt state).
5. **MoE: fixed expert accumulation order**, fixed top-k tie-breaking (lowest id), router in fp32.
6. **Prefill may use different (tile) kernels**, because both the speculative and plain run share the same prompt state. Row-invariance is needed only for rows that exist in both runs, i.e. the decode and verify family (M <= ~16).

### What it costs

| Source | Cost |
|---|---|
| llama.cpp #25618 commenter's CUDA patch (MTP matches baseline on 9 of 9 answers) | about 12% speed at long context, not merged (third-party) |
| #28111 workarounds | pinning MMVQ `nwarps`: "a performance cost" (one commenter); chunking into calls of at most 8 columns: 0.68 to 0.94x of the forced-MMQ path on one GTX 1650 (third-party) |
| Vega-Fafnir "rebuild the cache with one-token passes" | 7.2 model passes per token: too expensive; "fixed-width decoding" 0.75 passes per token: fine |
| vLLM `VLLM_BATCH_INVARIANT=1` | docs say "may impact performance", no number; Hopper/Blackwell/AMD Instinct only |
| Arbiter's own gate | Their rule: a change is "exact" if `test-backend-ops` gives identical bits for every touched op, plus KLD and greedy gates; non-exact patches go in optional tiers |

Retrofitting this into llama.cpp means touching dozens of kernel heuristics, which is why the three issues above are open. In a new engine it is a design constraint on about 25 ops with a reference implementation each (the survey's plan), which is the cheap case. I have not measured the cost on any hardware (UNVERIFIED for our kernels); the PoC in section 5 is the measurement.

### The test (concrete)

1. **Op test (CI, no model).** For each op, dtype and backend: random inputs; `y_M = op(X[M cols])`; require `y_M[:, j] == op(X[:, j])` bitwise for M in 1..16, all j, including the M where kernels switch. This is the `MUL_MAT_BATCH_INVARIANCE` test proposed in #28111, generalized to attention, norms, GDN, MoE, sampler.
2. **Model test (small real model, MoE + GDN tiny config).** Run a 64-token greedy decode, record logits and KV/state bytes at each step. Then replay the same tokens as verify batches of width 2..8 and require equal logits for every row and equal cache bytes after commit. After a forced rejection at row r, state equals the single-step state at that position (rollback test, GDN included).
3. **End-to-end identity test.** Greedy, temp 0, fixed prompt set; plain decode output vs speculative output for k = 1..8 and with `p-min` varied (this changes the verify width, which is itself a trap per the arbiter docs). Drafters: (a) **oracle**, proposes the plain run's next k tokens, so acceptance must be 100% (catches batch variance and verify bugs, the #31472 diagnostic); (b) **anti-oracle**, always wrong, so every step rolls back (catches rollback, draft-state, sampler-state bugs); (c) **random**; (d) real drafters. Compare token ids, not text.
4. **Triage when something diverges:** log the plain run's top-1 minus top-2 gap at the first divergent token. In an L1 engine the answer must be "bug" regardless of the gap. In a non-invariant engine (llama.cpp today), a small gap (e.g. under 0.4 logit, matching the Vega-Fafnir range) means numerics and a large gap means a bug; report both so users can see which kind they have. The page I wanted for this classification test ([erimaki-kobo.github.io](https://erimaki-kobo.github.io/en/spec-decode-lossless-check)) returned 404 to my fetcher, so I used only its search snippet (UNVERIFIED beyond the three causes it names: numerics, bugs, and a test that separates them).
5. **Sampling test.** Seeded temp 1.0: with Gumbel-coupled draft and verify picks, output with and without speculation should match for the same seed (arbiter G1 claims seed-stable outputs; the test is the check). Without coupling, test distribution equality statistically (chi-square on first-token histograms over many seeds), not identity.

---

## 4. Measured gains by workload and hardware

Third-party unless stated. "Decode" means tokens per second after the prompt; speculation also slows prefill by 6 to 30% in the Qwen4 numbers.

### MoE (Qwen4-35B-A3B) and Apple Silicon

| Setup | Without | With | Notes |
|---|---|---|---|
| M5 Max 128 GB, llama.cpp Metal, UD-Q4_K_XL, MTP n-max 2 ([bluehawana eval](https://github.com/bluehawana/qwen4-35b-a3b-m5max-eval)) | 87.9 / 85.2 / 78.8 / 62.1 tok/s at 512 / 4k / 32k / 131k | 96.9 / 96.4 / 91.7 / 77.7 | +10% to +25%, rising with context; acceptance 60 to 66%; prefill 1557 to 1118 at 512 |
| Same machine class, [Unsloth guide via RigBase](https://getrigbase.com/builds/mac-m5-max-128gb-qwen4-35b-a3b-unsloth-ud-q4-k-xl-llamacpp-mtp) | 91.2 | 118.5 on code (MTP depth 1) | +30%, quoted, not re-run |
| Same eval, MLX 4-bit | 74.5 at 512, 60.4 at 131k | no spec path | llama.cpp decodes faster than MLX on this MoE; MLX reads prompts 1.7 to 2.2x faster |
| 12-task agentic coding run, same machine | 79.3 tok/s, 9.5 min total, 24/24 passed | 102.5 tok/s, 8.3 min, 24/24 passed | **-13% wall time**; 5.4 tool calls per run both ways, so no behavior change was observed |
| Apple M6 + ANE, Qwen3.8-27B, DFlash2 block 7 ([anemll](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6)) | chain 8 rows | tree in the same 8 rows | greedy +1.9 to +6.5%; sampled +8.5 to +10.2%; tool-agent prompts **-1.6% and -3.9%**; tree adds 2 to 4% per cycle; replay says wider trees (16/32) lose at 32K. One device pair, 4.4% control noise |
| M3 Ultra, Qwen3.5-27B 4-bit, MLX ([ddtree-mlx](https://github.com/humanrouter/ddtree-mlx)) | 27.9 tok/s | DFlash 38.6, DFlash+DDTree 42.3 | on prose acceptance is 5 to 10% and gain about zero |
| Survey claim, Apple M5, Qwen3.5 9B ([uzu](https://x.com/_avichawla/status/2115010493899502058) via the design survey) | llama.cpp 22.0 | 92.1 (tree + DFlash) | self-reported, one prompt, different quants; treat 4x as an upper bound |
| Contrary evidence: [arXiv 2610.31479](https://arxiv.org/abs/2610.31479) | | | "all evaluated speculative decoding methods reduce throughput on Apple" (four Apple machines, M2 Pro and M3 Ultra among them; models and engines not given in the abstract; older stack than the llama.cpp numbers above; UNVERIFIED which methods) |

**My reading:** on Apple the gain for this MoE is 1.10 to 1.3x with MTP, lower than the 1.45 to 1.7x on NVIDIA and Strix Halo. A plausible reason is that decode is already at 88 tok/s (a verify step is a larger share of a fast step, and the fixed per-step cost on Metal is high), but I did not test this (UNVERIFIED).

### Consumer NVIDIA and AMD

| Hardware | MTP result (Qwen4-35B-A3B unless noted) | Best n-max | Source |
|---|---|---|---|
| RTX 3090 24 GB, IQ4_XS | 122.3 to 177.7 (+45%), acceptance 0.80 | 2 (177.7 vs 172.0 at 3) | [sudoingX](https://github.com/sudoingX/qwen4-35b-mtp) |
| RTX 5090 laptop 24 GB | 146.8 to 241.4 (+64%) | 2 | same |
| RTX 5090 desktop, Unsloth numbers | 174.9 to 224.0 (+28%) at depth 1 | | [qwen435b.wiki](https://qwen435b.wiki/guides/qwen4-35b-a3b-llama-cpp), quoted |
| Strix Halo (Radeon 8060S), Q8_0, Vulkan | 45.4 to 77.6 (+71%), acceptance 0.84 | 3 | sudoingX |
| Strix Halo, MTP vs DFlash2 drafter (Q4_K_M), Gufo, 21 prompts of 384 tokens, greedy | MTP 124.6, DFlash2 134.6 (+8%); at 8 users 219.6 vs 241.9 (+10%) | | [Gufo card](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/raw/main/README.md); code answers +2 to +7%, summaries **5 to 15% slower** with DFlash2; outputs same text |
| Tesla V100 | 69.7 to 106.9 | 2 | sudoingX |
| RTX 4090, Qwen3.8-27B dense, MTP | 43.06 to 84.51 (1.96x) | | llm-speed.com via the design survey |
| RX 7900 XTX, Qwen3.8-27B, Vulkan, 72K to 128K context | MTP3 faster than MTP6 over most of the range; MTP6 with a high p-min was a regression on short generations | 3 | [Reddit report](https://reddit.com/r/LocalLLM/comments/1w2q6hz/7900xtx_win_11_normal_load_qwen_38_27b_tuning), single user |
| Arbiter hybrid box (MoE experts on CPU, GPU for attention) | MTP +49% (12.8 to 19.3 tok/s) over no draft; CPU-only MTP worth +4.7 to +72.3% depending on prompt | 3 | measured, `docs/GPU-FOLLOWUPS.md`, `docs/PERF.md` |
| Hybrid CPU-expert setups elsewhere | MTP "net-negative" (28 to 27.2 tok/s) for DeepSeek-V4-Flash with experts on CPU; "low or negative" on a 3090 with 42 of 48 expert layers on CPU | | model-card quotes recorded in the arbiter's `docs/RESEARCH-CANDIDATES.md` R2 (UNVERIFIED by me): the verify batch routes to different experts, so each extra row reads more weights from slow memory |

### Why MoE behaves the way it does

- A fine-grained MoE verify step is cheaper than "k+1 times the experts". Qwen3-30B-A3B: verifying 4 tokens loads about 2.4x the experts of one token versus 3.6x under independent routing; adjacent tokens share about 43% of experts. Target efficiency (cost of verifying K+1 relative to one decode, higher is better) 0.55 to 0.86. Fine-grained MoEs show their highest speedup at batch 1, and larger K mostly lowers it ([arXiv 2610.38981](https://arxiv.org/html/2610.38981v1), third-party; the paper's batch-1 numbers are in figures I did not read).
- At E=512 with 10 active, the union of experts grows quickly with the window ("coupon-collector wall", [LuckySpec](https://arxiv.org/html/2612.19204v1)); cost-aware draft selection ([arXiv 2607.12696](https://arxiv.org/html/2607.12696), [EVICT](https://arxiv.org/html/2605.00342)) targets this. All are lossy or tree-oriented; the arbiter parked them as R7.
- Consequence: keep the verify width small (<= 4 rows for Qwen4-35B-A3B on Apple/bandwidth-bound devices; arbiter notes QSA's fast path ends above 4 tokens), and never let a drafter's confidence select rows that scatter across experts without measuring the union.

### Agentic coding

- **n-gram collapses on JSON-wrapped tool calls**: acceptance 79% on plain code rewrites (+56% decode) to **10.9%** when the same edits are wrapped in JSON escapes; native MTP gave +63% in the same agent loop ([llama.cpp #33299](https://github.com/ggml-org/llama.cpp/issues/33299), [write-up](https://l8w8.github.io/videos/json-escaping-prompt-lookup-vs-mtp), M5 Ultra, Metal; third-party).
- n-gram and suffix methods still win on long copy-heavy turns (file rewrite 6.2x with n-gram vs 3.2x DFlash on one A100, essay: DFlash 0.69x; [sotaaz](https://sotaaz.com/post/spec-decode-by-task-en), Qwen3.5-9B, third-party). SuffixDecoding reaches up to 5.3x and 4.5x end-to-end on agent tasks in a vLLM server ([Snowflake](https://snowflake.com/en/blog/engineering/suffixdecoding-arctic-inference-vllm), self-reported).
- Grammar-constrained JSON raises acceptance length (MTP 2.06 to 5.43 on Qwen3.5-0.8B) when the grammar is used in drafting ([arXiv 2611.28349](https://arxiv.org/html/2611.28349v3), third-party, on a TPU stack): relevant to tool-call JSON, not tried in llama.cpp.
- Tree verification lost on tool-agent prompts in the M6 study (see above); the vLLM Tree-Scan study on SWE/Codex tasks (batch 1, temp 0.6, MTP spine plus one sibling) reported +27.0% token-weighted decode throughput but only +4.0% when each request counts equally, and it is decode-only, not wall time.

---

## 5. Recommendation for our engine

### Architecture (matches the survey's plan)

```
verify(rows: [(token, parent)], state) -> logits per row     // the one primitive
drafter trait: draft(ctx, state, max_rows) -> rows           // n-gram, MTP, DFlash2
controller: picks drafter and k from live stats              // ~100 lines
rollback: commit(accepted_path) -> state                     // KV tail trim; GDN: per-row state slots
```

- Rows carry a parent index. The first kernel set supports chains only; the mask is built from parents so trees need no API change.
- GDN state slots per verify row (up to 8), kept as snapshots, so rollback is a pointer move and never a replay. This is what `n_rs_seq` does in llama.cpp, minus the checkpoint fallback.
- The draft state (DFlash KV, MTP hidden carry-over) is a function of the target's committed positions; rebuild it by construction after any rollback or skipped span (the core/0049 lesson).

### Drafters in order

1. **n-gram / suffix lookup over the whole token history, including tool results.** Free, default on, but gated by the controller (it collapsed to 10.9% on JSON-escaped tool calls). Do not chain it ahead of MTP by default: the arbiter measured -1.4 to -4.8%. Choose one drafter per step by recent tokens per ms, not a fixed chain.
2. **MTP from the GGUF's nextn layer.** The first real drafter: no extra file, best cold-start, +10 to +25% on M5 Max, +45 to +71% on NVIDIA and Strix Halo for this model.
3. **DFlash2 drafter** as a plug-in once exactness passes. Wins: +8 to 10% over MTP on Strix Halo, small KV (50 MiB at any context in the arbiter's run), much less VRAM, better on code. Loses: summaries, long-context prompts on one box, extra file and tap-layer plumbing. Taps need the target to expose five intermediate hidden states per row, so design the forward pass to export them from day one.
4. Skip for now: EAGLE-3 (no Qwen4 drafter, trains per target), DSpark and LiliCorr (no Qwen4 drafter, same backbone as DFlash2 so the plumbing carries over later), separate small draft models.

### Chain vs tree

Chain. Reasons: the evidence for trees on exactly our target type is thin (one M6 study, +2 to +10% at best, tool-agent regressions; one vLLM study +27% on decode throughput with custom Triton and FlashAttention forks); GDN needs a per-branch state or a tree-scan kernel on every backend (Metal, CUDA, HIP, so three kernels instead of one); MoE unions grow with branches; and **exactness for trees is unproven** (the vLLM paper claims only the "native numerical floor"; ddtree-mlx keeps a slow `DDTREE_EXACT_COMMIT` fallback). Revisit trees when (a) L1 exactness is green for chains and (b) a measured sibling-per-position row (the "cat6root" shape: a five-step spine plus one root sibling) shows more than 10% on our own agentic traces. Keep total rows at 8 or fewer.

### Draft length and the switch-off rule

Use the arbiter's own data as the model. Let `a_i` be the measured probability that at least `i` drafts are accepted (cumulative), `t(n)` the measured step time with `n` drafts. Throughput is `R(n) = (1 + sum_{i<=n} a_i) / t(n)`. Extend the draft to `n+1` only while `a_{n+1} / (t(n+1) - t(n)) > R(n)`. Worked example from the hybrid box: 2 to 3: 0.49 tokens per 19 ms = 25.8 tok/s against R(2) = 17.8, extend; 3 to 4: 0.34 per 23 ms = 14.8 against R(3) = 18.8, stop. That reproduces their fixed n-max 3 without hand-tuning, and shows why Bonsai (4 ms per extra row) prefers a different cap than the hybrid box (19 to 23 ms).

- **Default cap 3**, hard cap 8 (kernel width). Start new requests at 2 until statistics exist.
- **Statistics:** exponential moving average of per-position acceptance and per-width step time, per drafter, over the last ~32 steps. Cost per width is measured at load by a short warmup, not assumed.
- **Switch-off:** if `R(best n) < 1.05 / t(0)` over 16 steps, set k = 0 (plain decode). Probe with k = 1 every 32 steps. This is the rule that saves the essay case (DFlash 0.69x) and the hybrid-CPU-expert case (net-negative MTP in reports).
- **Do not use `p-min` truncation as the primary control.** The arbiter measured it as mixed (-4.9% to +33.2% by prompt on CPU, -2 to -5% on GPU at temp 1), and it makes the verify width vary, which is an exactness hazard in any non-invariant engine. In an L1 engine the hazard is gone, so it can be tried as a second knob.
- **Adaptive depth alone is low value** (arbiter U5/H4 +0.1 to +0.9%), but with L1 exactness it is free of side effects, and without L1 it changes the text (the arbiter notes "no draft-length change keeps greedy text byte-identical"). So build the controller after the exactness gate, not before.

### Sampling

Verify with the request's real sampler chain, accept with the equal test for greedy and with min(1, p/q) plus residual resampling when the drafter provides q. For seeded sampling, port the arbiter's idea of a **counter-based Gumbel noise keyed on (seed, accepted count, token id)** and draft with a copy of the target chain: +7.2% at temperature 1 for MTP on their box, and it makes sampled runs reproducible across speculation on and off. Credit and reuse belong to the arbiter project (core/0031 to 0035, 0047).

### Reuse from the arbiter project (to discuss with Vortiago)

- Per-position acceptance counters, per-width step-time instrumentation (core/0043 `gen_*_ms` timings) and the ABBA-order A/B harness (`tools/ab-all.sh`, `tools/depth-bench.py`) as the engine's own benchmark tooling.
- Draft-vocab trimming (`tools/gguf-add-d2t.py`) only as an option with a measured switch: it helped Bonsai on GPU and hurt on the CPU box.
- The Gumbel coupling above, per-row draft count config, the DFlash position fill-in invariant.
- The list of negatives in `docs/PERF.md` and `docs/GPU-FOLLOWUPS.md` as a do-not-repeat list (hnorm variants, GPU MoE cache, n-gram chain, adaptive depth on CPU).

### The PoC that should come first (tiny, answers the cost question)

1. In Rust, on CPU only, write a Q8_0 and a Q4_K mat-vec with M columns (M in 1..8) with a single fixed K-order, and test bitwise equality of column j across M (op test above). Measure GB/s for M = 1 and M = 4 and 8 against a plain 1-column kernel run M times. Expected (derived, not measured): about the same time for M = 1 to 4 on bandwidth-bound shapes.
2. Add a fixed-order decode attention and one GDN recurrence step; run the end-to-end oracle-drafter identity test on a tiny random-weight MoE+GDN model, no real weights needed. That shows exactness works as a CI test, before any GPU work.
3. Only then port the same K-order contract to the Metal and CUDA/HIP kernels. Each kernel PR must include the op test.

### Open items I could not close

- Whether Qwen4-35B-A3B DFlash2 runs on the exact llama.cpp commit we will compare against (Gufo says no on Dec 7, the arbiter says yes on `e14727229`).
- Why Apple gains are lower than NVIDIA/Strix for the same MTP head (hypothesis only).
- Real cost of L1 on our kernels (the PoC).
- DSpark and LiliCorr papers: read at abstract level only.
- Speed claims from self-reported vendors (DFlash, DFlash2, SuffixDecoding, uzu, Splash) have not been reproduced by us. No model benchmarks were run for this report (the Mac's GPU serves the owner's daily model).
- Two pages did not load for me: the classification-test article (404) and the Vega-Fafnir PDF body (compressed binary; I used its abstract).

## Sources (all linked inline above)

Methods: [DFlash](https://arxiv.org/abs/2602.06036), [DFlash2 blog](https://inco.ai/blog/dflash2), [DFlash2 in speculators](https://raw.githubusercontent.com/vllm-project/speculators/main/docs/user_guide/algorithms/dflash2.md), [DSpark](https://arxiv.org/abs/2607.05147), [EAGLE-3](https://arxiv.org/abs/2503.01840), [MTP](https://arxiv.org/abs/2404.19737), [SuffixDecoding](https://arxiv.org/abs/2411.04975), [Qwen4 DFlash2 card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
llama.cpp: `docs/speculative.md`, `common/speculative.cpp`, `common/sampling.cpp`, `tools/server/server-context.cpp` in the local clone; issues [#25618](https://github.com/ggml-org/llama.cpp/issues/25618), [#27407](https://github.com/ggml-org/llama.cpp/issues/27407), [#28111](https://github.com/ggml-org/llama.cpp/issues/28111), [#31472](https://github.com/ggml-org/llama.cpp/issues/31472), [#33299](https://github.com/ggml-org/llama.cpp/issues/33299).
Arbiter: [PR #17](https://github.com/Vortiago/llama-arbiter/pull/17), [PR #19](https://github.com/Vortiago/llama-arbiter/pull/19), `docs/PERF.md`, `docs/GPU-FOLLOWUPS.md`, `docs/RESEARCH-CANDIDATES.md`, `patches/README.md`.
Exactness: [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference), [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/), [vLLM #54506](https://github.com/vllm-project/vllm/issues/54506), [vLLM #70917](https://github.com/vllm-project/vllm/issues/70917), [arXiv 2611.27554](https://arxiv.org/abs/2611.27554), [arXiv 2611.29663](https://arxiv.org/abs/2611.29663).
Trees and MoE: [anemll M6](https://huggingface.co/blog/anemll/tree-speculative-decoding-apple-m6), [ddtree-mlx](https://github.com/humanrouter/ddtree-mlx), [GDN Tree-Scan](https://arxiv.org/html/2609.23900v1), [MoE SD study](https://arxiv.org/html/2610.38981v1), [MoESD](https://arxiv.org/html/2505.19645v3), [LuckySpec](https://arxiv.org/html/2612.19204v1), [EVICT](https://arxiv.org/html/2605.00342).
