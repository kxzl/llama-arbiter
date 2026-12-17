# Plan: own LLM engine for GGUF, design report + tiny PoC

## Goal
Find out whether a fresh engine, inspired by llama.cpp, can be simpler, safer and as fast or faster for local models. Answer with a design report and a small Rust PoC that is measured against llama.cpp on this M2.

## Owner decisions (2026-12-17)
- Targets: Mac (ARM + Metal), NVIDIA, AMD. Backends are modules. Kernels are compiled for the machine at install or first run, specialised to its hardware and the model.
- Language: Rust for host code.
- Models: dense Llama/Qwen style plus MoE (Qwen A3B type).
- Output this round: design report + tiny PoC.

## Steps
1. Design survey (Sonnet, done): tinygrad, luminal, MLX, MLC/TVM, Triton, minimal engines, serving tricks, safe parsing. Output `design-survey.md`.
2. Experiments (Sonnet, running): llama.cpp vs Rust engine, ggml kernel port to Rust. Output `experiments.md`.
3. Architecture design (Opus, hard design): small core IR, backend module interface, install-time kernel compile (Metal runtime compile now, NVRTC/hipRTC later), validated zero-copy GGUF loader, model definitions as data where possible, MoE plan. Output `design.md`.
4. PoC (Opus, same agent, so the design and code stay in one head), in `~/git/llama-rust-research/poc/`:
   - safe GGUF loader that validates every offset and size once, plus a cargo-fuzz target run for 10 min;
   - Qwen dense small model (Qwen2.5/Qwen3 0.5-0.6B, Q8_0 and Q4_K or Q4_0) on Metal with runtime-compiled, shape-specialised kernels, plus a CPU fallback;
   - output tokens match llama.cpp greedy output for a fixed prompt;
   - tok/s vs llama-bench on the same file.
   - decode as a recorded command sequence replayed each token, no allocation in the loop (survey rank 4);
   - stretch: n-gram speculative decoding on (survey rank 1);
   - stretch: a small MoE model on the same path. If out of time, MoE stays on paper.
5. Final report (me): one self-contained HTML file, conclusion first, covering the Rust rewrite question and the new engine design with measured numbers.

## Done means
- `design.md`, PoC code that builds with `cargo build --release`, a test that matches llama.cpp tokens, a fuzz run without crashes, a benchmark table, and the HTML report.
- NVIDIA and AMD are design only in this round (no such GPU on this Mac).

## Prod changes
None. Everything is local files under `~/git/llama-rust-research/` and clones in `~/git/`. No pushes, no new remote repos.

## Round 2 (started 2026-12-17, owner "go")
Code lives on branch research/own-engine: `engine/` (Cargo workspace) and `engine-experiments/` (standalone crates). Pushed to the fork when a phase is done.

Phase 1, in parallel:
- A (Opus, hard design): `design.md` + `engine/` skeleton: validated zero-copy GGUF view with cargo-fuzz target, core op set with CPU reference ops, Qwen2 dense model as config + block library, tokenizer, greedy CPU decode matching llama.cpp tokens on Qwen2.5-0.5B Q8_0.
- B (Sonnet): `engine-experiments/rowinv-cpu`: Q8_0 and Q4_K matvec for M=1..8 that is bit-identical across M, timed against M separate M=1 runs and a fastest non-invariant version.
- C (Sonnet): `engine-experiments/metal-verify`: runtime-compiled MSL matvec (Q8_0, Q4_K) for M=1..8 with function-constant specialisation and an on-disk pipeline cache; measure verify cost per extra row and row-invariance on the M2 GPU.

Phase 2 (Opus, after phase 1): Metal backend in `engine/` from C's kernels, the decode loop recorded once and replayed, tok/s vs llama-bench on the same file, then n-gram/MTP verify primitive if time allows. MoE stays design-only this round.
