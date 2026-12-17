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
