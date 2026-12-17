# engine: Phase 1 PoC of a small, safe GGUF engine in Rust

Design: `../docs/engine-research/design.md`. This is Phase 1: a validated GGUF view, CPU reference ops, Qwen2 dense, a GGUF-embedded BPE tokenizer and greedy decode that matches llama.cpp token for token. Speed is not a goal of this phase.

## Crates

| Crate | Contract | `unsafe` |
|---|---|---|
| `mapped` | Read-only map of a whole file. | one block |
| `gguf` | Parse and validate a GGUF byte slice once (checked arithmetic), then typed borrowed views. No dependencies. | forbidden |
| `engine-core` | Op enum, CPU reference ops, quant blocks (F32, F16, Q8_0, Q5_0, Q4_K, Q6_K), ggml-compatible quantized-activation matvec, ggml-order attention for token comparisons. | forbidden |
| `model` | Architectures as table rows (`ARCHS`) plus attention and gated-FFN blocks. Qwen2 tested; Qwen3 row is config only. | forbidden |
| `tokenizer` | Byte-level BPE from `tokenizer.ggml.*`, hand-written Qwen2 pre-tokenizer, special tokens. | forbidden |
| `cli` | `engine` binary: greedy generation with timing. | forbidden |
| `fuzz/` | cargo-fuzz target `parse` for the GGUF view (own workspace, nightly). | n/a |

The core crate is called `engine-core`, not `core`, because `core` is Rust's built-in crate name.

## Build, test, run

Rust 1.85+ (edition 2024). Tests that need model files look in `$ENGINE_MODELS`, else `$HOME/git/llama-rust-research/experiments/models`, and print `skip` when the file is absent.

```sh
cargo build --release
cargo test --release --workspace          # unit + llama.cpp match tests (about 10 s)
cargo clippy --release --workspace --all-targets

./target/release/engine path/to/qwen2.5-0.5b-instruct-q8_0.gguf -p "The capital of France is" -n 64 -t 4
#   --attn ref   plain f32 attention instead of the ggml-order emulation
#   --ids        print prompt and output token ids

cargo run --release -p gguf --example dump path/to/model.gguf   # metadata and tensor table
```

## Fuzz

```sh
cargo install cargo-fuzz
python3 -I fuzz/make_seeds.py path/to/model.gguf fuzz/seeds   # small valid file + truncations
cd fuzz
mkdir -p corpus && cp seeds/* corpus/     # corpus/ is git-ignored; seeds/ stays small
cargo +nightly fuzz run parse corpus -- -max_total_time=600 -max_len=16384
```

`make_seeds.py` keeps the real header's keys (arrays cut to 5 items), one tensor per quant type shrunk to one block row, and truncations of that file. Crashes land in `fuzz/artifacts/parse/` (git-ignored).

## Status (2026-12-17, Apple M2, 24 GB)

| Item | Result |
|---|---|
| Greedy tokens vs llama.cpp, Q8_0 | 40/40 on 2 prompts (llama-server `-ngl 0`, temp 0, raw prompt, default flags) |
| Greedy tokens vs llama.cpp, Q4_K_M | code prompt 40/40 vs llama.cpp `-nr`; prose prompt 28/40 vs default llama.cpp (llama.cpp's repack and `-nr` paths disagree from token 8 on that prompt) |
| Tokenizer vs `llama-tokenize` | 7/7 strings equal (ASCII, Norwegian, CJK, emoji, code, special tokens) |
| GGUF fuzz | 600 s, 59.0M execs (98k/s), 0 crashes |
| GHSA-class unit tests | 15 pass |
| Thread invariance | matvec bits equal for 1 to 7 threads (Q8_0, Q4_K, Q6_K) |
| CPU decode, Q8_0 (ours / llama-bench `-ngl 0 -dev none` tg64) | 1 thread 5.9 / 96.6 tok/s; 4 threads 14 to 17 / 110.8 |
| CPU decode, Q4_K_M | 1 thread 5.8 / 53.9; 4 threads 16.3 / 126.0 |

Why the token match needs care: llama.cpp's default CPU path computes attention with f16 Q and f16 dot products accumulated in NEON lane order. `ops::attention_ggml_fa` emulates that rounding. With plain f32 attention (`--attn ref`) the prose prompt departs at token 13 on a near-tie; llama.cpp itself departs at token 11 between `-fa on` and `-fa off`. Matching llama.cpp is therefore a test against one named configuration, not the engine's numeric contract (design.md section 3).

Why it is slow: scalar block loops, threads spawned per matvec, no weight repack. Profiling shows 99% in `quant::vec_dot`. Phase 2 brings NEON kernels (see `engine-experiments/rowinv-cpu`) and Metal.

## Known gaps

- Prompt is fed one token at a time (no batched prefill).
- `\p{L}` in the pre-tokenizer is approximated with `char::is_alphabetic` minus numerics; this differs for combining marks in some scripts (Indic, Thai). The 7 test strings match.
- Only `gpt2`/`qwen2` tokenizers; only NEOX RoPE; Qwen3 row untested; no chat template.
- The ggml-order attention emulation is slow (software f16) and exists only for the comparison test.
