//! Greedy decode must give the same token ids as llama.cpp (CPU, -ngl 0,
//! temp 0, raw prompt, no chat template). Reference ids were taken from
//! llama-server /completion with return_tokens. Skips when the model file is
//! absent (prints "skip"). Set ENGINE_MODELS to the folder holding the GGUF files.

use std::path::PathBuf;

fn model_path(file: &str) -> Option<PathBuf> {
    // Default: the research checkout next to this repo under $HOME/git.
    let dir = std::env::var("ENGINE_MODELS").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("git/llama-rust-research/experiments/models")
    });
    let p = dir.join(file);
    if p.exists() { Some(p) } else { eprintln!("skip: {} not found", p.display()); None }
}

/// "The capital of France is"
const P1: &[u32] = &[785, 6722, 315, 9625, 374];
const R1_Q8: &[u32] = &[
    12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 3283, 304, 279, 1879, 13, 1084, 374,
    7407, 304, 279, 4126, 315, 279, 8585, 92900, 11, 304, 279, 9806, 315, 9625, 13, 1084, 374, 30083, 389, 279,
];
/// "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"
const P2: &[u32] = &[750, 75698, 1445, 982, 262, 4210, 5598, 279, 308, 7563, 79683, 1372, 14442];
const R2_Q8: &[u32] = &[
    262, 421, 308, 2651, 220, 16, 510, 286, 470, 308, 198, 262, 770, 510, 286, 470, 75698, 1445, 12, 16, 8, 488,
    75698, 1445, 12, 17, 692, 750, 2629, 761, 579, 39345, 1445, 982, 262, 4210, 5598, 279, 2629, 315,
];

/// Assert that at least `min_prefix` leading tokens match (all of `want`
/// when `min_prefix == want.len()`).
fn run_prefix(file: &str, prompt: &[u32], want: &[u32], min_prefix: usize) {
    let Some(p) = model_path(file) else { return };
    let map = mapped::Mapped::open(&p).unwrap();
    let g = gguf::Gguf::parse(&map).unwrap();
    let m = model::Model::load(&g).unwrap();
    let got = model::generate_greedy(&m, prompt, want.len(), 4).unwrap();
    let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
    eprintln!("{file}: {same}/{} tokens match llama.cpp", want.len());
    assert!(same >= min_prefix, "only {same} tokens match, want {min_prefix}\ngot  {got:?}\nwant {want:?}");
}

fn run(file: &str, prompt: &[u32], want: &[u32]) {
    run_prefix(file, prompt, want, want.len());
}

#[test]
fn q8_0_capital() {
    run("qwen2.5-0.5b-instruct-q8_0.gguf", P1, R1_Q8);
}

#[test]
fn q8_0_code() {
    run("qwen2.5-0.5b-instruct-q8_0.gguf", P2, R2_Q8);
}

/// Q4_K_M mixes Q4_K, Q5_0, Q6_K and Q8_0 tensors. llama.cpp's own output
/// for this file depends on its kernel choice: with ARM weight repacking
/// (the default) and without (-nr) it differs at token 8 on the capital
/// prompt and at token 28 on the code prompt. We use plain (non-repacked)
/// block dot products, and match llama.cpp -nr on the code prompt exactly.
const R1_Q4KM_REPACK: &[u32] = &[
    12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279, 2086, 7772, 304, 279, 1879, 13, 1084, 374, 7407,
    304, 279, 9806, 315, 9625, 11, 389, 279, 22375, 21575, 13, 1084, 374, 279, 6722, 315, 279, 9292, 315, 12095,
];
/// llama-server -ngl 0 -nr (no repack).
const R2_Q4KM_NOREPACK: &[u32] = &[
    262, 421, 308, 2651, 220, 16, 510, 286, 470, 308, 198, 262, 770, 510, 286, 470, 75698, 1445, 12, 16, 8, 488,
    75698, 1445, 12, 17, 692, 750, 1887, 3932, 262, 4210, 8994, 279, 1156, 220, 16, 15, 15, 79683,
];

#[test]
fn q4_k_m_code_exact_vs_norepack() {
    run("qwen2.5-0.5b-instruct-q4_k_m.gguf", P2, R2_Q4KM_NOREPACK);
}

/// Near-tie prompt: llama.cpp's two kernel paths disagree with each other
/// (token 8). We match the default path for 28 tokens; guard that.
#[test]
fn q4_k_m_capital_prefix_vs_repack() {
    run_prefix("qwen2.5-0.5b-instruct-q4_k_m.gguf", P1, R1_Q4KM_REPACK, 28);
}
