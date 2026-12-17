//! Encode must give the same ids as llama-tokenize on the same GGUF.
//! Skips when the model is absent (ENGINE_MODELS or $HOME/git/llama-rust-research/experiments/models).

use std::path::PathBuf;

const CASES: &[(&str, &[u32])] = &[
    ("The capital of France is", &[785, 6722, 315, 9625, 374]),
    ("Hello, world! It's 2026 and we're testing   spaces.", &[9707, 11, 1879, 0, 1084, 594, 220, 17, 15, 17, 21, 323, 582, 2299, 7497, 256, 12621, 13]),
    ("<|im_start|>user", &[151644, 872]),
    ("Hva er hovedstaden i Norge? Ærlig talt, øl og blåbær.<|im_end|>", &[39, 6586, 2714, 305, 4941, 267, 21140, 600, 451, 6670, 30, 1683, 228, 2381, 343, 259, 3145, 11, 38118, 75, 7350, 1501, 3785, 65, 33471, 13, 151645]),
    ("    if x == 10:\n\t\treturn \"ok\"  ", &[262, 421, 856, 621, 220, 16, 15, 510, 197, 853, 330, 562, 1, 256]),
    ("日本語のテキストと emoji 🚀🔥 mixed 123456 numbers", &[101059, 102819, 15767, 56833, 61803, 70534, 19182, 42365, 11162, 248, 222, 144670, 9519, 220, 16, 17, 18, 19, 20, 21, 5109]),
    ("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", &[750, 75698, 1445, 982, 262, 4210, 5598, 279, 308, 7563, 79683, 1372, 14442]),
];

#[test]
fn matches_llama_tokenize() {
    let dir = std::env::var("ENGINE_MODELS").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("git/llama-rust-research/experiments/models")
    });
    let p = dir.join("qwen2.5-0.5b-instruct-q8_0.gguf");
    if !p.exists() {
        eprintln!("skip: {} not found", p.display());
        return;
    }
    let map = mapped::Mapped::open(&p).unwrap();
    let g = gguf::Gguf::parse(&map).unwrap();
    let t = tokenizer::Tokenizer::from_gguf(&g).unwrap();
    for (text, want) in CASES {
        let got = t.encode(text);
        assert_eq!(&got, want, "text {text:?}");
        assert_eq!(t.decode(&got).unwrap(), *text);
    }
}
