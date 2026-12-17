//! Byte-level BPE tokenizer read from GGUF metadata (tokenizer.ggml.*),
//! with the Qwen2 pre-tokenizer written by hand (no regex dependency).
//!
//! Untrusted input: vocab, merges and token ids come from the file. Every
//! lookup is checked; bad data is an error at load, never a panic later.

#![forbid(unsafe_code)]

use std::collections::HashMap;

#[derive(Debug)]
pub enum Error {
    Missing(&'static str),
    Unsupported(String),
    BadMerge(usize),
    BadId(u32),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

pub struct Tokenizer {
    tokens: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    ranks: HashMap<(Vec<u8>, Vec<u8>), u32>,
    /// Control and user-defined tokens, matched verbatim in the input.
    specials: Vec<(Vec<u8>, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub eos: Option<u32>,
}

/// GPT-2's reversible byte to printable-char map.
fn byte_map() -> [char; 256] {
    let mut m = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if printable {
            b
        } else {
            n += 1;
            255 + n
        };
        m[b as usize] = char::from_u32(cp).unwrap_or('\0');
    }
    m
}

impl Tokenizer {
    pub fn from_gguf(g: &gguf::Gguf) -> Result<Self, Error> {
        let model = g.get_str("tokenizer.ggml.model").ok_or(Error::Missing("tokenizer.ggml.model"))?;
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
        if model != "gpt2" || pre != "qwen2" {
            return Err(Error::Unsupported(format!("{model}/{pre}")));
        }
        let arr = |k: &'static str| g.get(k).and_then(|v| v.as_array()).ok_or(Error::Missing(k));
        let toks = arr("tokenizer.ggml.tokens")?.strings().ok_or(Error::Missing("tokenizer.ggml.tokens"))?;
        let merges = arr("tokenizer.ggml.merges")?.strings().ok_or(Error::Missing("tokenizer.ggml.merges"))?;
        let types = arr("tokenizer.ggml.token_type").ok();
        let tokens: Vec<Vec<u8>> = toks.iter().map(|t| t.to_vec()).collect();
        let mut ids = HashMap::with_capacity(tokens.len());
        let mut specials = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
            // llama.cpp token types: 3 = control, 4 = user defined.
            let ty = types.and_then(|a| a.get_i64(i)).unwrap_or(1);
            if (ty == 3 || ty == 4) && !t.is_empty() {
                specials.push((t.clone(), i as u32));
            }
        }
        // Longest first, so a long special wins over its own prefix.
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, m) in merges.iter().enumerate() {
            let sp = m.iter().position(|&c| c == b' ').ok_or(Error::BadMerge(r))?;
            ranks.entry((m[..sp].to_vec(), m[sp + 1..].to_vec())).or_insert(r as u32);
        }
        let byte_to_char = byte_map();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = g
            .get_u64("tokenizer.ggml.eos_token_id")
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| (v as usize) < tokens.len());
        Ok(Self { tokens, ids, ranks, specials, byte_to_char, char_to_byte, eos })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Encode text. Special tokens in the text are matched verbatim (like
    /// llama.cpp with parse_special = true). No BOS is added (Qwen2).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0, 0);
        while i < bytes.len() {
            match self.specials.iter().find(|(s, _)| bytes[i..].starts_with(s)) {
                // Specials are valid UTF-8 tokens matched at a char boundary
                // of valid UTF-8 input, so these slices are on boundaries.
                Some((s, id)) if text.is_char_boundary(i) => {
                    self.encode_plain(&text[start..i], &mut out);
                    out.push(*id);
                    i += s.len();
                    start = i;
                }
                _ => i += 1,
            }
        }
        self.encode_plain(&text[start..], &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize(text) {
            self.bpe(piece, out);
        }
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<Vec<u8>> = piece
            .bytes()
            .map(|b| {
                let mut s = [0u8; 4];
                self.byte_to_char[b as usize].encode_utf8(&mut s).as_bytes().to_vec()
            })
            .collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone()))
                    && best.is_none_or(|(br, _)| r < br)
                {
                    best = Some((r, i));
                }
            }
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].extend_from_slice(&right);
        }
        for p in parts {
            if let Some(&id) = self.ids.get(&p) {
                out.push(id);
            }
            // A piece with no id means a broken vocab (byte tokens missing).
            // It is dropped, not a panic.
        }
    }

    /// Bytes of one token (special tokens as their text).
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, Error> {
        let t = self.tokens.get(id as usize).ok_or(Error::BadId(id))?;
        if self.specials.iter().any(|(_, s)| *s == id) {
            return Ok(t.clone());
        }
        let s = String::from_utf8_lossy(t);
        Ok(s.chars().map(|c| self.char_to_byte.get(&c).copied().unwrap_or(b'?')).collect())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let mut b = Vec::new();
        for &id in ids {
            b.extend(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
}

/// \p{L}. `is_alphabetic` also counts Nl and Other_Alphabetic marks, so
/// this is close but not exact for some scripts (README lists the gap).
fn is_l(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}
fn is_n(c: char) -> bool {
    c.is_numeric()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Split like the Qwen2 pre-tokenizer regex:
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn pretokenize(text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs[i].1;
    let off = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = at(i);
        // 1. contractions
        if c == '\'' && i + 1 < n {
            let l1 = at(i + 1).to_ascii_lowercase();
            let l2 = if i + 2 < n { at(i + 2).to_ascii_lowercase() } else { '\0' };
            let len = match (l1, l2) {
                ('r', 'e') | ('v', 'e') | ('l', 'l') => 3,
                ('s' | 't' | 'm' | 'd', _) => 2,
                _ => 0,
            };
            if len > 0 {
                out.push(&text[off(i)..off(i + len)]);
                i += len;
                continue;
            }
        }
        // 2. optional one non-letter/digit/newline char, then letters
        let j = if !is_nl(c) && !is_l(c) && !is_n(c) { i + 1 } else { i };
        if j < n && is_l(at(j)) {
            let mut k = j;
            while k < n && is_l(at(k)) {
                k += 1;
            }
            out.push(&text[off(i)..off(k)]);
            i = k;
            continue;
        }
        // 3. one digit
        if is_n(c) {
            out.push(&text[off(i)..off(i + 1)]);
            i += 1;
            continue;
        }
        // 4. optional space, punctuation run, trailing newlines
        let punct = |x: char| !x.is_whitespace() && !is_l(x) && !is_n(x);
        let j = if c == ' ' { i + 1 } else { i };
        if j < n && punct(at(j)) {
            let mut k = j;
            while k < n && punct(at(k)) {
                k += 1;
            }
            while k < n && is_nl(at(k)) {
                k += 1;
            }
            out.push(&text[off(i)..off(k)]);
            i = k;
            continue;
        }
        // 5. \s*[\r\n]+ : whitespace run up to its last newline
        let mut k = i;
        while k < n && at(k).is_whitespace() {
            k += 1;
        }
        if let Some(last) = (i..k).rev().find(|&x| is_nl(at(x))) {
            out.push(&text[off(i)..off(last + 1)]);
            i = last + 1;
            continue;
        }
        // 6. \s+(?!\S): leave the last space to the following word
        if k < n && k - i > 1 {
            out.push(&text[off(i)..off(k - 1)]);
            i = k - 1;
            continue;
        }
        // 7. \s+ (or a lone char nothing else took)
        let k = k.max(i + 1);
        out.push(&text[off(i)..off(k)]);
        i = k;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::pretokenize;
    #[test]
    fn splits() {
        assert_eq!(pretokenize("Hello world"), ["Hello", " world"]);
        assert_eq!(pretokenize("it's 42!"), ["it", "'s", " ", "4", "2", "!"]);
        assert_eq!(pretokenize("a  b"), ["a", " ", " b"]);
        assert_eq!(pretokenize("x\n\n  y"), ["x", "\n\n", " ", " y"]);
        assert_eq!(pretokenize("f(n):\n    return"), ["f", "(n", "):\n", "   ", " return"]);
    }
}
