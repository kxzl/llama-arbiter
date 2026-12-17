//! Unit tests for the overflow and bounds classes in llama.cpp's GHSA list.

use super::*;

/// Tiny GGUF writer for crafted inputs.
struct B(Vec<u8>);
impl B {
    fn new(n_tensors: u64, n_kv: u64) -> Self {
        let mut b = B(Vec::new());
        b.0.extend_from_slice(MAGIC);
        b.u32(3).u64(n_tensors).u64(n_kv);
        b
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn str(&mut self, s: &str) -> &mut Self {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
        self
    }
    fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> &mut Self {
        self.str(name).u32(dims.len() as u32);
        for &d in dims {
            self.u64(d);
        }
        self.u32(ty).u64(offset)
    }
    /// Pad to 32 and append `n` data bytes.
    fn data(&mut self, n: usize) -> Vec<u8> {
        let mut v = self.0.clone();
        v.resize(v.len().next_multiple_of(32) + n, 0);
        v
    }
}

#[test]
fn minimal_ok() {
    let mut b = B::new(1, 1);
    b.str("general.architecture").u32(8).str("qwen2");
    b.tensor("t", &[32, 2], 0, 0);
    let f = b.data(256);
    let g = Gguf::parse(&f).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("qwen2"));
    let t = g.tensor("t").unwrap();
    assert_eq!(t.data.len(), 256);
    assert_eq!(t.rows(), 2);
}

#[test]
fn bad_magic_and_version() {
    assert_eq!(Gguf::parse(b"GGUX\x03\0\0\0").unwrap_err(), Error::BadMagic);
    let mut b = B::new(0, 0);
    b.0[4] = 9;
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::UnsupportedVersion(9));
}

#[test]
fn truncation_never_panics() {
    let mut b = B::new(1, 1);
    b.str("k").u32(8).str("value");
    b.tensor("t", &[32], 0, 0);
    let f = b.data(128);
    for n in 0..f.len() {
        let _ = Gguf::parse(&f[..n]); // must return, not panic
    }
}

#[test]
fn n_dims_too_large() {
    let mut b = B::new(1, 0);
    b.str("t").u32(5);
    for _ in 0..5 {
        b.u64(1);
    }
    b.u32(0).u64(0);
    let f = b.data(64);
    assert!(matches!(Gguf::parse(&f), Err(Error::TooManyDims { n_dims: 5, .. })));
    let mut b = B::new(1, 0);
    b.str("t").u32(u32::MAX);
    assert!(matches!(Gguf::parse(&b.data(64)), Err(Error::TooManyDims { .. })));
}

#[test]
fn element_count_overflow() {
    // 2^32 * 2^32 overflows u64.
    let mut b = B::new(1, 0);
    b.tensor("t", &[1 << 32, 1 << 32], 0, 0);
    assert_eq!(Gguf::parse(&b.data(64)).unwrap_err(), Error::Overflow("n_elements"));
}

#[test]
fn byte_size_overflow() {
    // Elements fit in u64, bytes (x4 for F32) do not.
    let mut b = B::new(1, 0);
    b.tensor("t", &[1 << 31, 1 << 31, 2], 0, 0);
    assert_eq!(Gguf::parse(&b.data(64)).unwrap_err(), Error::Overflow("tensor bytes"));
}

#[test]
fn offset_plus_size_overflow() {
    // Offset near u64::MAX (aligned) plus a small size wraps.
    let mut b = B::new(1, 0);
    b.tensor("t", &[32], 0, u64::MAX - 31);
    assert_eq!(Gguf::parse(&b.data(64)).unwrap_err(), Error::Overflow("offset + size"));
}

#[test]
fn tensor_out_of_bounds() {
    let mut b = B::new(1, 0);
    b.tensor("t", &[64], 0, 0); // 256 bytes
    assert!(matches!(Gguf::parse(&b.data(255)), Err(Error::OutOfBounds { .. })));
}

#[test]
fn misaligned_offset() {
    let mut b = B::new(1, 0);
    b.tensor("t", &[8], 0, 4);
    assert!(matches!(Gguf::parse(&b.data(64)), Err(Error::Misaligned { offset: 4, .. })));
}

#[test]
fn bad_alignment_key() {
    let mut b = B::new(0, 1);
    b.str("general.alignment").u32(4).u32(24); // not a power of two
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::BadAlignment(24));
    let mut b = B::new(0, 1);
    b.str("general.alignment").u32(4).u32(0);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::BadAlignment(0));
}

#[test]
fn overlapping_tensors() {
    let mut b = B::new(2, 0);
    b.tensor("a", &[64], 0, 0).tensor("b", &[64], 0, 128);
    assert!(matches!(Gguf::parse(&b.data(512)), Err(Error::Overlap { .. })));
}

#[test]
fn string_length_overflow() {
    // Length u64::MAX: must fail as truncated, not allocate or wrap.
    let mut b = B::new(0, 1);
    b.str("k").u32(8).u64(u64::MAX);
    assert!(matches!(Gguf::parse(&b.0), Err(Error::Overflow(_)) | Err(Error::Truncated { .. })));
    // Length just past the end.
    let mut b = B::new(0, 1);
    b.str("k").u32(8).u64(10);
    b.0.extend_from_slice(b"short");
    assert!(matches!(Gguf::parse(&b.0), Err(Error::Truncated { .. })));
    // Key name length huge.
    let mut b = B::new(0, 1);
    b.u64(u64::MAX).u64(0).u64(0);
    assert!(matches!(Gguf::parse(&b.0), Err(Error::NameTooLong(_))));
}

#[test]
fn array_count_overflow() {
    // count * 8 overflows u64.
    let mut b = B::new(0, 1);
    b.str("k").u32(9).u32(10).u64(u64::MAX / 4);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::Overflow("array bytes"));
    // String array count far larger than the file.
    let mut b = B::new(0, 1);
    b.str("k").u32(9).u32(8).u64(1 << 40);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::CountTooLarge("string array"));
    // Nested arrays are refused.
    let mut b = B::new(0, 1);
    b.str("k").u32(9).u32(9).u64(1);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::NestedArray);
}

#[test]
fn huge_counts_do_not_allocate() {
    let b = B::new(u64::MAX, 0);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::CountTooLarge("n_tensors"));
    let b = B::new(0, u64::MAX);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::CountTooLarge("n_kv"));
}

#[test]
fn duplicates_and_bad_types() {
    let mut b = B::new(0, 2);
    b.str("k").u32(4).u32(1).str("k").u32(4).u32(2);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::DuplicateKey("k".into()));
    let mut b = B::new(0, 1);
    b.str("k").u32(99);
    assert_eq!(Gguf::parse(&b.0).unwrap_err(), Error::BadValueType(99));
    let mut b = B::new(1, 0);
    b.tensor("t", &[32], 77, 0);
    assert!(matches!(Gguf::parse(&b.data(64)), Err(Error::UnknownTensorType { ty: 77, .. })));
    let mut b = B::new(1, 0);
    b.tensor("t", &[33], 8, 0); // Q8_0 needs a multiple of 32
    assert!(matches!(Gguf::parse(&b.data(64)), Err(Error::BadBlockShape { .. })));
}
