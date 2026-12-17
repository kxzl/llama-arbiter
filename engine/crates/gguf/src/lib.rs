//! Validated, zero-copy view of a GGUF file.
//!
//! `Gguf::parse` reads the header, every key/value pair and every tensor
//! info once. All size and offset math happens here, in checked arithmetic.
//! When `parse` returns `Ok`, every tensor's byte range is known to lie inside
//! the data section, to be aligned, and not to overlap another tensor. After
//! that, callers get typed borrowed views (`&[u8]`, `&str`) and never touch a
//! raw offset again.
//!
//! The bug classes from the llama.cpp GHSA list map to errors here:
//! n_dims too large, element count overflow, byte size overflow,
//! offset + size overflow, misaligned offset, string length past the end,
//! array count past the end, bad type ids, duplicate names.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fmt;

pub const MAGIC: &[u8; 4] = b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// GGML_MAX_DIMS in ggml.
pub const MAX_DIMS: u32 = 4;
/// Longest key or tensor name we accept. ggml uses 64 for tensor names.
pub const MAX_NAME_LEN: u64 = 1 << 16;

/// Everything that can be wrong with a file. Never a panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    UnsupportedVersion(u32),
    /// Needed `need` bytes at `at`, file has `len`.
    Truncated { at: u64, need: u64, len: u64 },
    /// An integer computation overflowed (what, value context).
    Overflow(&'static str),
    BadValueType(u32),
    NestedArray,
    BadUtf8,
    NameTooLong(u64),
    DuplicateKey(String),
    DuplicateTensor(String),
    BadAlignment(u64),
    TooManyDims { tensor: String, n_dims: u32 },
    ZeroDim { tensor: String },
    UnknownTensorType { tensor: String, ty: u32 },
    /// First dimension is not a multiple of the type's block size.
    BadBlockShape { tensor: String },
    Misaligned { tensor: String, offset: u64 },
    OutOfBounds { tensor: String },
    Overlap { a: String, b: String },
    CountTooLarge(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// GGUF metadata value types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    fn from_u32(v: u32) -> Result<Self> {
        use ValueType::*;
        Ok(match v {
            0 => U8,
            1 => I8,
            2 => U16,
            3 => I16,
            4 => U32,
            5 => I32,
            6 => F32,
            7 => Bool,
            8 => String,
            9 => Array,
            10 => U64,
            11 => I64,
            12 => F64,
            _ => return Err(Error::BadValueType(v)),
        })
    }
    /// Fixed size of scalar types. `None` for strings and arrays.
    pub fn scalar_size(self) -> Option<u64> {
        use ValueType::*;
        match self {
            U8 | I8 | Bool => Some(1),
            U16 | I16 => Some(2),
            U32 | I32 | F32 => Some(4),
            U64 | I64 | F64 => Some(8),
            String | Array => None,
        }
    }
}

/// ggml tensor types this engine knows the size of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    I8,
    I16,
    I32,
    I64,
    F64,
    BF16,
}

impl TensorType {
    pub fn from_u32(v: u32) -> Option<Self> {
        use TensorType::*;
        Some(match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            30 => BF16,
            _ => return None,
        })
    }
    /// (elements per block, bytes per block), from ggml's type_traits.
    pub fn block(self) -> (u64, u64) {
        use TensorType::*;
        match self {
            F32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_1 => (32, 36),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            I8 => (1, 1),
            I16 => (1, 2),
            I32 => (1, 4),
            I64 | F64 => (1, 8),
        }
    }
}

/// A metadata value, borrowing from the file.
#[derive(Debug, Clone, PartialEq)]
pub enum Value<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    /// Raw bytes. GGUF says UTF-8; we do not reject values that are not,
    /// callers use `as_str` when they need text.
    Str(&'a [u8]),
    Array(Array<'a>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl<'a> Value<'a> {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Value::Str(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&Array<'a>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// A validated array. Scalar arrays keep their raw little-endian bytes;
/// string arrays keep one slice per element (located once at parse time).
#[derive(Debug, Clone, PartialEq)]
pub enum Array<'a> {
    Scalars { ty: ValueType, len: usize, raw: &'a [u8] },
    Strings(Vec<&'a [u8]>),
}

impl<'a> Array<'a> {
    pub fn len(&self) -> usize {
        match self {
            Array::Scalars { len, .. } => *len,
            Array::Strings(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn strings(&self) -> Option<&[&'a [u8]]> {
        match self {
            Array::Strings(v) => Some(v),
            _ => None,
        }
    }
    /// Element `i` of a scalar array as i64 (ints) or None.
    pub fn get_i64(&self, i: usize) -> Option<i64> {
        let Array::Scalars { ty, raw, len } = self else { return None };
        if i >= *len {
            return None;
        }
        let sz = ty.scalar_size()? as usize;
        let b = raw.get(i * sz..i * sz + sz)?;
        Some(match ty {
            ValueType::U8 => b[0] as i64,
            ValueType::I8 => b[0] as i8 as i64,
            ValueType::U16 => u16::from_le_bytes([b[0], b[1]]) as i64,
            ValueType::I16 => i16::from_le_bytes([b[0], b[1]]) as i64,
            ValueType::U32 => u32::from_le_bytes(b.try_into().ok()?) as i64,
            ValueType::I32 => i32::from_le_bytes(b.try_into().ok()?) as i64,
            ValueType::U64 => i64::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok()?,
            ValueType::I64 => i64::from_le_bytes(b.try_into().ok()?),
            ValueType::Bool => b[0] as i64,
            _ => return None,
        })
    }
    pub fn get_f32(&self, i: usize) -> Option<f32> {
        let Array::Scalars { ty, raw, len } = self else { return None };
        if i >= *len {
            return None;
        }
        match ty {
            ValueType::F32 => Some(f32::from_le_bytes(raw.get(i * 4..i * 4 + 4)?.try_into().ok()?)),
            _ => self.get_i64(i).map(|v| v as f32),
        }
    }
}

/// One validated tensor.
#[derive(Debug, Clone)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub ty: TensorType,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub n_elements: u64,
    /// Exactly the tensor's bytes, inside the file.
    pub data: &'a [u8],
    /// Offset relative to the data section (as stored in the file).
    pub offset: u64,
}

impl Tensor<'_> {
    /// Number of rows when seen as a 2-D matrix [rows, dims[0]].
    pub fn rows(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }
    /// Bytes in one row (dims[0] elements).
    pub fn row_bytes(&self) -> usize {
        let (bs, bb) = self.ty.block();
        // Checked at parse time: dims[0] % bs == 0 and the total fits.
        (self.dims[0] / bs * bb) as usize
    }
}

/// The whole file, validated.
#[derive(Debug)]
pub struct Gguf<'a> {
    pub version: u32,
    pub alignment: u64,
    pub kv: Vec<(&'a str, Value<'a>)>,
    pub tensors: Vec<Tensor<'a>>,
    /// Absolute offset of the data section.
    pub data_offset: u64,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let len = self.buf.len() as u64;
        let end = (self.pos as u64).checked_add(n).ok_or(Error::Overflow("read length"))?;
        if end > len {
            return Err(Error::Truncated { at: self.pos as u64, need: n, len });
        }
        let s = &self.buf[self.pos..end as usize];
        self.pos = end as usize;
        Ok(s)
    }
    fn remaining(&self) -> u64 {
        (self.buf.len() - self.pos) as u64
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N as u64)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn bytes_str(&mut self) -> Result<&'a [u8]> {
        let n = self.u64()?;
        // `take` rejects n larger than what is left, so a huge length
        // never turns into a huge allocation.
        self.take(n)
    }
    fn name(&mut self) -> Result<&'a str> {
        let n = self.u64()?;
        if n > MAX_NAME_LEN {
            return Err(Error::NameTooLong(n));
        }
        let b = self.take(n)?;
        std::str::from_utf8(b).map_err(|_| Error::BadUtf8)
    }

    fn value(&mut self, ty: ValueType, depth: u32) -> Result<Value<'a>> {
        Ok(match ty {
            ValueType::U8 => Value::U8(self.arr::<1>()?[0]),
            ValueType::I8 => Value::I8(self.arr::<1>()?[0] as i8),
            ValueType::U16 => Value::U16(u16::from_le_bytes(self.arr()?)),
            ValueType::I16 => Value::I16(i16::from_le_bytes(self.arr()?)),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(i32::from_le_bytes(self.arr()?)),
            ValueType::F32 => Value::F32(f32::from_le_bytes(self.arr()?)),
            ValueType::Bool => match self.arr::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return Err(Error::BadValueType(7)),
            },
            ValueType::String => Value::Str(self.bytes_str()?),
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(i64::from_le_bytes(self.arr()?)),
            ValueType::F64 => Value::F64(f64::from_le_bytes(self.arr()?)),
            ValueType::Array => {
                if depth > 0 {
                    return Err(Error::NestedArray);
                }
                let ety = ValueType::from_u32(self.u32()?)?;
                let count = self.u64()?;
                match ety {
                    ValueType::Array => return Err(Error::NestedArray),
                    ValueType::String => {
                        // Each string costs at least its 8-byte length, so a
                        // count above remaining/8 is a lie: reject before
                        // reserving anything.
                        if count > self.remaining() / 8 {
                            return Err(Error::CountTooLarge("string array"));
                        }
                        let mut v = Vec::with_capacity(count as usize);
                        for _ in 0..count {
                            v.push(self.bytes_str()?);
                        }
                        Value::Array(Array::Strings(v))
                    }
                    _ => {
                        let sz = ety.scalar_size().ok_or(Error::BadValueType(9))?;
                        let total = count.checked_mul(sz).ok_or(Error::Overflow("array bytes"))?;
                        let raw = self.take(total)?;
                        if ety == ValueType::Bool && raw.iter().any(|&b| b > 1) {
                            return Err(Error::BadValueType(7));
                        }
                        Value::Array(Array::Scalars { ty: ety, len: count as usize, raw })
                    }
                }
            }
        })
    }
}

impl<'a> Gguf<'a> {
    /// Parse and validate. `buf` is the whole file.
    pub fn parse(buf: &'a [u8]) -> Result<Self> {
        let mut r = Reader { buf, pos: 0 };
        if r.take(4)? != MAGIC {
            return Err(Error::BadMagic);
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(Error::UnsupportedVersion(version));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        // Smallest kv: 8 (key len) + 4 (type) + 1 (u8 value) = 13 bytes.
        if n_kv > r.remaining() / 13 {
            return Err(Error::CountTooLarge("n_kv"));
        }

        let mut kv = Vec::with_capacity(n_kv as usize);
        let mut keys = HashSet::new();
        for _ in 0..n_kv {
            let key = r.name()?;
            let ty = ValueType::from_u32(r.u32()?)?;
            let val = r.value(ty, 0)?;
            if !keys.insert(key) {
                return Err(Error::DuplicateKey(key.to_string()));
            }
            kv.push((key, val));
        }

        let alignment = match kv.iter().find(|(k, _)| *k == "general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some((_, Value::U32(a))) => u64::from(*a),
            Some((_, v)) => return Err(Error::BadAlignment(v.as_u64().unwrap_or(0))),
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::BadAlignment(alignment));
        }

        // Smallest tensor info: 8 (name len) + 4 (n_dims) + 8 (one dim) +
        // 4 (type) + 8 (offset) = 32 bytes.
        if n_tensors > r.remaining() / 32 {
            return Err(Error::CountTooLarge("n_tensors"));
        }
        struct Info<'a> {
            name: &'a str,
            ty: TensorType,
            dims: Vec<u64>,
            n_elements: u64,
            size: u64,
            offset: u64,
        }
        let mut infos = Vec::with_capacity(n_tensors as usize);
        let mut names = HashSet::new();
        for _ in 0..n_tensors {
            let name = r.name()?;
            let n_dims = r.u32()?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(Error::TooManyDims { tensor: name.into(), n_dims });
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut n_elements: u64 = 1;
            for _ in 0..n_dims {
                let d = r.u64()?;
                if d == 0 {
                    return Err(Error::ZeroDim { tensor: name.into() });
                }
                n_elements = n_elements.checked_mul(d).ok_or(Error::Overflow("n_elements"))?;
                dims.push(d);
            }
            let raw_ty = r.u32()?;
            let ty = TensorType::from_u32(raw_ty)
                .ok_or_else(|| Error::UnknownTensorType { tensor: name.into(), ty: raw_ty })?;
            let (bs, bb) = ty.block();
            if dims[0] % bs != 0 {
                return Err(Error::BadBlockShape { tensor: name.into() });
            }
            // n_elements is a multiple of bs because dims[0] is.
            let size = (n_elements / bs).checked_mul(bb).ok_or(Error::Overflow("tensor bytes"))?;
            let offset = r.u64()?;
            if offset % alignment != 0 {
                return Err(Error::Misaligned { tensor: name.into(), offset });
            }
            if !names.insert(name) {
                return Err(Error::DuplicateTensor(name.into()));
            }
            infos.push(Info { name, ty, dims, n_elements, size, offset });
        }

        let header_end = r.pos as u64;
        let data_offset = header_end
            .checked_next_multiple_of(alignment)
            .ok_or(Error::Overflow("data offset"))?;
        let file_len = buf.len() as u64;
        // An empty data section is fine when there are no tensors.
        if data_offset > file_len && !infos.is_empty() {
            return Err(Error::Truncated { at: header_end, need: data_offset - header_end, len: file_len });
        }
        let data_len = file_len.saturating_sub(data_offset);

        // Bounds, then overlap (sorted by offset).
        let mut order: Vec<usize> = (0..infos.len()).collect();
        for i in &infos {
            let end = i.offset.checked_add(i.size).ok_or(Error::Overflow("offset + size"))?;
            if end > data_len {
                return Err(Error::OutOfBounds { tensor: i.name.into() });
            }
        }
        order.sort_by_key(|&i| infos[i].offset);
        for w in order.windows(2) {
            let (a, b) = (&infos[w[0]], &infos[w[1]]);
            // a.offset + a.size cannot overflow: checked above.
            if a.offset + a.size > b.offset {
                return Err(Error::Overlap { a: a.name.into(), b: b.name.into() });
            }
        }

        let tensors = infos
            .into_iter()
            .map(|i| {
                // All in range: checked above, so these casts and the slice
                // cannot fail on any platform where buf fits in memory.
                let start = (data_offset + i.offset) as usize;
                let end = start + i.size as usize;
                Tensor {
                    name: i.name,
                    ty: i.ty,
                    dims: i.dims,
                    n_elements: i.n_elements,
                    data: &buf[start..end],
                    offset: i.offset,
                }
            })
            .collect();

        Ok(Gguf { version, alignment, kv, tensors, data_offset })
    }

    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        self.kv.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }
    pub fn get_str(&self, key: &str) -> Option<&'a str> {
        self.get(key)?.as_str()
    }
    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests;
