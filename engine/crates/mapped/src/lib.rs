//! Read-only file mapping. This crate holds the only `unsafe` block on the
//! model-loading path. Everything that reads the bytes is safe code.

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::path::Path;

/// A read-only memory map of a whole file.
pub struct Mapped {
    map: memmap2::Mmap,
}

impl Mapped {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the map is read-only. If another process truncates or
        // rewrites the file while it is mapped, reads can fault (SIGBUS) or
        // see changed bytes. That is the same contract as llama.cpp's mmap
        // loader. Model files are treated as immutable while loaded.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { map })
    }
}

impl Deref for Mapped {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.map
    }
}
