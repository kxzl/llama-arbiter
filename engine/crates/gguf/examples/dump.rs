//! Print a GGUF file's metadata and tensor table. Uses std::fs::read (no mmap).
fn main() {
    let path = std::env::args().nth(1).expect("usage: dump <file.gguf>");
    let buf = std::fs::read(path).expect("read");
    let g = gguf::Gguf::parse(&buf).expect("parse");
    println!("version {} alignment {} tensors {}", g.version, g.alignment, g.tensors.len());
    for (k, v) in &g.kv {
        match v {
            gguf::Value::Array(a) => println!("{k} = array[{}]", a.len()),
            gguf::Value::Str(_) => println!("{k} = {:?}", v.as_str()),
            _ => println!("{k} = {v:?}"),
        }
    }
    let mut counts = std::collections::BTreeMap::new();
    for t in &g.tensors {
        *counts.entry(format!("{:?}", t.ty)).or_insert(0) += 1;
        if t.name.starts_with("blk.0.") || !t.name.starts_with("blk.") {
            println!("{} {:?} {:?}", t.name, t.ty, t.dims);
        }
    }
    println!("{counts:?}");
}
