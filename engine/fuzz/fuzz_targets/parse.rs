#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(g) = gguf::Gguf::parse(data) {
        // Touch every view the parser hands out: they must be in bounds.
        for t in &g.tensors {
            let _ = t.data.first();
            let _ = t.rows();
            let _ = t.row_bytes();
        }
        for (_, v) in &g.kv {
            if let Some(a) = v.as_array() {
                for i in 0..a.len().min(64) {
                    let _ = a.get_i64(i);
                    let _ = a.get_f32(i);
                }
                let _ = a.strings();
            }
        }
    }
});
