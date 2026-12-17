//! Benchmark driver. Usage:
//!   rowinv-cpu bench [--out FILE.csv] [--reps N] [--threads 1,4] [--fmt q8|q4k|all] [--hot]
//! Cold mode (default): each call uses the next of several weight copies (>= 256 MB in total),
//! so every call streams its weights from DRAM, like layers of a real model do.
//! Hot mode: one copy, repeated (stays in L2/SLC when small enough).
use rowinv_cpu::*;
use std::io::Write;
use std::time::Instant;

extern "C" {
    fn getloadavg(l: *mut f64, n: i32) -> i32;
}
fn load1() -> f64 {
    let mut l = [0f64; 3];
    unsafe { getloadavg(l.as_mut_ptr(), 3) };
    l[0]
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Cfg {
    reps: usize,
    threads: Vec<usize>,
    fmt: String,
    hot: bool,
    out: Option<String>,
}

fn main() {
    pool::set_qos_interactive();
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Cfg { reps: 15, threads: vec![1, 4], fmt: "all".into(), hot: false, out: None };
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--reps" => { cfg.reps = args[i + 1].parse().unwrap(); i += 1 }
            "--threads" => { cfg.threads = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect(); i += 1 }
            "--fmt" => { cfg.fmt = args[i + 1].clone(); i += 1 }
            "--out" => { cfg.out = Some(args[i + 1].clone()); i += 1 }
            "--hot" => cfg.hot = true,
            x => panic!("unknown arg {x}"),
        }
        i += 1;
    }
    if args.get(1).map(|s| s.as_str()) != Some("bench") {
        eprintln!("usage: rowinv-cpu bench [--out F] [--reps N] [--threads 1,4] [--fmt q8|q4k|all] [--hot]");
        return;
    }
    let mut csv = String::from("fmt,shape,mode,threads,M,kernel,median_ns,min_ns,weight_bytes,load1\n");
    let mode = if cfg.hot { "hot" } else { "cold" };
    // (name, rows n, K)
    let q8_shapes = [("sq4096", 4096usize, 4096usize), ("ffn_up_4864x896", 4864, 896), ("ffn_down_896x4864", 896, 4864)];
    let q4_shapes = [("sq4096", 4096usize, 4096usize), ("ffn_down_896x4864", 896, 4864)];
    if cfg.fmt == "all" || cfg.fmt == "q8" {
        for &(name, n, k) in &q8_shapes {
            let w0 = data::random_q8_0_weights(n, k / 32, 11);
            let bytes = w0.bytes();
            let nc = if cfg.hot { 1 } else { (256usize << 20).div_ceil(bytes).max(4) };
            let sweep = if cfg.hot { 32 } else { nc };
            let mut ws = vec![];
            for _ in 1..nc { ws.push(q8_0::W { n, nb: w0.nb, data: w0.data.clone() }); }
            ws.push(w0);
            let kinds = [Kind::Single, Kind::Inv, Kind::Fast];
            for &nt in &cfg.threads {
                let pool = if nt > 1 { Some(Pool::new(nt)) } else { None };
                for m in 1..=8 {
                    let a = data::random_acts_q8_0(m, k, 77);
                    let mut out = vec![0f32; m * n];
                    let l = load1();
                    let mut times: Vec<Vec<f64>> = vec![vec![]; kinds.len()];
                    for rep in 0..=cfg.reps {
                        for (ki, &kind) in kinds.iter().enumerate() {
                            let t = Instant::now();
                            for c in 0..sweep { q8_0::matmul(kind, &ws[c % nc], &a, &mut out, pool.as_ref()); }
                            let ns = t.elapsed().as_nanos() as f64 / sweep as f64;
                            if rep > 0 { times[ki].push(ns); }
                        }
                    }
                    for (ki, kind) in kinds.iter().enumerate() {
                        let mn = times[ki].iter().cloned().fold(f64::MAX, f64::min);
                        let md = median(&mut times[ki]);
                        csv += &format!("q8_0,{name},{mode},{nt},{m},{kind:?},{md:.0},{mn:.0},{bytes},{l:.2}\n");
                    }
                    eprintln!("q8_0 {name} nt={nt} M={m} done (load {l:.2})");
                }
            }
        }
    }
    if cfg.fmt == "all" || cfg.fmt == "q4k" {
        for &(name, n, k) in &q4_shapes {
            let w0 = data::random_q4k_weights(n, k / 256, 12);
            let bytes = w0.bytes();
            let nc = if cfg.hot { 1 } else { (256usize << 20).div_ceil(bytes).max(4) };
            let sweep = if cfg.hot { 32 } else { nc };
            let mut ws = vec![];
            for _ in 1..nc { ws.push(q4_k::W { n, nb: w0.nb, data: w0.data.clone() }); }
            ws.push(w0);
            let kinds = [Kind::Single, Kind::Inv, Kind::InvOpt, Kind::Fast];
            for &nt in &cfg.threads {
                let pool = if nt > 1 { Some(Pool::new(nt)) } else { None };
                for m in 1..=8 {
                    let a = data::random_acts_q8_k(m, k, 78);
                    let mut out = vec![0f32; m * n];
                    let l = load1();
                    let mut times: Vec<Vec<f64>> = vec![vec![]; kinds.len()];
                    for rep in 0..=cfg.reps {
                        for (ki, &kind) in kinds.iter().enumerate() {
                            let t = Instant::now();
                            for c in 0..sweep { q4_k::matmul(kind, &ws[c % nc], &a, &mut out, pool.as_ref()); }
                            let ns = t.elapsed().as_nanos() as f64 / sweep as f64;
                            if rep > 0 { times[ki].push(ns); }
                        }
                    }
                    for (ki, kind) in kinds.iter().enumerate() {
                        let mn = times[ki].iter().cloned().fold(f64::MAX, f64::min);
                        let md = median(&mut times[ki]);
                        csv += &format!("q4_k,{name},{mode},{nt},{m},{kind:?},{md:.0},{mn:.0},{bytes},{l:.2}\n");
                    }
                    eprintln!("q4_k {name} nt={nt} M={m} done (load {l:.2})");
                }
            }
        }
    }
    match cfg.out {
        Some(f) => std::fs::File::create(f).unwrap().write_all(csv.as_bytes()).unwrap(),
        None => print!("{csv}"),
    }
}
