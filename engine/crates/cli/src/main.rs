//! engine MODEL.gguf [-p PROMPT] [-n N] [-t THREADS] [--attn ref|ggml] [--ids]
//! Greedy decode on the CPU. Prints the text, then timing on stderr.

#![forbid(unsafe_code)]

use std::time::Instant;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut path, mut prompt, mut n, mut threads, mut attn, mut ids) = (None, "The capital of France is".to_string(), 32usize, 1usize, "ggml".to_string(), false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-p" => prompt = args.next().ok_or("-p needs a value")?,
            "-n" => n = args.next().ok_or("-n needs a value")?.parse()?,
            "-t" => threads = args.next().ok_or("-t needs a value")?.parse()?,
            "--attn" => attn = args.next().ok_or("--attn needs a value")?,
            "--ids" => ids = true,
            "-h" | "--help" => {
                println!("engine MODEL.gguf [-p PROMPT] [-n N] [-t THREADS] [--attn ref|ggml] [--ids]");
                return Ok(());
            }
            _ if path.is_none() => path = Some(a),
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let path = path.ok_or("missing model path")?;
    let t0 = Instant::now();
    let map = mapped::Mapped::open(&path)?;
    let g = gguf::Gguf::parse(&map)?;
    let t_parse = t0.elapsed();
    let mut m = model::Model::load(&g)?;
    m.set_attention(if attn == "ref" { model::AttnMode::Reference } else { model::AttnMode::GgmlFa });
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let t_load = t0.elapsed();

    let input = tok.encode(&prompt);
    if input.is_empty() {
        return Err("empty prompt".into());
    }
    let mut st = m.state(input.len() + n);
    let t1 = Instant::now();
    let mut last = 0;
    for &t in &input {
        last = engine_core::ops::argmax(m.forward(&mut st, t, threads)?);
    }
    let t_prompt = t1.elapsed();
    let t2 = Instant::now();
    let mut out = vec![last as u32];
    print!("{prompt}{}", tok.decode(&out)?);
    for _ in 1..n {
        if Some(last as u32) == tok.eos {
            break;
        }
        last = engine_core::ops::argmax(m.forward(&mut st, last as u32, threads)?);
        out.push(last as u32);
        print!("{}", tok.decode(&[last as u32])?);
        use std::io::Write;
        std::io::stdout().flush()?;
    }
    let t_gen = t2.elapsed();
    println!();
    if ids {
        println!("prompt ids {input:?}\noutput ids {out:?}");
    }
    let gen_steps = out.len().saturating_sub(1).max(1);
    eprintln!(
        "parse {:.1} ms, load {:.1} ms | prompt {} tok {:.1} tok/s | decode {} tok {:.2} tok/s | threads {threads} attn {attn}",
        t_parse.as_secs_f64() * 1e3,
        t_load.as_secs_f64() * 1e3,
        input.len(),
        input.len() as f64 / t_prompt.as_secs_f64(),
        gen_steps,
        gen_steps as f64 / t_gen.as_secs_f64(),
    );
    Ok(())
}
