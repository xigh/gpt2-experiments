//! GPT-2 Async Tokio Implementation
//!
//! Fully async GPT-2 using Tokio runtime.

use clap::Parser;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

mod attention;
mod config;
mod kv_cache;
mod layer;
mod loader;
mod mlp;
mod model;
mod tensor;
mod tokenizer;

use loader::load_model;
use tokenizer::Tokenizer;

#[derive(Parser)]
#[command(name = "gpt2-rs-async-tokio")]
#[command(about = "Async GPT-2 inference with Tokio")]
struct Cli {
    /// Model directory
    #[arg(short, long)]
    model: PathBuf,

    /// Text prompt
    #[arg(short, long, default_value = "Once upon a time")]
    prompt: String,

    /// Maximum new tokens to generate
    #[arg(long, default_value = "50")]
    max_tokens: usize,

    /// Print profiling information
    #[arg(long)]
    profile: bool,

    /// Number of worker threads (0 = auto)
    #[arg(long, default_value = "0")]
    workers: usize,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    let num_workers = if cli.workers > 0 {
        cli.workers
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    };

    // Load model (sync - file I/O)
    let load_start = Instant::now();
    let model = load_model(&cli.model)?;
    let load_time = load_start.elapsed();

    // Load tokenizer
    let tokenizer = Tokenizer::from_model_dir(&cli.model)?;

    // Encode prompt
    let input_ids = tokenizer.encode(&cli.prompt)?;

    if cli.profile {
        eprintln!("Tokio workers: {}", num_workers);
        eprintln!("Model loaded in {:.1} ms", load_time.as_secs_f64() * 1000.0);
        eprintln!(
            "Parameters: {} ({:.1} MB)",
            model.num_parameters(),
            model.size_bytes() as f64 / 1024.0 / 1024.0
        );
        eprintln!("Prompt tokens: {}", input_ids.len());
    }

    // Generate
    print!("{}", cli.prompt);
    io::stdout().flush()?;

    let gen_start = Instant::now();
    let mut ttft: Option<std::time::Duration> = None;

    let generated = model.generate(&input_ids, cli.max_tokens, |token_id, step| {
        let token_time = gen_start.elapsed();

        if step == 1 {
            ttft = Some(token_time);
        }

        if let Ok(text) = tokenizer.decode(&[token_id]) {
            print!("{}", text);
            io::stdout().flush().unwrap();
        }

        if let Ok(text) = tokenizer.decode(&[token_id]) {
            matches!(text.trim(), "." | "!" | "?")
        } else {
            false
        }
    }).await?;

    println!();

    if cli.profile {
        let total_time = gen_start.elapsed();
        let new_tokens = generated.len() - input_ids.len();

        eprintln!("\n--- Profile ---");
        eprintln!("Tokio workers: {}", num_workers);
        eprintln!(
            "Parameter memory: {:.1} MiB",
            model.size_bytes() as f64 / 1024.0 / 1024.0
        );

        if let Some(ttft) = ttft {
            eprintln!("TTFT: {:.1} ms", ttft.as_secs_f64() * 1000.0);
        }

        if new_tokens > 1 {
            let gen_time = total_time.as_secs_f64() - ttft.map_or(0.0, |t| t.as_secs_f64());
            let tps = (new_tokens - 1) as f64 / gen_time;
            eprintln!("Tokens/s avg: {:.2}", tps);
        }
    }

    Ok(())
}
