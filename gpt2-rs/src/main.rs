use clap::Parser;
use std::path::PathBuf;
use tracing::Level;
use tracing_subscriber::EnvFilter;

mod generate;
use crate::tensor::{matmul_stats, pool_stats};
use generate::TextGenerator;
use std::collections::HashMap;

pub mod attention;
pub mod config;
pub mod kv_cache;
pub mod layer;
pub mod loader;
pub mod mlp;
pub mod model;
pub mod tensor;
pub mod tokenizer;

#[derive(Parser)]
#[command(name = "gpt2-rs")]
#[command(about = "GPT-2 inference in Rust")]
#[command(version)]
pub struct Cli {
    /// Model directory containing metadata.json and weights.bin
    #[arg(short, long)]
    pub model: PathBuf,

    /// Text prompt to generate from
    #[arg(short, long)]
    pub prompt: Option<String>,

    /// Maximum number of new tokens to generate
    #[arg(long, default_value = "50")]
    pub max_tokens: usize,

    /// Print per-token timing summary to stderr
    #[arg(long)]
    pub profile: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    // Validate model directory
    if !cli.model.exists() {
        return Err(format!("Model directory does not exist: {}", cli.model.display()).into());
    }

    // Create text generator
    let generator = TextGenerator::new(&cli.model)?;

    // Single prompt generation
    let prompt = cli
        .prompt
        .ok_or("Prompt is required unless using interactive mode")?;

    print!("Prompt: {}", prompt);
    if tracing::enabled!(Level::INFO) {
        println!("\nGenerating...");
    }

    let result = generator.generate(&prompt, cli.max_tokens, cli.profile)?;
    if tracing::enabled!(Level::INFO) {
        println!("\nResult:\n{}", result);
    }

    if cli.profile {
        let stats = pool_stats();
        eprintln!(
            "POOL hits={} misses={} returns={} pool_len={} pool_bytes={}",
            stats.hits, stats.misses, stats.returns, stats.pool_len, stats.pool_bytes
        );
        let mm_stats = matmul_stats();
        if !mm_stats.is_empty() {
            let layers = generator.num_layers().max(1);
            let mut by_m: HashMap<usize, usize> = HashMap::new();
            let mut lm_by_m: HashMap<usize, usize> = HashMap::new();
            let mut by_kn: HashMap<(usize, usize), usize> = HashMap::new();

            for (m, k, n, count) in &mm_stats {
                *by_m.entry(*m).or_insert(0) += *count;
                *by_kn.entry((*k, *n)).or_insert(0) += *count;
                if *k == 768 && *n == 50257 {
                    *lm_by_m.entry(*m).or_insert(0) += *count;
                }
            }

            let mut by_m_vec: Vec<(usize, usize)> = by_m.into_iter().collect();
            by_m_vec.sort_by(|a, b| a.0.cmp(&b.0));
            eprintln!("MATMUL by seq_len (m):");
            for (m, count) in by_m_vec {
                let lm_count = lm_by_m.get(&m).copied().unwrap_or(0);
                let per_layer = (count as f64) / (layers as f64);
                let per_layer_no_lm = ((count - lm_count) as f64) / (layers as f64);
                eprintln!(
                    "  m={} => total={} per_layer={:.2} per_layer_no_lm={:.2}",
                    m, count, per_layer, per_layer_no_lm
                );
            }

            let mut by_kn_vec: Vec<((usize, usize), usize)> = by_kn.into_iter().collect();
            by_kn_vec.sort_by(|a, b| b.1.cmp(&a.1));
            eprintln!("MATMUL by (k x n):");
            for ((k, n), count) in by_kn_vec {
                let per_layer = count as f64 / layers as f64;
                eprintln!(
                    "  {} x {} => total={} per_layer={:.2}",
                    k, n, count, per_layer
                );
            }

            eprintln!("MATMUL sizes (m x k x n):");
            for (m, k, n, count) in mm_stats {
                eprintln!("  {} x {} x {} => {}", m, k, n, count);
            }
        }
    }

    Ok(())
}
