use crate::loader::load_gpt2_model;
use crate::model::GPT2Model;
use crate::tokenizer::GPT2Tokenizer;
use std::io::{self, Write};
use std::path::Path;
use tracing::{info, Level};

/// Text generator for GPT-2
pub struct TextGenerator {
    model: GPT2Model,
    tokenizer: GPT2Tokenizer,
}

impl TextGenerator {
    /// Create new text generator
    pub fn new(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let model = load_gpt2_model(model_dir)?;
        let tokenizer = GPT2Tokenizer::from_model_dir(model_dir)?;

        Ok(Self { model, tokenizer })
    }

    /// Generate text from a prompt
    pub fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        profile: bool,
    ) -> Result<String, Box<dyn std::error::Error>> {
        // Encode prompt
        let input_ids = self.tokenizer.encode(prompt)?;

        // Generate tokens
        let (generated_ids, durations) = if profile {
            let (ids, durations) = self.model.generate_with_callback_profile(
                &input_ids,
                max_new_tokens,
                |token_id, step| {
                    let token_text = self
                        .tokenizer
                        .decode(&[token_id])
                        .unwrap_or_else(|_| "<decode_error>".to_string());

                    if tracing::enabled!(Level::INFO) {
                        info!("token {}: {:?} (id {})", step, token_text, token_id);
                    } else {
                        print!("{token_text}");
                        io::stdout().flush().unwrap();
                    }
                    match token_text.as_str() {
                        "." | "!" | "?" => true,
                        _ => false,
                    }
                },
            )?;
            (ids, durations)
        } else {
            let ids = self.model.generate_with_callback(
                &input_ids,
                max_new_tokens,
                |token_id, step| {
                    let token_text = self
                        .tokenizer
                        .decode(&[token_id])
                        .unwrap_or_else(|_| "<decode_error>".to_string());

                    if tracing::enabled!(Level::INFO) {
                        info!("token {}: {:?} (id {})", step, token_text, token_id);
                    } else {
                        print!("{token_text}");
                        io::stdout().flush().unwrap();
                    }
                    match token_text.as_str() {
                        "." | "!" | "?" => true,
                        _ => false,
                    }
                },
            )?;
            (ids, Vec::new())
        };

        if profile {
            let input_len = input_ids.len();
            let output_len = generated_ids.len();
            let new_len = output_len.saturating_sub(input_len);
            eprintln!(
                "TOKENS input={} output={} new={}",
                input_len, output_len, new_len
            );
            let mut total_ns: u128 = 0;
            for (i, d) in durations.iter().enumerate() {
                total_ns += d.as_nanos();
                eprintln!(
                    "PROFILE token {}: {:.3} ms",
                    i + 1,
                    d.as_secs_f64() * 1000.0
                );
            }
            if !durations.is_empty() {
                let total_ms = (total_ns as f64) / 1_000_000.0;
                let avg_ms = total_ms / durations.len() as f64;
                eprintln!(
                    "PROFILE total_tokens={} total_ms={:.3} avg_ms={:.3}",
                    durations.len(),
                    total_ms,
                    avg_ms
                );
            }
        }

        // Decode all tokens (including input)
        let generated_text = self.tokenizer.decode(&generated_ids)?;

        Ok(generated_text)
    }

    pub fn num_layers(&self) -> usize {
        self.model.config.num_layers
    }
}
