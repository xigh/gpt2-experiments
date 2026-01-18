//! GPT-2 Tokenizer
//!
//! BPE tokenizer using HuggingFace tokenizer.json format

use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// GPT-2 BPE Tokenizer
pub struct Tokenizer {
    /// Token to ID
    token_to_id: HashMap<String, u32>,
    /// ID to token
    id_to_token: HashMap<u32, String>,
    /// Byte to unicode mapping
    byte_to_unicode: HashMap<u8, char>,
    /// Unicode to byte mapping
    unicode_to_byte: HashMap<char, u8>,
    /// BPE merge ranks
    bpe_ranks: HashMap<(String, String), u32>,
}

impl Tokenizer {
    /// Load tokenizer from model directory (tokenizer.json format)
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let tokenizer_path = model_dir.join("tokenizer.json");
        let content = fs::read_to_string(&tokenizer_path)?;
        let json: Value = serde_json::from_str(&content)?;

        // Extract vocab from model.vocab
        let vocab_obj = json.get("model")
            .and_then(|m| m.get("vocab"))
            .ok_or("Missing model.vocab in tokenizer.json")?;

        let mut token_to_id = HashMap::new();
        if let Value::Object(map) = vocab_obj {
            for (token, id) in map {
                if let Some(id_num) = id.as_u64() {
                    token_to_id.insert(token.clone(), id_num as u32);
                }
            }
        }

        // Reverse mapping
        let id_to_token: HashMap<u32, String> = token_to_id.iter()
            .map(|(k, v)| (*v, k.clone()))
            .collect();

        // Byte-to-unicode mapping
        let byte_to_unicode = create_byte_to_unicode();
        let unicode_to_byte: HashMap<char, u8> = byte_to_unicode.iter()
            .map(|(&b, &c)| (c, b))
            .collect();

        // Extract merges from model.merges
        let merges_arr = json.get("model")
            .and_then(|m| m.get("merges"))
            .ok_or("Missing model.merges in tokenizer.json")?;

        let mut bpe_ranks = HashMap::new();
        if let Value::Array(arr) = merges_arr {
            for (rank, merge) in arr.iter().enumerate() {
                if let Some(merge_str) = merge.as_str() {
                    if let Some((first, second)) = merge_str.split_once(' ') {
                        bpe_ranks.insert(
                            (first.to_string(), second.to_string()),
                            rank as u32
                        );
                    }
                }
            }
        }

        Ok(Self {
            token_to_id,
            id_to_token,
            byte_to_unicode,
            unicode_to_byte,
            bpe_ranks,
        })
    }

    /// Encode text to token IDs
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut tokens = Vec::new();
        let pre_tokens = self.pre_tokenize(text);

        for piece in pre_tokens {
            let piece_tokens = self.encode_piece(piece)?;
            tokens.extend(piece_tokens);
        }

        Ok(tokens)
    }

    /// Decode token IDs to text
    pub fn decode(&self, tokens: &[u32]) -> Result<String, Box<dyn std::error::Error>> {
        let mut bytes = Vec::new();

        for &token_id in tokens {
            if let Some(token_str) = self.id_to_token.get(&token_id) {
                for ch in token_str.chars() {
                    if let Some(&byte) = self.unicode_to_byte.get(&ch) {
                        bytes.push(byte);
                    }
                }
            }
        }

        Ok(String::from_utf8_lossy(&bytes).to_string())
    }

    fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut tokens = Vec::new();
        let mut pos = 0;

        while pos < text.len() {
            let remaining = &text[pos..];
            let len = self.match_next_token(remaining).unwrap_or(1);
            tokens.push(&text[pos..pos + len]);
            pos += len;
        }

        tokens
    }

    fn match_next_token(&self, text: &str) -> Option<usize> {
        // Contractions
        if text.starts_with('\'') {
            for (suffix, len) in [("re", 2), ("ve", 2), ("ll", 2), ("s", 1), ("t", 1), ("m", 1), ("d", 1)] {
                if text.len() > len && text[1..].to_lowercase().starts_with(suffix) {
                    return Some(1 + len);
                }
            }
        }

        // Space + word
        let mut chars = text.chars().peekable();
        if let Some(' ') = chars.next() {
            if chars.peek().map(|c| c.is_alphabetic()).unwrap_or(false) {
                let mut len = 1;
                for ch in chars {
                    if ch.is_alphabetic() {
                        len += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some(len);
            }
        }

        // Word only (at start)
        let mut chars = text.chars();
        if let Some(first) = chars.next() {
            if first.is_alphabetic() {
                let mut len = first.len_utf8();
                for ch in chars {
                    if ch.is_alphabetic() {
                        len += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some(len);
            }
        }

        None
    }

    fn encode_piece(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        if text.is_empty() {
            return Ok(vec![]);
        }

        // Convert to byte-level representation
        let byte_repr: String = text.bytes().map(|b| self.byte_to_unicode[&b]).collect();
        let mut symbols: Vec<String> = byte_repr.chars().map(|c| c.to_string()).collect();

        // BPE merging
        while symbols.len() > 1 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len() - 1 {
                let pair = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if best.map_or(true, |(_, br)| rank < br) {
                        best = Some((i, rank));
                    }
                }
            }

            let Some((idx, _)) = best else { break };

            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        // Convert to IDs
        let mut tokens = Vec::new();
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                tokens.push(id);
            }
        }

        Ok(tokens)
    }
}

fn create_byte_to_unicode() -> HashMap<u8, char> {
    let mut map = HashMap::new();
    let mut n = 0u32;

    for b in 0u8..=255 {
        let is_printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        if is_printable {
            map.insert(b, b as char);
        } else {
            map.insert(b, char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }

    map
}
