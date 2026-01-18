use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// GPT-2 tokenizer implementation
pub struct GPT2Tokenizer {
    /// Token to ID mapping
    token_to_id: HashMap<String, u32>,
    /// ID to token mapping
    id_to_token: HashMap<u32, String>,
    /// Byte to unicode mapping (GPT-2 ByteLevel)
    byte_to_unicode: HashMap<u8, char>,
    /// Unicode to byte mapping (reverse)
    unicode_to_byte: HashMap<char, u8>,
    /// BPE merge ranks: (token1, token2) -> rank (lower = merge first)
    bpe_ranks: HashMap<(String, String), u32>,
}

impl GPT2Tokenizer {
    /// Create tokenizer from HuggingFace model directory
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        // Load vocab
        let vocab_path = model_dir.join("vocab.json");
        let vocab_content = fs::read_to_string(&vocab_path)?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_content)?;

        // Create reverse mapping
        let mut id_to_token = HashMap::new();
        for (token, id) in &vocab {
            id_to_token.insert(*id, token.clone());
        }

        // Initialize byte-to-unicode mapping (GPT-2 standard)
        let byte_to_unicode = Self::create_byte_to_unicode();
        let unicode_to_byte: HashMap<char, u8> =
            byte_to_unicode.iter().map(|(&b, &c)| (c, b)).collect();

        // Load BPE merges
        let merges_path = model_dir.join("merges.txt");
        let bpe_ranks = Self::load_merges(&merges_path)?;

        Ok(Self {
            token_to_id: vocab,
            id_to_token,
            byte_to_unicode,
            unicode_to_byte,
            bpe_ranks,
        })
    }

    /// Load BPE merges from merges.txt
    fn load_merges(
        path: &Path,
    ) -> Result<HashMap<(String, String), u32>, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(path)?;
        let mut ranks = HashMap::new();
        let mut rank = 0u32;

        for line in content.lines() {
            // Skip version header and empty lines
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            // Each line is "token1 token2" separated by a single space
            if let Some((first, second)) = line.split_once(' ') {
                ranks.insert((first.to_string(), second.to_string()), rank);
                rank += 1;
            }
        }

        Ok(ranks)
    }

    /// Create GPT-2 byte-to-unicode mapping
    fn create_byte_to_unicode() -> HashMap<u8, char> {
        let mut map = HashMap::new();
        let mut n = 0;

        for b in 0u8..=255 {
            // Printable ASCII and Latin-1 ranges
            let is_printable = matches!(b,
                b'!'..=b'~' |      // 33-126: printable ASCII
                0xA1..=0xAC |      // 161-172: Latin-1 printables
                0xAE..=0xFF        // 174-255: Latin-1 printables
            );

            if is_printable {
                map.insert(b, b as char);
            } else {
                // Non-printable bytes get shifted to Unicode range 256+
                map.insert(b, char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }

        map
    }

    /// Encode text to token IDs
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut tokens = Vec::new();

        // Pre-tokenize using GPT-2 pattern
        let pre_tokens = self.pre_tokenize(text);

        // Encode each piece
        for piece in pre_tokens {
            let piece_tokens = self.encode_piece(&piece)?;
            tokens.extend(piece_tokens);
        }

        Ok(tokens)
    }

    /// Pre-tokenize using GPT-2 pattern
    /// GPT-2 keeps leading spaces attached to words
    fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut tokens = Vec::new();
        let mut pos = 0;

        while pos < text.len() {
            let remaining = &text[pos..];
            let len = self
                .match_next_token(remaining)
                .unwrap_or_else(|| remaining.chars().next().unwrap().len_utf8());

            tokens.push(&text[pos..pos + len]);
            pos += len;
        }

        tokens
    }

    /// Match next token using GPT-2 patterns
    /// Key insight: spaces should be attached to the FOLLOWING word
    fn match_next_token(&self, text: &str) -> Option<usize> {
        // Try contractions first
        if let Some(len) = self.match_contraction(text) {
            return Some(len);
        }

        // Try space+word (GPT-2 style: space is part of the word token)
        if let Some(len) = self.match_space_word(text) {
            return Some(len);
        }

        // Try standalone word (at start of text)
        if let Some(len) = self.match_word_only(text) {
            return Some(len);
        }

        // Try numbers (with optional leading space)
        if let Some(len) = self.match_space_number(text) {
            return Some(len);
        }

        // Try space+punctuation
        if let Some(len) = self.match_space_punctuation(text) {
            return Some(len);
        }

        // Fallback: single character
        None
    }

    /// Match space followed by word (GPT-2 style)
    fn match_space_word(&self, text: &str) -> Option<usize> {
        let mut chars = text.chars().peekable();

        // Must start with space
        let first = chars.next()?;
        if first != ' ' {
            return None;
        }

        // Must be followed by a letter
        if !chars.peek().map(|c| c.is_alphabetic()).unwrap_or(false) {
            return None;
        }

        // Count space + all following letters
        let mut len = 1; // space
        for ch in chars {
            if ch.is_alphabetic() {
                len += ch.len_utf8();
            } else {
                break;
            }
        }

        Some(len)
    }

    /// Match word without leading space (for start of text)
    fn match_word_only(&self, text: &str) -> Option<usize> {
        let mut chars = text.chars();
        let first = chars.next()?;

        if !first.is_alphabetic() {
            return None;
        }

        let mut len = first.len_utf8();
        for ch in chars {
            if ch.is_alphabetic() {
                len += ch.len_utf8();
            } else {
                break;
            }
        }

        Some(len)
    }

    /// Match space followed by number
    fn match_space_number(&self, text: &str) -> Option<usize> {
        let mut chars = text.chars().peekable();
        let first = chars.next()?;

        let has_space = first == ' ';
        let start_len = if has_space {
            if !chars.peek().map(|c| c.is_numeric()).unwrap_or(false) {
                return None;
            }
            1
        } else if first.is_numeric() {
            first.len_utf8()
        } else {
            return None;
        };

        let mut len = start_len;
        for ch in chars {
            if ch.is_numeric() {
                len += ch.len_utf8();
            } else {
                break;
            }
        }

        Some(len)
    }

    /// Match space followed by punctuation or standalone punctuation
    fn match_space_punctuation(&self, text: &str) -> Option<usize> {
        let mut chars = text.chars();
        let first = chars.next()?;

        if first == ' ' {
            // Space + punctuation
            if let Some(next) = chars.next() {
                if !next.is_whitespace() && !next.is_alphabetic() && !next.is_numeric() {
                    return Some(1 + next.len_utf8());
                }
            }
            // Just space
            return Some(1);
        }

        // Standalone punctuation
        if !first.is_whitespace() && !first.is_alphabetic() && !first.is_numeric() {
            return Some(first.len_utf8());
        }

        None
    }

    /// Match English contractions
    fn match_contraction(&self, text: &str) -> Option<usize> {
        if !text.starts_with('\'') {
            return None;
        }

        let rest = &text[1..];
        let suffixes = [
            ("re", 2),
            ("ve", 2),
            ("ll", 2),
            ("s", 1),
            ("t", 1),
            ("m", 1),
            ("d", 1),
        ];

        for (suffix, len) in suffixes {
            if rest.len() >= len && rest[..len].eq_ignore_ascii_case(suffix) {
                return Some(1 + len);
            }
        }

        None
    }

    /// Encode a single pre-tokenized piece using BPE
    fn encode_piece(&self, text: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        if text.is_empty() {
            return Ok(vec![]);
        }

        // Apply ByteLevel encoding and split into individual characters
        let byte_representation: String = text.bytes().map(|b| self.byte_to_unicode[&b]).collect();
        let mut symbols: Vec<String> = byte_representation.chars().map(|c| c.to_string()).collect();

        // Apply BPE merges iteratively
        while symbols.len() > 1 {
            // Find the pair with the lowest rank (highest priority)
            let mut best_pair: Option<(usize, u32)> = None;
            for i in 0..symbols.len() - 1 {
                let pair = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if best_pair.map_or(true, |(_, best_rank)| rank < best_rank) {
                        best_pair = Some((i, rank));
                    }
                }
            }

            // If no mergeable pair found, we're done
            let Some((idx, _)) = best_pair else { break };

            // Merge the pair
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        // Convert symbols to token IDs
        let mut tokens = Vec::new();
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                tokens.push(id);
            } else {
                eprintln!("Warning: unknown token '{}' in piece '{}'", sym, text);
            }
        }

        Ok(tokens)
    }

    /// Decode token IDs back to text
    pub fn decode(&self, tokens: &[u32]) -> Result<String, Box<dyn std::error::Error>> {
        let mut result = String::new();
        let mut bytes = Vec::new();

        for &token_id in tokens {
            if let Some(token_str) = self.id_to_token.get(&token_id) {
                // Convert Unicode chars back to bytes
                for ch in token_str.chars() {
                    if let Some(&byte) = self.unicode_to_byte.get(&ch) {
                        bytes.push(byte);
                    } else {
                        // Flush accumulated bytes and add char directly
                        if !bytes.is_empty() {
                            result.push_str(&String::from_utf8_lossy(&bytes));
                            bytes.clear();
                        }
                        result.push(ch);
                    }
                }
            }
        }

        // Flush remaining bytes
        if !bytes.is_empty() {
            result.push_str(&String::from_utf8_lossy(&bytes));
        }

        Ok(result)
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.token_to_id.len()
    }

    /// Get BPE ranks count (for testing)
    #[cfg(test)]
    pub fn bpe_ranks_count(&self) -> usize {
        self.bpe_ranks.len()
    }

    /// Check if a BPE merge exists (for testing)
    #[cfg(test)]
    pub fn has_merge(&self, first: &str, second: &str) -> Option<u32> {
        self.bpe_ranks
            .get(&(first.to_string(), second.to_string()))
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get_tokenizer() -> GPT2Tokenizer {
        GPT2Tokenizer::from_model_dir(Path::new("rust-models/gpt2"))
            .expect("Failed to load tokenizer")
    }

    #[test]
    fn test_load_merges() {
        let tokenizer = get_tokenizer();
        // Should have ~50000 merges
        assert!(
            tokenizer.bpe_ranks_count() > 49000,
            "Expected >49000 merges, got {}",
            tokenizer.bpe_ranks_count()
        );
        // First merge should be ("Ġ", "t") with rank 0
        assert_eq!(tokenizer.has_merge("Ġ", "t"), Some(0));
    }

    #[test]
    fn test_encode_the() {
        let tokenizer = get_tokenizer();
        // "the" should be token 1169
        let ids = tokenizer.encode("the").unwrap();
        assert_eq!(ids, vec![1169], "Expected 'the' -> [1169], got {:?}", ids);
    }

    #[test]
    fn test_encode_space_the() {
        let tokenizer = get_tokenizer();
        // " the" (with space) should be token 262
        let ids = tokenizer.encode(" the").unwrap();
        assert_eq!(ids, vec![262], "Expected ' the' -> [262], got {:?}", ids);
    }

    #[test]
    fn test_encode_hello() {
        let tokenizer = get_tokenizer();
        // "Hello" should be token 15496
        let ids = tokenizer.encode("Hello").unwrap();
        assert_eq!(
            ids,
            vec![15496],
            "Expected 'Hello' -> [15496], got {:?}",
            ids
        );
    }

    #[test]
    fn test_roundtrip() {
        let tokenizer = get_tokenizer();
        let texts = ["Hello", "the", " the", "Once upon a time", "Hello, world!"];

        for text in texts {
            let ids = tokenizer.encode(text).unwrap();
            let decoded = tokenizer.decode(&ids).unwrap();
            assert_eq!(
                decoded, text,
                "Roundtrip failed for '{}': encoded {:?}, decoded '{}'",
                text, ids, decoded
            );
        }
    }

    #[test]
    fn test_encode_once_upon_a_time() {
        let tokenizer = get_tokenizer();
        // "Once upon a time" should be [7454, 2402, 257, 640]
        let ids = tokenizer.encode("Once upon a time").unwrap();
        assert_eq!(
            ids,
            vec![7454, 2402, 257, 640],
            "Expected [7454, 2402, 257, 640], got {:?}",
            ids
        );
    }
}
