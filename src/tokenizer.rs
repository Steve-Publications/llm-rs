//! Tokenization (Chapter 2 of `note.md`).
//!
//! The book wraps HuggingFace's `tokenizers` crate. Offline and dependency-free,
//! we implement a **byte-level tokenizer**: each of the 256 byte values is a
//! token, exactly like the base alphabet of a byte-level BPE before any merges
//! are learned. This gives a real, lossless encode/decode roundtrip for any
//! UTF-8 (or arbitrary bytes) input and pairs with the `tiny` model's
//! `vocab_size = 256`. Special tokens (BOS/EOS) live at IDs >= 256; callers
//! that use them must size the vocab accordingly.

/// A byte-level tokenizer with configurable special-token IDs.
pub struct Tokenizer {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    /// Number of ordinary (byte) tokens. Fixed at 256 for byte-level.
    byte_vocab: u32,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Byte-level tokenizer. BOS/EOS are placed just past the byte range so
    /// they never collide with real bytes.
    pub fn new() -> Self {
        Self { bos_token_id: 256, eos_token_id: 257, byte_vocab: 256 }
    }

    /// Encode text to token IDs. Prepends BOS when `add_bos` is set.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() + 1);
        if add_bos {
            out.push(self.bos_token_id);
        }
        out.extend(text.bytes().map(|b| b as u32));
        out
    }

    /// Decode token IDs back to a String. Byte tokens are reassembled and
    /// interpreted as UTF-8 (lossily, so partial multi-byte sequences degrade
    /// gracefully rather than panic). Special tokens are skipped when
    /// `skip_special_tokens` is set.
    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &t in tokens {
            if t < self.byte_vocab {
                bytes.push(t as u8);
            } else if !skip_special_tokens {
                // Represent unknown/special tokens explicitly when not skipping.
                let tag = if t == self.bos_token_id {
                    "<bos>".to_string()
                } else if t == self.eos_token_id {
                    "<eos>".to_string()
                } else {
                    format!("<{t}>")
                };
                bytes.extend(tag.as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Number of tokens `text` encodes to (without BOS).
    pub fn count_tokens(&self, text: &str) -> usize {
        text.len()
    }

    /// Total vocabulary size including special tokens.
    pub fn vocab_size(&self) -> usize {
        (self.byte_vocab + 2) as usize
    }
}

/// Assembles a chat prompt from a template (Chapter 2's `PromptAssembler`).
pub struct PromptAssembler {
    template: String,
}

impl PromptAssembler {
    /// Llama 3-style chat template.
    pub fn llama3() -> Self {
        Self {
            template: "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\
                       {system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\
                       {user_message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
                .to_string(),
        }
    }

    pub fn assemble(&self, system_prompt: &str, user_message: &str) -> String {
        self.template
            .replace("{system_prompt}", system_prompt)
            .replace("{user_message}", user_message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip() {
        let t = Tokenizer::new();
        let tokens = t.encode("Hello, world!", true);
        assert_eq!(tokens[0], t.bos_token_id);
        assert_eq!(tokens.len(), "Hello, world!".len() + 1);
        // Round-trips exactly when we skip the BOS special token.
        let decoded = t.decode(&tokens, true);
        assert_eq!(decoded, "Hello, world!");
    }

    #[test]
    fn utf8_roundtrip() {
        let t = Tokenizer::new();
        let s = "caf\u{e9} \u{2014} \u{1f980}"; // café — 🦀 (multi-byte)
        let tokens = t.encode(s, false);
        assert_eq!(t.decode(&tokens, true), s);
    }

    #[test]
    fn special_tokens_shown_when_not_skipped() {
        let t = Tokenizer::new();
        let tokens = t.encode("Hi", true);
        assert!(t.decode(&tokens, false).starts_with("<bos>"));
    }

    #[test]
    fn prompt_assembler_fills_placeholders() {
        let p = PromptAssembler::llama3();
        let out = p.assemble("be terse", "hello");
        assert!(out.contains("be terse"));
        assert!(out.contains("hello"));
        assert!(!out.contains("{system_prompt}"));
    }
}
