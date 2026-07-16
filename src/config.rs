//! Model configuration (Chapter 1 of `note.md`).
//!
//! `ModelConfig` is the single source of truth for the architecture: every
//! module reads tensor shapes from it. Presets for Llama 3 8B, GPT-2 small,
//! and a `tiny` config (used for fast, runnable demos and tests) are provided.

/// Hyperparameters for a decoder-only transformer model.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Vocabulary size (number of tokens in the tokenizer).
    pub vocab_size: usize,
    /// Number of layers (depth of the network).
    pub num_layers: usize,
    /// Hidden dimension (d_model).
    pub hidden_size: usize,
    /// Number of attention (query) heads.
    pub num_heads: usize,
    /// Number of KV heads (for GQA; equals num_heads for MHA).
    pub num_kv_heads: usize,
    /// Dimension of each attention head (d_k = d_v).
    pub head_dim: usize,
    /// SwiGLU intermediate (feed-forward) dimension.
    pub ffn_hidden_dim: usize,
    /// Maximum context length the model was trained on.
    pub max_context_length: usize,
    /// Base frequency for RoPE (e.g. 500_000 for Llama 3, 10_000 classic).
    pub rope_theta: f32,
    /// Epsilon for RMSNorm.
    pub rms_norm_eps: f32,
}

impl ModelConfig {
    /// Configuration matching Llama 3 8B.
    pub fn llama3_8b() -> Self {
        Self {
            vocab_size: 128_256,
            num_layers: 32,
            hidden_size: 4_096,
            num_heads: 32,
            num_kv_heads: 8, // GQA with factor 4
            head_dim: 128,
            ffn_hidden_dim: 14_336,
            max_context_length: 8_192,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// GPT-2 small (~124M params). Uses MHA (num_kv_heads == num_heads).
    pub fn gpt2_small() -> Self {
        Self {
            vocab_size: 50_257,
            num_layers: 12,
            hidden_size: 768,
            num_heads: 12,
            num_kv_heads: 12,
            head_dim: 64,
            ffn_hidden_dim: 3_072,
            max_context_length: 1_024,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// A tiny decoder-only model that actually runs fast on CPU with random
    /// weights. Keeps GQA (num_kv_heads < num_heads) so the full code path is
    /// exercised. This is the default preset for the runnable demo.
    ///
    /// `vocab_size` is 258 = 256 byte tokens + BOS + EOS, matching the
    /// byte-level `Tokenizer`, so every token id (including specials) indexes a
    /// valid embedding row.
    pub fn tiny() -> Self {
        Self {
            vocab_size: 258, // 256 bytes + BOS + EOS
            num_layers: 4,
            hidden_size: 128,
            num_heads: 8,
            num_kv_heads: 2, // GQA with factor 4
            head_dim: 16,    // 8 * 16 = 128 = hidden_size
            ffn_hidden_dim: 344,
            max_context_length: 512,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
        }
    }

    /// How many times each KV head is repeated to match the query heads (GQA).
    pub fn kv_repeat(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    /// Total number of parameters (excluding the KV cache), matching the
    /// book's `param_count`: tied-shape embedding + output projection plus
    /// per-layer attention and FFN weights (norm gammas omitted as negligible).
    pub fn param_count(&self) -> usize {
        let embedding = self.vocab_size * self.hidden_size;
        let output_proj = self.vocab_size * self.hidden_size;

        let per_layer = {
            let wq = self.hidden_size * self.num_heads * self.head_dim;
            let wk = self.hidden_size * self.num_kv_heads * self.head_dim;
            let wv = self.hidden_size * self.num_kv_heads * self.head_dim;
            let wo = self.num_heads * self.head_dim * self.hidden_size;
            let w1 = self.hidden_size * self.ffn_hidden_dim;
            let w3 = self.hidden_size * self.ffn_hidden_dim;
            let w2 = self.ffn_hidden_dim * self.hidden_size;
            wq + wk + wv + wo + w1 + w3 + w2
        };

        embedding + output_proj + self.num_layers * per_layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama3_8b_param_count_in_range() {
        let c = ModelConfig::llama3_8b();
        let p = c.param_count();
        assert!(p > 7_500_000_000, "got {p}");
        assert!(p < 8_500_000_000, "got {p}");
    }

    #[test]
    fn gqa_repeat_factor() {
        assert_eq!(ModelConfig::llama3_8b().kv_repeat(), 4);
        assert_eq!(ModelConfig::tiny().kv_repeat(), 4);
        assert_eq!(ModelConfig::gpt2_small().kv_repeat(), 1); // MHA
    }

    #[test]
    fn tiny_head_dims_consistent() {
        let c = ModelConfig::tiny();
        assert_eq!(c.num_heads * c.head_dim, c.hidden_size);
    }
}
