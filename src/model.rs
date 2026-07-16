//! The full decoder-only transformer and the autoregressive generation loop
//! (Chapter 4 of `note.md`).
//!
//! Assembles embedding -> N pre-norm blocks (RMSNorm -> GQA attention ->
//! residual -> RMSNorm -> SwiGLU FFN -> residual) -> final RMSNorm -> output
//! projection to vocab logits. Weights are synthesized deterministically from a
//! seed (`Transformer::random`) so the engine runs end-to-end without a model
//! download; the layout matches what a real safetensors loader would produce.

use crate::attention::Attention;
use crate::config::ModelConfig;
use crate::kvcache::KvCache;
use crate::layers::{rms_norm, sample, Sampling, SwigluFfn};
use crate::tensor::{Matrix, Rng};
use crate::tokenizer::Tokenizer;

/// One decoder block.
pub struct TransformerLayer {
    pub attn: Attention,
    pub ffn: SwigluFfn,
    /// RMSNorm gamma before attention.
    pub attn_norm: Vec<f32>,
    /// RMSNorm gamma before FFN.
    pub ffn_norm: Vec<f32>,
}

/// A complete decoder-only transformer.
pub struct Transformer {
    pub config: ModelConfig,
    /// `[vocab_size, hidden_size]` token embedding matrix.
    pub tok_embeddings: Matrix,
    /// `[vocab_size, hidden_size]` output projection.
    pub output_proj: Matrix,
    /// Final RMSNorm gamma.
    pub final_norm: Vec<f32>,
    pub layers: Vec<TransformerLayer>,
}

impl Transformer {
    /// Build a transformer with deterministic pseudo-random weights.
    ///
    /// Weight scales are kept small and roughly normalized per fan-in so that
    /// the forward pass stays numerically stable across many layers (no NaNs /
    /// blow-ups), which lets the untrained model still produce well-formed
    /// (if not meaningful) token distributions for the runnable demo.
    pub fn random(config: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let emb_scale = 1.0 / (h as f32).sqrt();

        let tok_embeddings = Matrix::randn(config.vocab_size, h, emb_scale, &mut rng);
        let output_proj = Matrix::randn(config.vocab_size, h, emb_scale, &mut rng);
        let final_norm = vec![1.0f32; h];

        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            let attn = Attention::from_config(
                &config,
                Matrix::randn(q_dim, h, 1.0 / (h as f32).sqrt(), &mut rng),
                Matrix::randn(kv_dim, h, 1.0 / (h as f32).sqrt(), &mut rng),
                Matrix::randn(kv_dim, h, 1.0 / (h as f32).sqrt(), &mut rng),
                Matrix::randn(h, q_dim, 1.0 / (q_dim as f32).sqrt(), &mut rng),
            );
            let ffn = SwigluFfn {
                w1: Matrix::randn(config.ffn_hidden_dim, h, 1.0 / (h as f32).sqrt(), &mut rng),
                w3: Matrix::randn(config.ffn_hidden_dim, h, 1.0 / (h as f32).sqrt(), &mut rng),
                w2: Matrix::randn(h, config.ffn_hidden_dim, 1.0 / (config.ffn_hidden_dim as f32).sqrt(), &mut rng),
            };
            layers.push(TransformerLayer {
                attn,
                ffn,
                attn_norm: vec![1.0f32; h],
                ffn_norm: vec![1.0f32; h],
            });
        }

        Self { config, tok_embeddings, output_proj, final_norm, layers }
    }

    /// Allocate a fresh per-layer KV cache set.
    pub fn new_kv_cache(&self) -> Vec<KvCache> {
        (0..self.config.num_layers)
            .map(|_| {
                KvCache::new(
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    self.config.max_context_length,
                )
            })
            .collect()
    }

    /// Embed a slice of token ids into `[seq, hidden_size]`.
    fn embed(&self, tokens: &[u32]) -> Matrix {
        let h = self.config.hidden_size;
        let mut x = Matrix::zeros(tokens.len(), h);
        for (i, &tok) in tokens.iter().enumerate() {
            let row = self.tok_embeddings.row(tok as usize);
            x.data[i * h..(i + 1) * h].copy_from_slice(row);
        }
        x
    }

    /// Forward pass over `tokens` beginning at absolute position `start_pos`.
    /// Returns logits `[seq, vocab_size]` and updates the KV cache in place.
    pub fn forward(&self, tokens: &[u32], start_pos: usize, kv: &mut [KvCache]) -> Matrix {
        let mut h = self.embed(tokens);

        for (idx, layer) in self.layers.iter().enumerate() {
            // Attention sub-layer (pre-norm + residual).
            let normed = rms_norm(&h, &layer.attn_norm, self.config.rms_norm_eps);
            let attn_out = layer.attn.forward(&normed, start_pos, &mut kv[idx]);
            h.add_assign(&attn_out);

            // FFN sub-layer (pre-norm + residual).
            let normed = rms_norm(&h, &layer.ffn_norm, self.config.rms_norm_eps);
            let ffn_out = layer.ffn.forward(&normed);
            h.add_assign(&ffn_out);
        }

        let h = rms_norm(&h, &self.final_norm, self.config.rms_norm_eps);
        // logits = h @ output_proj^T  -> [seq, vocab_size]
        h.matmul_transposed(&self.output_proj)
    }

    /// Logits for the final position only (what we sample from).
    pub fn last_logits(&self, tokens: &[u32], start_pos: usize, kv: &mut [KvCache]) -> Vec<f32> {
        let logits = self.forward(tokens, start_pos, kv);
        logits.row(logits.rows - 1).to_vec()
    }

    /// All weight matrices in a fixed, canonical order. Used by the gradient
    /// container, the optimizer, and (de)serialization so every consumer walks
    /// the parameters identically. Order: token embeddings, output projection,
    /// then per layer `[wq, wk, wv, wo, w1, w3, w2]`.
    pub fn weight_matrices(&self) -> Vec<&Matrix> {
        let mut out = vec![&self.tok_embeddings, &self.output_proj];
        for l in &self.layers {
            out.push(&l.attn.wq);
            out.push(&l.attn.wk);
            out.push(&l.attn.wv);
            out.push(&l.attn.wo);
            out.push(&l.ffn.w1);
            out.push(&l.ffn.w3);
            out.push(&l.ffn.w2);
        }
        out
    }

    /// Mutable view of [`Self::weight_matrices`], same order.
    pub fn weight_matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut out = vec![&mut self.tok_embeddings, &mut self.output_proj];
        for l in &mut self.layers {
            out.push(&mut l.attn.wq);
            out.push(&mut l.attn.wk);
            out.push(&mut l.attn.wv);
            out.push(&mut l.attn.wo);
            out.push(&mut l.ffn.w1);
            out.push(&mut l.ffn.w3);
            out.push(&mut l.ffn.w2);
        }
        out
    }

    /// All RMSNorm gamma vectors in canonical order: final norm, then per layer
    /// `[attn_norm, ffn_norm]`.
    pub fn norm_vectors(&self) -> Vec<&Vec<f32>> {
        let mut out = vec![&self.final_norm];
        for l in &self.layers {
            out.push(&l.attn_norm);
            out.push(&l.ffn_norm);
        }
        out
    }

    /// Mutable view of [`Self::norm_vectors`], same order.
    pub fn norm_vectors_mut(&mut self) -> Vec<&mut Vec<f32>> {
        let mut out = vec![&mut self.final_norm];
        for l in &mut self.layers {
            out.push(&mut l.attn_norm);
            out.push(&mut l.ffn_norm);
        }
        out
    }
}

/// Result of a generation run.
pub struct GenerationOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// Autoregressive generation (Chapter 4's `generate`): tokenize, prefill the
/// prompt in one pass, then decode one token at a time until `max_tokens` or an
/// EOS token. `seed` drives sampling reproducibly.
pub fn generate(
    model: &Transformer,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
    strategy: Sampling,
    seed: u64,
) -> GenerationOutput {
    let mut rng = Rng::new(seed);
    let prompt_tokens = tokenizer.encode(prompt, true);
    let mut kv = model.new_kv_cache();

    // Prefill: process the whole prompt; sample the token that follows it.
    let logits = model.last_logits(&prompt_tokens, 0, &mut kv);
    let mut next = sample(&logits, strategy, &mut rng);

    let mut generated = Vec::with_capacity(max_tokens);
    let mut pos = prompt_tokens.len();

    for _ in 0..max_tokens {
        if next == tokenizer.eos_token_id {
            break;
        }
        generated.push(next);
        // Decode: single-token forward against the growing cache.
        let logits = model.last_logits(&[next], pos, &mut kv);
        next = sample(&logits, strategy, &mut rng);
        pos += 1;
        if pos >= model.config.max_context_length {
            break;
        }
    }

    GenerationOutput {
        text: tokenizer.decode(&generated, true),
        prompt_tokens: prompt_tokens.len(),
        generated_tokens: generated.len(),
        tokens: generated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_produces_vocab_logits() {
        let cfg = ModelConfig::tiny();
        let model = Transformer::random(cfg.clone(), 1);
        let mut kv = model.new_kv_cache();
        let logits = model.forward(&[1, 2, 3, 4], 0, &mut kv);
        assert_eq!((logits.rows, logits.cols), (4, cfg.vocab_size));
        assert!(logits.data.iter().all(|v| v.is_finite()), "logits must be finite");
    }

    #[test]
    fn greedy_generation_is_deterministic() {
        let model = Transformer::random(ModelConfig::tiny(), 123);
        let tok = Tokenizer::new();
        let a = generate(&model, &tok, "hello", 16, Sampling::Greedy, 0);
        let b = generate(&model, &tok, "hello", 16, Sampling::Greedy, 0);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.prompt_tokens, "hello".len() + 1); // +1 BOS
    }

    #[test]
    fn generation_respects_max_tokens() {
        let model = Transformer::random(ModelConfig::tiny(), 5);
        let tok = Tokenizer::new();
        let out = generate(
            &model,
            &tok,
            "abc",
            8,
            Sampling::TopP { temperature: 0.8, top_p: 0.9 },
            99,
        );
        assert!(out.generated_tokens <= 8);
    }

    #[test]
    fn decode_path_matches_prefill_last_logits() {
        // End-to-end: the logits obtained by prefilling [t0..t3] then decoding
        // t4 must equal the logits from prefilling [t0..t4] at position 4.
        let model = Transformer::random(ModelConfig::tiny(), 77);
        let seq = [3u32, 9, 21, 200, 5];

        // Path A: prefill first 4, decode the 5th.
        let mut kv_a = model.new_kv_cache();
        let _ = model.forward(&seq[..4], 0, &mut kv_a);
        let dec = model.last_logits(&seq[4..5], 4, &mut kv_a);

        // Path B: prefill all 5 in one pass, take last position's logits.
        let mut kv_b = model.new_kv_cache();
        let full = model.forward(&seq, 0, &mut kv_b);
        let pre = full.row(4).to_vec();

        for (i, (a, b)) in dec.iter().zip(&pre).enumerate() {
            assert!((a - b).abs() < 1e-3, "logit {i}: {a} vs {b}");
        }
    }
}
