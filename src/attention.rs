//! Grouped-Query Attention with RoPE, causal masking, and KV caching
//! (Chapter 3 of `note.md`).
//!
//! Handles both phases of autoregressive inference with one code path:
//!   * **prefill** — a chunk of prompt tokens is processed together;
//!   * **decode** — a single new token is processed against the cache.
//! In both cases K and V for the incoming tokens are appended to the layer's
//! `KvCache`, then each query head attends over every cached position up to and
//! including its own (causal masking). KV heads are shared across query heads by
//! the GQA repeat factor.

use crate::config::ModelConfig;
use crate::kvcache::KvCache;
use crate::layers::apply_rope;
use crate::tensor::{softmax_inplace, Matrix};

/// A GQA attention layer's weights. All stored `[out, in]` (row-major),
/// projected via `x @ W^T`.
pub struct Attention {
    /// `[num_heads * head_dim, d_model]`
    pub wq: Matrix,
    /// `[num_kv_heads * head_dim, d_model]`
    pub wk: Matrix,
    /// `[num_kv_heads * head_dim, d_model]`
    pub wv: Matrix,
    /// `[d_model, num_heads * head_dim]`
    pub wo: Matrix,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
}

impl Attention {
    /// Forward pass over `x` = `[seq, d_model]`, with the incoming tokens
    /// occupying absolute positions `start_pos .. start_pos + seq`.
    ///
    /// Appends K/V to `cache` and returns `[seq, d_model]`.
    pub fn forward(&self, x: &Matrix, start_pos: usize, cache: &mut KvCache) -> Matrix {
        let seq = x.rows;
        let hd = self.head_dim;
        let q_dim = self.num_heads * hd;
        let kv_dim = self.num_kv_heads * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let repeat = self.num_heads / self.num_kv_heads;

        // Projections: Q [seq, q_dim], K/V [seq, kv_dim].
        let mut q = x.matmul_transposed(&self.wq);
        let mut k = x.matmul_transposed(&self.wk);
        let v = x.matmul_transposed(&self.wv);

        // Absolute positions of the incoming rows.
        let positions: Vec<usize> = (0..seq).map(|i| start_pos + i).collect();

        // Apply RoPE to each Q head and each K head independently.
        // We rotate by copying each head into a [seq, head_dim] view, rotating,
        // and writing back.
        rope_per_head(&mut q, self.num_heads, hd, &positions, self.rope_theta);
        rope_per_head(&mut k, self.num_kv_heads, hd, &positions, self.rope_theta);

        // Append the rotated K and raw V for each new token to the cache.
        for i in 0..seq {
            cache.append(&k.row(i)[..kv_dim], &v.row(i)[..kv_dim]);
        }

        // Attention output accumulator [seq, q_dim].
        let mut attn_out = Matrix::zeros(seq, q_dim);

        for i in 0..seq {
            let query_pos = start_pos + i;
            for h in 0..self.num_heads {
                let kv_head = h / repeat; // GQA: which KV head this query head uses
                let q_head = &q.row(i)[h * hd..(h + 1) * hd];

                // Scores over all cached positions t with cache index <= query_pos
                // (causal mask). Cache index equals absolute position here.
                let limit = query_pos + 1;
                let mut scores = vec![0.0f32; limit];
                for (t, s) in scores.iter_mut().enumerate().take(limit) {
                    let key = cache.key(t, kv_head);
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_head[d] * key[d];
                    }
                    *s = dot * scale;
                }
                softmax_inplace(&mut scores);

                // Weighted sum of values.
                let out_base = i * q_dim + h * hd;
                for (t, &w) in scores.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let val = cache.value(t, kv_head);
                    for d in 0..hd {
                        attn_out.data[out_base + d] += w * val[d];
                    }
                }
            }
        }

        // Output projection back to d_model.
        attn_out.matmul_transposed(&self.wo)
    }
}

/// Apply RoPE to every head of a `[seq, num_heads * head_dim]` projection.
fn rope_per_head(m: &mut Matrix, num_heads: usize, head_dim: usize, positions: &[usize], theta: f32) {
    let seq = m.rows;
    for h in 0..num_heads {
        // Extract this head into a contiguous [seq, head_dim] matrix.
        let mut head = Matrix::zeros(seq, head_dim);
        for i in 0..seq {
            let src = &m.row(i)[h * head_dim..(h + 1) * head_dim];
            head.data[i * head_dim..(i + 1) * head_dim].copy_from_slice(src);
        }
        apply_rope(&mut head, positions, theta);
        // Write back.
        for i in 0..seq {
            let dst_base = i * m.cols + h * head_dim;
            m.data[dst_base..dst_base + head_dim]
                .copy_from_slice(&head.row(i)[..head_dim]);
        }
    }
}

impl Attention {
    /// Convenience constructor used by the model loader.
    pub fn from_config(cfg: &ModelConfig, wq: Matrix, wk: Matrix, wv: Matrix, wo: Matrix) -> Self {
        Self {
            wq,
            wk,
            wv,
            wo,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Rng;

    fn tiny_attention(rng: &mut Rng) -> (Attention, ModelConfig) {
        let mut cfg = ModelConfig::tiny();
        cfg.num_layers = 1;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let attn = Attention::from_config(
            &cfg,
            Matrix::randn(q_dim, cfg.hidden_size, 0.05, rng),
            Matrix::randn(kv_dim, cfg.hidden_size, 0.05, rng),
            Matrix::randn(kv_dim, cfg.hidden_size, 0.05, rng),
            Matrix::randn(cfg.hidden_size, q_dim, 0.05, rng),
        );
        (attn, cfg)
    }

    #[test]
    fn output_shape_is_correct() {
        let mut rng = Rng::new(1);
        let (attn, cfg) = tiny_attention(&mut rng);
        let x = Matrix::randn(3, cfg.hidden_size, 0.1, &mut rng);
        let mut cache = KvCache::new(cfg.num_kv_heads, cfg.head_dim, cfg.max_context_length);
        let out = attn.forward(&x, 0, &mut cache);
        assert_eq!((out.rows, out.cols), (3, cfg.hidden_size));
        assert_eq!(cache.len, 3);
    }

    #[test]
    fn kv_cache_decode_matches_full_prefill() {
        // Correctness of caching: decoding token-by-token must give the same
        // output for each position as processing the whole sequence at once.
        let mut rng = Rng::new(7);
        let (attn, cfg) = tiny_attention(&mut rng);
        let seq = 5;
        let x = Matrix::randn(seq, cfg.hidden_size, 0.1, &mut rng);

        // Full prefill in one pass.
        let mut cache_full = KvCache::new(cfg.num_kv_heads, cfg.head_dim, cfg.max_context_length);
        let full = attn.forward(&x, 0, &mut cache_full);

        // Incremental decode, one row at a time.
        let mut cache_inc = KvCache::new(cfg.num_kv_heads, cfg.head_dim, cfg.max_context_length);
        for i in 0..seq {
            let row = Matrix::from_vec(1, cfg.hidden_size, x.row(i).to_vec());
            let out_i = attn.forward(&row, i, &mut cache_inc);
            for c in 0..cfg.hidden_size {
                let a = full.get(i, c);
                let b = out_i.get(0, c);
                assert!((a - b).abs() < 1e-4, "pos {i} col {c}: {a} vs {b}");
            }
        }
    }
}
