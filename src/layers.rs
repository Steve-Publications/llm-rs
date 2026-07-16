//! Core transformer building blocks (Chapters 1, 3, 4 of `note.md`):
//! RMSNorm, RoPE, the SwiGLU feed-forward network, and token sampling.

use crate::tensor::{silu, softmax_inplace, Matrix, Rng};

/// Root Mean Square Layer Normalization (Chapter 1/4).
///
/// `RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma`, applied per row (per
/// token) over the feature dimension. `gamma` is the learnable scale.
pub fn rms_norm(x: &Matrix, gamma: &[f32], eps: f32) -> Matrix {
    assert_eq!(gamma.len(), x.cols);
    let mut out = Matrix::zeros(x.rows, x.cols);
    for r in 0..x.rows {
        let row = x.row(r);
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / x.cols as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for c in 0..x.cols {
            out.set(r, c, row[c] * inv * gamma[c]);
        }
    }
    out
}

/// Rotary Position Embeddings (Chapter 3).
///
/// Applies a position-dependent rotation to each `(2k, 2k+1)` pair of a head's
/// dimensions. `head` is `[seq_len, head_dim]` for a single head; `positions`
/// gives the absolute position of each row (so decode with a KV cache can pass
/// the true sequence index). `theta` is the RoPE base frequency.
///
/// The rotation for pair `k` at position `m` is by angle `m * theta^(-2k/d)`.
/// The key property (verified in tests) is that `<rotate(q,m), rotate(k,n)>`
/// depends only on `m - n`.
pub fn apply_rope(head: &mut Matrix, positions: &[usize], theta: f32) {
    let d = head.cols;
    assert!(d % 2 == 0, "head_dim must be even for RoPE, got {d}");
    assert_eq!(positions.len(), head.rows);
    let half = d / 2;
    for r in 0..head.rows {
        let pos = positions[r] as f32;
        for k in 0..half {
            let freq = theta.powf(-2.0 * k as f32 / d as f32);
            let angle = pos * freq;
            let (sin, cos) = angle.sin_cos();
            let i_even = 2 * k;
            let i_odd = 2 * k + 1;
            let e = head.get(r, i_even);
            let o = head.get(r, i_odd);
            head.set(r, i_even, e * cos - o * sin);
            head.set(r, i_odd, e * sin + o * cos);
        }
    }
}

/// SwiGLU feed-forward network (Chapter 4).
///
/// `FFN(x) = W2 @ (SiLU(W1 @ x) * (W3 @ x))`.
/// Weights are stored `[out, in]`, so each projection is `x @ W^T`.
pub struct SwigluFfn {
    /// gate projection, `[ffn_hidden, d_model]`
    pub w1: Matrix,
    /// up projection, `[ffn_hidden, d_model]`
    pub w3: Matrix,
    /// down projection, `[d_model, ffn_hidden]`
    pub w2: Matrix,
}

impl SwigluFfn {
    pub fn forward(&self, x: &Matrix) -> Matrix {
        // gate = x @ W1^T ; up = x @ W3^T   -> [seq, ffn_hidden]
        let mut gate = x.matmul_transposed(&self.w1);
        let up = x.matmul_transposed(&self.w3);
        // SiLU(gate) * up, element-wise.
        for v in gate.data.iter_mut() {
            *v = silu(*v);
        }
        let gated = gate.mul(&up);
        // down = gated @ W2^T -> [seq, d_model]
        gated.matmul_transposed(&self.w2)
    }
}

/// Sampling strategy for the next token given logits (Chapter 4).
#[derive(Debug, Clone, Copy)]
pub enum Sampling {
    /// argmax — deterministic.
    Greedy,
    /// temperature + nucleus (top-p) sampling.
    TopP { temperature: f32, top_p: f32 },
}

/// Sample a token id from a logits row.
///
/// Mirrors the book's `sample_logits`: greedy when temperature is 0, otherwise
/// numerically-stable softmax over temperature-scaled logits, top-p filtering,
/// renormalization, then inverse-CDF sampling from the seeded RNG.
pub fn sample(logits: &[f32], strategy: Sampling, rng: &mut Rng) -> u32 {
    match strategy {
        Sampling::Greedy => argmax(logits),
        Sampling::TopP { temperature, top_p } => {
            if temperature <= 0.0 {
                return argmax(logits);
            }
            // Temperature-scaled probabilities.
            let mut probs: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();
            softmax_inplace(&mut probs);

            // Pair with ids and sort by probability descending.
            let mut idx: Vec<usize> = (0..probs.len()).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());

            // Top-p (nucleus): smallest prefix whose cumulative prob >= top_p.
            let mut cutoff = idx.len();
            if top_p > 0.0 && top_p < 1.0 {
                let mut cum = 0.0f32;
                for (rank, &i) in idx.iter().enumerate() {
                    cum += probs[i];
                    if cum >= top_p {
                        cutoff = rank + 1;
                        break;
                    }
                }
            }
            idx.truncate(cutoff);

            // Renormalize within the kept set.
            let total: f32 = idx.iter().map(|&i| probs[i]).sum();
            let target = rng.next_f32() * total;
            let mut cum = 0.0f32;
            for &i in &idx {
                cum += probs[i];
                if cum >= target {
                    return i as u32;
                }
            }
            *idx.last().unwrap() as u32
        }
    }
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_unit_scale_normalizes() {
        // With gamma=1 the row RMS becomes ~1.
        let x = Matrix::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]);
        let out = rms_norm(&x, &[1.0; 4], 1e-6);
        let ms: f32 = out.row(0).iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((ms - 1.0).abs() < 1e-4, "mean-square was {ms}");
    }

    #[test]
    fn rope_relative_distance_property() {
        // The book's key RoPE property: <rotate(q,m), rotate(k,n)> depends only
        // on m-n. We check <q@m, k@n> ~= <q@0, k@(n-m)> for several m,n.
        let theta = 10_000.0f32;
        let base_q = vec![0.3, -0.7, 0.5, 0.1, -0.2, 0.9, 0.4, -0.6];
        let base_k = vec![-0.1, 0.8, 0.2, -0.5, 0.6, -0.3, 0.7, 0.0];
        let d = base_q.len();

        let rotate = |v: &[f32], pos: usize| -> Vec<f32> {
            let mut m = Matrix::from_vec(1, d, v.to_vec());
            apply_rope(&mut m, &[pos], theta);
            m.data
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();

        for (m, n) in [(2usize, 5usize), (3, 7), (0, 4), (6, 6)] {
            let lhs = dot(&rotate(&base_q, m), &rotate(&base_k, n));
            let rhs = dot(&rotate(&base_q, 0), &rotate(&base_k, n.wrapping_sub(m)));
            // Only valid when n >= m (relative distance well-defined here).
            if n >= m {
                assert!((lhs - rhs).abs() < 1e-3, "m={m} n={n}: {lhs} vs {rhs}");
            }
        }
    }

    #[test]
    fn greedy_picks_max_logit() {
        let mut rng = Rng::new(0);
        let logits = vec![0.1, 5.0, -2.0, 3.0];
        assert_eq!(sample(&logits, Sampling::Greedy, &mut rng), 1);
    }

    #[test]
    fn topp_one_hot_is_deterministic() {
        // A logit vector dominated by one entry must sample that entry.
        let mut rng = Rng::new(42);
        let logits = vec![0.0, 100.0, 0.0];
        for _ in 0..20 {
            let t = sample(&logits, Sampling::TopP { temperature: 1.0, top_p: 0.9 }, &mut rng);
            assert_eq!(t, 1);
        }
    }
}
