//! Gradient container and the Adam optimizer.
//!
//! [`Grads`] mirrors a [`Transformer`]'s learnable parameters one-for-one, in
//! the same canonical order as [`Transformer::weight_matrices`] /
//! [`Transformer::norm_vectors`], so the backward pass in [`crate::train`] can
//! accumulate into it by index and the optimizer can walk model and gradients
//! together without any name lookups.
//!
//! Index layout (matches the model accessors exactly):
//! - weight matrices: `[tok_embeddings, output_proj, then per layer
//!   [wq, wk, wv, wo, w1, w3, w2]]`
//! - norm gammas: `[final_norm, then per layer [attn_norm, ffn_norm]]`

use crate::model::Transformer;
use crate::tensor::Matrix;

/// Fixed weight-matrix indices.
pub const W_TOK_EMB: usize = 0;
pub const W_OUT_PROJ: usize = 1;
/// Per-layer weight offsets, added to [`w_layer_base`].
pub const WQ: usize = 0;
pub const WK: usize = 1;
pub const WV: usize = 2;
pub const WO: usize = 3;
pub const W1: usize = 4;
pub const W3: usize = 5;
pub const W2: usize = 6;
/// Number of weight matrices per layer.
pub const PER_LAYER: usize = 7;

/// First weight-matrix index for layer `l`.
#[inline]
pub fn w_layer_base(l: usize) -> usize {
    2 + l * PER_LAYER
}

/// Fixed norm indices.
pub const N_FINAL: usize = 0;
/// Per-layer norm offsets, added to [`n_layer_base`].
pub const N_ATTN: usize = 0;
pub const N_FFN: usize = 1;

/// First norm index for layer `l`.
#[inline]
pub fn n_layer_base(l: usize) -> usize {
    1 + l * 2
}

/// Gradients for every learnable parameter, shaped like the model.
pub struct Grads {
    /// Grad per weight matrix, canonical order.
    pub weights: Vec<Matrix>,
    /// Grad per RMSNorm gamma, canonical order.
    pub norms: Vec<Vec<f32>>,
}

impl Grads {
    /// Zero-initialized gradients matching every parameter shape in `model`.
    pub fn zeros_like(model: &Transformer) -> Self {
        let weights = model
            .weight_matrices()
            .iter()
            .map(|m| Matrix::zeros(m.rows, m.cols))
            .collect();
        let norms = model.norm_vectors().iter().map(|n| vec![0.0f32; n.len()]).collect();
        Self { weights, norms }
    }

    /// Reset all gradients to zero (reuse buffers between steps).
    pub fn zero(&mut self) {
        for m in &mut self.weights {
            m.data.iter_mut().for_each(|v| *v = 0.0);
        }
        for n in &mut self.norms {
            n.iter_mut().for_each(|v| *v = 0.0);
        }
    }

    /// Global L2 norm over all gradient elements.
    pub fn global_norm(&self) -> f32 {
        let mut sq = 0.0f64;
        for m in &self.weights {
            for &v in &m.data {
                sq += (v as f64) * (v as f64);
            }
        }
        for n in &self.norms {
            for &v in n {
                sq += (v as f64) * (v as f64);
            }
        }
        sq.sqrt() as f32
    }
}

/// Adam optimizer with bias correction and global-norm gradient clipping.
///
/// Adam is chosen over SGD here because the tiny model trains in seconds and
/// Adam removes almost all learning-rate tuning — it adapts per-parameter step
/// sizes, which matters when embedding, attention, and FFN gradients live on
/// very different scales.
pub struct Adam {
    m_w: Vec<Matrix>,
    v_w: Vec<Matrix>,
    m_n: Vec<Vec<f32>>,
    v_n: Vec<Vec<f32>>,
    beta1: f32,
    beta2: f32,
    eps: f32,
    pub lr: f32,
    /// Clip gradients to this global L2 norm before the step (<= 0 disables).
    pub clip: f32,
    t: u64,
}

impl Adam {
    /// Standard Adam defaults with the given learning rate and grad clip.
    pub fn new(model: &Transformer, lr: f32, clip: f32) -> Self {
        let m_w: Vec<Matrix> =
            model.weight_matrices().iter().map(|m| Matrix::zeros(m.rows, m.cols)).collect();
        let v_w = m_w.clone();
        let m_n: Vec<Vec<f32>> =
            model.norm_vectors().iter().map(|n| vec![0.0f32; n.len()]).collect();
        let v_n = m_n.clone();
        Self {
            m_w,
            v_w,
            m_n,
            v_n,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            lr,
            clip,
            t: 0,
        }
    }

    /// Apply one Adam update to `model` using `grads`. Gradients are optionally
    /// scaled down first so their global norm does not exceed `self.clip`.
    pub fn step(&mut self, model: &mut Transformer, grads: &Grads) {
        self.t += 1;
        let t = self.t as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);

        // Global-norm gradient clipping.
        let mut scale = 1.0f32;
        if self.clip > 0.0 {
            let norm = grads.global_norm();
            if norm > self.clip {
                scale = self.clip / (norm + 1e-12);
            }
        }

        let (b1, b2, eps, lr) = (self.beta1, self.beta2, self.eps, self.lr);

        // Weight matrices.
        {
            let mut weights = model.weight_matrices_mut();
            for i in 0..weights.len() {
                let g = &grads.weights[i].data;
                let m = &mut self.m_w[i].data;
                let v = &mut self.v_w[i].data;
                let w = &mut weights[i].data;
                for j in 0..w.len() {
                    let grad = g[j] * scale;
                    m[j] = b1 * m[j] + (1.0 - b1) * grad;
                    v[j] = b2 * v[j] + (1.0 - b2) * grad * grad;
                    let mhat = m[j] / bc1;
                    let vhat = v[j] / bc2;
                    w[j] -= lr * mhat / (vhat.sqrt() + eps);
                }
            }
        }

        // RMSNorm gammas.
        {
            let mut norms = model.norm_vectors_mut();
            for i in 0..norms.len() {
                let g = &grads.norms[i];
                let m = &mut self.m_n[i];
                let v = &mut self.v_n[i];
                let n = &mut norms[i];
                for j in 0..n.len() {
                    let grad = g[j] * scale;
                    m[j] = b1 * m[j] + (1.0 - b1) * grad;
                    v[j] = b2 * v[j] + (1.0 - b2) * grad * grad;
                    let mhat = m[j] / bc1;
                    let vhat = v[j] / bc2;
                    n[j] -= lr * mhat / (vhat.sqrt() + eps);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn grads_shapes_match_model() {
        let model = Transformer::random(ModelConfig::tiny(), 1);
        let g = Grads::zeros_like(&model);
        assert_eq!(g.weights.len(), model.weight_matrices().len());
        assert_eq!(g.norms.len(), model.norm_vectors().len());
        for (gm, wm) in g.weights.iter().zip(model.weight_matrices()) {
            assert_eq!((gm.rows, gm.cols), (wm.rows, wm.cols));
        }
    }

    #[test]
    fn index_helpers_are_consistent() {
        let model = Transformer::random(ModelConfig::tiny(), 1);
        let n_layers = model.config.num_layers;
        // Last layer's w2 must be the final weight matrix.
        assert_eq!(w_layer_base(n_layers - 1) + W2, model.weight_matrices().len() - 1);
        // Last layer's ffn_norm must be the final gamma.
        assert_eq!(n_layer_base(n_layers - 1) + N_FFN, model.norm_vectors().len() - 1);
    }

    #[test]
    fn adam_step_moves_weights_downhill() {
        // Minimize f(w) = sum(w^2): grad = 2w, so weights should shrink.
        let mut model = Transformer::random(ModelConfig::tiny(), 2);
        let mut opt = Adam::new(&model, 1e-2, 1.0);
        let before: f32 = model.weight_matrices()[0].data.iter().map(|v| v * v).sum();
        for _ in 0..20 {
            let mut g = Grads::zeros_like(&model);
            for (gm, wm) in g.weights.iter_mut().zip(model.weight_matrices()) {
                for (gd, &wd) in gm.data.iter_mut().zip(&wm.data) {
                    *gd = 2.0 * wd;
                }
            }
            opt.step(&mut model, &g);
        }
        let after: f32 = model.weight_matrices()[0].data.iter().map(|v| v * v).sum();
        assert!(after < before, "sum of squares should shrink: {before} -> {after}");
    }
}
