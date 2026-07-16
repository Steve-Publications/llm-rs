//! Training: cached forward pass, manual backward pass, and the train loop.
//!
//! The inference `Transformer::forward` ([`crate::model`]) discards
//! intermediates and uses a KV cache. Training instead does a full-sequence,
//! causal forward that **caches every activation** the backward pass needs,
//! then backpropagates cross-entropy loss through every op by hand (pure std,
//! no autograd) and updates weights with [`Adam`](crate::grads::Adam).
//!
//! Every gradient here is verified against finite differences in the tests —
//! that numerical gradient check is the correctness guarantee for the whole
//! backward pass, in the same spirit as the KV-cache-equivalence test guards
//! inference.

use crate::grads::{self, Adam, Grads};
use crate::model::Transformer;
use crate::tensor::{silu, softmax_inplace, Matrix, Rng};
use crate::tokenizer::Tokenizer;

/// Activations cached during the training forward pass of one layer.
struct LayerCache {
    /// Residual stream entering the layer, `[seq, hidden]`.
    h_in: Matrix,
    /// Per-row inverse RMS from the attention norm.
    attn_inv: Vec<f32>,
    /// RMSNorm output fed into attention, `[seq, hidden]`.
    normed_attn: Matrix,
    /// Q/K after RoPE, and V (no RoPE).
    q_rot: Matrix,
    k_rot: Matrix,
    v: Matrix,
    /// Per query-head softmax weights, each `[seq, seq]` (lower-triangular).
    probs: Vec<Matrix>,
    /// Concatenated per-head attention output before `wo`, `[seq, q_dim]`.
    attn_concat: Matrix,
    /// Residual stream after the attention block, `[seq, hidden]`.
    h_mid: Matrix,
    /// Per-row inverse RMS from the FFN norm.
    ffn_inv: Vec<f32>,
    /// RMSNorm output fed into the FFN, `[seq, hidden]`.
    normed_ffn: Matrix,
    /// SwiGLU gate and up projections, `[seq, ffn_hidden]`.
    gate: Matrix,
    up: Matrix,
}

/// All activations from a full training forward pass.
pub struct Cache {
    tokens: Vec<u32>,
    positions: Vec<usize>,
    layers: Vec<LayerCache>,
    /// Residual stream before the final norm.
    h_final: Matrix,
    final_inv: Vec<f32>,
    /// Final-norm output; the input to the output projection, `[seq, hidden]`.
    hf: Matrix,
    /// Output logits, `[seq, vocab]`.
    pub logits: Matrix,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// RMSNorm forward that also returns the per-row inverse RMS (needed for the
/// backward pass). Mirrors [`crate::layers::rms_norm`].
fn rms_norm_fwd(x: &Matrix, gamma: &[f32], eps: f32) -> (Matrix, Vec<f32>) {
    let mut out = Matrix::zeros(x.rows, x.cols);
    let mut inv = vec![0.0f32; x.rows];
    for r in 0..x.rows {
        let row = x.row(r);
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / x.cols as f32;
        let i = 1.0 / (mean_sq + eps).sqrt();
        inv[r] = i;
        for c in 0..x.cols {
            out.set(r, c, row[c] * i * gamma[c]);
        }
    }
    (out, inv)
}

/// RMSNorm backward. Returns `(dx, dgamma)`.
///
/// With `y_c = gamma_c * inv * x_c` and `inv = (mean(x^2)+eps)^-1/2`:
/// `dgamma_c = sum_rows dy_c * inv * x_c`, and with the coupling term
/// `c = sum_c dy_c * gamma_c * x_c`,
/// `dx_j = inv*gamma_j*dy_j - (inv^3 * x_j / d) * c`.
fn rms_norm_bwd(dy: &Matrix, x: &Matrix, gamma: &[f32], inv: &[f32]) -> (Matrix, Vec<f32>) {
    let d = x.cols;
    let mut dx = Matrix::zeros(x.rows, x.cols);
    let mut dgamma = vec![0.0f32; d];
    for r in 0..x.rows {
        let invr = inv[r];
        let xr = x.row(r);
        let dyr = dy.row(r);
        let mut coup = 0.0f32;
        for c in 0..d {
            coup += dyr[c] * gamma[c] * xr[c];
        }
        let k = invr * invr * invr / d as f32 * coup;
        for j in 0..d {
            dx.set(r, j, invr * gamma[j] * dyr[j] - k * xr[j]);
            dgamma[j] += dyr[j] * invr * xr[j];
        }
    }
    (dx, dgamma)
}

/// Apply RoPE per head. `transpose = true` applies the transpose (inverse)
/// rotation used by the backward pass. Forward rotation of a `(2k,2k+1)` pair
/// by angle `a` is `e' = e c - o s ; o' = e s + o c`; the transpose is
/// `e = e' c + o' s ; o = -e' s + o' c` (rotation by `-a`).
fn rope_per_head(
    m: &mut Matrix,
    num_heads: usize,
    head_dim: usize,
    positions: &[usize],
    theta: f32,
    transpose: bool,
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        for r in 0..m.rows {
            let pos = positions[r] as f32;
            let base = h * head_dim;
            for k in 0..half {
                let freq = theta.powf(-2.0 * k as f32 / head_dim as f32);
                let angle = pos * freq;
                let (sin, cos) = angle.sin_cos();
                let ie = base + 2 * k;
                let io = base + 2 * k + 1;
                let e = m.data[r * m.cols + ie];
                let o = m.data[r * m.cols + io];
                let (ne, no) = if transpose {
                    (e * cos + o * sin, -e * sin + o * cos)
                } else {
                    (e * cos - o * sin, e * sin + o * cos)
                };
                m.data[r * m.cols + ie] = ne;
                m.data[r * m.cols + io] = no;
            }
        }
    }
}

/// `dx = dout @ W` for a linear layer `out = x @ W^T`.
#[inline]
fn linear_dx(dout: &Matrix, w: &Matrix) -> Matrix {
    dout.matmul(w)
}

/// `dW = dout^T @ x` for a linear layer `out = x @ W^T`.
/// `dout` is `[n, out]`, `x` is `[n, in]`, result is `[out, in]`.
fn grad_weight(dout: &Matrix, x: &Matrix) -> Matrix {
    let n = dout.rows;
    let out = dout.cols;
    let inn = x.cols;
    let mut dw = Matrix::zeros(out, inn);
    for r in 0..n {
        let do_row = dout.row(r);
        let x_row = x.row(r);
        for o in 0..out {
            let g = do_row[o];
            if g == 0.0 {
                continue;
            }
            let base = o * inn;
            for i in 0..inn {
                dw.data[base + i] += g * x_row[i];
            }
        }
    }
    dw
}

/// Full-sequence causal forward pass, caching activations for backward.
pub fn forward_train(model: &Transformer, tokens: &[u32]) -> Cache {
    let cfg = &model.config;
    let seq = tokens.len();
    let hd = cfg.head_dim;
    let q_dim = cfg.num_heads * hd;
    let kv_dim = cfg.num_kv_heads * hd;
    let repeat = cfg.num_heads / cfg.num_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let positions: Vec<usize> = (0..seq).collect();

    // Embedding lookup.
    let mut h = Matrix::zeros(seq, cfg.hidden_size);
    for (i, &tok) in tokens.iter().enumerate() {
        let row = model.tok_embeddings.row(tok as usize);
        h.data[i * cfg.hidden_size..(i + 1) * cfg.hidden_size].copy_from_slice(row);
    }

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for layer in &model.layers {
        let h_in = h.clone();

        // --- attention block ---
        let (normed_attn, attn_inv) = rms_norm_fwd(&h, &layer.attn_norm, cfg.rms_norm_eps);
        let mut q_rot = normed_attn.matmul_transposed(&layer.attn.wq);
        let mut k_rot = normed_attn.matmul_transposed(&layer.attn.wk);
        let v = normed_attn.matmul_transposed(&layer.attn.wv);
        rope_per_head(&mut q_rot, cfg.num_heads, hd, &positions, cfg.rope_theta, false);
        rope_per_head(&mut k_rot, cfg.num_kv_heads, hd, &positions, cfg.rope_theta, false);

        let mut attn_concat = Matrix::zeros(seq, q_dim);
        let mut probs = Vec::with_capacity(cfg.num_heads);
        for hh in 0..cfg.num_heads {
            let kvh = hh / repeat;
            let mut probs_h = Matrix::zeros(seq, seq);
            for i in 0..seq {
                let mut scores = vec![0.0f32; i + 1];
                for (t, s) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_rot.get(i, hh * hd + d) * k_rot.get(t, kvh * hd + d);
                    }
                    *s = dot * scale;
                }
                softmax_inplace(&mut scores);
                for (t, &p) in scores.iter().enumerate() {
                    probs_h.set(i, t, p);
                    for d in 0..hd {
                        let cur = attn_concat.get(i, hh * hd + d);
                        attn_concat.set(i, hh * hd + d, cur + p * v.get(t, kvh * hd + d));
                    }
                }
            }
            probs.push(probs_h);
        }
        let attn_out = attn_concat.matmul_transposed(&layer.attn.wo);
        h.add_assign(&attn_out);
        let h_mid = h.clone();

        // --- FFN block ---
        let (normed_ffn, ffn_inv) = rms_norm_fwd(&h, &layer.ffn_norm, cfg.rms_norm_eps);
        let gate = normed_ffn.matmul_transposed(&layer.ffn.w1);
        let up = normed_ffn.matmul_transposed(&layer.ffn.w3);
        let mut gated = Matrix::zeros(seq, cfg.ffn_hidden_dim);
        for j in 0..gated.data.len() {
            gated.data[j] = silu(gate.data[j]) * up.data[j];
        }
        let ffn_out = gated.matmul_transposed(&layer.ffn.w2);
        h.add_assign(&ffn_out);

        layers.push(LayerCache {
            h_in,
            attn_inv,
            normed_attn,
            q_rot,
            k_rot,
            v,
            probs,
            attn_concat,
            h_mid,
            ffn_inv,
            normed_ffn,
            gate,
            up,
        });

        let _ = kv_dim; // documented dim; heads sliced directly above
    }

    // Final norm + output projection.
    let h_final = h.clone();
    let (hf, final_inv) = rms_norm_fwd(&h, &model.final_norm, cfg.rms_norm_eps);
    let logits = hf.matmul_transposed(&model.output_proj);

    Cache { tokens: tokens.to_vec(), positions, layers, h_final, final_inv, hf, logits }
}

/// Mean cross-entropy over all positions and the gradient w.r.t. logits.
/// `dlogits[i] = (softmax(logits[i]) - onehot(target[i])) / seq`.
pub fn loss_and_dlogits(logits: &Matrix, targets: &[u32]) -> (f32, Matrix) {
    let seq = logits.rows;
    let vocab = logits.cols;
    let mut dlogits = Matrix::zeros(seq, vocab);
    let mut loss = 0.0f32;
    for i in 0..seq {
        let mut p = logits.row(i).to_vec();
        softmax_inplace(&mut p);
        let tgt = targets[i] as usize;
        loss += -(p[tgt].max(1e-12)).ln();
        for c in 0..vocab {
            let onehot = if c == tgt { 1.0 } else { 0.0 };
            dlogits.set(i, c, (p[c] - onehot) / seq as f32);
        }
    }
    (loss / seq as f32, dlogits)
}

/// Backpropagate `dlogits` through the cached forward pass, accumulating into
/// `grads`. `grads` is expected to be zeroed by the caller.
pub fn backward(model: &Transformer, cache: &Cache, dlogits: &Matrix, grads: &mut Grads) {
    let cfg = &model.config;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_heads * hd;
    let kv_dim = cfg.num_kv_heads * hd;
    let repeat = cfg.num_heads / cfg.num_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let seq = cache.tokens.len();

    // Output projection: logits = hf @ output_proj^T.
    grads.weights[grads::W_OUT_PROJ].add_assign(&grad_weight(dlogits, &cache.hf));
    let dhf = linear_dx(dlogits, &model.output_proj);

    // Final RMSNorm.
    let (mut dh, dg_final) = rms_norm_bwd(&dhf, &cache.h_final, &model.final_norm, &cache.final_inv);
    add_into_norm(&mut grads.norms[grads::N_FINAL], &dg_final);

    // Layers, in reverse.
    for l in (0..cfg.num_layers).rev() {
        let layer = &model.layers[l];
        let lc = &cache.layers[l];
        let wbase = grads::w_layer_base(l);
        let nbase = grads::n_layer_base(l);

        // --- FFN block: h_out = h_mid + ffn_out ---
        let d_ffn_out = dh.clone(); // gradient to the FFN branch (identity keeps dh for h_mid)

        // Recompute gated = silu(gate) * up.
        let mut gated = Matrix::zeros(seq, cfg.ffn_hidden_dim);
        for j in 0..gated.data.len() {
            gated.data[j] = silu(lc.gate.data[j]) * lc.up.data[j];
        }
        grads.weights[wbase + grads::W2].add_assign(&grad_weight(&d_ffn_out, &gated));
        let dgated = linear_dx(&d_ffn_out, &layer.ffn.w2); // [seq, ffn_hidden]

        // gated = silu(gate) * up  ->  dsg, dup, then dgate via silu'.
        let mut dgate = Matrix::zeros(seq, cfg.ffn_hidden_dim);
        let mut dup = Matrix::zeros(seq, cfg.ffn_hidden_dim);
        for j in 0..dgated.data.len() {
            let g = lc.gate.data[j];
            let sig = sigmoid(g);
            let sg = g * sig; // silu(g)
            let dprime = sig * (1.0 + g * (1.0 - sig)); // silu'(g)
            dup.data[j] = dgated.data[j] * sg;
            dgate.data[j] = dgated.data[j] * lc.up.data[j] * dprime;
        }
        grads.weights[wbase + grads::W1].add_assign(&grad_weight(&dgate, &lc.normed_ffn));
        grads.weights[wbase + grads::W3].add_assign(&grad_weight(&dup, &lc.normed_ffn));
        let mut d_normed_ffn = linear_dx(&dgate, &layer.ffn.w1);
        d_normed_ffn.add_assign(&linear_dx(&dup, &layer.ffn.w3));

        // FFN RMSNorm (input was h_mid). Add its dx onto the residual dh.
        let (dx_ffn, dg_ffn) = rms_norm_bwd(&d_normed_ffn, &lc.h_mid, &layer.ffn_norm, &lc.ffn_inv);
        add_into_norm(&mut grads.norms[nbase + grads::N_FFN], &dg_ffn);
        dh.add_assign(&dx_ffn);

        // --- attention block: h_mid = h_in + attn_out ---
        let d_attn_out = dh.clone();

        // wo: attn_out = attn_concat @ wo^T.
        grads.weights[wbase + grads::WO].add_assign(&grad_weight(&d_attn_out, &lc.attn_concat));
        let d_attn_concat = linear_dx(&d_attn_out, &layer.attn.wo); // [seq, q_dim]

        // Per-head: through weighted sum of V and the softmax, to Q/K/V (rotated).
        let mut d_q_rot = Matrix::zeros(seq, q_dim);
        let mut d_k_rot = Matrix::zeros(seq, kv_dim);
        let mut d_v = Matrix::zeros(seq, kv_dim);
        for hh in 0..cfg.num_heads {
            let kvh = hh / repeat;
            let probs_h = &lc.probs[hh];
            for i in 0..seq {
                // d_ctx = slice of d_attn_concat for this head.
                // d_probs[t] = sum_d d_ctx[d] * v[t]; d_v[t] += probs[i,t]*d_ctx[d].
                let mut d_probs = vec![0.0f32; i + 1];
                for t in 0..=i {
                    let p = probs_h.get(i, t);
                    let mut dp = 0.0f32;
                    for d in 0..hd {
                        let dctx = d_attn_concat.get(i, hh * hd + d);
                        dp += dctx * lc.v.get(t, kvh * hd + d);
                        let cur = d_v.get(t, kvh * hd + d);
                        d_v.set(t, kvh * hd + d, cur + p * dctx);
                    }
                    d_probs[t] = dp;
                }
                // Softmax backward: d_scores[t] = p[t]*(d_probs[t] - sum_t' d_probs[t']*p[t']).
                let mut dot = 0.0f32;
                for t in 0..=i {
                    dot += d_probs[t] * probs_h.get(i, t);
                }
                // scores[i,t] = scale * (q_rot[i]·k_rot[t]).
                for t in 0..=i {
                    let ds = probs_h.get(i, t) * (d_probs[t] - dot) * scale;
                    for d in 0..hd {
                        let qv = lc.q_rot.get(i, hh * hd + d);
                        let kv = lc.k_rot.get(t, kvh * hd + d);
                        let cq = d_q_rot.get(i, hh * hd + d);
                        d_q_rot.set(i, hh * hd + d, cq + ds * kv);
                        let ck = d_k_rot.get(t, kvh * hd + d);
                        d_k_rot.set(t, kvh * hd + d, ck + ds * qv);
                    }
                }
            }
        }

        // RoPE backward (transpose rotation) on Q and K.
        rope_per_head(&mut d_q_rot, cfg.num_heads, hd, &cache.positions, cfg.rope_theta, true);
        rope_per_head(&mut d_k_rot, cfg.num_kv_heads, hd, &cache.positions, cfg.rope_theta, true);

        // Q/K/V weight grads and gradient back to normed_attn.
        grads.weights[wbase + grads::WQ].add_assign(&grad_weight(&d_q_rot, &lc.normed_attn));
        grads.weights[wbase + grads::WK].add_assign(&grad_weight(&d_k_rot, &lc.normed_attn));
        grads.weights[wbase + grads::WV].add_assign(&grad_weight(&d_v, &lc.normed_attn));
        let mut d_normed_attn = linear_dx(&d_q_rot, &layer.attn.wq);
        d_normed_attn.add_assign(&linear_dx(&d_k_rot, &layer.attn.wk));
        d_normed_attn.add_assign(&linear_dx(&d_v, &layer.attn.wv));

        // Attention RMSNorm (input was h_in). Add its dx onto the residual dh.
        let (dx_attn, dg_attn) =
            rms_norm_bwd(&d_normed_attn, &lc.h_in, &layer.attn_norm, &lc.attn_inv);
        add_into_norm(&mut grads.norms[nbase + grads::N_ATTN], &dg_attn);
        dh.add_assign(&dx_attn);
    }

    // Embedding backward: scatter-add residual grad into the token rows.
    let h = cfg.hidden_size;
    let emb = &mut grads.weights[grads::W_TOK_EMB].data;
    for (i, &tok) in cache.tokens.iter().enumerate() {
        let base = tok as usize * h;
        let dh_row = &dh.data[i * h..(i + 1) * h];
        for c in 0..h {
            emb[base + c] += dh_row[c];
        }
    }
}

#[inline]
fn add_into_norm(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// One optimization step over a single token window. Returns the loss.
pub fn train_step(
    model: &mut Transformer,
    opt: &mut Adam,
    grads: &mut Grads,
    input: &[u32],
    targets: &[u32],
) -> f32 {
    grads.zero();
    let cache = forward_train(model, input);
    let (loss, dlogits) = loss_and_dlogits(&cache.logits, targets);
    backward(model, &cache, &dlogits, grads);
    opt.step(model, grads);
    loss
}

/// Configuration for a training run.
pub struct TrainConfig {
    pub steps: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub seed: u64,
    /// Print a loss line every `log_every` steps.
    pub log_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self { steps: 4000, seq_len: 48, lr: 1e-3, seed: 1, log_every: 200 }
    }
}

/// Train `model` on a byte corpus, sampling random fixed-length windows with
/// teacher forcing. Prints loss periodically. Returns the final logged loss.
pub fn train(model: &mut Transformer, corpus: &str, cfg: &TrainConfig) -> f32 {
    let tok = Tokenizer::new();
    // Encode corpus as a flat byte-token stream (no BOS between windows).
    let data: Vec<u32> = tok.encode(corpus, false);
    assert!(
        data.len() > cfg.seq_len + 1,
        "corpus too small ({}) for seq_len {}",
        data.len(),
        cfg.seq_len
    );

    let mut opt = Adam::new(model, cfg.lr, 1.0);
    let mut grads = Grads::zeros_like(model);
    let mut rng = Rng::new(cfg.seed);
    let max_start = data.len() - (cfg.seq_len + 1);

    let mut running = 0.0f32;
    let mut counted = 0usize;
    let mut last = 0.0f32;
    for step in 1..=cfg.steps {
        let start = (rng.next_u64() as usize) % (max_start + 1);
        let window = &data[start..start + cfg.seq_len + 1];
        let input = &window[..cfg.seq_len];
        let targets = &window[1..cfg.seq_len + 1];
        let loss = train_step(model, &mut opt, &mut grads, input, targets);
        running += loss;
        counted += 1;
        if step % cfg.log_every == 0 || step == cfg.steps {
            last = running / counted as f32;
            println!("  step {step:>6}/{}  loss {last:.4}", cfg.steps);
            running = 0.0;
            counted = 0;
        }
    }
    last
}

/// A short, untrained `tiny` model handy for tests.
#[cfg(test)]
fn test_model() -> (Transformer, crate::config::ModelConfig) {
    let mut cfg = crate::config::ModelConfig::tiny();
    cfg.num_layers = 2;
    cfg.hidden_size = 32;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.ffn_hidden_dim = 48;
    cfg.max_context_length = 32;
    (Transformer::random(cfg.clone(), 7), cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loss for a fixed (model, input, target), for finite differencing.
    ///
    /// The cross-entropy is accumulated in f64: the forward pass runs in f32,
    /// but at loss ~ln(vocab) the f32 rounding (ulp ~5e-7) would swamp the tiny
    /// `l(+eps)-l(-eps)` differences a finite-difference gradient check relies
    /// on. Computing softmax+log in f64 from the f32 logits keeps the reference
    /// precise enough to validate the analytic gradients.
    fn loss_of(model: &Transformer, input: &[u32], targets: &[u32]) -> f64 {
        let cache = forward_train(model, input);
        let logits = &cache.logits;
        let seq = logits.rows;
        let mut loss = 0.0f64;
        for i in 0..seq {
            let row = logits.row(i);
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum = 0.0f64;
            for &l in row {
                sum += ((l as f64) - max).exp();
            }
            let tgt = targets[i] as usize;
            let logp = ((row[tgt] as f64) - max) - sum.ln();
            loss += -logp;
        }
        loss / seq as f64
    }

    /// Central finite-difference check: perturb one scalar, compare numeric vs
    /// analytic gradient. Returns (numeric, analytic).
    fn fd_check(
        model: &mut Transformer,
        input: &[u32],
        targets: &[u32],
        analytic: f32,
        set: impl Fn(&mut Transformer, f32),
        get: impl Fn(&Transformer) -> f32,
    ) -> (f32, f32) {
        let eps = 1e-3f32;
        let orig = get(model);
        set(model, orig + eps);
        let lp = loss_of(model, input, targets);
        set(model, orig - eps);
        let lm = loss_of(model, input, targets);
        set(model, orig);
        (((lp - lm) / (2.0 * eps as f64)) as f32, analytic)
    }

    fn assert_close(a: f32, b: f32, tag: &str) {
        let denom = a.abs().max(b.abs()).max(1e-3);
        assert!((a - b).abs() / denom < 5e-2, "{tag}: numeric {a} vs analytic {b}");
    }

    #[test]
    fn gradcheck_output_proj_and_embedding() {
        let (mut model, cfg) = test_model();
        let input = [3u32, 40, 200, 7, 100];
        let targets = [40u32, 200, 7, 100, 5];
        let cache = forward_train(&model, &input);
        let (_, dlogits) = loss_and_dlogits(&cache.logits, &targets);
        let mut grads = Grads::zeros_like(&model);
        backward(&model, &cache, &dlogits, &mut grads);

        // Output projection element.
        let idx = 11 * cfg.hidden_size + 5;
        let g = grads.weights[grads::W_OUT_PROJ].data[idx];
        let (num, ana) = fd_check(
            &mut model,
            &input,
            &targets,
            g,
            |m, v| m.output_proj.data[idx] = v,
            |m| m.output_proj.data[idx],
        );
        assert_close(num, ana, "output_proj");

        // Embedding row for token 200 (appears in the input).
        let eidx = 200 * cfg.hidden_size + 3;
        let ge = grads.weights[grads::W_TOK_EMB].data[eidx];
        let (num, ana) = fd_check(
            &mut model,
            &input,
            &targets,
            ge,
            |m, v| m.tok_embeddings.data[eidx] = v,
            |m| m.tok_embeddings.data[eidx],
        );
        assert_close(num, ana, "tok_embeddings");
    }

    #[test]
    fn gradcheck_norms() {
        let (mut model, _cfg) = test_model();
        let input = [10u32, 20, 30, 40];
        let targets = [20u32, 30, 40, 50];
        let cache = forward_train(&model, &input);
        let (_, dlogits) = loss_and_dlogits(&cache.logits, &targets);
        let mut grads = Grads::zeros_like(&model);
        backward(&model, &cache, &dlogits, &mut grads);

        // Final norm gamma.
        let g = grads.norms[grads::N_FINAL][4];
        let (num, ana) = fd_check(
            &mut model,
            &input,
            &targets,
            g,
            |m, v| m.final_norm[4] = v,
            |m| m.final_norm[4],
        );
        assert_close(num, ana, "final_norm");

        // Layer 0 attention norm gamma.
        let nbase = grads::n_layer_base(0) + grads::N_ATTN;
        let ga = grads.norms[nbase][2];
        let (num, ana) = fd_check(
            &mut model,
            &input,
            &targets,
            ga,
            |m, v| m.layers[0].attn_norm[2] = v,
            |m| m.layers[0].attn_norm[2],
        );
        assert_close(num, ana, "attn_norm");
    }

    #[test]
    fn gradcheck_attention_and_ffn_weights() {
        let (mut model, _cfg) = test_model();
        let input = [1u32, 2, 3, 4, 5, 6];
        let targets = [2u32, 3, 4, 5, 6, 7];
        let cache = forward_train(&model, &input);
        let (_, dlogits) = loss_and_dlogits(&cache.logits, &targets);
        let mut grads = Grads::zeros_like(&model);
        backward(&model, &cache, &dlogits, &mut grads);

        // Check one element of each layer-1 weight matrix against finite diff.
        // `$field` is the path from the model to the weight's data vector.
        macro_rules! check {
            ($slot:expr, $tag:expr, $($field:tt)+) => {{
                let idx = 3usize;
                let wbase = grads::w_layer_base(1);
                let g = grads.weights[wbase + $slot].data[idx];
                let (num, ana) = fd_check(
                    &mut model,
                    &input,
                    &targets,
                    g,
                    |m, v| m.$($field)+.data[idx] = v,
                    |m| m.$($field)+.data[idx],
                );
                assert_close(num, ana, $tag);
            }};
        }

        check!(grads::WQ, "wq", layers[1].attn.wq);
        check!(grads::WK, "wk", layers[1].attn.wk);
        check!(grads::WV, "wv", layers[1].attn.wv);
        check!(grads::WO, "wo", layers[1].attn.wo);
        check!(grads::W1, "w1", layers[1].ffn.w1);
        check!(grads::W3, "w3", layers[1].ffn.w3);
        check!(grads::W2, "w2", layers[1].ffn.w2);
    }

    #[test]
    fn loss_decreases_when_training() {
        let (mut model, _cfg) = test_model();
        let corpus = "the quick brown fox jumps over the lazy dog . ".repeat(50);
        let cfg = TrainConfig { steps: 300, seq_len: 16, lr: 5e-3, seed: 2, log_every: 100 };
        // Loss before.
        let tok = Tokenizer::new();
        let data: Vec<u32> = tok.encode(&corpus, false);
        let before = loss_of(&model, &data[..16], &data[1..17]);
        train(&mut model, &corpus, &cfg);
        let after = loss_of(&model, &data[..16], &data[1..17]);
        assert!(after < before * 0.9, "loss should drop: {before} -> {after}");
    }
}
