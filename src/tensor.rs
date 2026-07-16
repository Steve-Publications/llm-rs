//! Minimal linear-algebra core for `llm-rs`.
//!
//! The book (`note.md`) builds on top of `candle`'s `Tensor`. Since we run
//! fully offline with no external crates, we reimplement the pieces we need
//! from first principles: a row-major 2-D `Matrix` of `f32` plus the handful
//! of operations the transformer forward pass requires (matmul, transpose,
//! softmax, element-wise ops). Inference in this engine is batch size 1, so a
//! 2-D matrix (rows = tokens, cols = features) is all the generality we need;
//! multi-head attention is handled head-by-head with matrix slices.

/// A row-major dense matrix of `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    /// `data[r * cols + c]`
    pub data: Vec<f32>,
}

impl Matrix {
    /// A `rows x cols` matrix filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// Build from an existing buffer. Panics if the length is wrong.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "data length {} != {}x{}", data.len(), rows, cols);
        Self { rows, cols, data }
    }

    /// Deterministic pseudo-random init in roughly `[-scale, scale]`, seeded so
    /// runs are reproducible without any RNG dependency. Used to synthesize
    /// model weights so the engine runs end-to-end without a model download.
    pub fn randn(rows: usize, cols: usize, scale: f32, rng: &mut Rng) -> Self {
        let mut data = vec![0.0f32; rows * cols];
        for v in data.iter_mut() {
            // Approximate a zero-mean normal via sum of uniforms (CLT), cheap.
            let mut acc = 0.0f32;
            for _ in 0..4 {
                acc += rng.next_f32();
            }
            *v = (acc / 4.0 - 0.5) * 2.0 * scale;
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }

    /// Return row `r` as a slice.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// `C = self @ other^T`.
    ///
    /// This is the shape used by every linear layer: weights are stored as
    /// `[out_features, in_features]` (HuggingFace/PyTorch convention, see the
    /// book's `linear` fn), and activations are `[tokens, in_features]`, so the
    /// output is `[tokens, out_features]`. Computing `self @ other^T` directly
    /// avoids materializing a transpose and keeps both operands' rows
    /// contiguous for cache-friendly dot products.
    pub fn matmul_transposed(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.cols,
            "matmul_transposed: inner dims must match ({} vs {})",
            self.cols, other.cols
        );
        let m = self.rows;
        let n = other.rows;
        let k = self.cols;
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            for j in 0..n {
                let b_row = &other.data[j * k..(j + 1) * k];
                let mut sum = 0.0f32;
                for l in 0..k {
                    sum += a_row[l] * b_row[l];
                }
                out.data[i * n + j] = sum;
            }
        }
        out
    }

    /// Standard `C = self @ other` (both row-major, no transpose).
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.rows,
            "matmul: inner dims must match ({} vs {})",
            self.cols, other.rows
        );
        let m = self.rows;
        let n = other.cols;
        let k = self.cols;
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            for l in 0..k {
                let a = a_row[l];
                let b_row = &other.data[l * n..(l + 1) * n];
                let o_row = &mut out.data[i * n..(i + 1) * n];
                for j in 0..n {
                    o_row[j] += a * b_row[j];
                }
            }
        }
        out
    }

    /// Element-wise add (same shape).
    pub fn add(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self.data.iter().zip(&other.data).map(|(a, b)| a + b).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    /// In-place element-wise add.
    pub fn add_assign(&mut self, other: &Matrix) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }

    /// Element-wise multiply (same shape).
    pub fn mul(&self, other: &Matrix) -> Matrix {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self.data.iter().zip(&other.data).map(|(a, b)| a * b).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }

    /// Multiply every element by a scalar.
    pub fn scale(&self, s: f32) -> Matrix {
        Matrix::from_vec(self.rows, self.cols, self.data.iter().map(|v| v * s).collect())
    }
}

/// Numerically-stable softmax over a slice (in place), using the log-sum-exp
/// trick from the book's sampler: subtract the max before exponentiating.
pub fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// SiLU / Swish activation: `x * sigmoid(x) = x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A tiny, dependency-free deterministic RNG (SplitMix64) for reproducible
/// weight initialization and sampling. Not cryptographic.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        // SplitMix64
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Top 24 bits -> [0,1).
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_identity() {
        // 2x2 identity times a matrix returns the matrix.
        let id = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(id.matmul(&a), a);
    }

    #[test]
    fn matmul_transposed_matches_true_qkt() {
        // Chapter 3 uses Q=[[1,2],[3,4]], K=[[5,6],[7,8]]. The true Q@K^T is
        // [[1*5+2*6, 1*7+2*8],[3*5+4*6, 3*7+4*8]] = [[17,23],[39,53]].
        // (The book's worked example prints [[19,22],[43,50]], which is Q@K
        // without transposing K — a slip in the prose. Our matmul is correct.)
        let q = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let k = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let qk = q.matmul_transposed(&k);
        assert_eq!(qk.data, vec![17.0, 23.0, 39.0, 53.0]);
    }

    #[test]
    fn softmax_sums_to_one() {
        // softmax of the *scaled* scores [13.44, 15.56] (diff 2.12).
        let mut x = vec![13.44, 15.56];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // exp(0)=1 vs exp(2.12)=8.33 -> ~[0.107, 0.893].
        assert!((x[0] - 0.107).abs() < 0.01, "got {}", x[0]);
        assert!((x[1] - 0.893).abs() < 0.01, "got {}", x[1]);
    }

    #[test]
    fn silu_is_smooth() {
        assert!((silu(0.0)).abs() < 1e-6);
        assert!(silu(10.0) > 9.9); // ~ x for large x
        assert!(silu(-10.0) > -0.001 && silu(-10.0) < 0.0); // small negative tail
    }
}
