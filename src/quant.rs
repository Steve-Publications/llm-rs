//! Weight quantization (Chapter 6 of `note.md`).
//!
//! Implements symmetric per-group affine quantization for INT8 and INT4, plus
//! the "dequantize-and-multiply" primitive the book highlights: instead of
//! materializing a full dequantized matrix, we fold dequantization into the
//! dot product so quantized weights multiply activations in a single pass.
//!
//! Quantization here is weight-only (activations stay f32), which the book
//! notes is the dominant approach for LLMs.

/// A block of weights quantized to signed integers with one f32 scale per group.
///
/// `bits` is 8 or 4. Values are stored as `i8` (INT4 uses the range [-8, 7]).
pub struct QuantizedTensor {
    pub bits: u8,
    pub group_size: usize,
    /// Quantized integer codes, one per original weight.
    pub codes: Vec<i8>,
    /// One scale per group: `scales[i]` applies to codes `[i*group_size ..]`.
    pub scales: Vec<f32>,
    pub len: usize,
}

impl QuantizedTensor {
    /// Symmetric quantize `weights` with the given bit width and group size.
    ///
    /// Per group: `scale = max(|w|) / qmax`, `code = round(w / scale)`, where
    /// `qmax = 2^(bits-1) - 1`. Symmetric (zero_point = 0) as in the book's
    /// INT8 formulation.
    pub fn quantize(weights: &[f32], bits: u8, group_size: usize) -> Self {
        assert!(bits == 8 || bits == 4, "only INT8/INT4 supported, got {bits}");
        let qmax = ((1i32 << (bits - 1)) - 1) as f32; // 127 or 7
        let qmin = -(1i32 << (bits - 1)) as f32; // -128 or -8
        let mut codes = Vec::with_capacity(weights.len());
        let mut scales = Vec::with_capacity(weights.len().div_ceil(group_size));

        for group in weights.chunks(group_size) {
            let max_abs = group.iter().fold(0.0f32, |m, &w| m.max(w.abs()));
            let scale = if max_abs > 0.0 { max_abs / qmax } else { 1.0 };
            scales.push(scale);
            for &w in group {
                let q = (w / scale).round().clamp(qmin, qmax);
                codes.push(q as i8);
            }
        }

        Self { bits, group_size, codes, scales, len: weights.len() }
    }

    /// Dequantize back to f32 (`code * scale` per group).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for (i, &code) in self.codes.iter().enumerate() {
            let scale = self.scales[i / self.group_size];
            out.push(code as f32 * scale);
        }
        out
    }

    /// Dequantize-and-multiply: dot product of these (quantized) weights with a
    /// slice of f32 activations, dequantizing on the fly without allocating a
    /// dequantized buffer. `activations.len()` must equal `self.len`.
    pub fn dequant_dot(&self, activations: &[f32]) -> f32 {
        assert_eq!(activations.len(), self.len);
        let mut sum = 0.0f32;
        for (i, (&code, &act)) in self.codes.iter().zip(activations).enumerate() {
            let scale = self.scales[i / self.group_size];
            sum += code as f32 * scale * act;
        }
        sum
    }

    /// Bytes used by the codes (scales excluded), for compression reporting.
    pub fn code_bytes(&self) -> usize {
        match self.bits {
            8 => self.len,               // 1 byte per code
            4 => self.len.div_ceil(2),   // 2 codes per byte when packed
            _ => unreachable!(),
        }
    }

    /// Mean absolute quantization error against the original weights.
    pub fn mean_abs_error(&self, original: &[f32]) -> f32 {
        let deq = self.dequantize();
        let sum: f32 = deq.iter().zip(original).map(|(a, b)| (a - b).abs()).sum();
        sum / original.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Rng;

    fn random_weights(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..n).map(|_| (rng.next_f32() - 0.5) * 2.0).collect() // [-1, 1]
    }

    #[test]
    fn int8_error_is_small() {
        let w = random_weights(1024, 1);
        let q = QuantizedTensor::quantize(&w, 8, 32);
        let mae = q.mean_abs_error(&w);
        // INT8 with per-group scaling: MAE well under 0.01 on [-1,1] weights.
        assert!(mae < 0.01, "INT8 MAE too high: {mae}");
    }

    #[test]
    fn int4_error_below_threshold() {
        let w = random_weights(1024, 2);
        let q = QuantizedTensor::quantize(&w, 4, 32);
        let mae = q.mean_abs_error(&w);
        // Book's exercise target: MAE below 0.1 for INT4.
        assert!(mae < 0.1, "INT4 MAE too high: {mae}");
    }

    #[test]
    fn dequant_dot_matches_dequantize_then_dot() {
        let w = random_weights(256, 3);
        let acts = random_weights(256, 4);
        let q = QuantizedTensor::quantize(&w, 8, 64);

        let fused = q.dequant_dot(&acts);
        let deq = q.dequantize();
        let two_pass: f32 = deq.iter().zip(&acts).map(|(a, b)| a * b).sum();

        assert!((fused - two_pass).abs() < 1e-3, "{fused} vs {two_pass}");
    }

    #[test]
    fn int4_is_more_compressed_than_int8() {
        let w = random_weights(1000, 5);
        let q8 = QuantizedTensor::quantize(&w, 8, 32);
        let q4 = QuantizedTensor::quantize(&w, 4, 32);
        assert_eq!(q8.code_bytes(), 1000);
        assert_eq!(q4.code_bytes(), 500);
    }
}
