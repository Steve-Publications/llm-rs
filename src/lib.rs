//! `llm-rs` — a from-scratch decoder-only transformer inference engine.
//!
//! This crate follows the architecture of the book in `note.md` ("Building a
//! High-Performance LLM Inference Engine from Scratch"), reimplemented in pure
//! Rust with no external dependencies so it builds, runs, and tests fully
//! offline on CPU. The pieces map to the book's chapters:
//!
//! | Module        | Chapter | Purpose                                        |
//! |---------------|---------|------------------------------------------------|
//! | [`config`]    | 1       | `ModelConfig`, presets, parameter counting     |
//! | [`tokenizer`] | 2       | byte-level encode/decode, prompt assembly      |
//! | [`layers`]    | 1,3,4   | RMSNorm, RoPE, SwiGLU, sampling                |
//! | [`attention`] | 3       | GQA attention, causal mask, RoPE, KV read      |
//! | [`kvcache`]   | 5       | contiguous KV cache + PagedAttention allocator |
//! | [`quant`]     | 6       | INT8/INT4 quantize + dequantize-and-multiply   |
//! | [`model`]     | 4       | transformer forward pass + generation loop     |
//! | [`tensor`]    | —       | minimal f32 matrix / matmul / RNG core         |
//!
//! The demo model uses deterministic random weights ([`model::Transformer::random`]),
//! so generated text is well-formed but not meaningful — the point is a correct,
//! observable inference pipeline, verified by the test suite (KV-cache
//! equivalence, RoPE relative-distance, quantization error bounds, etc.).

pub mod attention;
pub mod config;
pub mod corpus;
pub mod grads;
pub mod kvcache;
pub mod layers;
pub mod model;
pub mod quant;
pub mod serialize;
pub mod tensor;
pub mod tokenizer;
pub mod train;
