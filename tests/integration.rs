//! End-to-end integration tests exercising the whole `llm-rs` pipeline the way
//! a user would: build a model, tokenize, generate, and check invariants that
//! span multiple modules.

use llm_rs::config::ModelConfig;
use llm_rs::layers::Sampling;
use llm_rs::model::{generate, Transformer};
use llm_rs::tokenizer::Tokenizer;

#[test]
fn full_pipeline_runs_and_decodes() {
    let model = Transformer::random(ModelConfig::tiny(), 2024);
    let tok = Tokenizer::new();
    let out = generate(&model, &tok, "Hello", 24, Sampling::Greedy, 1);

    // Prompt is byte-encoded + BOS.
    assert_eq!(out.prompt_tokens, "Hello".len() + 1);
    // We asked for up to 24 tokens.
    assert!(out.generated_tokens <= 24);
    // Decoded text is valid UTF-8 (String guarantees it) and length-consistent
    // with the number of byte tokens produced.
    assert!(out.text.len() <= out.generated_tokens);
}

#[test]
fn different_seeds_can_diverge_but_greedy_is_stable() {
    let model = Transformer::random(ModelConfig::tiny(), 9);
    let tok = Tokenizer::new();

    // Greedy is seed-independent for token choice.
    let g1 = generate(&model, &tok, "abc", 12, Sampling::Greedy, 1);
    let g2 = generate(&model, &tok, "abc", 12, Sampling::Greedy, 2);
    assert_eq!(g1.tokens, g2.tokens);

    // Sampling with the same seed reproduces exactly.
    let s = Sampling::TopP { temperature: 1.0, top_p: 0.95 };
    let a = generate(&model, &tok, "abc", 12, s, 7);
    let b = generate(&model, &tok, "abc", 12, s, 7);
    assert_eq!(a.tokens, b.tokens);
}

#[test]
fn context_length_is_respected() {
    let mut cfg = ModelConfig::tiny();
    cfg.max_context_length = 20; // tight budget
    let model = Transformer::random(cfg, 3);
    let tok = Tokenizer::new();
    // Prompt (5 + BOS = 6) leaves room for at most ~14 tokens before the cap.
    let out = generate(&model, &tok, "12345", 1000, Sampling::Greedy, 1);
    assert!(out.prompt_tokens + out.generated_tokens <= 20 + 1);
}
