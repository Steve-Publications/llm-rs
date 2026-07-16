//! `llm-rs` command-line interface.
//!
//! Usage:
//!   llm-rs generate [--prompt TEXT] [--max-tokens N] [--temperature T]
//!                   [--top-p P] [--seed S] [--model tiny|gpt2|llama3]
//!                   [--weights PATH]
//!   llm-rs info    [--model tiny|gpt2|llama3] [--weights PATH]
//!   llm-rs gen-data [--out PATH] [--bytes N] [--seed S]
//!   llm-rs train   [--corpus PATH] [--out PATH] [--steps N] [--lr L]
//!                  [--seq-len K] [--seed S]
//!
//! `generate` builds a transformer (random weights, or trained weights loaded
//! from `--weights`) and runs the full tokenize -> prefill -> decode pipeline.
//! `train` fits the `tiny` model on a synthetic corpus so it emits real words.
//! `info` prints the chosen model's architecture and parameter count.

use std::time::Instant;

use llm_rs::config::ModelConfig;
use llm_rs::corpus;
use llm_rs::layers::Sampling;
use llm_rs::model::{generate, Transformer};
use llm_rs::tokenizer::Tokenizer;
use llm_rs::train::{self, TrainConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("generate");

    match cmd {
        "generate" => cmd_generate(&args[2..]),
        "info" => cmd_info(&args[2..]),
        "gen-data" => cmd_gen_data(&args[2..]),
        "train" => cmd_train(&args[2..]),
        "-h" | "--help" | "help" => print_help(),
        other => {
            eprintln!("unknown command: {other}\n");
            print_help();
            std::process::exit(2);
        }
    }
}

fn print_help() {
    println!(
        "llm-rs — from-scratch transformer inference + training engine\n\n\
         COMMANDS:\n\
         \x20 generate   run the tokenize -> prefill -> decode pipeline\n\
         \x20 train      train the tiny model on a synthetic corpus\n\
         \x20 gen-data   write a synthetic training corpus to disk\n\
         \x20 info       print model architecture + parameter count\n\n\
         OPTIONS (generate):\n\
         \x20 --prompt TEXT       prompt text (default: \"The quick brown fox\")\n\
         \x20 --max-tokens N      tokens to generate (default: 64)\n\
         \x20 --temperature T     sampling temperature, 0 = greedy (default: 0.8)\n\
         \x20 --top-p P           nucleus sampling threshold (default: 0.9)\n\
         \x20 --seed S            RNG seed for weights + sampling (default: 42)\n\
         \x20 --model NAME        tiny | gpt2 | llama3 (default: tiny)\n\
         \x20 --weights PATH      load trained weights instead of random\n\n\
         OPTIONS (train):\n\
         \x20 --corpus PATH       corpus file (default: data/corpus.txt, auto-generated)\n\
         \x20 --out PATH          output weights (default: data/tiny.llmw)\n\
         \x20 --steps N           training steps (default: 4000)\n\
         \x20 --lr L              learning rate (default: 0.001)\n\
         \x20 --seq-len K         training window length (default: 48)\n\
         \x20 --seed S            RNG seed (default: 1)\n\n\
         OPTIONS (gen-data):\n\
         \x20 --out PATH          output corpus (default: data/corpus.txt)\n\
         \x20 --bytes N           approximate corpus size (default: 120000)\n\
         \x20 --seed S            RNG seed (default: 1)\n"
    );
}

fn pick_model(name: &str) -> ModelConfig {
    match name {
        "tiny" => ModelConfig::tiny(),
        "gpt2" | "gpt2_small" => ModelConfig::gpt2_small(),
        "llama3" | "llama3_8b" => ModelConfig::llama3_8b(),
        other => {
            eprintln!("unknown model '{other}', using 'tiny'");
            ModelConfig::tiny()
        }
    }
}

fn get_opt<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn cmd_info(args: &[String]) {
    let cfg = if let Some(path) = get_opt(args, "--weights") {
        match Transformer::load(path) {
            Ok(m) => m.config,
            Err(e) => {
                eprintln!("failed to load weights from {path}: {e}");
                std::process::exit(1);
            }
        }
    } else {
        pick_model(get_opt(args, "--model").unwrap_or("tiny"))
    };
    println!("Model configuration");
    println!("  vocab_size          {}", cfg.vocab_size);
    println!("  num_layers          {}", cfg.num_layers);
    println!("  hidden_size         {}", cfg.hidden_size);
    println!("  num_heads           {}", cfg.num_heads);
    println!("  num_kv_heads        {} (GQA repeat {})", cfg.num_kv_heads, cfg.kv_repeat());
    println!("  head_dim            {}", cfg.head_dim);
    println!("  ffn_hidden_dim      {}", cfg.ffn_hidden_dim);
    println!("  max_context_length  {}", cfg.max_context_length);
    println!("  rope_theta          {}", cfg.rope_theta);
    let p = cfg.param_count();
    println!("  parameters          {p} (~{:.2} B)", p as f64 / 1e9);
    println!("  weights @ FP16       ~{:.2} GB", p as f64 * 2.0 / 1e9);
}

fn cmd_generate(args: &[String]) {
    let model_name = get_opt(args, "--model").unwrap_or("tiny");
    let prompt = get_opt(args, "--prompt").unwrap_or("The quick brown fox").to_string();
    let max_tokens: usize = get_opt(args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(64);
    let temperature: f32 = get_opt(args, "--temperature").and_then(|s| s.parse().ok()).unwrap_or(0.8);
    let top_p: f32 = get_opt(args, "--top-p").and_then(|s| s.parse().ok()).unwrap_or(0.9);
    let seed: u64 = get_opt(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(42);

    let cfg = pick_model(model_name);
    if get_opt(args, "--weights").is_none() && (model_name == "llama3" || model_name == "gpt2") {
        eprintln!(
            "note: '{model_name}' allocates real-scale random weights ({:.2} B params) \
             and will be slow / memory-heavy. 'tiny' is recommended for a demo.",
            cfg.param_count() as f64 / 1e9
        );
    }

    let strategy = if temperature <= 0.0 {
        Sampling::Greedy
    } else {
        Sampling::TopP { temperature, top_p }
    };

    let load_start = Instant::now();
    let (model, source) = if let Some(path) = get_opt(args, "--weights") {
        match Transformer::load(path) {
            Ok(m) => (m, format!("trained weights {path}")),
            Err(e) => {
                eprintln!("failed to load weights from {path}: {e}");
                std::process::exit(1);
            }
        }
    } else {
        (Transformer::random(cfg, seed), format!("random '{model_name}' (seed {seed})"))
    };
    let tokenizer = Tokenizer::new();
    println!(
        "Loaded {source}, {} params in {:.2?}.",
        model.config.param_count(),
        load_start.elapsed()
    );

    println!("Prompt: {prompt:?}");
    println!("Generating up to {max_tokens} tokens ({strategy:?})...\n");

    let gen_start = Instant::now();
    let out = generate(&model, &tokenizer, &prompt, max_tokens, strategy, seed);
    let elapsed = gen_start.elapsed();

    println!("--- output ---");
    println!("{}", out.text);
    println!("--- stats ---");
    println!("  prompt tokens     {}", out.prompt_tokens);
    println!("  generated tokens  {}", out.generated_tokens);
    let secs = elapsed.as_secs_f64();
    let tps = if secs > 0.0 { out.generated_tokens as f64 / secs } else { 0.0 };
    println!("  wall time         {elapsed:.2?}");
    println!("  throughput        {tps:.1} tokens/sec");
}

fn cmd_gen_data(args: &[String]) {
    let out = get_opt(args, "--out").unwrap_or("data/corpus.txt").to_string();
    let bytes: usize =
        get_opt(args, "--bytes").and_then(|s| s.parse().ok()).unwrap_or(corpus::DEFAULT_BYTES);
    let seed: u64 = get_opt(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(1);

    let text = corpus::generate(bytes, seed);
    if let Some(parent) = std::path::Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("failed to create {}: {e}", parent.display());
                std::process::exit(1);
            }
        }
    }
    if let Err(e) = std::fs::write(&out, &text) {
        eprintln!("failed to write {out}: {e}");
        std::process::exit(1);
    }
    println!("Wrote {} bytes of synthetic corpus to {out}", text.len());
    let preview: String = text.lines().take(3).collect::<Vec<_>>().join("\n");
    println!("--- preview ---\n{preview}");
}

fn cmd_train(args: &[String]) {
    let corpus_path = get_opt(args, "--corpus").unwrap_or("data/corpus.txt").to_string();
    let out = get_opt(args, "--out").unwrap_or("data/tiny.llmw").to_string();
    let steps: usize = get_opt(args, "--steps").and_then(|s| s.parse().ok()).unwrap_or(4000);
    let lr: f32 = get_opt(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(1e-3);
    let seq_len: usize = get_opt(args, "--seq-len").and_then(|s| s.parse().ok()).unwrap_or(48);
    let seed: u64 = get_opt(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(1);

    // Load the corpus, generating one if the file is missing.
    let corpus_text = match std::fs::read_to_string(&corpus_path) {
        Ok(t) => t,
        Err(_) => {
            println!("corpus {corpus_path} not found; generating a default one...");
            let text = corpus::generate(corpus::DEFAULT_BYTES, seed);
            if let Some(parent) = std::path::Path::new(&corpus_path).parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            if let Err(e) = std::fs::write(&corpus_path, &text) {
                eprintln!("failed to write {corpus_path}: {e}");
                std::process::exit(1);
            }
            text
        }
    };

    let cfg = pick_model("tiny");
    println!(
        "Training tiny model ({} params) on {} bytes for {steps} steps (lr {lr}, seq_len {seq_len})...",
        cfg.param_count(),
        corpus_text.len()
    );
    let mut model = Transformer::random(cfg, seed);
    let tcfg = TrainConfig { steps, seq_len, lr, seed, log_every: 200 };

    let start = Instant::now();
    let final_loss = train::train(&mut model, &corpus_text, &tcfg);
    println!("Done in {:.2?}. Final loss {final_loss:.4}.", start.elapsed());

    match model.save(&out) {
        Ok(()) => println!("Saved trained weights to {out}"),
        Err(e) => {
            eprintln!("failed to save weights to {out}: {e}");
            std::process::exit(1);
        }
    }
    println!("Try:  llm-rs generate --weights {out} --prompt \"the\" --temperature 0");
}
