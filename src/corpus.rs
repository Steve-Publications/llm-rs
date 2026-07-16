//! Synthetic training corpus generator.
//!
//! The `tiny` model is a byte-level, 758K-parameter transformer — far too small
//! to learn natural text from scratch, but big enough to memorize a *small,
//! regular* language. So we generate simple, valid English sentences from a
//! closed vocabulary using a fixed template grammar. Training on this corpus
//! teaches the model real words and simple sentence structure, so greedy
//! decoding produces readable output ("the quick fox runs .") instead of
//! gibberish.
//!
//! Generation is deterministic given a seed (reusing [`crate::tensor::Rng`]) so
//! the corpus — and therefore a trained model — is reproducible.

use crate::tensor::Rng;

/// Small closed vocabulary. Kept tiny and repetitive on purpose: the model must
/// see each word many times to memorize its byte spelling.
const ARTICLES: &[&str] = &["the", "a"];
const ADJECTIVES: &[&str] = &["quick", "lazy", "red", "small", "happy", "clever", "brown", "quiet"];
const NOUNS: &[&str] = &["fox", "dog", "cat", "bird", "man", "child", "river", "hill"];
const VERBS: &[&str] = &["runs", "jumps", "sleeps", "watches", "chases", "finds", "sees", "likes"];

/// Pick a random element of `items` using `rng`.
fn pick<'a>(items: &'a [&'a str], rng: &mut Rng) -> &'a str {
    let i = (rng.next_u64() as usize) % items.len();
    items[i]
}

/// Build one sentence from the template `"{art} {adj} {noun} {verb} {art} {noun} ."`.
fn sentence(rng: &mut Rng) -> String {
    format!(
        "{} {} {} {} {} {} .",
        pick(ARTICLES, rng),
        pick(ADJECTIVES, rng),
        pick(NOUNS, rng),
        pick(VERBS, rng),
        pick(ARTICLES, rng),
        pick(NOUNS, rng),
    )
}

/// Generate a corpus of roughly `target_bytes` characters, one sentence per
/// line, deterministically from `seed`. Returns the corpus as a `String`.
pub fn generate(target_bytes: usize, seed: u64) -> String {
    let mut rng = Rng::new(seed);
    let mut out = String::with_capacity(target_bytes + 64);
    while out.len() < target_bytes {
        out.push_str(&sentence(&mut rng));
        out.push('\n');
    }
    out
}

/// Default corpus size: ~120 KB. Big enough to expose the model to every word
/// thousands of times, small enough to train on CPU in seconds.
pub const DEFAULT_BYTES: usize = 120_000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_seed() {
        assert_eq!(generate(2_000, 7), generate(2_000, 7));
    }

    #[test]
    fn only_known_words_and_punctuation() {
        let corpus = generate(5_000, 1);
        let known: Vec<&str> = ARTICLES
            .iter()
            .chain(ADJECTIVES)
            .chain(NOUNS)
            .chain(VERBS)
            .chain(&["."])
            .copied()
            .collect();
        for tok in corpus.split_whitespace() {
            assert!(known.contains(&tok), "unexpected token {tok:?}");
        }
    }

    #[test]
    fn reaches_target_size() {
        let corpus = generate(10_000, 3);
        assert!(corpus.len() >= 10_000);
    }
}
