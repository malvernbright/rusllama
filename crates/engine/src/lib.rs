//! Inference engine: a `Backend` trait plus a llama.cpp implementation (CPU-first).

#[allow(unused_imports)]
use anyhow::{bail, Result};
use std::path::Path;

#[cfg(feature = "llama")]
mod llama;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.into(), content: content.into() }
    }
    pub fn system(c: &str) -> Self { Self::new("system", c) }
    pub fn user(c: &str) -> Self { Self::new("user", c) }
    pub fn assistant(c: &str) -> Self { Self::new("assistant", c) }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: usize,
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u32,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { max_tokens: 1024, temperature: 0.7, top_p: 0.95, seed: 1234 }
    }
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub n_ctx: u32,
    pub n_threads: i32,
    /// Show llama.cpp's own log output.
    pub verbose: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { n_ctx: 4096, n_threads: 4, verbose: false }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    /// Tokens in the full prompt.
    pub prompt_tokens: usize,
    /// Of those, how many were already in the KV cache (not re-processed).
    pub reused_tokens: usize,
    /// Seconds spent processing the new prompt tokens (prefill).
    pub prompt_secs: f64,
    pub gen_tokens: usize,
    pub gen_secs: f64,
    /// True if generation stopped because the context or token limit was hit.
    pub truncated: bool,
}

impl GenStats {
    pub fn prompt_tps(&self) -> f64 {
        let n = self.prompt_tokens.saturating_sub(self.reused_tokens);
        if self.prompt_secs > 0.0 { n as f64 / self.prompt_secs } else { 0.0 }
    }
    pub fn gen_tps(&self) -> f64 {
        if self.gen_secs > 0.0 { self.gen_tokens as f64 / self.gen_secs } else { 0.0 }
    }
}

pub trait Backend {
    fn name(&self) -> String;
    /// Context window in tokens.
    fn context_len(&self) -> u32;
    /// Generate a reply to the conversation, streaming text pieces to `on_token`.
    /// Return `false` from the callback to stop early.
    fn chat(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats>;
    /// Forget cached conversation state.
    fn reset(&mut self);
}

/// Load a GGUF model with the llama.cpp backend.
pub fn load(path: &Path, opts: &LoadOptions) -> Result<Box<dyn Backend>> {
    #[cfg(feature = "llama")]
    {
        Ok(Box::new(llama::LlamaEngine::load(path, opts)?))
    }
    #[cfg(not(feature = "llama"))]
    {
        let _ = (path, opts);
        bail!("this build has no inference backend; rebuild with `--features llama`")
    }
}

/// Fallback prompt format when a model has no (supported) chat template.
pub fn chatml(messages: &[ChatMessage]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

/// Streams bytes to text, holding back incomplete UTF-8 sequences.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                    match e.error_len() {
                        None => {
                            // incomplete sequence at the end: wait for more bytes
                            self.pending.drain(..valid);
                            break;
                        }
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + n);
                        }
                    }
                }
            }
        }
        out
    }
}

/// A trivial backend for development and tests: echoes the last user message.
pub struct MockBackend {
    ctx: u32,
}

impl MockBackend {
    pub fn new(ctx: u32) -> Self {
        Self { ctx }
    }
}

impl Backend for MockBackend {
    fn name(&self) -> String {
        "mock".into()
    }
    fn context_len(&self) -> u32 {
        self.ctx
    }
    fn chat(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let last = messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.as_str()).unwrap_or("");
        let reply = format!("(mock) You said: {last}");
        let t = std::time::Instant::now();
        let mut n = 0;
        for w in reply.split_inclusive(' ') {
            if n >= params.max_tokens || !on_token(w) {
                break;
            }
            n += 1;
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        Ok(GenStats {
            prompt_tokens: messages.iter().map(|m| m.content.split_whitespace().count()).sum(),
            gen_tokens: n,
            gen_secs: t.elapsed().as_secs_f64(),
            ..Default::default()
        })
    }
    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_holds_partial_sequences() {
        let mut u = Utf8Stream::default();
        let euro = "€".as_bytes(); // 3 bytes
        assert_eq!(u.push(&euro[..1]), "");
        assert_eq!(u.push(&euro[1..2]), "");
        assert_eq!(u.push(&euro[2..]), "€");
        assert_eq!(u.push(b"ab"), "ab");
    }

    #[test]
    fn chatml_ends_with_assistant_turn() {
        let s = chatml(&[ChatMessage::user("hi")]);
        assert!(s.ends_with("<|im_start|>assistant\n"));
    }
}
