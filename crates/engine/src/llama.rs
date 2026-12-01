//! llama.cpp backend via the `llama-cpp-2` crate.

use crate::{chatml, Backend, ChatMessage, GenParams, GenStats, LoadOptions, Utf8Stream};
use anyhow::{anyhow, bail, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

pub struct LlamaEngine {
    // Field order matters: fields drop top-to-bottom, so the context is freed
    // before the model, and the model before the backend.
    ctx: LlamaContext<'static>,
    model: Box<LlamaModel>,
    _backend: LlamaBackend,
    /// Tokens currently held in the KV cache (sequence 0).
    cached: Vec<LlamaToken>,
    n_ctx: u32,
    n_batch: usize,
    label: String,
}

impl LlamaEngine {
    pub fn load(path: &Path, opts: &LoadOptions) -> Result<Self> {
        if !path.exists() {
            bail!("model file not found: {}", path.display());
        }
        let mut backend = LlamaBackend::init().context("failed to initialise llama.cpp")?;
        if !opts.verbose {
            backend.void_logs();
        }
        let model = LlamaModel::load_from_file(&backend, path, &LlamaModelParams::default())
            .map_err(|e| anyhow!("could not load {}: {e}", path.display()))?;
        let model = Box::new(model);

        let train = model.n_ctx_train();
        let n_ctx = if train > 0 { opts.n_ctx.min(train) } else { opts.n_ctx }.max(64);
        let n_batch = 512usize;
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_batch as u32)
            .with_n_threads(opts.n_threads)
            .with_n_threads_batch(opts.n_threads);

        // SAFETY: the context borrows `model`, which lives on the heap in a Box that is
        // never moved out of this struct and is dropped after `ctx` (field order above).
        let model_ref: &'static LlamaModel = unsafe { &*(model.as_ref() as *const LlamaModel) };
        let ctx = model_ref
            .new_context(&backend, params)
            .map_err(|e| anyhow!("could not create context: {e}"))?;

        let label = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { ctx, model, _backend: backend, cached: Vec::new(), n_ctx, n_batch, label })
    }

    fn render_prompt(&self, messages: &[ChatMessage]) -> String {
        let rendered = (|| -> Option<String> {
            let tmpl = self.model.chat_template(None).ok()?;
            let msgs: Vec<LlamaChatMessage> = messages
                .iter()
                .map(|m| LlamaChatMessage::new(m.role.clone(), m.content.clone()))
                .collect::<Result<_, _>>()
                .ok()?;
            self.model.apply_chat_template(&tmpl, &msgs, true).ok()
        })();
        rendered.unwrap_or_else(|| chatml(messages))
    }
}

impl Backend for LlamaEngine {
    fn name(&self) -> String {
        format!("llama.cpp · {}", self.label)
    }

    fn context_len(&self) -> u32 {
        self.n_ctx
    }

    fn reset(&mut self) {
        self.ctx.clear_kv_cache();
        self.cached.clear();
    }

    fn chat(
        &mut self,
        messages: &[ChatMessage],
        params: &GenParams,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenStats> {
        let prompt = self.render_prompt(messages);

        // Tokenise. Don't add a second BOS if the template already emitted one.
        let vocab = self.model.vocab();
        let bos_in_prompt = vocab
            .text(vocab.bos())
            .and_then(|t| t.to_str().ok())
            .map_or(false, |t| !t.is_empty() && prompt.starts_with(t));
        let add_special = vocab.should_add_bos() && !bos_in_prompt;
        let tokens = vocab.tokenize(prompt.as_bytes(), add_special, true);

        let n_ctx = self.n_ctx as usize;
        if tokens.is_empty() {
            bail!("prompt produced no tokens");
        }
        if tokens.len() + 8 >= n_ctx {
            bail!(
                "conversation is {} tokens but the context window is {n_ctx}; use /reset or a larger --ctx",
                tokens.len()
            );
        }

        // Reuse the KV cache for the longest common prefix with the previous turn.
        let mut common = self.cached.iter().zip(&tokens).take_while(|(a, b)| a == b).count();
        if common == tokens.len() {
            common -= 1; // need at least one token to decode to get logits
        }
        if common < self.cached.len() {
            let ok = self
                .ctx
                .clear_kv_cache_seq(Some(0), Some(common as u32), None)
                .map_err(|e| anyhow!("kv cache: {e}"))?;
            if !ok {
                self.ctx.clear_kv_cache();
                common = 0;
            }
            self.cached.truncate(common);
        }

        let mut stats = GenStats {
            prompt_tokens: tokens.len(),
            reused_tokens: common,
            ..Default::default()
        };

        // Prefill the new part of the prompt in batches.
        let mut batch = LlamaBatch::new(self.n_batch, 1);
        let t_prompt = Instant::now();
        let last_index = tokens.len() - 1;
        let mut pos = common;
        for chunk in tokens[common..].chunks(self.n_batch) {
            batch.clear();
            for t in chunk {
                batch.add(*t, pos as i32, &[0], pos == last_index)?;
                pos += 1;
            }
            self.ctx.decode(&mut batch).map_err(|e| anyhow!("decode failed: {e}"))?;
        }
        self.cached = tokens.clone();
        stats.prompt_secs = t_prompt.elapsed().as_secs_f64();

        // Generate.
        let mut sampler = if params.temperature <= 0.0 {
            LlamaSampler::greedy()
        } else {
            LlamaSampler::chain_simple([
                LlamaSampler::top_p(params.top_p, 1),
                LlamaSampler::temp(params.temperature),
                LlamaSampler::dist(params.seed),
            ])
        };
        let mut utf8 = Utf8Stream::default();
        let mut n_cur = tokens.len();
        let t_gen = Instant::now();
        loop {
            if stats.gen_tokens >= params.max_tokens || n_cur + 1 >= n_ctx {
                stats.truncated = true;
                break;
            }
            let tok = sampler.sample(&self.ctx, batch.n_tokens() - 1);
            sampler.accept(tok);
            if vocab.is_eog(tok) {
                break;
            }
            let piece = utf8.push(&vocab.token_to_piece(tok, false, None));

            batch.clear();
            batch.add(tok, n_cur as i32, &[0], true)?;
            self.ctx.decode(&mut batch).map_err(|e| anyhow!("decode failed: {e}"))?;
            self.cached.push(tok);
            n_cur += 1;
            stats.gen_tokens += 1;

            if !piece.is_empty() && !on_token(&piece) {
                break;
            }
        }
        stats.gen_secs = t_gen.elapsed().as_secs_f64();
        Ok(stats)
    }
}
