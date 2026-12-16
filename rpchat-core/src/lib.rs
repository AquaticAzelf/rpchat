//! rpchat-core: minimal llama.cpp engine wrapper (phase-2 spike).
//!
//! Loads a GGUF model (mmap), builds a fresh [`LlamaContext`] per
//! [`Engine::generate`] call, prefills the prompt in one batch, then
//! autoregressively samples up to `max_tokens`. Keeping the context
//! inside `generate` avoids a self-referential `Engine` (context borrows
//! the model); a persistent context is a phase-3 concern.
//!
//! Known spike limitations: the prompt is decoded in a single batch
//! (batch size is widened to fit it; no chunking), and there is no
//! streaming callback — output tokens are detokenized once at the end.

use std::fmt;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::{Duration, Instant};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;

/// Context-size / threading options taken at model load time.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub n_ctx: u32,
    /// `None` keeps llama.cpp's own default thread count.
    pub n_threads: Option<i32>,
    pub n_threads_batch: Option<i32>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            n_ctx: 2048,
            n_threads: None,
            n_threads_batch: None,
        }
    }
}

/// Sampler knobs. Defaults match the design spec's RP preset family
/// (temp 0.8 / top-p 0.95 / min-p 0.05).
#[derive(Debug, Clone, Copy)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            min_p: 0.05,
            seed: 1234,
        }
    }
}

/// Token counts and timings for one [`Engine::generate`] call.
#[derive(Debug, Clone, Copy)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    /// Total time inside `generate` (prompt prefill + generation).
    pub elapsed: Duration,
    /// Time to decode the prompt batch only.
    pub prompt_elapsed: Duration,
    /// Time from end of prefill to end of generation.
    pub gen_elapsed: Duration,
}

impl GenStats {
    pub fn prompt_tokens_per_sec(&self) -> f64 {
        rate(self.prompt_tokens, self.prompt_elapsed)
    }
    pub fn gen_tokens_per_sec(&self) -> f64 {
        rate(self.gen_tokens, self.gen_elapsed)
    }
}

fn rate(tokens: usize, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        tokens as f64 / secs
    }
}

#[derive(Debug)]
pub struct EngineError(String);

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EngineError {}

impl From<String> for EngineError {
    fn from(msg: String) -> Self {
        Self(msg)
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(EngineError(msg.into()))
}

pub struct Engine {
    backend: LlamaBackend,
    model: LlamaModel,
    config: EngineConfig,
}

impl Engine {
    /// Load a GGUF model from `path` (memory-mapped) with `config`.
    pub fn load(path: &Path, config: EngineConfig) -> Result<Self> {
        if config.n_ctx == 0 {
            return err("n_ctx must be > 0");
        }
        let backend = LlamaBackend::init().map_err(|e| EngineError(format!("backend init: {e}")))?;
        let model_params = LlamaModelParams::default().with_use_mmap(true);
        let model = LlamaModel::load_from_file(&backend, path, &model_params)
            .map_err(|e| EngineError(format!("load model {}: {e}", path.display())))?;
        Ok(Self {
            backend,
            model,
            config,
        })
    }

    /// Context length the model was trained for.
    pub fn n_ctx_train(&self) -> u32 {
        self.model.n_ctx_train()
    }

    /// Generate up to `max_tokens` tokens for `prompt`.
    ///
    /// Returns the detokenized text (end-of-generation token excluded)
    /// plus [`GenStats`].
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampler_params: &SamplerParams,
    ) -> Result<(String, GenStats)> {
        let sp = sampler_params;
        if !sp.temperature.is_finite() || sp.temperature < 0.0 {
            return err(format!("invalid temperature {}", sp.temperature));
        }
        if !(sp.top_p > 0.0 && sp.top_p <= 1.0) {
            return err(format!("invalid top_p {} (want 0 < p <= 1)", sp.top_p));
        }
        if !(sp.min_p >= 0.0 && sp.min_p <= 1.0) {
            return err(format!("invalid min_p {} (want 0 <= p <= 1)", sp.min_p));
        }

        let vocab = self.model.vocab();
        let prompt_tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        if prompt_tokens.is_empty() {
            return err("empty prompt");
        }
        let prompt_len = prompt_tokens.len();
        if prompt_len + max_tokens > self.config.n_ctx as usize {
            return err(format!(
                "prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds n_ctx ({})",
                self.config.n_ctx
            ));
        }

        // Batch must hold the whole prompt in this spike; n_ubatch stays at
        // its 512 default, so n_batch is floored at 512.
        let n_batch = (prompt_len as u32).max(512);
        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.config.n_ctx))
            .with_n_batch(n_batch);
        if let Some(n) = self.config.n_threads {
            ctx_params = ctx_params.with_n_threads(n);
        }
        if let Some(n) = self.config.n_threads_batch.or(self.config.n_threads) {
            ctx_params = ctx_params.with_n_threads_batch(n);
        }
        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| EngineError(format!("create context: {e}")))?;

        let batch_cap = n_batch as usize;
        let mut batch = LlamaBatch::new(batch_cap, 1);
        let last = (prompt_len - 1) as i32;
        for (i, token) in prompt_tokens.into_iter().enumerate() {
            batch
                .add(token, i as i32, &[0], i as i32 == last)
                .map_err(|e| EngineError(format!("batch add prompt token: {e}")))?;
        }

        let t_start = Instant::now();
        ctx.decode(&mut batch)
            .map_err(|e| EngineError(format!("decode prompt: {e}")))?;
        let prompt_elapsed = t_start.elapsed();
        let t_gen_start = Instant::now();

        let mut sampler = build_sampler(sp);
        let mut output_tokens = Vec::with_capacity(max_tokens);
        let mut n_cur = prompt_len as i32;

        for _ in 0..max_tokens {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);
            if vocab.is_eog(token) {
                break;
            }
            output_tokens.push(token);
            if output_tokens.len() == max_tokens {
                break;
            }
            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| EngineError(format!("batch add generated token: {e}")))?;
            ctx.decode(&mut batch)
                .map_err(|e| EngineError(format!("decode generated token: {e}")))?;
            n_cur += 1;
        }

        let gen_elapsed = t_gen_start.elapsed();
        let bytes = vocab.detokenize(&output_tokens, true, true);
        let text = String::from_utf8_lossy(&bytes).into_owned();

        Ok((
            text,
            GenStats {
                prompt_tokens: prompt_len,
                gen_tokens: output_tokens.len(),
                elapsed: t_start.elapsed(),
                prompt_elapsed,
                gen_elapsed,
            },
        ))
    }
}

fn build_sampler(sp: &SamplerParams) -> LlamaSampler {
    if sp.temperature == 0.0 {
        return LlamaSampler::chain_simple([LlamaSampler::greedy()]);
    }
    let mut chain: Vec<LlamaSampler> = Vec::with_capacity(4);
    if sp.top_p < 1.0 {
        chain.push(LlamaSampler::top_p(sp.top_p, 1));
    }
    if sp.min_p > 0.0 {
        chain.push(LlamaSampler::min_p(sp.min_p, 1));
    }
    chain.push(LlamaSampler::temp(sp.temperature));
    chain.push(LlamaSampler::dist(sp.seed));
    LlamaSampler::chain_simple(chain)
}
