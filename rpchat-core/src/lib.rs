//! rpchat-core: llama.cpp engine wrapper with streaming generation and
//! incremental chat sessions (phase 3a).
//!
//! API summary:
//! - [`Engine::load`] loads a GGUF model (mmap). `EngineConfig` carries the
//!   same knobs (`n_ctx`, threads, `gpu_layers`, batch size) for callers
//!   that want the struct form.
//! - [`Engine::generate_stream`] / [`Engine::generate_stream_msgs`] stream
//!   detokenized pieces through an `FnMut(&str)` callback (flushed by the
//!   caller per piece for token streaming) and return [`GenStats`].
//!   [`Engine::generate`] keeps the phase-2 signature as a wrapper.
//! - Chat-template rendering happens inside the core:
//!   [`Engine::render_chat`] first tries the template baked into the GGUF
//!   via llama-cpp-2's `chat_template` / `apply_chat_template` (available
//!   in 0.1.161), falling back to manual ChatML rendering
//!   ([`render_chatml`]) when the model has no template or applying it
//!   fails. The target Qwen model uses ChatML, which is exactly the
//!   fallback format.
//! - [`Session`] holds a persistent `LlamaContext`, the rendered message
//!   history, the token ids fed to KV (`kv_len` of them), and the full
//!   token history including sampled tokens. Each turn re-renders the
//!   whole history, tokenizes it, and verifies the cached tokens are a
//!   prefix of the new rendering (rig-r7 style): on a match only the
//!   suffix is fed; on a mismatch the KV cache is cleared and the whole
//!   prompt is re-fed ("rebuild").
//! - Per-turn variants: [`Session::chat_turn_with_system`] replaces the
//!   system message for that turn (e.g. world-info injection) and stores
//!   the replacement as the session system, so the next turn prefix-
//!   verifies against it or rebuilds if the caller restores the base
//!   system. [`Session::regenerate_reply`] re-generates the reply to a
//!   trailing user message (dropping a trailing assistant message first).
//!   [`Session::continue_reply`] continues a trailing assistant message:
//!   the GGUF chat template cannot express an open (unclosed) assistant
//!   turn, so continuation renders manual ChatML with the partial
//!   assistant text left open ([`render_chatml_open_assistant`]) — correct
//!   for the ChatML/Qwen target model, rebuild-fed rather than
//!   suffix-fed when its tokenization differs from the sampled tokens.
//! - [`Session::truncate`] rebuilds KV by feed-only replay, or (E4) drops
//!   the tail with `llama_memory_seq_rm` when the kept render is already a
//!   prefix of the cached tokens ([`truncate_fast_len`]).
//!   [`Session::load_history`] always rebuilds by feed-only replay
//!   (render kept history, decode it, sample nothing).
//! - KV persistence (E3): [`Session::save_kv_state`] writes the cached
//!   prefix via `llama_state_seq_save_file`; [`Session::load_kv_state`]
//!   restores it (replacing the cache), and [`Session::set_history`]
//!   adopts a persisted history without replay so the next turn
//!   prefix-verifies the restored tokens and rebuilds only on mismatch.

use std::fmt;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::{Duration, Instant};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::vocab::LlamaVocab;

/// Flash-attention policy for context creation (P2). `Auto` keeps
/// llama.cpp's own default (-1: enable when the backend supports it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttn {
    Auto,
    Enabled,
    Disabled,
}

impl FlashAttn {
    /// Parse `auto` / `on` / `off` (also accepts `true`/`false`).
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "on" | "true" | "1" => Ok(Self::Enabled),
            "off" | "false" | "0" => Ok(Self::Disabled),
            _ => Err(format!(
                "invalid flash-attn {value:?} (want auto|on|off)"
            )),
        }
    }
}

/// KV-cache element type (P2). Applied to both K and V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvType {
    F16,
    Q8_0,
    F32,
}

impl KvType {
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            "f32" => Ok(Self::F32),
            _ => Err(format!("invalid kv-type {value:?} (want f16|q8_0|f32)")),
        }
    }
}

/// Context-size / threading / offload options taken at model load time.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub n_ctx: u32,
    /// `None` keeps llama.cpp's own default thread count.
    pub n_threads: Option<i32>,
    pub n_threads_batch: Option<i32>,
    /// Max tokens per decode batch (prefill is chunked to this size).
    /// `0` is normalized to 512 at load.
    pub n_batch: u32,
    /// Micro-batch (physical) size. `0` keeps llama.cpp's default (512);
    /// clamped to `n_batch` when larger.
    pub n_ubatch: u32,
    /// Layers to offload to GPU. `0` leaves llama.cpp's default (CPU-only
    /// builds offload nothing); only applied when > 0.
    pub gpu_layers: u32,
    /// Flash-attention policy (P2).
    pub flash_attn: FlashAttn,
    /// KV cache type for K / V (P2).
    pub type_k: KvType,
    pub type_v: KvType,
    /// Offload KQV ops to the GPU when layers are offloaded (P2).
    pub offload_kqv: bool,
    /// Lock the model in RAM (P2; CPU-side knob).
    pub use_mlock: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            n_ctx: 2048,
            n_threads: None,
            n_threads_batch: None,
            n_batch: 512,
            n_ubatch: 0,
            gpu_layers: 0,
            flash_attn: FlashAttn::Auto,
            type_k: KvType::F16,
            type_v: KvType::F16,
            offload_kqv: true,
            use_mlock: false,
        }
    }
}

/// Sampler knobs. Defaults match the design spec's RP preset family
/// (temp 0.8 / top-p 0.95 / min-p 0.05) plus neutral repetition-control
/// values (E2): penalties off (repeat 1.0, freq/present 0) and DRY off
/// (multiplier 0), so the default chain is exactly the pre-E2 one.
#[derive(Debug, Clone)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u32,
    /// Max tokens to generate per call. Must be > 0.
    pub max_tokens: usize,
    /// Stop strings: generation stops when the accumulated reply contains
    /// one (the reply is truncated before it, and streamed pieces that are
    /// a prefix of a stop string are held back until it is decided).
    pub stop_seqs: Vec<String>,
    /// Repetition penalty (1.0 = off).
    pub repeat_penalty: f32,
    /// Last-N window for the penalties and DRY samplers (0 = disabled).
    pub repeat_last_n: i32,
    /// Frequency penalty (0.0 = off).
    pub freq_penalty: f32,
    /// Presence penalty (0.0 = off).
    pub present_penalty: f32,
    /// DRY repetition penalty multiplier (0.0 = off).
    pub dry_multiplier: f32,
    /// DRY exponential base (only used when `dry_multiplier > 0`).
    pub dry_base: f32,
    /// DRY minimum repeat length before it penalizes (0 = every repeat).
    pub dry_allowed_len: i32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            min_p: 0.05,
            seed: 1234,
            max_tokens: 256,
            stop_seqs: Vec::new(),
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            freq_penalty: 0.0,
            present_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_len: 2,
        }
    }
}

/// One chat message for template rendering / session history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

impl ChatMsg {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Token counts and timings for one generation call.
///
/// `prompt_tokens` is the number of prompt tokens actually decoded during
/// this call (for a fresh context: the whole prompt; for a [`Session`]
/// turn: only the newly fed suffix). `cached_tokens` is how many prompt
/// tokens were already in the KV cache (0 for fresh contexts).
#[derive(Debug, Clone, Copy)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub gen_tokens: usize,
    /// Total time inside the generation call (prefill fed + generation).
    pub elapsed: Duration,
    /// Time to decode the prompt tokens fed by this call.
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

fn validate_sampler(sp: &SamplerParams) -> Result<()> {
    if !sp.temperature.is_finite() || sp.temperature < 0.0 {
        return err(format!("invalid temperature {}", sp.temperature));
    }
    if !(sp.top_p > 0.0 && sp.top_p <= 1.0) {
        return err(format!("invalid top_p {} (want 0 < p <= 1)", sp.top_p));
    }
    if !(sp.min_p >= 0.0 && sp.min_p <= 1.0) {
        return err(format!("invalid min_p {} (want 0 <= p <= 1)", sp.min_p));
    }
    if sp.max_tokens == 0 {
        return err("max_tokens must be > 0");
    }
    if sp.stop_seqs.iter().any(|s| s.is_empty()) {
        return err("stop_seqs must not contain empty strings");
    }
    if !sp.repeat_penalty.is_finite() || sp.repeat_penalty <= 0.0 {
        return err(format!(
            "invalid repeat_penalty {} (want > 0, 1.0 = off)",
            sp.repeat_penalty
        ));
    }
    if sp.repeat_last_n < 0 {
        return err(format!(
            "invalid repeat_last_n {} (want >= 0, 0 = disabled)",
            sp.repeat_last_n
        ));
    }
    if !sp.freq_penalty.is_finite() || !sp.present_penalty.is_finite() {
        return err("freq_penalty/present_penalty must be finite");
    }
    if !sp.dry_multiplier.is_finite() || sp.dry_multiplier < 0.0 {
        return err(format!(
            "invalid dry_multiplier {} (want >= 0, 0 = off)",
            sp.dry_multiplier
        ));
    }
    if !sp.dry_base.is_finite() || sp.dry_base <= 1.0 {
        return err(format!("invalid dry_base {} (want > 1)", sp.dry_base));
    }
    if sp.dry_allowed_len < 0 {
        return err(format!(
            "invalid dry_allowed_len {} (want >= 0)",
            sp.dry_allowed_len
        ));
    }
    Ok(())
}

/// Manual ChatML rendering (the Qwen template format). Used as the
/// fallback when the GGUF carries no usable chat template.
pub fn render_chatml(messages: &[ChatMsg], add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

/// Render history for continuation: if the last message is an assistant
/// message it is left *open* (no trailing `<|im_end|>`, partial content
/// kept verbatim) so generation resumes mid-message. With any other
/// trailing role this is exactly a generation-prompt render. Manual
/// ChatML only — see module docs for why continue cannot use the GGUF
/// chat template.
pub fn render_chatml_open_assistant(messages: &[ChatMsg]) -> String {
    match messages.last() {
        Some(last) if last.role == "assistant" => {
            let mut out = render_chatml(&messages[..messages.len() - 1], false);
            out.push_str("<|im_start|>assistant\n");
            out.push_str(&last.content);
            out
        }
        _ => render_chatml(messages, true),
    }
}

/// Number of leading system messages in `messages` (0 or 1 in practice;
/// a session stores at most one, at index 0).
pub fn system_prefix_len(messages: &[ChatMsg]) -> usize {
    match messages.first() {
        Some(m) if m.role == "system" => 1,
        _ => 0,
    }
}

/// Clamped keep-count for [`Session::truncate`]: never more than the
/// non-system messages that exist.
pub fn truncate_keep_len(non_system_len: usize, requested: usize) -> usize {
    requested.min(non_system_len)
}

/// Fast-path decision for [`Session::truncate`] (E4): given the number of
/// cached tokens, the cached token history and the kept history's closed
/// render, return `Some(n)` when the first `n` cached tokens are exactly
/// the render (so the KV tail can be dropped with `seq_rm`). `None` means
/// the caller must rebuild by replay.
pub fn truncate_fast_len(
    cached: usize,
    history: &[LlamaToken],
    rendered: &[LlamaToken],
) -> Option<usize> {
    let n = rendered.len();
    let cached = cached.min(history.len());
    if n == 0 || n > cached {
        return None;
    }
    if common_prefix_len(&history[..cached], rendered) < n {
        return None;
    }
    Some(n)
}

/// Length of the longest common prefix of two token sequences.
pub fn common_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Decide where feeding resumes for an incremental turn.
///
/// Returns `(feed_start, rebuild)`: if the first `kv_len` cached tokens are
/// a prefix of the newly rendered tokens (and there is at least one new
/// token to feed), feeding resumes at `kv_len` and the KV cache is kept.
/// Otherwise the caller must clear the KV cache and feed from 0.
pub fn feed_plan(kv_len: usize, history: &[LlamaToken], rendered: &[LlamaToken]) -> (usize, bool) {
    if kv_len == 0 {
        return (0, false);
    }
    if rendered.len() <= kv_len {
        return (0, true);
    }
    if common_prefix_len(history, rendered) >= kv_len {
        (kv_len, false)
    } else {
        (0, true)
    }
}

/// Earliest byte position of any stop string in `text`, if any.
pub fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            best = Some(best.map_or(pos, |b: usize| b.min(pos)));
        }
    }
    best
}

/// Length of the longest suffix of `text` that is a proper prefix of some
/// stop string. Streamed output holds this much back so a stop string is
/// never partially emitted before it is recognized.
pub fn stop_holdback_len(text: &str, stops: &[String]) -> usize {
    let mut best = 0usize;
    for stop in stops {
        if stop.len() < 2 {
            continue;
        }
        let max_k = text.len().min(stop.len() - 1);
        for k in (1..=max_k).rev() {
            let start = text.len() - k;
            if text.is_char_boundary(start) && stop.starts_with(&text[start..]) {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

/// Drain the longest valid UTF-8 prefix from `bytes`, leaving an incomplete
/// trailing sequence in place (used to stream BPE pieces that may split a
/// multi-byte character). Invalid bytes are replaced lossily.
pub fn take_completed_utf8(bytes: &mut Vec<u8>) -> String {
    match std::str::from_utf8(bytes) {
        Ok(valid) => {
            let s = valid.to_owned();
            bytes.clear();
            s
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            let end = match e.error_len() {
                Some(len) => (valid_up_to + len).min(bytes.len()),
                None => valid_up_to, // incomplete trailing sequence: keep it
            };
            let s = String::from_utf8_lossy(&bytes[..end]).into_owned();
            bytes.drain(..end);
            s
        }
    }
}

pub struct Engine {
    backend: LlamaBackend,
    model: LlamaModel,
    config: EngineConfig,
}

impl Engine {
    /// Load a GGUF model from `path` (memory-mapped).
    ///
    /// `n_ctx` is the context size, `n_threads` the thread count (`None`
    /// keeps llama.cpp's default), `gpu_layers` the layers to offload
    /// (0 = none / llama.cpp default).
    pub fn load(
        path: &Path,
        n_ctx: u32,
        n_threads: Option<i32>,
        gpu_layers: u32,
    ) -> Result<Self> {
        Self::load_with_config(
            path,
            EngineConfig {
                n_ctx,
                n_threads,
                n_threads_batch: n_threads,
                n_batch: 512,
                gpu_layers,
                ..EngineConfig::default()
            },
        )
    }

    /// Load with a full [`EngineConfig`] (the phase-2 form).
    pub fn load_with_config(path: &Path, mut config: EngineConfig) -> Result<Self> {
        if config.n_ctx == 0 {
            return err("n_ctx must be > 0");
        }
        if config.n_batch == 0 {
            config.n_batch = 512;
        }
        let backend = LlamaBackend::init().map_err(|e| EngineError(format!("backend init: {e}")))?;
        let mut model_params = LlamaModelParams::default().with_use_mmap(true);
        if config.use_mlock {
            model_params = model_params.with_use_mlock(true);
        }
        if config.gpu_layers > 0 {
            model_params = model_params.with_n_gpu_layers(config.gpu_layers);
        }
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

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn batch_cap(&self) -> usize {
        (self.config.n_batch as usize)
            .min(self.config.n_ctx as usize)
            .max(1)
    }

    fn ubatch_cap(&self) -> u32 {
        let ub = if self.config.n_ubatch == 0 {
            512
        } else {
            self.config.n_ubatch
        };
        ub.min(self.batch_cap() as u32).max(1)
    }

    fn new_context(&self) -> Result<LlamaContext<'_>> {
        fn kv(t: KvType) -> llama_cpp_2::context::params::KvCacheType {
            use llama_cpp_2::context::params::KvCacheType;
            match t {
                KvType::F16 => KvCacheType::F16,
                KvType::Q8_0 => KvCacheType::Q8_0,
                KvType::F32 => KvCacheType::F32,
            }
        }
        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.config.n_ctx))
            .with_n_batch(self.batch_cap() as u32)
            .with_n_ubatch(self.ubatch_cap())
            .with_type_k(kv(self.config.type_k))
            .with_type_v(kv(self.config.type_v))
            .with_offload_kqv(self.config.offload_kqv);
        match self.config.flash_attn {
            FlashAttn::Auto => {} // llama.cpp default is LLAMA_FLASH_ATTN_TYPE_AUTO
            FlashAttn::Enabled => {
                ctx_params = ctx_params.with_flash_attention_policy(
                    llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED,
                )
            }
            FlashAttn::Disabled => {
                ctx_params = ctx_params.with_flash_attention_policy(
                    llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED,
                )
            }
        }
        if let Some(n) = self.config.n_threads {
            ctx_params = ctx_params.with_n_threads(n);
        }
        if let Some(n) = self.config.n_threads_batch.or(self.config.n_threads) {
            ctx_params = ctx_params.with_n_threads_batch(n);
        }
        self.model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| EngineError(format!("create context: {e}")))
    }

    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(text.as_bytes(), true, true)
    }

    /// Render chat messages to a prompt string. Tries the GGUF's baked-in
    /// chat template (llama-cpp-2 `apply_chat_template`) first; falls back
    /// to manual ChatML ([`render_chatml`]) if the model has no template
    /// or applying it fails.
    pub fn render_chat(
        &self,
        messages: &[ChatMsg],
        add_generation_prompt: bool,
    ) -> Result<String> {
        if let Ok(tmpl) = self.model.chat_template(None) {
            let mut msgs: Vec<LlamaChatMessage> = Vec::with_capacity(messages.len());
            let mut build_ok = true;
            for m in messages {
                match LlamaChatMessage::new(m.role.clone(), m.content.clone()) {
                    Ok(msg) => msgs.push(msg),
                    Err(_) => {
                        build_ok = false;
                        break;
                    }
                }
            }
            if build_ok {
                if let Ok(s) =
                    self.model.apply_chat_template(&tmpl, &msgs, add_generation_prompt)
                {
                    return Ok(s);
                }
            }
        }
        Ok(render_chatml(messages, add_generation_prompt))
    }

    /// Create a fresh incremental session bound to this engine.
    pub fn new_session(&self) -> Result<Session<'_>> {
        Session::new(self)
    }

    /// Create a session with an optional system message.
    pub fn new_session_with_system(&self, system: Option<&str>) -> Result<Session<'_>> {
        Session::with_system(self, system)
    }

    /// Generate for a raw prompt string, streaming pieces to `on_token`.
    /// Returns stats only; the reply text is the concatenation of pieces
    /// (minus any stop-string tail, which is held back / truncated).
    /// `sampler.max_tokens` caps generation.
    pub fn generate_stream(
        &self,
        prompt: &str,
        sampler: &SamplerParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<GenStats> {
        let (_, stats) = self.generate_internal(prompt, sampler, &mut on_token)?;
        Ok(stats)
    }

    /// Generate for chat messages: renders them with the chat template
    /// (generation prompt added), then streams like [`Self::generate_stream`].
    pub fn generate_stream_msgs(
        &self,
        messages: &[ChatMsg],
        sampler: &SamplerParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<GenStats> {
        if messages.is_empty() {
            return err("empty messages");
        }
        let prompt = self.render_chat(messages, true)?;
        let (_, stats) = self.generate_internal(&prompt, sampler, &mut on_token)?;
        Ok(stats)
    }

    /// Non-streaming generate for chat messages. Returns reply + stats.
    pub fn generate_msgs(
        &self,
        messages: &[ChatMsg],
        sampler: &SamplerParams,
    ) -> Result<(String, GenStats)> {
        if messages.is_empty() {
            return err("empty messages");
        }
        let prompt = self.render_chat(messages, true)?;
        self.generate_internal(&prompt, sampler, &mut |_| {})
    }

    /// Generate up to `max_tokens` tokens for `prompt` (phase-2 signature,
    /// kept as a wrapper over the streaming path; the explicit
    /// `max_tokens` argument wins over `sampler.max_tokens`).
    ///
    /// Returns the detokenized text (end-of-generation token excluded)
    /// plus [`GenStats`].
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampler_params: &SamplerParams,
    ) -> Result<(String, GenStats)> {
        let mut sp = sampler_params.clone();
        sp.max_tokens = max_tokens;
        self.generate_internal(prompt, &sp, &mut |_| {})
    }

    fn generate_internal(
        &self,
        prompt: &str,
        sampler: &SamplerParams,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<(String, GenStats)> {
        validate_sampler(sampler)?;
        let prompt_tokens = self.tokenize(prompt);
        if prompt_tokens.is_empty() {
            return err("empty prompt");
        }
        let prompt_len = prompt_tokens.len();
        if prompt_len + sampler.max_tokens > self.config.n_ctx as usize {
            return err(format!(
                "prompt ({prompt_len} tokens) + max_tokens ({}) exceeds n_ctx ({})",
                sampler.max_tokens, self.config.n_ctx
            ));
        }

        let mut ctx = self.new_context()?;
        let batch_cap = self.batch_cap();
        let mut batch = LlamaBatch::new(batch_cap, 1);

        let t_start = Instant::now();
        decode_tokens(&mut ctx, &mut batch, &prompt_tokens, 0, batch_cap)?;
        let prompt_elapsed = t_start.elapsed();
        let t_gen_start = Instant::now();

        let vocab = self.model.vocab();
        let run = run_generation(
            &mut ctx,
            &vocab,
            &self.model,
            prompt_len as i32,
            &mut batch,
            sampler,
            on_token,
            batch_cap,
        )?;

        let gen_elapsed = t_gen_start.elapsed();
        Ok((
            run.text,
            GenStats {
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                gen_tokens: run.tokens.len(),
                elapsed: t_start.elapsed(),
                prompt_elapsed,
                gen_elapsed,
            },
        ))
    }
}

enum TurnKind<'a> {
    NewUser(&'a str),
    Regenerate,
    Continue,
}

/// An incremental chat session: a persistent context plus the message and
/// token history needed to feed only new tokens per turn.
pub struct Session<'engine> {
    engine: &'engine Engine,
    ctx: LlamaContext<'engine>,
    system: Option<String>,
    messages: Vec<ChatMsg>,
    /// Tokens of the last rendered prompt followed by the sampled reply
    /// tokens (and the EOG token, if generation ended on one). The first
    /// `kv_len` of these are in the KV cache; the rest were sampled but
    /// not fed yet.
    token_history: Vec<LlamaToken>,
    /// Number of leading `token_history` tokens present in the KV cache.
    kv_len: usize,
}

impl<'engine> Session<'engine> {
    pub fn new(engine: &'engine Engine) -> Result<Self> {
        Self::with_system(engine, None)
    }

    pub fn with_system(engine: &'engine Engine, system: Option<&str>) -> Result<Self> {
        let ctx = engine.new_context()?;
        let messages = match system {
            Some(s) => vec![ChatMsg::system(s.to_owned())],
            None => Vec::new(),
        };
        Ok(Self {
            engine,
            ctx,
            system: system.map(str::to_owned),
            messages,
            token_history: Vec::new(),
            kv_len: 0,
        })
    }

    pub fn engine(&self) -> &Engine {
        self.engine
    }

    pub fn messages(&self) -> &[ChatMsg] {
        &self.messages
    }

    /// Tokens currently resident in the KV cache.
    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Full token history (rendered prompt + sampled tokens, last turn).
    pub fn token_history(&self) -> &[LlamaToken] {
        &self.token_history
    }

    /// Clear the KV cache and history, keeping only the system message
    /// (if any). The next turn re-feeds the whole prompt.
    pub fn reset(&mut self) {
        self.ctx.clear_kv_cache();
        self.messages = match &self.system {
            Some(s) => vec![ChatMsg::system(s.clone())],
            None => Vec::new(),
        };
        self.token_history.clear();
        self.kv_len = 0;
    }

    fn invalidate_cache(&mut self) {
        self.ctx.clear_kv_cache();
        self.token_history.clear();
        self.kv_len = 0;
    }

    /// One chat turn: append `user_text`, render the full history, feed
    /// only the new suffix (prefix-verified against the cached tokens;
    /// full rebuild on mismatch), generate a reply, and append it to the
    /// history. Pieces stream to `on_token`; returns `(reply, stats)`
    /// where `stats.prompt_tokens` is the number of tokens fed this turn
    /// and `stats.cached_tokens` the number reused from KV.
    ///
    /// On error the KV/token cache is invalidated (messages are kept), so
    /// the next turn rebuilds from scratch; call [`Self::reset`] if the
    /// history itself should also be discarded.
    pub fn chat_turn(
        &mut self,
        user_text: &str,
        sampler: &SamplerParams,
        on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.chat_turn_with_system(user_text, None, sampler, on_token)
    }

    /// Like [`Self::chat_turn`] but with a per-turn system override:
    /// `Some(system)` replaces the system message for this turn (stored
    /// as the new session system; `Some("")` means no system message),
    /// `None` keeps the stored system. A changed system fails the
    /// prefix check and rebuilds KV from scratch for this turn.
    pub fn chat_turn_with_system(
        &mut self,
        user_text: &str,
        system_override: Option<&str>,
        sampler: &SamplerParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.run_turn(
            system_override,
            TurnKind::NewUser(user_text),
            sampler,
            &mut on_token,
        )
    }

    /// Re-generate the reply to the trailing user message: a trailing
    /// assistant message (if any) is dropped first, then a fresh reply
    /// is generated (streamed pieces are the full fresh reply). Returns
    /// `(reply, stats)` like [`Self::chat_turn`].
    pub fn regenerate_reply(
        &mut self,
        sampler: &SamplerParams,
        on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.regenerate_reply_with_system(None, sampler, on_token)
    }

    /// [`Self::regenerate_reply`] with a per-turn system override (see
    /// [`Self::chat_turn_with_system`]).
    pub fn regenerate_reply_with_system(
        &mut self,
        system_override: Option<&str>,
        sampler: &SamplerParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.run_turn(system_override, TurnKind::Regenerate, sampler, &mut on_token)
    }

    /// Continue the trailing assistant message: the partial assistant
    /// text is left open (manual ChatML render, see module docs), the
    /// continuation is generated and streamed (pieces are the
    /// continuation only), and the stored assistant message becomes
    /// partial + continuation. Returns `(full_reply, stats)` where
    /// `stats.gen_tokens` counts continuation tokens only. With a
    /// trailing user message this behaves like
    /// [`Self::regenerate_reply`].
    pub fn continue_reply(
        &mut self,
        sampler: &SamplerParams,
        on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.continue_reply_with_system(None, sampler, on_token)
    }

    /// [`Self::continue_reply`] with a per-turn system override (see
    /// [`Self::chat_turn_with_system`]).
    pub fn continue_reply_with_system(
        &mut self,
        system_override: Option<&str>,
        sampler: &SamplerParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<(String, GenStats)> {
        self.run_turn(system_override, TurnKind::Continue, sampler, &mut on_token)
    }

    /// Replace the non-system history and rebuild KV by feed-only
    /// replay (render, decode, sample nothing). System-role entries in
    /// `history` are ignored; the session's stored system is kept.
    /// This is how a persisted history is lazily restored into a fresh
    /// session. On error the cache is left cleared (messages kept).
    pub fn load_history(&mut self, history: &[ChatMsg]) -> Result<()> {
        self.set_history(history);
        self.rebuild_kv()
    }

    /// Replace the non-system history WITHOUT touching the KV cache (no
    /// replay). System-role entries in `history` are ignored; the
    /// session's stored system is kept. Intended for resume flows that
    /// restore the matching KV right after ([`Self::load_kv_state`]); if
    /// the cached tokens do not match the next rendering the next turn
    /// rebuilds anyway, so this is always safe.
    pub fn set_history(&mut self, history: &[ChatMsg]) {
        let mut msgs = Vec::with_capacity(history.len() + 1);
        if let Some(s) = &self.system {
            msgs.push(ChatMsg::system(s.clone()));
        }
        msgs.extend(
            history
                .iter()
                .filter(|m| m.role != "system")
                .cloned(),
        );
        self.messages = msgs;
    }

    /// Tokens of the closed rendering of the current history (no
    /// generation prompt). Empty history renders to an empty vec.
    pub fn render_history_tokens(&self) -> Result<Vec<LlamaToken>> {
        if self.messages.is_empty() {
            return Ok(Vec::new());
        }
        let rendered = self.engine.render_chat(&self.messages, false)?;
        Ok(self.engine.tokenize(&rendered))
    }

    /// Token ids of the cached KV prefix (for sidecar/checksum bookkeeping
    /// by persistence layers).
    pub fn kv_token_ids(&self) -> Vec<i32> {
        self.token_history[..self.kv_len.min(self.token_history.len())]
            .iter()
            .map(|t| t.0)
            .collect()
    }

    /// Token ids of the closed rendering of the current history (no
    /// generation prompt); empty history yields an empty vec.
    pub fn history_token_ids(&self) -> Result<Vec<i32>> {
        Ok(self.render_history_tokens()?.iter().map(|t| t.0).collect())
    }

    /// Save the KV state of the cached prefix (`kv_len` tokens) to
    /// `path` via `llama_state_seq_*`. Returns the number of tokens saved.
    /// Errors when there is no cached state to save.
    pub fn save_kv_state(&self, path: &Path) -> Result<usize> {
        if self.kv_len == 0 {
            return err("no KV state to save (kv_len = 0)");
        }
        let n = self.kv_len.min(self.token_history.len());
        self.ctx
            .state_seq_save_file(path, 0, &self.token_history[..n])
            .map_err(|e| {
                EngineError(format!("save KV state {}: {e}", path.display()))
            })?;
        Ok(n)
    }

    /// Load a KV state saved by [`Self::save_kv_state`] into this session,
    /// replacing the KV cache and token history. Returns the number of
    /// restored tokens. The next turn prefix-verifies the restored tokens
    /// against its rendering and rebuilds on mismatch, so a stale or
    /// foreign state file is safe (just useless).
    pub fn load_kv_state(&mut self, path: &Path) -> Result<usize> {
        self.invalidate_cache();
        let max_tokens = self.engine.config.n_ctx as usize;
        let (tokens, _bytes) = self
            .ctx
            .state_seq_load_file(path, 0, max_tokens)
            .map_err(|e| {
                EngineError(format!("load KV state {}: {e}", path.display()))
            })?;
        if tokens.is_empty() {
            return err(format!("KV state {} contains no tokens", path.display()));
        }
        if tokens.len() > max_tokens {
            return err(format!(
                "KV state {} has {} tokens > n_ctx {max_tokens}",
                path.display(),
                tokens.len()
            ));
        }
        self.token_history = tokens;
        self.kv_len = self.token_history.len();
        Ok(self.kv_len)
    }

    /// Keep only the first `keep_messages` non-system messages (the
    /// system message, if any, is always kept).
    ///
    /// Fast path (E4): when the kept history's closed render is already a
    /// prefix of the cached tokens, the KV tail is dropped with
    /// `llama_memory_seq_rm` instead of replaying. Otherwise (or if the
    /// partial removal fails) KV is rebuilt by feed-only replay.
    /// `keep_messages` is clamped to the current non-system length
    /// ([`truncate_keep_len`]).
    pub fn truncate(&mut self, keep_messages: usize) -> Result<()> {
        let prefix = system_prefix_len(&self.messages);
        let non_system = self.messages.len() - prefix;
        let keep = truncate_keep_len(non_system, keep_messages);
        self.messages.truncate(prefix + keep);
        if self.kv_len > 0 {
            if let Ok(tokens) = self.render_history_tokens() {
                if let Some(n) =
                    truncate_fast_len(self.kv_len, &self.token_history, &tokens)
                {
                    if n == self.kv_len.min(self.token_history.len()) {
                        return Ok(()); // nothing to drop
                    }
                    // `None` end bound removes everything from n on.
                    if self.ctx.kv_cache_seq_rm(0, Some(n as u32), None).is_ok() {
                        self.kv_len = n;
                        self.token_history.truncate(n);
                        return Ok(());
                    }
                }
            }
        }
        self.rebuild_kv()
    }

    /// Feed-only replay of `self.messages` into a cleared KV cache.
    /// Leaves `token_history`/`kv_len` describing the rendered history
    /// (closed turns, no generation prompt) so the next turn's render
    /// prefix-verifies and feeds only its suffix. On error the cache
    /// stays cleared and messages are kept.
    fn rebuild_kv(&mut self) -> Result<()> {
        self.invalidate_cache();
        if self.messages.is_empty() {
            return Ok(());
        }
        let rendered = self.engine.render_chat(&self.messages, false)?;
        if rendered.is_empty() {
            return Ok(());
        }
        let tokens = self.engine.tokenize(&rendered);
        if tokens.is_empty() {
            return Ok(());
        }
        let n_ctx = self.engine.config.n_ctx as usize;
        if tokens.len() > n_ctx {
            return err(format!(
                "history ({} tokens) exceeds n_ctx ({n_ctx}); cache left cleared",
                tokens.len()
            ));
        }
        let batch_cap = self.engine.batch_cap();
        let mut batch = LlamaBatch::new(batch_cap, 1);
        if let Err(e) = decode_tokens(&mut self.ctx, &mut batch, &tokens, 0, batch_cap) {
            self.invalidate_cache();
            return Err(e);
        }
        self.kv_len = tokens.len();
        self.token_history = tokens;
        Ok(())
    }

    fn run_turn(
        &mut self,
        system_override: Option<&str>,
        kind: TurnKind<'_>,
        sampler: &SamplerParams,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<(String, GenStats)> {
        validate_sampler(sampler)?;
        let n_ctx = self.engine.config.n_ctx as usize;

        // Effective system: override wins (empty = none), else stored.
        let effective_system: Option<String> = match system_override {
            Some(s) if !s.is_empty() => Some(s.to_owned()),
            Some(_) => None,
            None => self.system.clone(),
        };
        let old_prefix = system_prefix_len(&self.messages);
        let mut candidate: Vec<ChatMsg> = Vec::with_capacity(self.messages.len() + 1);
        if let Some(s) = &effective_system {
            candidate.push(ChatMsg::system(s.clone()));
        }
        candidate.extend(self.messages[old_prefix..].iter().cloned());

        let mut open_assistant = false;
        let mut partial_prefix = String::new();
        match kind {
            TurnKind::NewUser(user_text) => {
                if user_text.is_empty() {
                    return err("empty user_text");
                }
                candidate.push(ChatMsg::user(user_text));
            }
            TurnKind::Regenerate => {
                if matches!(candidate.last(), Some(m) if m.role == "assistant") {
                    candidate.pop();
                }
                if !matches!(candidate.last(), Some(m) if m.role == "user") {
                    return err("regenerate requires a trailing user message");
                }
            }
            TurnKind::Continue => match candidate.last() {
                Some(m) if m.role == "assistant" => {
                    open_assistant = true;
                    partial_prefix = m.content.clone();
                }
                Some(m) if m.role == "user" => {}
                _ => {
                    return err(
                        "continue requires a trailing assistant or user message",
                    )
                }
            },
        }

        let rendered = if open_assistant {
            // Chat templates cannot express an open assistant turn; use
            // manual ChatML (the Qwen target format). See module docs.
            render_chatml_open_assistant(&candidate)
        } else {
            self.engine.render_chat(&candidate, true)?
        };
        let rendered_tokens = self.engine.tokenize(&rendered);
        if rendered_tokens.is_empty() {
            return err("empty rendered prompt");
        }
        if rendered_tokens.len() + sampler.max_tokens > n_ctx {
            return err(format!(
                "prompt ({} tokens) + max_tokens ({}) exceeds n_ctx ({n_ctx})",
                rendered_tokens.len(),
                sampler.max_tokens
            ));
        }

        let (feed_start, rebuild) =
            feed_plan(self.kv_len, &self.token_history, &rendered_tokens);
        if rebuild {
            self.ctx.clear_kv_cache();
            self.token_history.clear();
            self.kv_len = 0;
        }
        let cached_tokens = self.kv_len;
        debug_assert_eq!(feed_start, cached_tokens);
        let suffix = &rendered_tokens[feed_start..];
        if suffix.is_empty() {
            // feed_plan guarantees this cannot happen; be loud if it does.
            self.invalidate_cache();
            return err("internal: empty incremental suffix");
        }

        // Commit candidate messages only once the size check passed.
        self.messages = candidate;
        self.system = effective_system;

        let batch_cap = self.engine.batch_cap();
        let mut batch = LlamaBatch::new(batch_cap, 1);
        let t_start = Instant::now();
        if let Err(e) = decode_tokens(&mut self.ctx, &mut batch, suffix, feed_start as i32, batch_cap)
        {
            self.invalidate_cache();
            return Err(e);
        }
        let prompt_elapsed = t_start.elapsed();
        let t_gen_start = Instant::now();

        let run = {
            let vocab = self.engine.model.vocab();
            match run_generation(
                &mut self.ctx,
                &vocab,
                &self.engine.model,
                rendered_tokens.len() as i32,
                &mut batch,
                sampler,
                on_token,
                batch_cap,
            ) {
                Ok(r) => r,
                Err(e) => {
                    self.invalidate_cache();
                    return Err(e);
                }
            }
        };
        let gen_elapsed = t_gen_start.elapsed();

        // New cached state: rendered prompt tokens (first
        // `rendered_tokens.len()` are now in KV except any sampled-but-
        // unfed tail), then the sampled reply tokens, then the EOG token
        // if generation ended on one (also not fed yet; the next turn's
        // rendering contains it and prefix-verify will feed it then).
        let mut history = rendered_tokens.clone();
        history.extend(run.tokens.iter().copied());
        if let Some(eog) = run.eog {
            history.push(eog);
        }
        self.token_history = history;
        self.kv_len = rendered_tokens.len() + run.fed_tokens;

        let stats = GenStats {
            prompt_tokens: suffix.len(),
            cached_tokens,
            gen_tokens: run.tokens.len(),
            elapsed: t_start.elapsed(),
            prompt_elapsed,
            gen_elapsed,
        };
        if open_assistant {
            let full = format!("{partial_prefix}{}", run.text);
            if let Some(last) = self.messages.last_mut() {
                last.content = full.clone();
            }
            Ok((full, stats))
        } else {
            self.messages.push(ChatMsg::assistant(run.text.clone()));
            Ok((run.text, stats))
        }
    }
}

/// Decode `tokens` at positions `start_pos..` in chunks of at most
/// `batch_cap`. Only the very last token overall gets `logits = true`.
/// On return, `batch` holds the last chunk (for sampler indexing).
fn decode_tokens(
    ctx: &mut LlamaContext,
    batch: &mut LlamaBatch,
    tokens: &[LlamaToken],
    start_pos: i32,
    batch_cap: usize,
) -> Result<()> {
    if tokens.is_empty() {
        return err("decode_tokens: no tokens");
    }
    let total_chunks = tokens.len().div_ceil(batch_cap);
    for (chunk_idx, chunk) in tokens.chunks(batch_cap).enumerate() {
        batch.clear();
        let is_last_chunk = chunk_idx + 1 == total_chunks;
        for (j, token) in chunk.iter().enumerate() {
            let pos = start_pos + (chunk_idx * batch_cap + j) as i32;
            let logits = is_last_chunk && j + 1 == chunk.len();
            batch
                .add(*token, pos, &[0], logits)
                .map_err(|e| EngineError(format!("batch add prompt token: {e}")))?;
        }
        ctx.decode(batch)
            .map_err(|e| EngineError(format!("decode prompt: {e}")))?;
    }
    Ok(())
}

struct GenRun {
    text: String,
    /// All sampled non-EOG tokens, in order (including a final unfed
    /// token when stopping on max_tokens / stop string).
    tokens: Vec<LlamaToken>,
    eog: Option<LlamaToken>,
    /// How many of `tokens` were fed back through decode.
    fed_tokens: usize,
}

/// Sampling loop. `batch` must hold the just-decoded chunk whose last
/// token should be sampled from; `start_pos` is the position the next
/// generated token will occupy. Streams pieces to `on_token` (with
/// stop-string holdback) and returns the authoritative reply text.
fn run_generation(
    ctx: &mut LlamaContext,
    vocab: &LlamaVocab,
    model: &LlamaModel,
    start_pos: i32,
    batch: &mut LlamaBatch,
    sampler: &SamplerParams,
    on_token: &mut dyn FnMut(&str),
    _batch_cap: usize,
) -> Result<GenRun> {
    let mut chain = build_sampler(sampler, model);
    let mut text = String::new();
    let mut emitted = 0usize;
    let mut pending_bytes: Vec<u8> = Vec::new();
    let mut tokens: Vec<LlamaToken> = Vec::with_capacity(sampler.max_tokens);
    let mut fed_tokens = 0usize;
    let mut eog: Option<LlamaToken> = None;
    let mut stopped_by_stop = false;
    let mut n_cur = start_pos;
    let mut sample_idx = batch.n_tokens() - 1;

    for _ in 0..sampler.max_tokens {
        let token = chain.sample(ctx, sample_idx);
        chain.accept(token);
        if vocab.is_eog(token) {
            eog = Some(token);
            break;
        }
        tokens.push(token);

        pending_bytes.extend(vocab.token_to_piece(token, false, None));
        let completed = take_completed_utf8(&mut pending_bytes);
        if !completed.is_empty() {
            text.push_str(&completed);
            if let Some(pos) = find_stop(&text, &sampler.stop_seqs) {
                if pos > emitted {
                    let piece = text[emitted..pos].to_string();
                    on_token(&piece);
                }
                text.truncate(pos);
                stopped_by_stop = true;
                break;
            }
            let hold = stop_holdback_len(&text, &sampler.stop_seqs);
            let emit_end = text.len() - hold;
            if emit_end > emitted {
                let piece = text[emitted..emit_end].to_string();
                on_token(&piece);
                emitted = emit_end;
            }
        }

        if tokens.len() >= sampler.max_tokens {
            break;
        }
        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .map_err(|e| EngineError(format!("batch add generated token: {e}")))?;
        ctx.decode(batch)
            .map_err(|e| EngineError(format!("decode generated token: {e}")))?;
        n_cur += 1;
        fed_tokens += 1;
        sample_idx = 0;
    }

    if !stopped_by_stop {
        if !pending_bytes.is_empty() {
            let lossy = String::from_utf8_lossy(&pending_bytes).into_owned();
            text.push_str(&lossy);
        }
        if let Some(pos) = find_stop(&text, &sampler.stop_seqs) {
            if pos > emitted {
                let piece = text[emitted..pos].to_string();
                on_token(&piece);
            }
            text.truncate(pos);
        } else if text.len() > emitted {
            let piece = text[emitted..].to_string();
            on_token(&piece);
        }
    }

    Ok(GenRun {
        text,
        tokens,
        eog,
        fed_tokens,
    })
}

/// One step of the sampler chain in application order. A pure description
/// of [`build_sampler`] so the params-to-chain mapping is unit-testable
/// without loading a model.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplerStep {
    /// Repetition/frequency/presence penalties.
    Penalties {
        last_n: i32,
        repeat: f32,
        freq: f32,
        present: f32,
    },
    /// DRY repetition penalty (sequence breakers: newline).
    Dry {
        multiplier: f32,
        base: f32,
        allowed_len: i32,
        last_n: i32,
    },
    TopP(f32),
    MinP(f32),
    Temp(f32),
    Dist(u32),
    Greedy,
}

/// Map sampler params to ordered chain steps.
///
/// Order: penalties, DRY, then truncation/temperature/distribution - the
/// llama.cpp convention (penalties act on logits before truncation).
/// Neutral values are omitted (`repeat_penalty` 1.0 with zero
/// freq/present, `dry_multiplier` 0), so [`SamplerParams::default`]
/// yields exactly the pre-E2 chain. Temperature 0 selects greedy sampling
/// (after any configured penalties).
pub fn sampler_steps(sp: &SamplerParams) -> Vec<SamplerStep> {
    let mut steps = Vec::new();
    if sp.repeat_last_n > 0
        && (sp.repeat_penalty != 1.0 || sp.freq_penalty != 0.0 || sp.present_penalty != 0.0)
    {
        steps.push(SamplerStep::Penalties {
            last_n: sp.repeat_last_n,
            repeat: sp.repeat_penalty,
            freq: sp.freq_penalty,
            present: sp.present_penalty,
        });
    }
    if sp.dry_multiplier > 0.0 && sp.repeat_last_n > 0 {
        steps.push(SamplerStep::Dry {
            multiplier: sp.dry_multiplier,
            base: sp.dry_base,
            allowed_len: sp.dry_allowed_len,
            last_n: sp.repeat_last_n,
        });
    }
    if sp.temperature == 0.0 {
        steps.push(SamplerStep::Greedy);
        return steps;
    }
    if sp.top_p < 1.0 {
        steps.push(SamplerStep::TopP(sp.top_p));
    }
    if sp.min_p > 0.0 {
        steps.push(SamplerStep::MinP(sp.min_p));
    }
    steps.push(SamplerStep::Temp(sp.temperature));
    steps.push(SamplerStep::Dist(sp.seed));
    steps
}

fn build_sampler(sp: &SamplerParams, model: &LlamaModel) -> LlamaSampler {
    let steps = sampler_steps(sp);
    let mut chain: Vec<LlamaSampler> = Vec::with_capacity(steps.len());
    for step in steps {
        chain.push(match step {
            SamplerStep::Penalties {
                last_n,
                repeat,
                freq,
                present,
            } => LlamaSampler::penalties(model.n_vocab(), last_n, repeat, freq, present),
            SamplerStep::Dry {
                multiplier,
                base,
                allowed_len,
                last_n,
            } => LlamaSampler::dry(model, multiplier, base, allowed_len, last_n, ["\n"]),
            SamplerStep::TopP(p) => LlamaSampler::top_p(p, 1),
            SamplerStep::MinP(p) => LlamaSampler::min_p(p, 1),
            SamplerStep::Temp(t) => LlamaSampler::temp(t),
            SamplerStep::Dist(seed) => LlamaSampler::dist(seed),
            SamplerStep::Greedy => LlamaSampler::greedy(),
        });
    }
    LlamaSampler::chain_simple(chain)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().map(|&i| LlamaToken::new(i)).collect()
    }

    #[test]
    fn render_chatml_with_generation_prompt() {
        let msgs = vec![
            ChatMsg::system("You are Mira."),
            ChatMsg::user("Hello?"),
        ];
        let rendered = render_chatml(&msgs, true);
        assert_eq!(
            rendered,
            "<|im_start|>system\nYou are Mira.<|im_end|>\n\
             <|im_start|>user\nHello?<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn render_chatml_without_generation_prompt_and_with_assistant() {
        let msgs = vec![
            ChatMsg::user("Hi"),
            ChatMsg::assistant("Hello there."),
            ChatMsg::user("Again?"),
        ];
        let rendered = render_chatml(&msgs, false);
        assert_eq!(
            rendered,
            "<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello there.<|im_end|>\n\
             <|im_start|>user\nAgain?<|im_end|>\n"
        );
        assert!(!rendered.ends_with("assistant\n"));
    }

    #[test]
    fn feed_plan_incremental_when_prefix_matches() {
        let history = toks(&[1, 2, 3, 9, 9]); // 3 fed, 2 sampled-not-fed
        let rendered = toks(&[1, 2, 3, 9, 9, 4, 5]);
        assert_eq!(feed_plan(3, &history, &rendered), (3, false));
    }

    #[test]
    fn feed_plan_rebuild_on_mismatch_or_short_render() {
        let history = toks(&[1, 2, 3, 9]);
        let mismatched = toks(&[1, 2, 7, 4, 5, 6]);
        assert_eq!(feed_plan(3, &history, &mismatched), (0, true));
        let shorter = toks(&[1, 2, 3]);
        assert_eq!(feed_plan(3, &history, &shorter), (0, true));
        assert_eq!(feed_plan(0, &history, &shorter), (0, false));
    }

    #[test]
    fn truncate_fast_len_only_when_render_is_cached_prefix() {
        let history = toks(&[1, 2, 3, 4, 5]);
        // Kept render is a strict prefix: drop the tail.
        assert_eq!(truncate_fast_len(5, &history, &toks(&[1, 2, 3])), Some(3));
        // Equal length: fast path with nothing to drop (caller no-ops).
        assert_eq!(truncate_fast_len(5, &history, &toks(&[1, 2, 3, 4, 5])), Some(5));
        // Render longer than cache or diverging: rebuild.
        assert_eq!(truncate_fast_len(3, &history, &toks(&[1, 2, 3, 4])), None);
        assert_eq!(truncate_fast_len(5, &history, &toks(&[1, 2, 9])), None);
        // Empty render or empty cache: rebuild/no-op handled by caller.
        assert_eq!(truncate_fast_len(5, &history, &[]), None);
        assert_eq!(truncate_fast_len(0, &history, &toks(&[1])), None);
        // kv_len is clamped to the history length.
        assert_eq!(truncate_fast_len(9, &toks(&[1, 2]), &toks(&[1])), Some(1));
    }

    #[test]
    fn common_prefix_len_basics() {
        assert_eq!(common_prefix_len(&toks(&[1, 2, 3]), &toks(&[1, 2, 4])), 2);
        assert_eq!(common_prefix_len(&[], &toks(&[1])), 0);
        assert_eq!(common_prefix_len(&toks(&[1]), &[]), 0);
    }

    #[test]
    fn stop_helpers() {
        let stops = vec!["<|im_end|>".to_string(), "STOP".to_string()];
        assert_eq!(find_stop("hello STOP world", &stops), Some(6));
        assert_eq!(find_stop("hello", &stops), None);
        assert_eq!(find_stop("x<|im_end|>", &stops), Some(1));
        // Longest suffix that is a proper prefix of a stop string.
        assert_eq!(stop_holdback_len("hello <|im", &stops), 4);
        assert_eq!(stop_holdback_len("hello ST", &stops), 2);
        assert_eq!(stop_holdback_len("hello", &stops), 0);
        // A full stop string is handled by find_stop, not holdback.
        assert_eq!(stop_holdback_len("hello STOP", &stops), 0);
        assert_eq!(stop_holdback_len("hello", &[]), 0);
    }

    #[test]
    fn take_completed_utf8_splits_multibyte() {
        let mut pending: Vec<u8> = Vec::new();
        // 'é' = 0xC3 0xA9, fed one byte at a time.
        pending.extend_from_slice("h".as_bytes());
        assert_eq!(take_completed_utf8(&mut pending), "h");
        pending.push(0xC3);
        assert_eq!(take_completed_utf8(&mut pending), "");
        pending.push(0xA9);
        assert_eq!(take_completed_utf8(&mut pending), "é");
        // Invalid byte is replaced, not held forever.
        pending.push(0xFF);
        assert_eq!(take_completed_utf8(&mut pending), "\u{FFFD}");
        assert!(pending.is_empty());
    }

    #[test]
    fn validate_sampler_accepts_default_and_rejects_bad() {
        assert!(validate_sampler(&SamplerParams::default()).is_ok());
        let mut sp = SamplerParams::default();
        sp.max_tokens = 0;
        assert!(validate_sampler(&sp).is_err());
        sp.max_tokens = 16;
        sp.top_p = 0.0;
        assert!(validate_sampler(&sp).is_err());
        sp.top_p = 0.95;
        sp.stop_seqs = vec![String::new()];
        assert!(validate_sampler(&sp).is_err());
        sp.stop_seqs.clear();
        sp.repeat_penalty = 0.0;
        assert!(validate_sampler(&sp).is_err());
        sp.repeat_penalty = 1.0;
        sp.repeat_last_n = -1;
        assert!(validate_sampler(&sp).is_err());
        sp.repeat_last_n = 64;
        sp.dry_base = 1.0;
        assert!(validate_sampler(&sp).is_err());
    }

    #[test]
    fn sampler_steps_default_is_pre_e2_chain() {
        // Neutral penalties + DRY off: exactly top_p, min_p, temp, dist.
        assert_eq!(
            sampler_steps(&SamplerParams::default()),
            vec![
                SamplerStep::TopP(0.95),
                SamplerStep::MinP(0.05),
                SamplerStep::Temp(0.8),
                SamplerStep::Dist(1234),
            ]
        );
    }

    #[test]
    fn sampler_steps_greedy_when_temp_zero() {
        let mut sp = SamplerParams::default();
        sp.temperature = 0.0;
        assert_eq!(sampler_steps(&sp), vec![SamplerStep::Greedy]);
        // Penalties still apply before greedy when configured.
        sp.repeat_penalty = 1.1;
        assert_eq!(
            sampler_steps(&sp),
            vec![
                SamplerStep::Penalties {
                    last_n: 64,
                    repeat: 1.1,
                    freq: 0.0,
                    present: 0.0,
                },
                SamplerStep::Greedy,
            ]
        );
    }

    #[test]
    fn sampler_steps_penalties_then_dry_before_truncation() {
        let mut sp = SamplerParams::default();
        sp.repeat_penalty = 1.15;
        sp.freq_penalty = 0.1;
        sp.present_penalty = 0.2;
        sp.dry_multiplier = 0.8;
        let steps = sampler_steps(&sp);
        assert_eq!(
            steps[0],
            SamplerStep::Penalties {
                last_n: 64,
                repeat: 1.15,
                freq: 0.1,
                present: 0.2,
            }
        );
        assert_eq!(
            steps[1],
            SamplerStep::Dry {
                multiplier: 0.8,
                base: 1.75,
                allowed_len: 2,
                last_n: 64,
            }
        );
        assert_eq!(steps[2], SamplerStep::TopP(0.95));
        // repeat_last_n = 0 disables both repetition samplers.
        sp.repeat_last_n = 0;
        assert_eq!(
            sampler_steps(&sp),
            vec![
                SamplerStep::TopP(0.95),
                SamplerStep::MinP(0.05),
                SamplerStep::Temp(0.8),
                SamplerStep::Dist(1234),
            ]
        );
    }

    #[test]
    fn render_chatml_open_assistant_leaves_partial_open() {
        let msgs = vec![
            ChatMsg::system("You are Mira."),
            ChatMsg::user("Hello?"),
            ChatMsg::assistant("Half a sent"),
        ];
        let rendered = render_chatml_open_assistant(&msgs);
        assert_eq!(
            rendered,
            "<|im_start|>system\nYou are Mira.<|im_end|>\n\
             <|im_start|>user\nHello?<|im_end|>\n\
             <|im_start|>assistant\nHalf a sent"
        );
        assert!(!rendered.ends_with("<|im_end|>\n"));
    }

    #[test]
    fn render_chatml_open_assistant_without_assistant_adds_gen_prompt() {
        let msgs = vec![ChatMsg::user("Hi")];
        assert_eq!(
            render_chatml_open_assistant(&msgs),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(render_chatml_open_assistant(&[]), "<|im_start|>assistant\n");
        // Empty partial assistant renders like a fresh generation prompt.
        let msgs = vec![ChatMsg::user("Hi"), ChatMsg::assistant("")];
        assert_eq!(
            render_chatml_open_assistant(&msgs),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn truncate_keep_len_clamps_to_non_system_len() {
        assert_eq!(truncate_keep_len(4, 0), 0);
        assert_eq!(truncate_keep_len(4, 2), 2);
        assert_eq!(truncate_keep_len(4, 4), 4);
        assert_eq!(truncate_keep_len(4, 99), 4);
        assert_eq!(truncate_keep_len(0, 3), 0);
    }

    #[test]
    fn system_prefix_len_detects_only_leading_system() {
        assert_eq!(system_prefix_len(&[]), 0);
        assert_eq!(system_prefix_len(&[ChatMsg::user("x")]), 0);
        assert_eq!(
            system_prefix_len(&[ChatMsg::system("s"), ChatMsg::user("x")]),
            1
        );
        // A system message elsewhere is not the stored system slot.
        assert_eq!(
            system_prefix_len(&[ChatMsg::user("x"), ChatMsg::system("s")]),
            0
        );
    }

    #[test]
    #[ignore = "needs a GGUF model via RPCHAT_TEST_MODEL"]
    fn model_generate_stream_smoke() {
        let Ok(path) = std::env::var("RPCHAT_TEST_MODEL") else {
            return;
        };
        let engine = Engine::load(Path::new(&path), 2048, Some(4), 0).expect("load model");
        let msgs = vec![
            ChatMsg::system("You are helpful."),
            ChatMsg::user("Say hello."),
        ];
        let mut sp = SamplerParams::default();
        sp.temperature = 0.0;
        sp.max_tokens = 16;
        let mut collected = String::new();
        let stats = engine
            .generate_stream_msgs(&msgs, &sp, |piece| collected.push_str(piece))
            .expect("generate");
        assert!(stats.gen_tokens > 0, "expected at least one generated token");
        assert!(!collected.is_empty(), "expected streamed text");
    }

    #[test]
    #[ignore = "needs a GGUF model via RPCHAT_TEST_MODEL"]
    fn model_kv_state_save_load_roundtrip() {
        let Ok(path) = std::env::var("RPCHAT_TEST_MODEL") else {
            return;
        };
        let engine = Engine::load(Path::new(&path), 2048, Some(4), 0).expect("load model");
        let mut sp = SamplerParams::default();
        sp.temperature = 0.0;
        sp.max_tokens = 8;
        let mut a = engine.new_session_with_system(Some("You are terse.")).unwrap();
        let (reply1, _) = a.chat_turn("Name a color.", &sp, |_| {}).unwrap();
        let mut b = engine.new_session_with_system(Some("You are terse.")).unwrap();
        let state = std::env::temp_dir().join(format!("rpchat-kv-{}.bin", std::process::id()));
        let saved = a.save_kv_state(&state).expect("save kv");
        assert!(saved > 0);
        b.set_history(a.messages());
        let loaded = b.load_kv_state(&state).expect("load kv");
        assert_eq!(loaded, saved);
        let (reply2, stats) = b.chat_turn("Name another color.", &sp, |_| {}).unwrap();
        assert!(stats.cached_tokens > 0, "expected KV reuse after load");
        assert!(!reply1.is_empty() && !reply2.is_empty());
        let _ = std::fs::remove_file(&state);
    }
}
