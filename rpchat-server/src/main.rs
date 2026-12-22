//! rpchat-server: axum HTTP server for rpchat-core (phase 3b + app features).
//!
//! Endpoints:
//! - `GET /api/health` -> `{ok, ready, model_path, ctx, backend, gpu_layers,
//!   compiled_backend}` (`ready` is false until the startup warmup decode
//!   finished - P2b; `backend` is `"vulkan"` only when this binary was
//!   compiled with the `vulkan` feature AND `gpu_layers > 0` at runtime;
//!   `compiled_backend` reports the compile-time choice alone).
//! - `GET /api/characters` -> `{characters:[{id,name,persona,setting,first_message}]}`
//! - `POST /api/characters` `{character:{id?,name,persona,setting,first_message}}`
//!   -> `{character}` (upsert; id assigned from a name slug when absent)
//! - `DELETE /api/characters/{id}` -> `{ok, id}`
//! - `GET /api/sessions` -> `{sessions:[{id,name,messages:int,updated_ms}]}`,
//!   newest first; `messages` is a count.
//! - `GET /api/session/{id}` -> `{id,character,prompt_extras,
//!   messages:[{role,content}],sampler}`
//! - `POST /api/session` `{character?, prompt_extras?}` -> `{session_id}`
//!   (persisted empty session; the character's `first_message` is stored
//!   on the card, NOT seeded as a message — frontends render it and may
//!   re-import it via the import endpoint)
//! - `POST /api/session/import` `{character?, prompt_extras?,
//!   messages:[{role,content}]}` -> `{session_id}` (persisted history;
//!   `system`-role entries are stripped, the system prompt is always
//!   derived from the character card + prompt_extras)
//! - `DELETE /api/session/{id}` -> `{ok, session_id}` (also legacy
//!   `DELETE /api/session` with a `{session_id}` body)
//! - `POST /api/chat` `{session_id?, character?, message,
//!   prompt_extras?{identity,style,reminder},
//!   sampler?{temp,top_p,min_p,max_tokens,seed,repeat_penalty,repeat_last_n,
//!   freq_penalty,present_penalty,dry_multiplier,dry_base,dry_allowed_len},
//!   worldinfo?[{keys,content,enabled}]}` -> SSE `token{text}` /
//!   `done{session_id,reply,stats{fed_tokens,cached_tokens,gen_tokens,
//!   tok_per_sec,elapsed_ms}}` / `error{message,session_id}`.
//!   An absent or unknown `session_id` auto-creates a session from
//!   `character` + `prompt_extras` (back-compat with the phase-3b flow).
//!   For a known session a supplied `character`/`prompt_extras` that
//!   differs from the stored one updates the stored entry (persisted) and
//!   drops the cached core so the turn rebuilds under the new card;
//!   otherwise the stored values win.
//!   The server owns prompt composition: the system prompt is
//!   `render_system_prompt(name, persona, setting)` (unchanged format)
//!   followed by the non-empty identity/style/reminder lines, blank-line
//!   joined (see [`compose_system_prompt`]). The frontend sends the raw
//!   persona plus the extras, never a pre-composed persona.
//!   World-info entries that are enabled and whose any key
//!   substring-matches (case-insensitive) the new user message are
//!   appended to the system prompt for THIS turn only (order preserved).
//! - `POST /api/chat/regenerate` `{session_id, character?, prompt_extras?,
//!   sampler?, worldinfo?}` -> same SSE: drop the trailing assistant
//!   message (if any) and generate a fresh reply. A supplied
//!   `character`/`prompt_extras` updates the stored session like chat, and
//!   supplied world-info entries match the LAST USER message in the stored
//!   history (same append rules as chat).
//! - `POST /api/chat/continue` `{session_id, character?, prompt_extras?,
//!   sampler?, worldinfo?}` -> same SSE: `token` events carry continuation
//!   text only; `done.reply` is the FULL assistant message (see
//!   rpchat-core `continue_reply`); card updates and world info behave like
//!   regenerate.
//! - `POST /api/chat/truncate` `{session_id, keep_messages}` ->
//!   `{messages}` (keeps the first `keep_messages` non-system messages).
//! - `POST /api/reset` `{session_id}` -> clears the session history and
//!   drops its core KV (the character/system is retained via the stored
//!   card; the next turn lazily rebuilds). Persisted as an empty session.
//! - `POST /api/generate` `{prompt, system?, max_tokens? (default 320,
//!   capped at 1024), sampler?}` -> `{reply, stats{gen_tokens,fed_tokens,
//!   tok_per_sec,elapsed_ms}}`: stateless one-shot generation for the
//!   character-creator helper. No session is created or persisted (fresh
//!   context per call, so the whole prompt is prefilled every time), but it
//!   takes the same generation gate as chat and a client disconnect sets
//!   the cooperative cancel flag like the SSE path.
//! - `POST /api/shutdown` (requires header `X-Rpchat-Action: shutdown`,
//!   400 without it) -> `{ok:true}`: exits the server process shortly
//!   after the response flushes (launcher stop button / app shutdown).
//!   The header requirement is CSRF hardening: a cross-origin form/fetch
//!   cannot set a custom header without a CORS preflight, which this
//!   server never approves.
//! - Static frontend via `tower_http::ServeDir` (index.html at `/`).
//!
//! Persistence: `--data-dir DIR` (default `./app-data` relative to cwd).
//! Characters live at `<data-dir>/characters/<id>.json`, sessions at
//! `<data-dir>/sessions/<id>.json` as
//! `{id,character,prompt_extras,messages,sampler,updated_ms}`. Every
//! mutation (create, import, chat/regenerate/continue completion, card
//! update, truncate, reset, delete) rewrites the file atomically
//! (tmp + rename). All files are loaded into
//! memory at startup; unreadable files are skipped with a warning, not
//! fatal. The server is the source of truth for history:
//! `SessionEntry { character, prompt_extras, history, sampler,
//! updated_ms, core }` and
//! the core `Session` (KV cache) is rebuilt lazily on first generation —
//! `reset` + feed-only replay (`Session::load_history`) — and then kept
//! in sync (history is re-derived from the core session after each turn).
//! KV state (E3): after a completed turn the cached token prefix is
//! saved to `<data-dir>/states/<id>.bin` (llama_state_seq format) with a
//! JSON sidecar `<id>.json` `{tokens_hash,tokens_len,updated_ms}`; on
//! restart `ensure_core` restores it (sidecar + prefix-of-render verified)
//! instead of replaying, and falls back to replay when anything does not
//! match. Saves are debounced per session (at most once per
//! `--kv-save-interval-secs`, default 60; 0 disables them) because the
//! blob is large: a stale blob is verified and discarded, never trusted.
//! Truncate/regenerate/reset/delete remove the pair.
//! If a post-generation persist fails, the streamed reply still succeeds
//! and a warning is logged (the next successful mutation re-persists).
//!
//! Concurrency: generation is serialized MVP-wide through a single gate
//! mutex (`gate`): at most one chat/regenerate/continue runs at a time,
//! because the engine is CPU-bound and one blocking thread runs the
//! decode loop. While a generation for a session is in flight that
//! session entry is out of the map, so reset/truncate/delete/get for it
//! return 404 until the turn finishes (unchanged from phase 3b).
//! Truncate takes the same gate before its blocking KV replay.
//!
//! Memory: at most one session keeps a live core (`LlamaContext`) at a
//! time (LRU-1, see [`evict_other_cores`]); starting a turn for a session
//! evicts every other cached core. Their KV blobs (if any) are on disk and
//! the history is persisted, so an evicted session lazily restores on its
//! next turn. The gate means an in-flight session is never the evicted one.
//!
//! Stop: closing the SSE stream (the frontend aborts the fetch) drops the
//! receiver; the next token send fails, which sets a cooperative cancel
//! flag that rpchat-core polls once per decode round. The turn then ends
//! early and the partial reply is committed to history. The prefill of a
//! prompt already being decoded is not interrupted mid-decode.
//!
//! Frontend dir resolution: `--frontend DIR` if given (must contain
//! `index.html`); otherwise the first existing cwd/exe-relative candidate
//! (see [`frontend_candidates`]); when nothing is found the UI embedded in
//! the binary is served (single-exe releases).
//!
//! Session ids: `{unix_nanos:x}-{pid}-{counter}` (see [`make_session_id`]),
//! no `uuid` crate. Character *and* session ids supplied by clients must be
//! a single safe path component (see [`validate_id`]): they become
//! filenames, so hostile ids are rejected with 400 instead of being
//! silently mangled into another session's file.
//!
//! Engine lifetime: the single process-lifetime `Box<Engine>` is leaked
//! to get `&'static Engine` so `Session<'static>` values can live in the
//! session map (see [`SessionEntry`]). Intentional, one allocation.

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use rpchat_core::{ChatMsg, Engine, EngineConfig, EngineError, GenStats, SamplerParams, Session};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc::{channel, Sender};
use tokio::sync::Mutex as TokioMutex;
use tokio_stream::wrappers::ReceiverStream;
use include_dir::{include_dir, Dir};
use tower_http::services::ServeDir;

type Sessions = Arc<Mutex<HashMap<String, SessionEntry>>>;
type Characters = Arc<Mutex<HashMap<String, CharacterCard>>>;

#[derive(Clone)]
struct AppState {
    /// The process-lifetime engine. Always `Some` in the real server;
    /// router tests that only exercise persistence/CRUD routes build a
    /// state with `None` (no GGUF model needed).
    engine: Option<&'static Engine>,
    model_path: String,
    sessions: Sessions,
    characters: Characters,
    data_dir: PathBuf,
    /// Serializes generation across all sessions (one decode at a time).
    gate: Arc<TokioMutex<()>>,
    id_counter: Arc<AtomicU64>,
    /// Set once the startup warmup decode finished (P2b). `/api/health`
    /// reports it; generation requests arriving earlier wait on `gate`.
    ready: Arc<AtomicBool>,
    /// Minimum gap between per-turn KV blob saves per session (ms; 0
    /// disables them). See `--kv-save-interval-secs`.
    kv_save_debounce_ms: u64,
    /// Operator explicitly opted into a non-loopback bind; disables the
    /// Host-header guard.
    allow_remote: bool,
}

fn lock_sessions<'a>(
    map: &'a Mutex<HashMap<String, SessionEntry>>,
) -> MutexGuard<'a, HashMap<String, SessionEntry>> {
    map.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock_characters<'a>(
    map: &'a Mutex<HashMap<String, CharacterCard>>,
) -> MutexGuard<'a, HashMap<String, CharacterCard>> {
    map.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------- CLI

#[derive(Debug, Clone, PartialEq)]
struct Config {
    model: Option<PathBuf>,
    port: u16,
    host: String,
    ctx: u32,
    /// 0 = pass `None` through to the core (llama.cpp default threads).
    /// Default is [`rpchat_core::default_thread_count`] (physical cores - 1).
    threads: u32,
    /// Layers to offload to GPU (E1). 0 = CPU only / core default.
    /// Only has an effect in a `--features vulkan` build.
    gpu_layers: u32,
    /// 0 = core default (llama.cpp default 512).
    batch: u32,
    /// 0 = core default (llama.cpp default 512, clamped to batch).
    ubatch: u32,
    /// `auto` keeps llama.cpp's default; `on`/`off` force it (P2).
    flash_attn: rpchat_core::FlashAttn,
    /// `f16` (default), `q8_0` or `f32` KV cache type for K and V (P2).
    kv_type: rpchat_core::KvType,
    /// Offload KQV ops to GPU (P2; only meaningful with gpu layers).
    offload_kqv: bool,
    /// Lock the model in RAM (P2; CPU-side knob).
    mlock: bool,
    /// Minimum seconds between per-turn KV saves of one session
    /// (0 = never save per turn; the restore path then replays).
    kv_save_interval_secs: u64,
    frontend: Option<PathBuf>,
    data_dir: PathBuf,
    /// Explicit opt-in to bind a non-loopback address (the API has no
    /// authentication). Also disables the Host-header guard.
    allow_remote: bool,
    help: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: None,
            port: 8787,
            host: "127.0.0.1".to_string(),
            ctx: 16384,
            // Design default: physical cores - 1. `--threads 0` still
            // means "let the core / llama.cpp decide".
            threads: rpchat_core::default_thread_count() as u32,
            gpu_layers: 0,
            batch: 0,
            ubatch: 0,
            // Measured CPU defaults: f16 KV + flash attention off
            // (see rpchat-core EngineConfig::default).
            flash_attn: rpchat_core::FlashAttn::Disabled,
            kv_type: rpchat_core::KvType::F16,
            offload_kqv: true,
            mlock: false,
            // The per-turn KV save debounce default (60s), in seconds.
            kv_save_interval_secs: KV_SAVE_DEBOUNCE_MS / 1000,
            frontend: None,
            data_dir: PathBuf::from("app-data"),
            allow_remote: false,
            help: false,
        }
    }
}

fn usage() -> &'static str {
    "usage: rpchat-server --model PATH [--port N] [--host ADDR] [--allow-remote] [--ctx N] [--threads N] [--gpu-layers N] \
[--batch N] [--ubatch N] [--flash-attn auto|on|off] [--kv-type f16|q8_0|f32] [--offload-kqv true|false] \
[--mlock true|false] [--kv-save-interval-secs N] [--frontend DIR] [--data-dir DIR]\n\
     \x20 defaults: --port 8787 --host 127.0.0.1 --ctx 16384 --threads (physical cores - 1) --gpu-layers 0 (CPU) \
--batch 0 --ubatch 0 (core defaults) --flash-attn off --kv-type f16 --offload-kqv true --mlock false \
--kv-save-interval-secs 60 --data-dir ./app-data\n\
     \x20 --threads 0 lets the core / llama.cpp choose\n\
     \x20 --host is loopback-only unless --allow-remote is passed (the API has no auth)\n\
     \x20 --kv-save-interval-secs 0 disables per-turn KV saves (history replays on restart)\n\
     \x20 --gpu-layers only offloads in a --features vulkan build (see /api/health)\n\
     \x20 --frontend defaults to a cwd/exe-relative search for app/frontend (see source docs)"
}

/// Parse a boolean CLI value (`true|false|1|0|yes|no`).
fn parse_bool(value: &str, name: &str) -> Result<bool, String> {
    match value {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("{name} must be true or false")),
    }
}

/// Parse CLI args (excluding argv[0]). Supports `--flag value` and
/// `--flag=value`. Hand-rolled on purpose: the flag count does not need
/// a derive-macro dependency, and the parser stays unit-testable.
fn parse_args(args: &[String]) -> Result<Config, String> {
    fn take<'a>(
        inline: &Option<String>,
        flag: &str,
        args: &'a [String],
        i: &mut usize,
    ) -> Result<String, String> {
        if let Some(v) = inline {
            return Ok(v.clone());
        }
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("missing value for {flag}"))
    }

    let mut cfg = Config::default();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let (flag, inline_val): (&str, Option<String>) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (arg.as_str(), None),
        };
        match flag {
            "--help" | "-h" => cfg.help = true,
            "--model" => cfg.model = Some(PathBuf::from(take(&inline_val, flag, args, &mut i)?)),
            "--frontend" => {
                cfg.frontend = Some(PathBuf::from(take(&inline_val, flag, args, &mut i)?))
            }
            "--data-dir" => {
                cfg.data_dir = PathBuf::from(take(&inline_val, flag, args, &mut i)?)
            }
            "--host" => cfg.host = take(&inline_val, flag, args, &mut i)?,
            "--allow-remote" => cfg.allow_remote = true,
            "--port" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.port = v.parse().map_err(|_| format!("invalid --port value: {v}"))?;
            }
            "--ctx" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.ctx = v.parse().map_err(|_| format!("invalid --ctx value: {v}"))?;
            }
            "--threads" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.threads = v
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
            }
            "--gpu-layers" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.gpu_layers = v
                    .parse()
                    .map_err(|_| format!("invalid --gpu-layers value: {v}"))?;
            }
            "--batch" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.batch = v
                    .parse()
                    .map_err(|_| format!("invalid --batch value: {v}"))?;
            }
            "--ubatch" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.ubatch = v
                    .parse()
                    .map_err(|_| format!("invalid --ubatch value: {v}"))?;
            }
            "--flash-attn" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.flash_attn = rpchat_core::FlashAttn::parse(&v)?;
            }
            "--kv-type" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.kv_type = rpchat_core::KvType::parse(&v)?;
            }
            "--offload-kqv" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.offload_kqv = parse_bool(&v, "--offload-kqv")?;
            }
            "--mlock" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.mlock = parse_bool(&v, "--mlock")?;
            }
            "--kv-save-interval-secs" => {
                let v = take(&inline_val, flag, args, &mut i)?;
                cfg.kv_save_interval_secs = v
                    .parse()
                    .map_err(|_| format!("invalid --kv-save-interval-secs value: {v}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

// ------------------------------------------------------- host guard

/// True for loopback bind/host names: `localhost`, or any loopback IP
/// (`127.0.0.0/8`, `::1`), with optional brackets around an IPv6 literal.
fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    let h = h
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(h);
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    h.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Host part of a `Host` header value: strips a numeric port and the
/// brackets of an IPv6 literal. Pure so the guard is testable.
fn host_header_name(value: &str) -> &str {
    let v = value.trim();
    if let Some(rest) = v.strip_prefix('[') {
        return rest.split(']').next().unwrap_or(rest);
    }
    // More than one colon without brackets: a bare IPv6 literal, no port.
    if v.matches(':').count() > 1 {
        return v;
    }
    match v.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => v,
    }
}

/// DNS-rebinding guard for the default loopback-only bind: reject requests
/// whose `Host` header is not a loopback name (a browser tricked into
/// resolving an attacker name to 127.0.0.1 still sends that name). A
/// missing Host header is allowed: HTTP/1.1 clients always send one, and
/// there is no rebinding without one.
async fn loopback_host_guard(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let allowed = req
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(|v| is_loopback_host(host_header_name(v)))
        .unwrap_or(true);
    if allowed {
        next.run(req).await
    } else {
        err_response(
            StatusCode::FORBIDDEN,
            "non-loopback Host header rejected (bind loopback or pass --allow-remote)",
        )
        .into_response()
    }
}

// ------------------------------------------------------- frontend dir

/// Ordered candidate dirs for the static frontend. Pure (no IO) so the
/// resolution order is testable; [`resolve_frontend`] picks the first
/// candidate that contains `index.html`.
fn frontend_candidates(explicit: Option<&Path>, cwd: &Path, exe_dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p.to_path_buf());
        }
    };
    if let Some(p) = explicit {
        push(p.to_path_buf());
    }
    push(cwd.join("frontend")); // cwd == app/
    push(cwd.join("app").join("frontend")); // cwd == repo root
    push(cwd.join("..").join("frontend")); // cwd == app/rpchat-server/ etc.
    push(exe_dir.join("frontend"));
    push(exe_dir.join("..").join("frontend"));
    // exe in .portable-target/release/ -> repo root is two levels up.
    push(exe_dir.join("..").join("..").join("app").join("frontend"));
    push(exe_dir.join("..").join("..").join("frontend"));
    out
}

fn resolve_frontend(explicit: Option<&Path>, cwd: &Path, exe_dir: &Path) -> Result<Option<PathBuf>, String> {
    // An explicit --frontend is authoritative: use it or fail clearly
    // rather than silently serving a different directory.
    if let Some(p) = explicit {
        if p.join("index.html").is_file() {
            return Ok(Some(p.to_path_buf()));
        }
        return Err(format!(
            "frontend not found at --frontend path {} (no index.html there)",
            p.display()
        ));
    }
    for c in frontend_candidates(None, cwd, exe_dir) {
        if c.join("index.html").is_file() {
            return Ok(Some(c));
        }
    }
    // Nothing on disk: the embedded copy serves the UI.
    Ok(None)
}

/// The UI compiled into the binary, so a release is a single exe with no
/// frontend folder to ship next to it. A `--frontend` dir (or one found by
/// the dev search above) still overrides it at runtime.
static EMBEDDED_FRONTEND: Dir<'static> = include_dir!("$CARGO_MANIFEST_DIR/../frontend");

fn mime_for(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "md" | "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Serves the embedded UI: `/` maps to index.html, anything unknown is 404.
async fn embedded_static(uri: axum::http::Uri) -> axum::response::Response {
    use axum::response::IntoResponse;
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match EMBEDDED_FRONTEND.get_file(path) {
        Some(file) => (
            [(axum::http::header::CONTENT_TYPE, mime_for(path))],
            file.contents(),
        )
            .into_response(),
        None => (axum::http::StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

// ------------------------------------------------------------- wire types

/// A character card. `id` is server-assigned on the characters endpoint
/// when absent; inside a session it is whatever the client supplied
/// (possibly "") — sessions snapshot the card at creation.
/// Character cards referenced by existing sessions are snapshots:
/// deleting/editing the card does not mutate live sessions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct CharacterCard {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    persona: String,
    #[serde(default)]
    setting: String,
    #[serde(default)]
    first_message: String,
}

/// Extra system-prompt lines the frontend sends separately from the card so
/// the server can compose the prompt once (and never accumulate duplicates
/// in the stored persona). Stored per session alongside the character.
/// All fields default to empty; the request wrapper is `Option` so an
/// omitted `prompt_extras` leaves the stored value untouched while an
/// explicit empty object clears it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct PromptExtras {
    #[serde(default)]
    identity: String,
    #[serde(default)]
    style: String,
    #[serde(default)]
    reminder: String,
}

/// One persisted/displayed chat message. The system message is never
/// stored here; it is derived from the character card per turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredMessage {
    role: String,
    content: String,
}

impl StoredMessage {
    fn to_chat_msg(&self) -> ChatMsg {
        ChatMsg::new(self.role.clone(), self.content.clone())
    }
}

/// Sampler settings as stored on a session and returned by
/// `GET /api/session/{id}`. Defaults are the spec RP preset
/// (temp 0.8 / top_p 0.95 / min_p 0.05 / max_tokens 256) plus neutral
/// repetition-control values (E2, see [`SamplerParams::default`]): every
/// field maps 1:1 to/from the core [`SamplerParams`], and neutral means
/// "no effect on the sampler chain" (repeat_penalty 1.0, freq/present 0.0,
/// dry_multiplier 0.0). The serde defaults keep stored sessions from older
/// builds loading unchanged when a field is missing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SamplerWire {
    temp: f32,
    top_p: f32,
    min_p: f32,
    max_tokens: usize,
    /// Repetition penalty (1.0 = neutral/off).
    #[serde(default = "default_repeat_penalty")]
    repeat_penalty: f32,
    /// Last-N window for the penalty and DRY samplers (0 disables them).
    #[serde(default = "default_repeat_last_n")]
    repeat_last_n: i32,
    /// Frequency penalty (0.0 = neutral/off).
    #[serde(default)]
    freq_penalty: f32,
    /// Presence penalty (0.0 = neutral/off).
    #[serde(default)]
    present_penalty: f32,
    /// DRY repetition multiplier (0.0 = neutral/off).
    #[serde(default)]
    dry_multiplier: f32,
    /// DRY exponential base (only used when dry_multiplier > 0).
    #[serde(default = "default_dry_base")]
    dry_base: f32,
    /// DRY minimum repeat length (only used when dry_multiplier > 0).
    #[serde(default = "default_dry_allowed_len")]
    dry_allowed_len: i32,
}

// Keep these in lockstep with SamplerParams::default (unit-tested).
fn default_repeat_penalty() -> f32 {
    1.0
}
fn default_repeat_last_n() -> i32 {
    64
}
fn default_dry_base() -> f32 {
    1.75
}
fn default_dry_allowed_len() -> i32 {
    2
}

impl Default for SamplerWire {
    fn default() -> Self {
        let d = SamplerParams::default();
        Self {
            temp: d.temperature,
            top_p: d.top_p,
            min_p: d.min_p,
            max_tokens: d.max_tokens,
            repeat_penalty: d.repeat_penalty,
            repeat_last_n: d.repeat_last_n,
            freq_penalty: d.freq_penalty,
            present_penalty: d.present_penalty,
            dry_multiplier: d.dry_multiplier,
            dry_base: d.dry_base,
            dry_allowed_len: d.dry_allowed_len,
        }
    }
}

impl SamplerWire {
    fn to_core(&self) -> SamplerParams {
        let d = SamplerParams::default();
        SamplerParams {
            temperature: self.temp,
            top_p: self.top_p,
            min_p: self.min_p,
            seed: d.seed,
            max_tokens: self.max_tokens,
            stop_seqs: Vec::new(),
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
            freq_penalty: self.freq_penalty,
            present_penalty: self.present_penalty,
            dry_multiplier: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed_len: self.dry_allowed_len,
            speculative: None,
        }
    }

    fn from_core(sp: &SamplerParams) -> Self {
        Self {
            temp: sp.temperature,
            top_p: sp.top_p,
            min_p: sp.min_p,
            max_tokens: sp.max_tokens,
            repeat_penalty: sp.repeat_penalty,
            repeat_last_n: sp.repeat_last_n,
            freq_penalty: sp.freq_penalty,
            present_penalty: sp.present_penalty,
            dry_multiplier: sp.dry_multiplier,
            dry_base: sp.dry_base,
            dry_allowed_len: sp.dry_allowed_len,
        }
    }
}

/// On-disk session file format (`<data-dir>/sessions/<id>.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredSession {
    id: String,
    #[serde(default)]
    character: CharacterCard,
    #[serde(default)]
    prompt_extras: PromptExtras,
    #[serde(default)]
    messages: Vec<StoredMessage>,
    #[serde(default)]
    sampler: SamplerWire,
    #[serde(default)]
    updated_ms: u64,
}

// ---------------------------------------------------------------- session state

/// Server-side session: history + character + prompt extras are the
/// persisted truth, `core` is the lazily rebuilt KV/session cache (None
/// until the first generation after startup/import/create, after reset,
/// after a mid-session card edit, or after the LRU-1 policy evicted it for
/// another session), `last_kv_save_ms` is the last time this session's KV
/// blob was written (0 = never; the save itself is debounced, see
/// [`kv_save_due`]).
struct SessionEntry {
    id: String,
    character: CharacterCard,
    prompt_extras: PromptExtras,
    history: Vec<StoredMessage>,
    sampler: SamplerWire,
    updated_ms: u64,
    core: Option<Session<'static>>,
    last_kv_save_ms: u64,
}

/// Drop cached cores except the `keep` session's own (LRU-1 policy): at
/// most one `LlamaContext` stays resident process-wide, so N touched
/// sessions cannot pin N multi-GB KV caches. Generic over the map value
/// and its core slot so the policy is unit-testable without a model.
fn evict_cores_except<K, V, T>(
    map: &mut HashMap<K, V>,
    keep: &K,
    mut core_slot: impl FnMut(&mut V) -> &mut Option<T>,
) -> usize
where
    K: Eq + std::hash::Hash,
{
    let mut evicted = 0;
    for (id, value) in map.iter_mut() {
        if id == keep {
            continue;
        }
        if core_slot(value).take().is_some() {
            evicted += 1;
        }
    }
    evicted
}

/// [`evict_cores_except`] for the session map.
fn evict_other_cores(map: &mut HashMap<String, SessionEntry>, keep: &str) -> usize {
    evict_cores_except(map, &keep.to_string(), |entry| &mut entry.core)
}

/// Render a character card to the session system prompt. Simple and
/// fixed format (documented, unit-tested):
/// - if `name` is non-empty and `persona` does not already contain it,
///   prefix `You are {name}.` followed by a blank line;
/// - then the persona text;
/// - then, if `setting` is non-empty, a blank line and
///   `Setting: {setting}`.
/// All inputs trimmed; returns "" when every part is empty (caller
/// then creates the core session with no system message).
fn render_system_prompt(name: &str, persona: &str, setting: &str) -> String {
    let name = name.trim();
    let persona = persona.trim();
    let setting = setting.trim();
    let mut out = String::new();
    if !name.is_empty() && !persona.contains(name) {
        out.push_str(&format!("You are {name}."));
    }
    if !persona.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(persona);
    }
    if !setting.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("Setting: {setting}"));
    }
    out
}

/// Non-empty identity/style/reminder lines as one blank-line-joined block.
fn render_prompt_extras(extras: &PromptExtras) -> String {
    [&extras.identity, &extras.style, &extras.reminder]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Full session system prompt: the card part exactly as
/// [`render_system_prompt`] (so a session without extras keeps the old
/// bytes and cached prefixes stay stable), then the extras block.
fn compose_system_prompt(
    name: &str,
    persona: &str,
    setting: &str,
    extras: &PromptExtras,
) -> String {
    let base = render_system_prompt(name, persona, setting);
    let extra = render_prompt_extras(extras);
    if extra.is_empty() {
        base
    } else if base.is_empty() {
        extra
    } else {
        format!("{base}\n\n{extra}")
    }
}

/// Whether a supplied card changes the stored presentation fields. `id` is
/// deliberately not compared: a session keeps the id it was created with.
fn character_presentation_differs(stored: &CharacterCard, new: &CharacterCard) -> bool {
    stored.name != new.name
        || stored.persona != new.persona
        || stored.setting != new.setting
        || stored.first_message != new.first_message
}

/// Apply a mid-session card/extras edit (review2 Important #3): update the
/// stored presentation fields and drop the cached core when anything
/// changed, so the next use rebuilds the system prompt under the new card.
/// Returns true when it changed something (the caller persists the entry).
/// Generic over the core slot so the drop is unit-testable without a model.
fn apply_presentation_update<T>(
    character: &mut CharacterCard,
    extras: &mut PromptExtras,
    core: &mut Option<T>,
    new_character: Option<&CharacterCard>,
    new_extras: Option<&PromptExtras>,
) -> bool {
    let mut changed = false;
    if let Some(new) = new_character {
        if character_presentation_differs(character, new) {
            character.name = new.name.clone();
            character.persona = new.persona.clone();
            character.setting = new.setting.clone();
            character.first_message = new.first_message.clone();
            changed = true;
        }
    }
    if let Some(new) = new_extras {
        if extras != new {
            *extras = new.clone();
            changed = true;
        }
    }
    if changed {
        *core = None;
    }
    changed
}

/// Display name for the sessions list: the character name, or
/// "Untitled" when the card has none.
fn session_display_name(character: &CharacterCard) -> String {
    let name = character.name.trim();
    if name.is_empty() {
        "Untitled".to_string()
    } else {
        name.to_string()
    }
}

/// ASCII slug for a character name: lowercase alphanumerics, every
/// other run collapses to one `-`, no leading/trailing `-`.
/// "" -> "character" so an id can always be assigned.
fn slugify_name(name: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !out.is_empty() && !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "character".to_string()
    } else {
        out
    }
}

/// Assign a fresh character id from the name slug: the slug itself if
/// free, else `{slug}-2`, `{slug}-3`, ... (stable for a given name as
/// long as the card set does not change underneath it).
fn assign_character_id(name: &str, existing: &HashMap<String, CharacterCard>) -> String {
    let base = slugify_name(name);
    if !existing.contains_key(&base) {
        return base;
    }
    for n in 2u32.. {
        let candidate = format!("{base}-{n}");
        if !existing.contains_key(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

/// Validate a client-supplied id that will become a filename: a single
/// non-empty path component, no separators, no `..`, no controls.
fn validate_id(id: &str) -> Result<String, String> {
    let trimmed = id.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(format!("invalid id: {id:?}"));
    }
    Ok(trimmed.to_string())
}

/// Validate a client-supplied session id at an API boundary: session ids
/// are map keys AND filenames, so they must be one safe path component
/// (same rule as character ids). Maps the error to a 400 response.
fn validate_session_id(id: &str) -> Result<String, (StatusCode, Json<Value>)> {
    validate_id(id).map_err(|e| err_response(StatusCode::BAD_REQUEST, e))
}

/// Filename stem for a (possibly server-generated) id. Validated and
/// generated ids pass through unchanged; anything else is mangled to
/// `-`s so a hostile id can never escape the data dir.
fn file_stem(id: &str) -> String {
    let stem: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if stem.is_empty() || stem == "." || stem == ".." {
        "id".to_string()
    } else {
        stem
    }
}

/// Session id from system time (unix nanos), process id and a
/// per-process counter. See module docs for why there is no uuid dep.
fn make_session_id(unix_nanos: u128, pid: u32, counter: u64) -> String {
    format!("s-{unix_nanos:x}-{pid}-{counter}")
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn fresh_session_id(counter: &AtomicU64, existing: &HashMap<String, SessionEntry>) -> String {
    loop {
        let n = counter.fetch_add(1, Ordering::Relaxed);
        let id = make_session_id(now_nanos(), std::process::id(), n);
        if !existing.contains_key(&id) {
            return id;
        }
    }
}

// ------------------------------------------------------------- persistence

fn character_path(data_dir: &Path, id: &str) -> PathBuf {
    data_dir
        .join("characters")
        .join(format!("{}.json", file_stem(id)))
}

fn session_path(data_dir: &Path, id: &str) -> PathBuf {
    data_dir
        .join("sessions")
        .join(format!("{}.json", file_stem(id)))
}

// -------------------------------------------------------- KV state persistence

/// KV state blob for a session (`llama_state_seq_*` file format).
fn kv_state_path(data_dir: &Path, id: &str) -> PathBuf {
    data_dir
        .join("states")
        .join(format!("{}.bin", file_stem(id)))
}

/// JSON sidecar next to the KV state: hash + length of the saved token
/// prefix, so a stale/foreign blob is discarded instead of loaded.
fn kv_meta_path(data_dir: &Path, id: &str) -> PathBuf {
    data_dir
        .join("states")
        .join(format!("{}.json", file_stem(id)))
}

/// Sidecar for `<states>/<id>.bin`: FNV-1a over the token ids plus their
/// count. Written after the blob; verified before trusting it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct KvSidecar {
    tokens_hash: u64,
    tokens_len: usize,
    updated_ms: u64,
}

/// Stable 64-bit FNV-1a over token ids (no crypto dep needed: this only
/// guards a local cache against stale/mismatched files).
fn tokens_hash(tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn remove_kv_state(data_dir: &Path, id: &str) {
    remove_file_quiet(&kv_state_path(data_dir, id));
    remove_file_quiet(&kv_meta_path(data_dir, id));
}

/// Minimum gap between per-turn KV saves for one session. A save rewrites
/// the whole cached prefix (hundreds of MB near the context limit), so
/// doing it after every turn is wasteful; a stale blob is safe because
/// restore verifies the sidecar hash against the loaded history.
const KV_SAVE_DEBOUNCE_MS: u64 = 60_000;

/// Whether a per-turn KV save is due: never saved yet, or the debounce
/// window elapsed. `debounce_ms == 0` disables per-turn saves entirely
/// (`--kv-save-interval-secs 0`); the next restore then just replays.
fn kv_save_due(last_saved_ms: u64, now_ms: u64, debounce_ms: u64) -> bool {
    if debounce_ms == 0 {
        return false;
    }
    last_saved_ms == 0 || now_ms.saturating_sub(last_saved_ms) >= debounce_ms
}

/// Persist the KV prefix of `core` plus its sidecar. Best effort: a failed
/// save logs a warning and removes a half-written pair; the chat turn
/// itself already succeeded.
fn save_kv_state(data_dir: &Path, id: &str, core: &Session) {
    if core.kv_len() == 0 {
        return;
    }
    let bin = kv_state_path(data_dir, id);
    if let Err(e) = core.save_kv_state(&bin) {
        eprintln!("warning: save KV state {id}: {e}");
        remove_kv_state(data_dir, id);
        return;
    }
    let ids = core.kv_token_ids();
    let sidecar = KvSidecar {
        tokens_hash: tokens_hash(&ids),
        tokens_len: ids.len(),
        updated_ms: now_millis(),
    };
    let value = match serde_json::to_value(&sidecar) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("warning: encode KV sidecar {id}: {e}");
            remove_kv_state(data_dir, id);
            return;
        }
    };
    if let Err(e) = write_json_atomic(&kv_meta_path(data_dir, id), &value) {
        eprintln!("warning: persist KV sidecar {id}: {e}");
        remove_kv_state(data_dir, id);
    }
}

/// Try to restore KV for a freshly built session whose history was just
/// adopted via [`Session::set_history`]. The sidecar must match the loaded
/// tokens and those tokens must be a prefix of the closed history render
/// (the saved prefix ends mid-turn: generation prompt + reply); otherwise
/// the files are discarded and the caller replays the history instead.
fn try_restore_kv(core: &mut Session, data_dir: &Path, id: &str) -> bool {
    let bin = kv_state_path(data_dir, id);
    let meta = kv_meta_path(data_dir, id);
    if !bin.is_file() || !meta.is_file() {
        return false;
    }
    let sidecar: KvSidecar = match std::fs::read_to_string(&meta)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
    {
        Some(s) => s,
        None => {
            remove_kv_state(data_dir, id);
            return false;
        }
    };
    if let Err(e) = core.load_kv_state(&bin) {
        eprintln!("warning: KV restore {id}: {e}; replaying history");
        remove_kv_state(data_dir, id);
        return false;
    }
    let ids = core.kv_token_ids();
    if ids.len() != sidecar.tokens_len || tokens_hash(&ids) != sidecar.tokens_hash {
        remove_kv_state(data_dir, id);
        return false;
    }
    let render = match core.history_token_ids() {
        Ok(r) => r,
        Err(_) => {
            remove_kv_state(data_dir, id);
            return false;
        }
    };
    if render.len() < ids.len() || render[..ids.len()] != ids[..] {
        remove_kv_state(data_dir, id);
        return false;
    }
    true
}

fn write_json_atomic(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(value).map_err(|e| e.to_string())? + "\n";
    {
        use std::io::Write;
        let mut file =
            std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(body.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        // fsync the temp file before the rename: a crash after the rename
        // must not leave the destination pointing at unflushed contents.
        file.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    }
    // Rename over the destination: atomic replace on Windows
    // (MoveFileEx with REPLACE_EXISTING, which std uses) and on Unix, so
    // there is no crash window where the destination is missing.
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })?;
    // Best effort: persist the directory entry too (no-op on Windows,
    // where the rename itself is durable enough for this local cache).
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn persist_character(data_dir: &Path, character: &CharacterCard) -> Result<(), String> {
    let value = serde_json::to_value(character).map_err(|e| e.to_string())?;
    write_json_atomic(&character_path(data_dir, &character.id), &value)
}

fn persist_session(data_dir: &Path, entry: &SessionEntry) -> Result<(), String> {
    let stored = StoredSession {
        id: entry.id.clone(),
        character: entry.character.clone(),
        prompt_extras: entry.prompt_extras.clone(),
        messages: entry.history.clone(),
        sampler: entry.sampler.clone(),
        updated_ms: entry.updated_ms,
    };
    let value = serde_json::to_value(&stored).map_err(|e| e.to_string())?;
    write_json_atomic(&session_path(data_dir, &entry.id), &value)
}

fn remove_file_quiet(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            eprintln!("warning: remove {}: {e}", path.display());
        }
    }
}

fn json_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    paths.sort();
    paths
}

fn load_characters(dir: &Path) -> HashMap<String, CharacterCard> {
    let mut map = HashMap::new();
    for path in json_files(&dir.join("characters")) {
        let parsed = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|body| {
                serde_json::from_str::<CharacterCard>(&body).map_err(|e| e.to_string())
            });
        match parsed {
            Ok(mut character) => {
                if character.id.trim().is_empty() {
                    character.id = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default();
                }
                if !character.id.is_empty() {
                    map.insert(character.id.clone(), character);
                }
            }
            Err(e) => eprintln!("warning: skipping unreadable character file {}: {e}", path.display()),
        }
    }
    map
}

fn load_sessions(dir: &Path) -> HashMap<String, SessionEntry> {
    let mut map = HashMap::new();
    for path in json_files(&dir.join("sessions")) {
        let parsed = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|body| {
                serde_json::from_str::<StoredSession>(&body).map_err(|e| e.to_string())
            });
        match parsed {
            Ok(mut stored) => {
                if stored.id.trim().is_empty() {
                    stored.id = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default();
                }
                if stored.id.is_empty() {
                    continue;
                }
                // System is derived from the card; never trust a stored
                // system-role message as history.
                stored.messages.retain(|m| m.role != "system");
                let id = stored.id.clone();
                map.insert(
                    id.clone(),
                    SessionEntry {
                        id,
                        character: stored.character,
                        prompt_extras: stored.prompt_extras,
                        history: stored.messages,
                        sampler: stored.sampler,
                        updated_ms: stored.updated_ms,
                        core: None, // rebuilt lazily on first generation
                        last_kv_save_ms: 0,
                    },
                );
            }
            Err(e) => eprintln!("warning: skipping unreadable session file {}: {e}", path.display()),
        }
    }
    map
}

// ------------------------------------------------------------- world info

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct WorldInfoInput {
    #[serde(default)]
    keys: Vec<String>,
    #[serde(default)]
    content: String,
    #[serde(default = "default_true")]
    enabled: bool,
}

/// True when any non-empty key is a case-insensitive substring of the
/// (new user) message. Empty/whitespace-only keys never match (they
/// would otherwise fire on every message).
fn worldinfo_matches(keys: &[String], message: &str) -> bool {
    let haystack = message.to_lowercase();
    keys.iter().any(|k| {
        let key = k.trim().to_lowercase();
        !key.is_empty() && haystack.contains(&key)
    })
}

/// Texts of enabled entries matching `message`, in request order.
/// Entries with empty (post-trim) content contribute nothing.
fn matched_worldinfo_texts(entries: &[WorldInfoInput], message: &str) -> Vec<String> {
    entries
        .iter()
        .filter(|e| e.enabled && worldinfo_matches(&e.keys, message))
        .map(|e| e.content.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

/// Content of the last user message in a stored history, if any. Anchor
/// for world-info matching on regenerate/continue: the new user message is
/// not in history yet on chat, which matches against the request text.
fn last_user_message(history: &[StoredMessage]) -> Option<&str> {
    history
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
}

/// Append matched world-info texts to the base system prompt for one
/// turn. Empty matches leave the base untouched.
fn system_with_worldinfo(base: &str, matched: &[String]) -> String {
    let texts: Vec<&str> = matched
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if texts.is_empty() {
        return base.to_string();
    }
    let joined = texts.join("\n\n");
    if base.trim().is_empty() {
        joined
    } else {
        format!("{base}\n\n{joined}")
    }
}

// ------------------------------------------------------------- requests / events

#[derive(Debug, Clone, Default, Deserialize)]
struct SamplerInput {
    temp: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    seed: Option<u32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<i32>,
    freq_penalty: Option<f32>,
    present_penalty: Option<f32>,
    dry_multiplier: Option<f32>,
    dry_base: Option<f32>,
    dry_allowed_len: Option<i32>,
}

/// Build core sampler params from the (fully optional) wire input.
/// Defaults are the spec RP preset: temp 0.8, top_p 0.95, min_p 0.05,
/// max_tokens 256, penalties off, DRY off. Range validation stays in
/// rpchat-core and surfaces to the client as an SSE `error` event.
fn sampler_from_input(input: Option<&SamplerInput>) -> SamplerParams {
    let mut sp = SamplerParams::default();
    // Fresh entropy per request: with the fixed default seed, regenerate and
    // continue would reproduce the same reply byte for byte.
    sp.seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() ^ (d.as_secs() as u32).wrapping_mul(2654435761))
        .unwrap_or(1234);
    let Some(s) = input else {
        return sp;
    };
    if let Some(v) = s.temp {
        sp.temperature = v;
    }
    if let Some(v) = s.top_p {
        sp.top_p = v;
    }
    if let Some(v) = s.min_p {
        sp.min_p = v;
    }
    if let Some(v) = s.max_tokens {
        sp.max_tokens = v;
    }
    if let Some(v) = s.seed {
        sp.seed = v;
    }
    if let Some(v) = s.repeat_penalty {
        sp.repeat_penalty = v;
    }
    if let Some(v) = s.repeat_last_n {
        sp.repeat_last_n = v;
    }
    if let Some(v) = s.freq_penalty {
        sp.freq_penalty = v;
    }
    if let Some(v) = s.present_penalty {
        sp.present_penalty = v;
    }
    if let Some(v) = s.dry_multiplier {
        sp.dry_multiplier = v;
    }
    if let Some(v) = s.dry_base {
        sp.dry_base = v;
    }
    if let Some(v) = s.dry_allowed_len {
        sp.dry_allowed_len = v;
    }
    sp
}

/// Explicit sampler input wins; otherwise the session's stored sampler.
fn resolve_sampler(input: Option<&SamplerInput>, stored: &SamplerWire) -> SamplerParams {
    match input {
        Some(_) => sampler_from_input(input),
        None => stored.to_core(),
    }
}

/// Default and hard cap for `/api/generate` (short creative drafts).
const GENERATE_DEFAULT_MAX_TOKENS: usize = 320;
const GENERATE_MAX_TOKENS_CAP: usize = 1024;

/// Effective `max_tokens` for `/api/generate`: the top-level field wins,
/// then `sampler.max_tokens`, then the 320 default; always capped at 1024.
fn generate_max_tokens(top: Option<u32>, sampler: Option<&SamplerInput>) -> usize {
    top.map(|n| n as usize)
        .or_else(|| sampler.and_then(|s| s.max_tokens))
        .unwrap_or(GENERATE_DEFAULT_MAX_TOKENS)
        .min(GENERATE_MAX_TOKENS_CAP)
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    character: Option<CharacterCard>,
    #[serde(default)]
    prompt_extras: Option<PromptExtras>,
    message: String,
    #[serde(default)]
    sampler: Option<SamplerInput>,
    #[serde(default)]
    worldinfo: Option<Vec<WorldInfoInput>>,
}

#[derive(Debug, Deserialize)]
struct GenActionRequest {
    session_id: String,
    #[serde(default)]
    character: Option<CharacterCard>,
    #[serde(default)]
    prompt_extras: Option<PromptExtras>,
    #[serde(default)]
    sampler: Option<SamplerInput>,
    #[serde(default)]
    worldinfo: Option<Vec<WorldInfoInput>>,
}

/// `POST /api/generate`: stateless one-shot generation for the creator
/// helper. `max_tokens` defaults to 320 and is capped at 1024; sampler
/// fields share the chat wire shape ([`SamplerInput`]).
#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    sampler: Option<SamplerInput>,
}

#[derive(Debug, Deserialize)]
struct TruncateRequest {
    session_id: String,
    keep_messages: usize,
}

#[derive(Debug, Deserialize)]
struct SessionIdRequest {
    session_id: String,
}

#[derive(Debug, Deserialize)]
struct UpsertCharacterRequest {
    character: CharacterCard,
}

#[derive(Debug, Deserialize)]
struct CreateSessionRequest {
    #[serde(default)]
    character: Option<CharacterCard>,
    #[serde(default)]
    prompt_extras: Option<PromptExtras>,
}

#[derive(Debug, Deserialize)]
struct ImportSessionRequest {
    #[serde(default)]
    character: Option<CharacterCard>,
    #[serde(default)]
    prompt_extras: Option<PromptExtras>,
    #[serde(default)]
    messages: Vec<StoredMessage>,
}

/// Wire stats for the SSE `done` event. `fed_tokens` is the core's
/// `prompt_tokens` (tokens actually decoded this turn; the rest was
/// cache hits, reported as `cached_tokens`).
fn stats_json(stats: &GenStats) -> Value {
    json!({
        "gen_tokens": stats.gen_tokens,
        "fed_tokens": stats.prompt_tokens,
        "cached_tokens": stats.cached_tokens,
        "tok_per_sec": stats.gen_tokens_per_sec(),
        "elapsed_ms": stats.elapsed.as_millis(),
    })
}

fn messages_json(messages: &[StoredMessage]) -> Value {
    serde_json::to_value(messages).unwrap_or_else(|_| json!([]))
}

#[derive(Debug, Clone)]
enum GenEvent {
    Token(String),
    Done { session_id: String, reply: String, stats: Value },
    Error { session_id: String, message: String },
}

fn event_to_sse(ev: GenEvent) -> Event {
    match ev {
        GenEvent::Token(text) => Event::default()
            .event("token")
            .data(json!({ "text": text }).to_string()),
        GenEvent::Done { session_id, reply, stats } => Event::default()
            .event("done")
            .data(json!({ "session_id": session_id, "reply": reply, "stats": stats }).to_string()),
        GenEvent::Error { session_id, message } => Event::default()
            .event("error")
            .data(json!({ "session_id": session_id, "message": message }).to_string()),
    }
}

// ------------------------------------------------------------ generation plumbing

/// Card/extras supplied with a generation request. For an existing session
/// they are a mid-session edit (review2 Important #3); for a new chat
/// session they seed the entry.
#[derive(Debug, Clone, Default)]
struct CardUpdate {
    character: Option<CharacterCard>,
    prompt_extras: Option<PromptExtras>,
}

enum GenKind {
    Chat {
        update: CardUpdate,
        message: String,
        worldinfo_texts: Vec<String>,
    },
    Regenerate {
        update: CardUpdate,
        worldinfo: Option<Vec<WorldInfoInput>>,
    },
    Continue {
        update: CardUpdate,
        worldinfo: Option<Vec<WorldInfoInput>>,
    },
}

impl GenKind {
    fn update(&self) -> &CardUpdate {
        match self {
            GenKind::Chat { update, .. }
            | GenKind::Regenerate { update, .. }
            | GenKind::Continue { update, .. } => update,
        }
    }
}

/// Lazily create the core session for an entry and feed-only replay its
/// stored history (non-empty history only; an empty history needs no
/// replay and the first turn feeds from the system up).
///
/// E3 resume: if a KV state blob + sidecar exist for the session and
/// verify ([`try_restore_kv`]), the history is adopted without replay and
/// the next turn feeds only its suffix; otherwise the history is replayed
/// once into a fresh KV.
fn ensure_core(
    engine: &'static Engine,
    data_dir: &Path,
    entry: &mut SessionEntry,
) -> Result<(), String> {
    if entry.core.is_some() {
        return Ok(());
    }
    let base = compose_system_prompt(
        &entry.character.name,
        &entry.character.persona,
        &entry.character.setting,
        &entry.prompt_extras,
    );
    let system = if base.is_empty() { None } else { Some(base) };
    let mut session = engine
        .new_session_with_system(system.as_deref())
        .map_err(|e| e.to_string())?;
    if !entry.history.is_empty() {
        let history: Vec<ChatMsg> = entry.history.iter().map(StoredMessage::to_chat_msg).collect();
        session.set_history(&history);
        if !try_restore_kv(&mut session, data_dir, &entry.id) {
            // On failure the fresh session is dropped (entry.core stays
            // None) so the next attempt retries from scratch.
            session.load_history(&history).map_err(|e| e.to_string())?;
        }
    }
    entry.core = Some(session);
    Ok(())
}

fn history_from_core(core: &Session) -> Vec<StoredMessage> {
    core.messages()
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| StoredMessage {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect()
}

/// Record a failed token send (the SSE receiver is gone) by setting the
/// cooperative cancel flag the core decode loop polls once per round.
/// A successful send leaves the flag untouched.
fn note_token_send<T>(send: Result<(), T>, cancel: &AtomicBool) {
    if send.is_err() {
        cancel.store(true, Ordering::Relaxed);
    }
}

/// Run one generation on the blocking pool. The session entry is taken
/// out of the map for the duration (see module concurrency docs) and
/// always put back, with history re-synced from the core session and
/// persisted — including on core error, where core semantics commit the
/// user message but not the failed reply (regenerate: the dropped
/// assistant stays dropped; continue: the partial assistant is kept).
fn run_generation(
    engine: &'static Engine,
    sessions: Sessions,
    data_dir: PathBuf,
    session_id: &str,
    kind: GenKind,
    sampler_input: Option<SamplerInput>,
    kv_save_debounce_ms: u64,
    token_tx: Sender<GenEvent>,
) -> Result<(String, GenStats), String> {
    let mut entry = {
        let mut map = lock_sessions(&sessions);
        let entry = match map.remove(session_id) {
            Some(e) => e,
            None => match &kind {
                GenKind::Chat { update, .. } => SessionEntry {
                    id: session_id.to_string(),
                    character: update.character.clone().unwrap_or_default(),
                    prompt_extras: update.prompt_extras.clone().unwrap_or_default(),
                    history: Vec::new(),
                    sampler: SamplerWire::default(),
                    updated_ms: now_millis(),
                    core: None,
                    last_kv_save_ms: 0,
                },
                GenKind::Regenerate { .. } | GenKind::Continue { .. } => {
                    return Err("unknown session_id".to_string())
                }
            },
        };
        // LRU-1: this turn's session is the only one allowed to keep a
        // core. The active entry just left the map, so nothing here can
        // be mid-generation (the gate serializes decodes); every other
        // core is dropped and lazily rebuilt from its persisted history
        // (KV blob or replay) on its next turn.
        evict_other_cores(&mut map, session_id);
        entry
    };

    // Mid-session card/extras edits (review2 Important #3): update the
    // stored presentation and drop the cached core so this turn rebuilds
    // the prompt under the new card. Persist right away so a later turn
    // failure cannot lose the edit. A just-created entry already carries
    // the request values, so this is a no-op for it.
    let update = kind.update().clone();
    if apply_presentation_update(
        &mut entry.character,
        &mut entry.prompt_extras,
        &mut entry.core,
        update.character.as_ref(),
        update.prompt_extras.as_ref(),
    ) {
        entry.updated_ms = now_millis();
        if let Err(e) = persist_session(&data_dir, &entry) {
            eprintln!("warning: persist session {}: {e}", entry.id);
        }
    }

    let result = (|| -> Result<(String, GenStats), String> {
        ensure_core(engine, &data_dir, &mut entry)?;
        let base = compose_system_prompt(
            &entry.character.name,
            &entry.character.persona,
            &entry.character.setting,
            &entry.prompt_extras,
        );
        // Regenerate/continue match world info against the last user
        // message already in the stored history (chat matches the new
        // message, which is not in history yet).
        let action_worldinfo_texts = match &kind {
            GenKind::Regenerate { worldinfo, .. } | GenKind::Continue { worldinfo, .. } => {
                match worldinfo {
                    Some(entries) => matched_worldinfo_texts(
                        entries,
                        last_user_message(&entry.history).unwrap_or(""),
                    ),
                    None => Vec::new(),
                }
            }
            GenKind::Chat { .. } => Vec::new(),
        };
        let sampler = resolve_sampler(sampler_input.as_ref(), &entry.sampler);
        let Some(mut core) = entry.core.take() else {
            // ensure_core above either populated it or returned an error.
            return Err("internal: session core missing after ensure_core".to_string());
        };
        // Cooperative stop: the token callback sets this flag when the SSE
        // client hung up (receiver dropped -> blocking_send fails); the
        // core decode loop polls it once per round and ends the turn early,
        // keeping the partial reply.
        let cancel = Arc::new(AtomicBool::new(false));
        let tx = token_tx.clone();
        let cancel_on_drop = cancel.clone();
        let mut on_piece = move |piece: &str| {
            note_token_send(
                tx.blocking_send(GenEvent::Token(piece.to_string())),
                &cancel_on_drop,
            );
        };
        let cancel_flag = Some(cancel.as_ref());
        let result = match &kind {
            GenKind::Chat {
                message,
                worldinfo_texts,
                ..
            } => {
                let full_system = system_with_worldinfo(&base, worldinfo_texts);
                core.chat_turn_with_system(
                    message,
                    Some(&full_system),
                    &sampler,
                    cancel_flag,
                    &mut on_piece,
                )
            }
            GenKind::Regenerate { .. } => {
                let full_system = system_with_worldinfo(&base, &action_worldinfo_texts);
                core.regenerate_reply_with_system(
                    Some(&full_system),
                    &sampler,
                    cancel_flag,
                    &mut on_piece,
                )
            }
            GenKind::Continue { .. } => {
                let full_system = system_with_worldinfo(&base, &action_worldinfo_texts);
                core.continue_reply_with_system(
                    Some(&full_system),
                    &sampler,
                    cancel_flag,
                    &mut on_piece,
                )
            }
        };
        entry.history = history_from_core(&core);
        if result.is_ok() {
            // Persist the post-turn KV prefix so a restarted server resumes
            // instead of replaying the whole history (E3). Debounced: the
            // blob is large, so it is rewritten at most once per interval
            // per session; a stale blob is verified-and-discarded on
            // restore, so skipping is safe.
            let now = now_millis();
            if kv_save_due(entry.last_kv_save_ms, now, kv_save_debounce_ms) {
                save_kv_state(&data_dir, &entry.id, &core);
                entry.last_kv_save_ms = now;
            }
        }
        entry.core = Some(core);
        entry.updated_ms = now_millis();
        if result.is_ok() {
            entry.sampler = SamplerWire::from_core(&sampler);
        }
        if let Err(e) = persist_session(&data_dir, &entry) {
            eprintln!("warning: persist session {}: {e}", entry.id);
        }
        result.map_err(|e| e.to_string())
    })();

    {
        let mut map = lock_sessions(&sessions);
        // Keep the LRU-1 invariant even if a future path forgets the
        // start-of-turn eviction.
        evict_other_cores(&mut map, session_id);
        map.insert(session_id.to_string(), entry);
    }
    result
}

/// Spawn the gated blocking generation and return the SSE response.
fn spawn_generation(
    state: &AppState,
    session_id: String,
    work: impl FnOnce(Sender<GenEvent>) -> Result<(String, GenStats), String> + Send + 'static,
) -> Response {
    // Bounded channel: the blocking generation thread uses
    // `blocking_send`, which only the bounded sender offers; a slow
    // client backpressures generation instead of buffering unboundedly.
    let (tx, rx) = channel::<GenEvent>(64);
    let gate = state.gate.clone();
    let sid_for_task = session_id.clone();
    tokio::spawn(async move {
        let _gate = gate.lock().await;
        // The client may have hung up while this request waited for the
        // gate; do not start a decode nobody will read.
        if tx.is_closed() {
            return;
        }
        let sid = sid_for_task;
        let block_tx = tx.clone();
        let joined = tokio::task::spawn_blocking(move || work(block_tx)).await;
        let ev = match joined {
            Ok(Ok((reply, stats))) => GenEvent::Done {
                session_id: sid,
                reply,
                stats: stats_json(&stats),
            },
            Ok(Err(msg)) => GenEvent::Error {
                session_id: sid,
                message: msg,
            },
            Err(e) => GenEvent::Error {
                session_id: sid,
                message: format!("generation task failed: {e}"),
            },
        };
        let _ = tx.send(ev).await;
    });

    let stream = ReceiverStream::new(rx).map(|ev| Ok::<Event, Infallible>(event_to_sse(ev)));
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response()
}

/// Sets the cooperative cancel flag when dropped. The `/api/generate`
/// handler keeps one for its whole life: if the client disconnects, axum
/// drops the handler future, the guard drops with it, and the blocking
/// decode loop stops at its next round (the partial reply is discarded -
/// there is no stream left to deliver it on).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Failure of a one-shot generation request. Request-shaped errors
/// (sampler ranges, prompt + max_tokens over n_ctx, empty input) map to
/// 400; engine failures (context creation, decode) and task plumbing
/// failures map to 500.
#[derive(Debug, Clone)]
struct GenFailure {
    status: StatusCode,
    message: String,
}

impl GenFailure {
    fn from_engine(e: EngineError) -> Self {
        Self {
            status: if e.is_request() {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            },
            message: e.to_string(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

/// Run one-shot generation on the blocking pool under the generation gate.
///
/// The gate and the blocking work live in a spawned task, not the caller's
/// future: when the client disconnects the handler future is dropped while
/// the decode is still winding down, and the gate must stay held until it
/// actually stops (same invariant as the SSE path). Cancellation travels
/// through `cancel`, which the caller's [`CancelOnDrop`] sets on disconnect.
async fn run_one_shot_generation(
    gate: Arc<TokioMutex<()>>,
    cancel: Arc<AtomicBool>,
    work: impl FnOnce(&AtomicBool) -> Result<(String, GenStats), GenFailure> + Send + 'static,
) -> Result<(String, GenStats), GenFailure> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let _gate = gate.lock().await;
        // The client may have hung up while this request waited for the
        // gate; do not start a decode nobody will read.
        if tx.is_closed() {
            return;
        }
        let joined = tokio::task::spawn_blocking(move || work(&cancel)).await;
        let _ = tx.send(match joined {
            Ok(result) => result,
            Err(e) => Err(GenFailure::internal(format!(
                "generation task failed: {e}"
            ))),
        });
    });
    rx.await
        .unwrap_or_else(|_| Err(GenFailure::internal("generation task dropped")))
}

// ------------------------------------------------------------ handlers

fn err_response(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({ "error": message.into() })))
}

/// The process-lifetime engine, or a 500 when a router test state was
/// built without one (the real server always loads a model first).
fn engine_or_500(state: &AppState) -> Result<&'static Engine, (StatusCode, Json<Value>)> {
    state.engine.ok_or_else(|| {
        err_response(StatusCode::INTERNAL_SERVER_ERROR, "engine not loaded")
    })
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    // Router tests run without a model; the real server always has one.
    let (gpu_layers, n_ctx) = state
        .engine
        .map(|e| (e.config().gpu_layers, e.config().n_ctx))
        .unwrap_or((0, 0));
    Json(json!({
        "ok": true,
        // P2b: false until the startup warmup decode finished; the first
        // real turn is then guaranteed to hit a warm pipeline cache.
        "ready": state.ready.load(Ordering::SeqCst),
        "model_path": state.model_path,
        "ctx": n_ctx,
        // Alias the current frontend reads (it does not look at `ctx`).
        "context_length": n_ctx,
        // Effective backend: Vulkan only when compiled in AND layers were
        // requested at runtime; a CPU build with --gpu-layers still runs CPU.
        "backend": if cfg!(feature = "vulkan") && gpu_layers > 0 { "vulkan" } else { "cpu" },
        "gpu_layers": gpu_layers,
        // Additive (E1): what this binary was compiled with, independent
        // of the runtime --gpu-layers choice above.
        "compiled_backend": if cfg!(feature = "vulkan") { "vulkan" } else { "cpu" },
    }))
}

async fn list_characters(State(state): State<AppState>) -> Json<Value> {
    let mut characters: Vec<CharacterCard> = lock_characters(&state.characters).values().cloned().collect();
    characters.sort_by(|a, b| a.id.cmp(&b.id));
    Json(json!({ "characters": characters }))
}

async fn upsert_character(
    State(state): State<AppState>,
    Json(req): Json<UpsertCharacterRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let mut character = req.character;
    if !character.id.trim().is_empty() {
        match validate_id(&character.id) {
            Ok(id) => character.id = id,
            Err(e) => return Err(err_response(StatusCode::BAD_REQUEST, e)),
        }
    }
    let mut map = lock_characters(&state.characters);
    if character.id.trim().is_empty() {
        character.id = assign_character_id(&character.name, &map);
    }
    let id = character.id.clone();
    map.insert(id.clone(), character.clone());
    if let Err(e) = persist_character(&state.data_dir, &character) {
        map.remove(&id);
        return Err(err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("persist character: {e}"),
        ));
    }
    Ok(Json(json!({ "character": character })))
}

async fn delete_character(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let removed = lock_characters(&state.characters).remove(&id).is_some();
    if !removed {
        return Err(err_response(StatusCode::NOT_FOUND, "unknown character id"));
    }
    remove_file_quiet(&character_path(&state.data_dir, &id));
    Ok(Json(json!({ "ok": true, "id": id })))
}

fn session_summary(entry: &SessionEntry) -> Value {
    json!({
        "id": entry.id,
        "name": session_display_name(&entry.character),
        "messages": entry.history.len(),
        "updated_ms": entry.updated_ms,
    })
}

async fn list_sessions(State(state): State<AppState>) -> Json<Value> {
    let mut sessions: Vec<Value> = lock_sessions(&state.sessions)
        .values()
        .map(session_summary)
        .collect();
    sessions.sort_by(|a, b| {
        b["updated_ms"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["updated_ms"].as_u64().unwrap_or(0))
            .then_with(|| a["id"].as_str().cmp(&b["id"].as_str()))
    });
    Json(json!({ "sessions": sessions }))
}

async fn get_session(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let map = lock_sessions(&state.sessions);
    match map.get(&id) {
        Some(entry) => Ok(Json(json!({
            "id": entry.id,
            "character": entry.character,
            "prompt_extras": entry.prompt_extras,
            "messages": messages_json(&entry.history),
            "sampler": entry.sampler,
        }))),
        None => Err(err_response(StatusCode::NOT_FOUND, "unknown session_id")),
    }
}

fn create_entry(
    state: &AppState,
    mut map: MutexGuard<'_, HashMap<String, SessionEntry>>,
    character: CharacterCard,
    prompt_extras: PromptExtras,
    history: Vec<StoredMessage>,
) -> Result<String, (StatusCode, Json<Value>)> {
    let id = fresh_session_id(&state.id_counter, &map);
    let mut entry = SessionEntry {
        id: id.clone(),
        character,
        prompt_extras,
        history,
        sampler: SamplerWire::default(),
        updated_ms: now_millis(),
        core: None,
        last_kv_save_ms: 0,
    };
    entry.history.retain(|m| m.role != "system");
    // Persist before publishing the entry: a failed write leaves the map
    // untouched (no half-created session).
    if let Err(e) = persist_session(&state.data_dir, &entry) {
        return Err(err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("persist session: {e}"),
        ));
    }
    map.insert(id.clone(), entry);
    Ok(id)
}

async fn create_session(
    State(state): State<AppState>,
    Json(req): Json<CreateSessionRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let map = lock_sessions(&state.sessions);
    let session_id = create_entry(
        &state,
        map,
        req.character.unwrap_or_default(),
        req.prompt_extras.unwrap_or_default(),
        Vec::new(),
    )?;
    Ok(Json(json!({ "session_id": session_id })))
}

async fn import_session(
    State(state): State<AppState>,
    Json(req): Json<ImportSessionRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let map = lock_sessions(&state.sessions);
    let session_id = create_entry(
        &state,
        map,
        req.character.unwrap_or_default(),
        req.prompt_extras.unwrap_or_default(),
        req.messages,
    )?;
    Ok(Json(json!({ "session_id": session_id })))
}

fn remove_session(state: &AppState, session_id: &str) -> bool {
    let removed = lock_sessions(&state.sessions).remove(session_id).is_some();
    if removed {
        remove_file_quiet(&session_path(&state.data_dir, session_id));
        remove_kv_state(&state.data_dir, session_id);
    }
    removed
}

async fn delete_session_path(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let id = validate_session_id(&id)?;
    if remove_session(&state, &id) {
        Ok(Json(json!({ "ok": true, "session_id": id })))
    } else {
        Err(err_response(StatusCode::NOT_FOUND, "unknown session_id"))
    }
}

async fn delete_session_body(
    State(state): State<AppState>,
    Json(req): Json<SessionIdRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.session_id.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let session_id = validate_session_id(&req.session_id)?;
    if remove_session(&state, &session_id) {
        Ok(Json(json!({ "ok": true, "session_id": session_id })))
    } else {
        Err(err_response(StatusCode::NOT_FOUND, "unknown session_id"))
    }
}

async fn chat(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<impl axum::response::IntoResponse, (StatusCode, Json<Value>)> {
    if req.message.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "message must not be empty"));
    }
    let session_id = match req.session_id.as_deref().map(str::trim) {
        Some(s) if !s.is_empty() => validate_session_id(s)?,
        _ => {
            let counter = state.id_counter.fetch_add(1, Ordering::Relaxed);
            make_session_id(now_nanos(), std::process::id(), counter)
        }
    };
    let worldinfo_texts = matched_worldinfo_texts(
        req.worldinfo.as_deref().unwrap_or(&[]),
        &req.message,
    );
    let kind_message = req.message;
    let kind_update = CardUpdate {
        character: req.character,
        prompt_extras: req.prompt_extras,
    };
    let sampler_input = req.sampler;
    let engine = engine_or_500(&state)?;
    let sessions = state.sessions.clone();
    let data_dir = state.data_dir.clone();
    let kv_save_debounce_ms = state.kv_save_debounce_ms;
    let sid_for_work = session_id.clone();
    let sse = spawn_generation(&state, session_id, move |token_tx| {
        run_generation(
            engine,
            sessions,
            data_dir,
            &sid_for_work,
            GenKind::Chat {
                update: kind_update,
                message: kind_message,
                worldinfo_texts,
            },
            sampler_input,
            kv_save_debounce_ms,
            token_tx,
        )
    });
    Ok(sse)
}

/// Which generation action a [`GenActionRequest`] drives.
#[derive(Debug, Clone, Copy)]
enum GenAction {
    Regenerate,
    Continue,
}

async fn gen_action(
    state: AppState,
    req: GenActionRequest,
    action: GenAction,
) -> Result<impl axum::response::IntoResponse, (StatusCode, Json<Value>)> {
    let session_id = req.session_id.trim().to_string();
    if session_id.is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let session_id = validate_session_id(&session_id)?;
    let engine = engine_or_500(&state)?;
    let sessions = state.sessions.clone();
    let data_dir = state.data_dir.clone();
    let kv_save_debounce_ms = state.kv_save_debounce_ms;
    let sampler_input = req.sampler;
    let update = CardUpdate {
        character: req.character,
        prompt_extras: req.prompt_extras,
    };
    let kind = match action {
        GenAction::Regenerate => GenKind::Regenerate {
            update,
            worldinfo: req.worldinfo,
        },
        GenAction::Continue => GenKind::Continue {
            update,
            worldinfo: req.worldinfo,
        },
    };
    let sid_for_work = session_id.clone();
    if matches!(&kind, GenKind::Regenerate { .. }) {
        // The regenerated reply replaces the trailing one: any persisted KV
        // prefix for it is stale (E3 invalidation).
        remove_kv_state(&data_dir, &session_id);
    }
    let sse = spawn_generation(&state, session_id, move |token_tx| {
        run_generation(
            engine,
            sessions,
            data_dir,
            &sid_for_work,
            kind,
            sampler_input,
            kv_save_debounce_ms,
            token_tx,
        )
    });
    Ok(sse)
}

async fn regenerate(
    State(state): State<AppState>,
    Json(req): Json<GenActionRequest>,
) -> Result<impl axum::response::IntoResponse, (StatusCode, Json<Value>)> {
    gen_action(state, req, GenAction::Regenerate).await
}

async fn continue_chat(
    State(state): State<AppState>,
    Json(req): Json<GenActionRequest>,
) -> Result<impl axum::response::IntoResponse, (StatusCode, Json<Value>)> {
    gen_action(state, req, GenAction::Continue).await
}

/// Reinserts a session entry into the map if it is dropped while still
/// holding it (review2 Important #4). Truncate removes the entry across
/// awaits (the gate + the blocking KV replay); if the client disconnects,
/// axum drops the handler future at an await point and the entry would
/// vanish from the map (404s until restart) even though its file is
/// intact. The normal path calls [`Self::take`] and reinserts explicitly,
/// which disarms the guard.
struct ReinsertOnDrop {
    sessions: Sessions,
    entry: Option<SessionEntry>,
}

impl ReinsertOnDrop {
    fn new(sessions: Sessions, entry: SessionEntry) -> Self {
        Self {
            sessions,
            entry: Some(entry),
        }
    }

    fn entry(&mut self) -> &mut SessionEntry {
        self.entry.as_mut().expect("guard entry present until drop")
    }

    /// Disarm the guard: the caller now owns the entry (and reinserts it).
    fn take(&mut self) -> SessionEntry {
        self.entry.take().expect("guard entry present until drop")
    }
}

impl Drop for ReinsertOnDrop {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            lock_sessions(&self.sessions).insert(entry.id.clone(), entry);
        }
    }
}

/// Clamp a requested keep count to the stored history and apply it.
/// Returns the effective keep count (also the core truncate target).
fn truncate_history(entry: &mut SessionEntry, keep_messages: usize) -> usize {
    let keep = keep_messages.min(entry.history.len());
    entry.history.truncate(keep);
    keep
}

/// Post-replay bookkeeping for a truncation: the persisted KV prefix is
/// stale, the timestamp advances, and the entry is written back. Returns
/// the wire form of the kept messages. Testable without a model (the core
/// replay itself is the only Engine-bound part).
fn finish_truncate(data_dir: &Path, entry: &mut SessionEntry) -> Value {
    // Truncation makes any persisted KV prefix stale (E3 invalidation).
    remove_kv_state(data_dir, &entry.id);
    entry.updated_ms = now_millis();
    if let Err(e) = persist_session(data_dir, entry) {
        eprintln!("warning: persist session {}: {e}", entry.id);
    }
    messages_json(&entry.history)
}

async fn truncate_chat(
    State(state): State<AppState>,
    Json(req): Json<TruncateRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.session_id.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let session_id = validate_session_id(&req.session_id)?;
    // Same discipline as generation: take the entry out of the map, then
    // run the CPU-bound KV replay on the blocking pool under the
    // generation gate. Holding the sessions mutex through the replay (or
    // racing a decode) would stall every other request. The guard puts the
    // entry back if this future is dropped mid-await (client disconnect).
    let mut guard = {
        let mut map = lock_sessions(&state.sessions);
        match map.remove(&session_id) {
            Some(e) => ReinsertOnDrop::new(state.sessions.clone(), e),
            None => return Err(err_response(StatusCode::NOT_FOUND, "unknown session_id")),
        }
    };
    // Clamp only; the history is truncated after the awaits so an early
    // drop leaves the stored history untouched (the core may be gone, the
    // next turn rebuilds it).
    let keep = req.keep_messages.min(guard.entry().history.len());
    let gate = state.gate.clone();
    let joined = {
        let _gate = gate.lock().await;
        let core = guard.entry().core.take();
        let id = guard.entry().id.clone();
        tokio::task::spawn_blocking(move || {
            let mut core = core;
            let mut failed = false;
            if let Some(c) = core.as_mut() {
                if let Err(e) = c.truncate(keep) {
                    eprintln!("warning: core truncate for {id}: {e}");
                    failed = true;
                }
            }
            if failed {
                core = None;
            }
            core
        })
        .await
    };
    // Normal path: disarm the guard, apply the truncation, reinsert.
    let mut entry = guard.take();
    truncate_history(&mut entry, keep);
    // A failed replay drops the core (the next turn retries); a panicked
    // task loses the core too but keeps the persisted history.
    entry.core = match joined {
        Ok(core) => core,
        Err(e) => {
            eprintln!("warning: truncate task for {} failed: {e}", entry.id);
            None
        }
    };
    let messages = finish_truncate(&state.data_dir, &mut entry);
    lock_sessions(&state.sessions).insert(session_id, entry);
    Ok(Json(json!({ "messages": messages })))
}

async fn reset_session(
    State(state): State<AppState>,
    Json(req): Json<SessionIdRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.session_id.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let session_id = validate_session_id(&req.session_id)?;
    let mut map = lock_sessions(&state.sessions);
    match map.get_mut(&session_id) {
        Some(entry) => {
            entry.history.clear();
            // Dropping core also drops any per-turn (world-info augmented)
            // system it stored; the next turn lazily rebuilds from the
            // stored character card + empty history.
            entry.core = None;
            remove_kv_state(&state.data_dir, &session_id);
            entry.updated_ms = now_millis();
            if let Err(e) = persist_session(&state.data_dir, entry) {
                eprintln!("warning: persist session {}: {e}", entry.id);
            }
            Ok(Json(json!({ "ok": true, "session_id": session_id })))
        }
        None => Err(err_response(StatusCode::NOT_FOUND, "unknown session_id")),
    }
}

/// `POST /api/generate`: stateless one-shot generation for the creator
/// helper (see module docs). All validation stays before the engine is
/// touched, so router tests can exercise it without a model.
async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.prompt.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "prompt must not be empty"));
    }
    let max_tokens = generate_max_tokens(req.max_tokens, req.sampler.as_ref());
    if max_tokens == 0 {
        return Err(err_response(StatusCode::BAD_REQUEST, "max_tokens must be > 0"));
    }
    let mut sampler = sampler_from_input(req.sampler.as_ref());
    sampler.max_tokens = max_tokens;
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = req.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(ChatMsg::system(system));
    }
    messages.push(ChatMsg::user(req.prompt));
    let engine = engine_or_500(&state)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancel.clone());
    let result = run_one_shot_generation(state.gate.clone(), cancel, move |cancel| {
        engine
            .generate_msgs_with_cancel(&messages, &sampler, Some(cancel))
            .map_err(GenFailure::from_engine)
    })
    .await;
    drop(guard);
    match result {
        Ok((reply, stats)) => Ok(Json(json!({
            "reply": reply,
            "stats": {
                "gen_tokens": stats.gen_tokens,
                "fed_tokens": stats.prompt_tokens,
                "tok_per_sec": stats.gen_tokens_per_sec(),
                "elapsed_ms": stats.elapsed.as_millis(),
            },
        }))),
        Err(failure) => Err(err_response(failure.status, failure.message)),
    }
}

// ---------------------------------------------------------------- main

/// Header a shutdown request must carry. A cross-origin form/fetch cannot
/// set a custom header without a CORS preflight, which this server never
/// approves, so requiring it blocks CSRF against the unauthenticated
/// loopback API.
const SHUTDOWN_ACTION_HEADER: &str = "x-rpchat-action";

/// `POST /api/shutdown` with `X-Rpchat-Action: shutdown` -> `{ok:true}`
/// then exits the process shortly after the response flushes (400 without
/// the header). Backs the launcher's stop button and the app's own
/// shutdown control; the loopback host guard applies like every route.
async fn shutdown(
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<Value>)> {
    let action_ok = headers
        .get(SHUTDOWN_ACTION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim() == "shutdown")
        .unwrap_or(false);
    if !action_ok {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "shutdown requires the X-Rpchat-Action: shutdown header",
        ));
    }
    #[cfg(not(test))]
    tokio::spawn(async {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        std::process::exit(0);
    });
    Ok(Json(serde_json::json!({"ok": true})))
}

/// Build the HTTP router: the API routes plus the static frontend
/// fallback. Extracted so tests can drive it with `tower::ServiceExt::
/// oneshot` (no socket needed).
fn build_router(state: AppState, frontend_dir: Option<PathBuf>) -> Router {
    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/characters", get(list_characters).post(upsert_character))
        .route("/api/characters/{id}", delete(delete_character))
        .route("/api/sessions", get(list_sessions))
        .route("/api/session", post(create_session).delete(delete_session_body))
        .route("/api/session/import", post(import_session))
        .route(
            "/api/session/{id}",
            get(get_session).delete(delete_session_path),
        )
        .route("/api/chat", post(chat))
        .route("/api/chat/regenerate", post(regenerate))
        .route("/api/chat/continue", post(continue_chat))
        .route("/api/chat/truncate", post(truncate_chat))
        .route("/api/reset", post(reset_session))
        .route("/api/generate", post(generate))
        .route("/api/shutdown", post(shutdown));
    let app = match frontend_dir {
        Some(dir) => {
            app.fallback_service(ServeDir::new(dir).append_index_html_on_directories(true))
        }
        None => app.fallback(embedded_static),
    };
    let app = if state.allow_remote {
        app
    } else {
        // Default bind is loopback-only: refuse foreign Host headers so a
        // DNS-rebinding page cannot drive the unauthenticated API.
        app.layer(axum::middleware::from_fn(loopback_host_guard))
    };
    app.with_state(state)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}\n{}", usage());
            std::process::exit(2);
        }
    };
    if cfg.help {
        println!("{}", usage());
        return;
    }
    let Some(model_path) = cfg.model.clone() else {
        eprintln!("error: --model PATH is required\n{}", usage());
        std::process::exit(2);
    };
    if cfg.ctx == 0 {
        eprintln!("error: --ctx must be > 0");
        std::process::exit(2);
    }
    // Quantized V cache is only implemented on the flash-attention path
    // (llama.cpp returns a null context otherwise), so reject the
    // combination up front instead of failing at the first request.
    if cfg.kv_type == rpchat_core::KvType::Q8_0
        && cfg.flash_attn == rpchat_core::FlashAttn::Disabled
    {
        eprintln!("error: --kv-type q8_0 requires flash attention; pass --flash-attn on or use --kv-type f16");
        std::process::exit(2);
    }
    if !is_loopback_host(&cfg.host) {
        if !cfg.allow_remote {
            eprintln!(
                "error: --host {} is not loopback and the API has no authentication; \
pass --allow-remote to bind anyway",
                cfg.host
            );
            std::process::exit(2);
        }
        eprintln!(
            "warning: binding {} (non-loopback): the API has NO authentication - \
anyone who can reach this port can read and modify your sessions",
            cfg.host
        );
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| cwd.clone());
    let frontend_dir = match resolve_frontend(cfg.frontend.as_deref(), &cwd, &exe_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}\n{}", usage());
            std::process::exit(1);
        }
    };

    for sub in ["characters", "sessions", "states"] {
        let dir = cfg.data_dir.join(sub);
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("error: create data dir {}: {e}", dir.display());
            std::process::exit(1);
        }
    }
    let characters = load_characters(&cfg.data_dir);
    let sessions_map = load_sessions(&cfg.data_dir);

    let threads = if cfg.threads == 0 {
        None // core/llama.cpp default (physical cores - 1 per llama.cpp)
    } else {
        Some(cfg.threads as i32)
    };
    let engine_cfg = EngineConfig {
        n_ctx: cfg.ctx,
        n_threads: threads,
        n_threads_batch: threads,
        n_batch: cfg.batch,
        n_ubatch: cfg.ubatch,
        gpu_layers: cfg.gpu_layers,
        flash_attn: cfg.flash_attn,
        type_k: cfg.kv_type,
        type_v: cfg.kv_type,
        offload_kqv: cfg.offload_kqv,
        use_mlock: cfg.mlock,
    };
    let engine = match Engine::load_with_config(&model_path, engine_cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: load model {}: {e}", model_path.display());
            std::process::exit(1);
        }
    };
    // One engine for the process lifetime; leak it so sessions can be
    // Session<'static> (see module docs).
    let engine: &'static Engine = Box::leak(Box::new(engine));

    let ready = Arc::new(AtomicBool::new(false));
    let state = AppState {
        engine: Some(engine),
        model_path: model_path.display().to_string(),
        sessions: Arc::new(Mutex::new(sessions_map)),
        characters: Arc::new(Mutex::new(characters)),
        data_dir: cfg.data_dir.clone(),
        gate: Arc::new(TokioMutex::new(())),
        id_counter: Arc::new(AtomicU64::new(0)),
        ready: ready.clone(),
        kv_save_debounce_ms: cfg.kv_save_interval_secs.saturating_mul(1000),
        allow_remote: cfg.allow_remote,
    };
    // Captured before `state` moves into the router; used by the warmup task.
    let warm_gate = state.gate.clone();
    let warm_ready = state.ready.clone();

    let app = build_router(state, frontend_dir.clone());

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "rpchat-server listening on http://{addr} (model {}, ctx {}, frontend {}, data-dir {})",
        model_path.display(),
        cfg.ctx,
        match &frontend_dir {
            Some(p) => p.display().to_string(),
            None => "embedded".to_string(),
        },
        cfg.data_dir.display()
    );

    // P2b warmup: after the port is bound (so /api/health can answer
    // ready:false) but before the first real request, run a tiny decode.
    // It holds the generation gate, so any chat arriving in between waits
    // instead of racing a second context through cold shader/pipeline
    // compilation. `ready` flips only when the warmup finished.
    tokio::spawn(async move {
        let _gate = warm_gate.lock().await;
        let joined = tokio::task::spawn_blocking(move || {
            let sp = SamplerParams {
                temperature: 0.0,
                max_tokens: 8,
                ..SamplerParams::default()
            };
            let t = std::time::Instant::now();
            engine
                .generate("Hello", 8, &sp)
                .map(|(_, stats)| (stats.gen_tokens, t.elapsed().as_secs_f64()))
        })
        .await;
        match joined {
            Ok(Ok((n, secs))) => {
                eprintln!("warmup: {n} tokens in {secs:.3}s (ready)")
            }
            Ok(Err(e)) => eprintln!("warning: warmup failed: {e} (ready anyway)"),
            Err(e) => eprintln!("warning: warmup task failed: {e} (ready anyway)"),
        }
        warm_ready.store(true, Ordering::SeqCst);
    });

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("error: serve: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn card(id: &str, name: &str) -> CharacterCard {
        CharacterCard {
            id: id.to_string(),
            name: name.to_string(),
            persona: String::new(),
            setting: String::new(),
            first_message: String::new(),
        }
    }

    /// Unique scratch dir under the system temp dir with the server's data
    /// layout (characters/sessions/states); cleaned by the caller.
    fn test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rpchat-test-{}-{tag}-{}",
            std::process::id(),
            now_nanos()
        ));
        for sub in ["characters", "sessions", "states"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        dir
    }

    fn stored(role: &str, content: &str) -> StoredMessage {
        StoredMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    /// App state for router tests: no engine (CRUD/persistence routes do
    /// not touch it), fresh in-memory maps, scratch data dir.
    fn test_state(tag: &str) -> (AppState, PathBuf) {
        let dir = test_dir(tag);
        let state = AppState {
            engine: None,
            model_path: "test-model".to_string(),
            sessions: Arc::new(Mutex::new(HashMap::new())),
            characters: Arc::new(Mutex::new(HashMap::new())),
            data_dir: dir.clone(),
            gate: Arc::new(TokioMutex::new(())),
            id_counter: Arc::new(AtomicU64::new(0)),
            ready: Arc::new(AtomicBool::new(false)),
            kv_save_debounce_ms: KV_SAVE_DEBOUNCE_MS,
            allow_remote: false,
        };
        (state, dir)
    }

    fn test_router(tag: &str) -> (Router, PathBuf) {
        let (state, dir) = test_state(tag);
        let router = build_router(state, Some(dir.join("frontend")));
        (router, dir)
    }

    /// Drive one request through the router in-process and decode the JSON
    /// response body (empty bodies become `Value::Null`).
    async fn send(
        app: &Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        use tower::ServiceExt;
        let mut builder = axum::http::Request::builder().method(method).uri(uri);
        let body = match body {
            Some(v) => {
                builder = builder.header("content-type", "application/json");
                axum::body::Body::from(v.to_string())
            }
            None => axum::body::Body::empty(),
        };
        let resp = app.clone().oneshot(builder.body(body).unwrap()).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap_or(Value::Null)
        };
        (status, value)
    }

    /// GET with an explicit `Host` header (for the rebinding guard test).
    async fn send_host(app: &Router, uri: &str, host: &str) -> StatusCode {
        use tower::ServiceExt;
        let req = axum::http::Request::builder()
            .method("GET")
            .uri(uri)
            .header("host", host)
            .body(axum::body::Body::empty())
            .unwrap();
        app.clone().oneshot(req).await.unwrap().status()
    }

    /// Empty-body request with one extra header, decoding the JSON reply.
    async fn send_with_header(
        app: &Router,
        method: &str,
        uri: &str,
        name: &str,
        value: &str,
    ) -> (StatusCode, Value) {
        use tower::ServiceExt;
        let req = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header(name, value)
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap_or(Value::Null)
        };
        (status, value)
    }

    #[test]
    fn note_token_send_sets_cancel_only_on_failure() {
        let flag = AtomicBool::new(false);
        note_token_send(Ok::<(), ()>(()), &flag);
        assert!(!flag.load(Ordering::Relaxed));
        note_token_send(Err::<(), ()>(()), &flag);
        assert!(flag.load(Ordering::Relaxed));
    }

    #[test]
    fn evict_cores_keeps_only_the_active_session() {
        let mut map: HashMap<String, Option<u32>> = HashMap::new();
        map.insert("a".into(), Some(1));
        map.insert("b".into(), Some(2));
        map.insert("c".into(), None);
        let evicted = evict_cores_except(&mut map, &"b".to_string(), |slot| slot);
        assert_eq!(evicted, 1);
        assert_eq!(map["a"], None);
        assert_eq!(map["b"], Some(2));
        assert_eq!(map["c"], None);
        // A keep id that is not present evicts every cached core.
        let evicted = evict_cores_except(&mut map, &"zzz".to_string(), |slot| slot);
        assert_eq!(evicted, 1);
        assert!(map.values().all(Option::is_none));
        // Empty map: nothing to do.
        let mut empty: HashMap<String, Option<u32>> = HashMap::new();
        assert_eq!(evict_cores_except(&mut empty, &"x".to_string(), |slot| slot), 0);
    }

    #[test]
    fn kv_save_debounce_policy() {
        // Never saved: the first successful turn saves.
        assert!(kv_save_due(0, 1_000, KV_SAVE_DEBOUNCE_MS));
        // Inside the window: skipped.
        assert!(!kv_save_due(
            1_000,
            1_000 + KV_SAVE_DEBOUNCE_MS - 1,
            KV_SAVE_DEBOUNCE_MS
        ));
        // At/after the window: due again.
        assert!(kv_save_due(
            1_000,
            1_000 + KV_SAVE_DEBOUNCE_MS,
            KV_SAVE_DEBOUNCE_MS
        ));
        assert!(kv_save_due(1_000, 999_999, KV_SAVE_DEBOUNCE_MS));
        // A backwards clock is never due (only the first save is special).
        assert!(!kv_save_due(5_000, 1_000, KV_SAVE_DEBOUNCE_MS));
        // 0 disables per-turn saves entirely, even the first.
        assert!(!kv_save_due(0, 1_000, 0));
    }

    #[test]
    fn truncate_history_clamps_and_applies() {
        let mut entry = SessionEntry {
            id: "s-1".into(),
            character: card("", "Mira"),
            prompt_extras: PromptExtras::default(),
            history: vec![stored("user", "a"), stored("assistant", "b"), stored("user", "c")],
            sampler: SamplerWire::default(),
            updated_ms: 0,
            core: None,
            last_kv_save_ms: 0,
        };
        assert_eq!(truncate_history(&mut entry, 99), 3);
        assert_eq!(entry.history.len(), 3);
        assert_eq!(truncate_history(&mut entry, 2), 2);
        assert_eq!(entry.history.len(), 2);
        assert_eq!(truncate_history(&mut entry, 0), 0);
        assert!(entry.history.is_empty());
    }

    #[test]
    fn finish_truncate_persists_history_and_drops_kv() {
        let dir = test_dir("truncate");
        let id = "s-truncate-1";
        let mut entry = SessionEntry {
            id: id.to_string(),
            character: card("mira", "Mira"),
            prompt_extras: PromptExtras::default(),
            history: vec![stored("user", "one"), stored("assistant", "two")],
            sampler: SamplerWire::default(),
            updated_ms: 0,
            core: None,
            last_kv_save_ms: 0,
        };
        persist_session(&dir, &entry).unwrap();
        std::fs::write(kv_state_path(&dir, id), b"blob").unwrap();
        std::fs::write(kv_meta_path(&dir, id), b"{}").unwrap();
        truncate_history(&mut entry, 1);
        let messages = finish_truncate(&dir, &mut entry);
        assert_eq!(messages.as_array().unwrap().len(), 1);
        assert!(entry.updated_ms > 0);
        assert!(!kv_state_path(&dir, id).exists());
        assert!(!kv_meta_path(&dir, id).exists());
        let on_disk: StoredSession =
            serde_json::from_str(&std::fs::read_to_string(session_path(&dir, id)).unwrap()).unwrap();
        assert_eq!(on_disk.messages.len(), 1);
        assert_eq!(on_disk.messages[0].content, "one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn presentation_update_replaces_card_and_drops_core() {
        let mut character = card("old-id", "Mira");
        character.persona = "Old persona.".into();
        character.setting = "Old setting.".into();
        character.first_message = "Old hi.".into();
        let mut extras = PromptExtras {
            identity: "Old identity.".into(),
            ..PromptExtras::default()
        };
        let mut core = Some(7u32);

        // Same presentation fields (even with a different id): no change,
        // the cached core survives.
        let same = CharacterCard {
            id: "other-id".into(),
            ..character.clone()
        };
        let same_extras = extras.clone();
        assert!(!apply_presentation_update(
            &mut character,
            &mut extras,
            &mut core,
            Some(&same),
            Some(&same_extras)
        ));
        assert_eq!(core, Some(7));
        assert_eq!(character.id, "old-id");

        // A changed name/persona drops the core and updates the stored card.
        let mut edited = character.clone();
        edited.name = "Mira the Bold".into();
        edited.persona = "New persona.".into();
        assert!(apply_presentation_update(
            &mut character,
            &mut extras,
            &mut core,
            Some(&edited),
            None
        ));
        assert_eq!(core, None);
        assert_eq!(character.name, "Mira the Bold");
        assert_eq!(character.persona, "New persona.");
        assert_eq!(extras.identity, "Old identity."); // not supplied: kept

        // Changed extras alone also drop the (rebuilt) core.
        let mut core = Some(9u32);
        let new_extras = PromptExtras {
            style: "Terse.".into(),
            ..PromptExtras::default()
        };
        assert!(apply_presentation_update(
            &mut character,
            &mut extras,
            &mut core,
            None,
            Some(&new_extras)
        ));
        assert_eq!(core, None);
        assert_eq!(extras, new_extras);

        // Unchanged card + extras: no-op.
        let mut core = Some(11u32);
        assert!(!apply_presentation_update(
            &mut character,
            &mut extras,
            &mut core,
            Some(&edited),
            Some(&new_extras)
        ));
        assert_eq!(core, Some(11));
    }

    #[test]
    fn truncate_guard_reinserts_entry_on_drop() {
        let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
        let entry = SessionEntry {
            id: "s-guard".into(),
            character: card("", "Mira"),
            prompt_extras: PromptExtras::default(),
            history: vec![stored("user", "a")],
            sampler: SamplerWire::default(),
            updated_ms: 1,
            core: None,
            last_kv_save_ms: 0,
        };
        {
            let _guard = ReinsertOnDrop::new(sessions.clone(), entry);
            assert!(lock_sessions(&sessions).is_empty());
        }
        let map = lock_sessions(&sessions);
        assert_eq!(map.len(), 1);
        assert_eq!(map["s-guard"].history.len(), 1);
    }

    #[test]
    fn truncate_guard_take_disarms_reinsert() {
        let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
        let entry = SessionEntry {
            id: "s-guard".into(),
            character: card("", "Mira"),
            prompt_extras: PromptExtras::default(),
            history: Vec::new(),
            sampler: SamplerWire::default(),
            updated_ms: 1,
            core: None,
            last_kv_save_ms: 0,
        };
        let mut guard = ReinsertOnDrop::new(sessions.clone(), entry);
        let entry = guard.take();
        lock_sessions(&sessions).insert(entry.id.clone(), entry);
        drop(guard);
        // Exactly one copy: the guard did not insert a second time.
        assert_eq!(lock_sessions(&sessions).len(), 1);
    }

    #[test]
    fn last_user_message_anchors_action_worldinfo() {
        let history = vec![
            stored("user", "first"),
            stored("assistant", "one"),
            stored("user", "the tavern at dusk"),
            stored("assistant", "two"),
        ];
        assert_eq!(last_user_message(&history), Some("the tavern at dusk"));
        assert_eq!(last_user_message(&[]), None);
        assert_eq!(last_user_message(&[stored("assistant", "x")]), None);

        let entries = vec![WorldInfoInput {
            keys: vec!["tavern".into()],
            content: "The tavern is loud.".into(),
            enabled: true,
        }];
        assert_eq!(
            matched_worldinfo_texts(&entries, last_user_message(&history).unwrap()),
            vec!["The tavern is loud.".to_string()]
        );
        // An older user message is not the anchor.
        let entries = vec![WorldInfoInput {
            keys: vec!["first".into()],
            content: "First lore.".into(),
            enabled: true,
        }];
        assert!(
            matched_worldinfo_texts(&entries, last_user_message(&history).unwrap())
                .is_empty()
        );
    }

    #[test]
    fn parse_args_defaults() {
        let cfg = parse_args(&["--model".into(), "m.gguf".into()]).unwrap();
        assert_eq!(cfg.model, Some(PathBuf::from("m.gguf")));
        assert_eq!(cfg.port, 8787);
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.ctx, 16384);
        assert_eq!(cfg.threads, rpchat_core::default_thread_count() as u32);
        assert_eq!(cfg.flash_attn, rpchat_core::FlashAttn::Disabled);
        assert_eq!(cfg.kv_type, rpchat_core::KvType::F16);
        assert_eq!(cfg.gpu_layers, 0);
        assert_eq!(cfg.kv_save_interval_secs, 60);
        assert!(!cfg.allow_remote);
        assert_eq!(cfg.data_dir, PathBuf::from("app-data"));
        assert!(!cfg.help);
    }

    #[test]
    fn parse_args_equals_form_and_help() {
        let cfg = parse_args(&[
            "--model=m.gguf".into(),
            "--port=9000".into(),
            "--ctx=4096".into(),
            "--gpu-layers=28".into(),
            "--kv-save-interval-secs=5".into(),
            "--allow-remote".into(),
            "--data-dir=data".into(),
        ])
        .unwrap();
        assert_eq!(cfg.model, Some(PathBuf::from("m.gguf")));
        assert_eq!(cfg.port, 9000);
        assert_eq!(cfg.ctx, 4096);
        assert_eq!(cfg.gpu_layers, 28);
        assert_eq!(cfg.kv_save_interval_secs, 5);
        assert!(cfg.allow_remote);
        assert_eq!(cfg.data_dir, PathBuf::from("data"));
        assert!(parse_args(&["--help".into()]).unwrap().help);
    }

    #[test]
    fn parse_args_rejects_unknown_and_missing_values() {
        assert!(parse_args(&["--nope".into()]).is_err());
        assert!(parse_args(&["--model".into()]).is_err());
        assert!(parse_args(&["--data-dir".into()]).is_err());
        assert!(parse_args(&["positional".into()]).is_err());
    }

    #[test]
    fn render_system_prompt_prefixes_name_when_absent() {
        assert_eq!(
            render_system_prompt("Mira", "Speaks softly.", "A night workshop."),
            "You are Mira.\n\nSpeaks softly.\n\nSetting: A night workshop."
        );
    }

    #[test]
    fn render_system_prompt_skips_prefix_and_handles_empties() {
        assert_eq!(
            render_system_prompt("Mira", "Mira speaks softly.", ""),
            "Mira speaks softly."
        );
        assert_eq!(
            render_system_prompt("", "  A drifter. ", "  The docks. "),
            "A drifter.\n\nSetting: The docks."
        );
        assert_eq!(render_system_prompt(" ", "", ""), "");
        assert_eq!(
            render_system_prompt("Mira", "", "The docks."),
            "You are Mira.\n\nSetting: The docks."
        );
    }

    #[test]
    fn make_session_id_format_and_uniqueness() {
        let a = make_session_id(0x1234, 42, 0);
        let b = make_session_id(0x1234, 42, 1);
        assert_eq!(a, "s-1234-42-0");
        assert_ne!(a, b);
    }

    #[test]
    fn sampler_from_input_defaults_and_overrides() {
        let d = sampler_from_input(None);
        assert_eq!(
            (d.temperature, d.top_p, d.min_p, d.max_tokens),
            (0.8, 0.95, 0.05, 256)
        );
        assert_eq!((d.repeat_penalty, d.repeat_last_n, d.dry_multiplier), (1.0, 64, 0.0));
        let input = SamplerInput {
            temp: Some(1.2),
            top_p: None,
            min_p: Some(0.1),
            max_tokens: Some(64),
            seed: None,
            ..SamplerInput::default()
        };
        let s = sampler_from_input(Some(&input));
        assert_eq!(
            (s.temperature, s.top_p, s.min_p, s.max_tokens),
            (1.2, 0.95, 0.1, 64)
        );
        let input = SamplerInput {
            repeat_penalty: Some(1.1),
            repeat_last_n: Some(32),
            freq_penalty: Some(0.1),
            present_penalty: Some(0.2),
            dry_multiplier: Some(0.8),
            dry_base: Some(1.5),
            dry_allowed_len: Some(3),
            ..SamplerInput::default()
        };
        let s = sampler_from_input(Some(&input));
        assert_eq!(
            (
                s.repeat_penalty,
                s.repeat_last_n,
                s.freq_penalty,
                s.present_penalty,
                s.dry_multiplier,
                s.dry_base,
                s.dry_allowed_len
            ),
            (1.1, 32, 0.1, 0.2, 0.8, 1.5, 3)
        );
    }

    #[test]
    fn sampler_wire_defaults_match_core_preset() {
        let w = SamplerWire::default();
        assert_eq!((w.temp, w.top_p, w.min_p, w.max_tokens), (0.8, 0.95, 0.05, 256));
        let d = SamplerParams::default();
        assert_eq!(
            (
                w.repeat_penalty,
                w.repeat_last_n,
                w.freq_penalty,
                w.present_penalty,
                w.dry_multiplier,
                w.dry_base,
                w.dry_allowed_len,
            ),
            (
                d.repeat_penalty,
                d.repeat_last_n,
                d.freq_penalty,
                d.present_penalty,
                d.dry_multiplier,
                d.dry_base,
                d.dry_allowed_len,
            )
        );
        // Serde defaults on new fields keep pre-E2 stored sessions loading.
        let legacy: SamplerWire =
            serde_json::from_str(r#"{"temp":0.7,"top_p":0.9,"min_p":0.02,"max_tokens":128}"#)
                .unwrap();
        assert_eq!(
            (
                legacy.repeat_penalty,
                legacy.repeat_last_n,
                legacy.freq_penalty,
                legacy.present_penalty,
                legacy.dry_multiplier,
                legacy.dry_allowed_len,
            ),
            (1.0, 64, 0.0, 0.0, 0.0, 2)
        );
        let core = w.to_core();
        assert_eq!(core.temperature, 0.8);
        assert_eq!(SamplerWire::from_core(&core), w);
        // Stored sampler is used when a turn omits sampler input.
        assert_eq!(resolve_sampler(None, &w).temperature, 0.8);
        let input = SamplerInput {
            temp: Some(0.3),
            ..SamplerInput::default()
        };
        assert_eq!(resolve_sampler(Some(&input), &w).temperature, 0.3);
    }

    #[test]
    fn sampler_wire_roundtrips_every_field() {
        // Every sampler knob the API accepts survives wire -> core -> wire
        // and a JSON round-trip (freq/present/dry_allowed_len included:
        // the frontend readSampler/applySampler gap is fixed separately,
        // the server side must not drop them).
        let wire = SamplerWire {
            temp: 0.7,
            top_p: 0.9,
            min_p: 0.02,
            max_tokens: 128,
            repeat_penalty: 1.1,
            repeat_last_n: 32,
            freq_penalty: 0.1,
            present_penalty: 0.2,
            dry_multiplier: 0.8,
            dry_base: 1.5,
            dry_allowed_len: 3,
        };
        let core = wire.to_core();
        assert_eq!(
            (
                core.freq_penalty,
                core.present_penalty,
                core.dry_allowed_len,
                core.dry_multiplier,
                core.repeat_penalty,
            ),
            (0.1, 0.2, 3, 0.8, 1.1)
        );
        assert_eq!(SamplerWire::from_core(&core), wire);
        let json = serde_json::to_value(&wire).unwrap();
        for field in [
            "temp",
            "top_p",
            "min_p",
            "max_tokens",
            "repeat_penalty",
            "repeat_last_n",
            "freq_penalty",
            "present_penalty",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_len",
        ] {
            assert!(json.get(field).is_some(), "missing {field}");
        }
        let back: SamplerWire = serde_json::from_value(json).unwrap();
        assert_eq!(back, wire);
        assert_eq!(back.to_core().dry_allowed_len, 3);
        // The stored session embeds the same wire shape.
        let stored = StoredSession {
            id: "s-1".into(),
            character: CharacterCard::default(),
            prompt_extras: PromptExtras::default(),
            messages: Vec::new(),
            sampler: wire.clone(),
            updated_ms: 0,
        };
        let v = serde_json::to_value(&stored).unwrap();
        let back: StoredSession = serde_json::from_value(v).unwrap();
        assert_eq!(back.sampler, wire);
    }

    #[tokio::test]
    async fn embedded_frontend_serves_index_and_404s() {
        let resp = embedded_static(axum::http::Uri::from_static("/")).await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let resp = embedded_static(axum::http::Uri::from_static("/no-such-asset.js")).await;
        assert_eq!(resp.status(), axum::http::StatusCode::NOT_FOUND);
    }

    #[test]
    fn stats_json_maps_core_fields() {
        let stats = GenStats {
            prompt_tokens: 21,
            cached_tokens: 103,
            gen_tokens: 10,
            elapsed: Duration::from_millis(2000),
            prompt_elapsed: Duration::from_millis(1000),
            gen_elapsed: Duration::from_secs(2),
        };
        let v = stats_json(&stats);
        assert_eq!(v["gen_tokens"], 10);
        assert_eq!(v["fed_tokens"], 21);
        assert_eq!(v["cached_tokens"], 103);
        assert_eq!(v["tok_per_sec"], 5.0);
        assert_eq!(v["elapsed_ms"], 2000);
    }

    #[test]
    fn frontend_candidates_explicit_first_and_expected_paths() {
        let cwd = PathBuf::from("repo");
        let exe = PathBuf::from("repo").join(".portable-target").join("release");
        let all = frontend_candidates(Some(Path::new("custom")), &cwd, &exe);
        assert_eq!(all[0], PathBuf::from("custom"));
        assert!(all.contains(&cwd.join("frontend")));
        assert!(all.contains(&cwd.join("app").join("frontend")));
        assert!(all.iter().any(|p| p.ends_with(Path::new("app").join("frontend"))));
        let mut deduped = all.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(all.len(), deduped.len());
    }

    #[test]
    fn chat_request_deserializes_with_optional_fields() {
        let req: ChatRequest = serde_json::from_str(
            r#"{"message":"hi","character":{"name":"Mira"},"prompt_extras":{"identity":"You are Ada."},"sampler":{"temp":1.0}}"#,
        )
        .unwrap();
        assert_eq!(req.message, "hi");
        assert_eq!(req.session_id, None);
        assert_eq!(req.character.unwrap().name, "Mira");
        assert_eq!(req.prompt_extras.unwrap().identity, "You are Ada.");
        let req2: ChatRequest = serde_json::from_str(r#"{"message":"hi"}"#).unwrap();
        assert!(req2.character.is_none() && req2.sampler.is_none());
        // Omitted extras stay None (stored value untouched); an explicit
        // empty object is Some(default) (clears the stored extras).
        assert!(req2.prompt_extras.is_none());
        let cleared: ChatRequest =
            serde_json::from_str(r#"{"message":"hi","prompt_extras":{}}"#).unwrap();
        assert_eq!(cleared.prompt_extras, Some(PromptExtras::default()));
    }

    #[test]
    fn prompt_extras_compose_after_the_stable_card_prefix() {
        // No extras: byte-identical to the old prompt (cached prefixes).
        assert_eq!(
            compose_system_prompt("Mira", "Soft.", "Docks.", &PromptExtras::default()),
            render_system_prompt("Mira", "Soft.", "Docks.")
        );
        let extras = PromptExtras {
            identity: " You are Ada. ".into(),
            style: "Terse.".into(),
            reminder: "  ".into(),
        };
        assert_eq!(
            compose_system_prompt("Mira", "Soft.", "Docks.", &extras),
            "You are Mira.\n\nSoft.\n\nSetting: Docks.\n\nYou are Ada.\n\nTerse."
        );
        // Only extras present: no leading blank line.
        assert_eq!(
            compose_system_prompt("", "", "", &extras),
            "You are Ada.\n\nTerse."
        );
    }

    #[test]
    fn worldinfo_matches_case_insensitive_substring() {
        let keys = vec!["Dragon".to_string(), " tavern ".to_string()];
        assert!(worldinfo_matches(&keys, "WE ENTER THE TAVERN at dusk"));
        assert!(worldinfo_matches(&keys, "a dragon dozes"));
        assert!(!worldinfo_matches(&keys, "a quiet village"));
        // Empty / whitespace-only keys never match everything.
        assert!(!worldinfo_matches(&["".to_string()], "anything"));
        assert!(!worldinfo_matches(&["  ".to_string()], "anything"));
        assert!(!worldinfo_matches(&[], "anything"));
    }

    #[test]
    fn matched_worldinfo_texts_enabled_order_and_content() {
        let entries = vec![
            WorldInfoInput {
                keys: vec!["inn".into()],
                content: " The inn has six rooms. ".into(),
                enabled: true,
            },
            WorldInfoInput {
                keys: vec!["inn".into()],
                content: "disabled entry".into(),
                enabled: false,
            },
            WorldInfoInput {
                keys: vec!["stable".into()],
                content: "The stable is full.".into(),
                enabled: true,
            },
            WorldInfoInput {
                keys: vec!["inn".into()],
                content: "   ".into(),
                enabled: true,
            },
        ];
        // Order preserved, disabled skipped, blank content skipped,
        // non-matching ("stable" not in message) skipped.
        assert_eq!(
            matched_worldinfo_texts(&entries, "We reach the INN."),
            vec!["The inn has six rooms.".to_string()]
        );
        assert_eq!(
            matched_worldinfo_texts(&entries, "inn and stable"),
            vec![
                "The inn has six rooms.".to_string(),
                "The stable is full.".to_string()
            ]
        );
        assert!(matched_worldinfo_texts(&entries, "nowhere").is_empty());
    }

    #[test]
    fn system_with_worldinfo_appends_per_turn() {
        assert_eq!(system_with_worldinfo("Base.", &[]), "Base.");
        assert_eq!(
            system_with_worldinfo("Base.", &["Lore one.".into(), "Lore two.".into()]),
            "Base.\n\nLore one.\n\nLore two."
        );
        assert_eq!(system_with_worldinfo("", &["Lore.".into()]), "Lore.");
        assert_eq!(system_with_worldinfo("", &[]), "");
    }

    #[test]
    fn slugify_name_basics() {
        assert_eq!(slugify_name("Mira the Bold"), "mira-the-bold");
        assert_eq!(slugify_name("  Mira--Bold!! "), "mira-bold");
        assert_eq!(slugify_name("Mira2"), "mira2");
        assert_eq!(slugify_name(""), "character");
        assert_eq!(slugify_name("!!!"), "character");
    }

    #[test]
    fn assign_character_id_suffixes_on_collision() {
        let mut map = HashMap::new();
        assert_eq!(assign_character_id("Mira", &map), "mira");
        map.insert("mira".to_string(), card("mira", "Mira"));
        assert_eq!(assign_character_id("Mira", &map), "mira-2");
        map.insert("mira-2".to_string(), card("mira-2", "Mira"));
        assert_eq!(assign_character_id("Mira!", &map), "mira-3");
        assert_eq!(assign_character_id("Other", &map), "other");
    }

    #[test]
    fn validate_id_rejects_paths_and_controls() {
        assert_eq!(validate_id("mira-1").unwrap(), "mira-1");
        assert_eq!(validate_id(" mira ").unwrap(), "mira");
        assert!(validate_id("").is_err());
        assert!(validate_id("..").is_err());
        assert!(validate_id("../evil").is_err());
        assert!(validate_id("a/b").is_err());
        assert!(validate_id("a\\b").is_err());
        assert!(validate_id("a..b").is_err());
        assert!(validate_id("a\u{0007}b").is_err());
    }

    #[test]
    fn file_stem_sanitizes_hostile_ids() {
        assert_eq!(file_stem("s-123-4-0"), "s-123-4-0");
        assert_eq!(file_stem("mira-1"), "mira-1");
        assert_eq!(file_stem(""), "id");
        assert_eq!(file_stem(".."), "id");
        assert!(!file_stem("../etc/passwd").contains('/'));
        assert!(!file_stem("..\\evil").contains('\\'));
    }

    #[test]
    fn session_display_name_falls_back_to_untitled() {
        assert_eq!(session_display_name(&card("", "Mira")), "Mira");
        assert_eq!(session_display_name(&card("", "  ")), "Untitled");
        assert_eq!(session_display_name(&CharacterCard::default()), "Untitled");
    }

    #[test]
    fn stored_session_file_shape_roundtrips() {
        // The persisted shape is fixed by the API spec; keep it stable.
        let stored = StoredSession {
            id: "s-1-2-3".into(),
            character: CharacterCard {
                id: "mira".into(),
                name: "Mira".into(),
                persona: "P".into(),
                setting: "S".into(),
                first_message: "Hi.".into(),
            },
            prompt_extras: PromptExtras {
                identity: "You are Ada.".into(),
                style: "Terse.".into(),
                reminder: "Stay in character.".into(),
            },
            messages: vec![StoredMessage {
                role: "user".into(),
                content: "hello".into(),
            }],
            sampler: SamplerWire::default(),
            updated_ms: 42,
        };
        let v = serde_json::to_value(&stored).unwrap();
        assert_eq!(v["id"], "s-1-2-3");
        assert_eq!(v["character"]["first_message"], "Hi.");
        assert_eq!(v["prompt_extras"]["identity"], "You are Ada.");
        assert_eq!(v["messages"][0]["role"], "user");
        assert!((v["sampler"]["temp"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(v["updated_ms"], 42);
        let back: StoredSession = serde_json::from_value(v).unwrap();
        assert_eq!(back.id, stored.id);
        assert_eq!(back.messages, stored.messages);
        assert_eq!(back.prompt_extras, stored.prompt_extras);
        // Missing optional fields on disk default sensibly.
        let minimal: StoredSession =
            serde_json::from_str(r#"{"id":"s-9"}"#).unwrap();
        assert_eq!(minimal.messages.len(), 0);
        assert_eq!(minimal.prompt_extras, PromptExtras::default());
        assert_eq!(minimal.sampler.max_tokens, 256);
    }

    #[test]
    fn kv_sidecar_hash_and_paths() {
        // FNV-1a is deterministic and order/content sensitive.
        assert_eq!(tokens_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(tokens_hash(&[1, 2, 3]), tokens_hash(&[1, 2, 3]));
        assert_ne!(tokens_hash(&[1, 2, 3]), tokens_hash(&[1, 3, 2]));
        assert_ne!(tokens_hash(&[1]), tokens_hash(&[1, 0]));
        let sidecar = KvSidecar {
            tokens_hash: tokens_hash(&[7, 8]),
            tokens_len: 2,
            updated_ms: 5,
        };
        let v = serde_json::to_value(&sidecar).unwrap();
        assert_eq!(v["tokens_len"], 2);
        let back: KvSidecar = serde_json::from_value(v).unwrap();
        assert_eq!(back, sidecar);
        // State files share the sanitized session id stem.
        let dir = PathBuf::from("data");
        assert_eq!(kv_state_path(&dir, "s-1-2-3"), dir.join("states").join("s-1-2-3.bin"));
        assert_eq!(kv_meta_path(&dir, "s-1-2-3"), dir.join("states").join("s-1-2-3.json"));
        let hostile = kv_state_path(&dir, "../evil");
        let name = hostile.file_name().unwrap().to_string_lossy();
        assert!(!name.contains('/') && !name.contains('\\'));
        assert_eq!(hostile.parent(), Some(dir.join("states").as_path()));
    }

    #[test]
    fn gen_action_and_truncate_requests_deserialize() {
        let req: GenActionRequest =
            serde_json::from_str(r#"{"session_id":"s-1"}"#).unwrap();
        assert_eq!(req.session_id, "s-1");
        assert!(req.sampler.is_none());
        assert!(req.character.is_none());
        assert!(req.prompt_extras.is_none());
        assert!(req.worldinfo.is_none());
        let req: GenActionRequest = serde_json::from_str(
            r#"{"session_id":"s-1","character":{"name":"Mira","persona":"raw"},
                "prompt_extras":{"reminder":"stay"},
                "worldinfo":[{"keys":["inn"],"content":"lore"}]}"#,
        )
        .unwrap();
        assert_eq!(req.character.unwrap().persona, "raw");
        assert_eq!(req.prompt_extras.unwrap().reminder, "stay");
        assert_eq!(req.worldinfo.unwrap()[0].content, "lore");
        let req: TruncateRequest =
            serde_json::from_str(r#"{"session_id":"s-1","keep_messages":3}"#).unwrap();
        assert_eq!(req.keep_messages, 3);
        let req: ImportSessionRequest = serde_json::from_str(
            r#"{"character":{"name":"M"},"messages":[{"role":"user","content":"x"}]}"#,
        )
        .unwrap();
        assert_eq!(req.messages[0].content, "x");
        let up: UpsertCharacterRequest =
            serde_json::from_str(r#"{"character":{"name":"Mira","persona":"p"}}"#).unwrap();
        assert_eq!(up.character.id, "");
        assert_eq!(up.character.first_message, "");
    }

    #[tokio::test]
    async fn http_health_reports_ready_and_backend() {
        let (app, dir) = test_router("health");
        let (status, v) = send(&app, "GET", "/api/health", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["ok"], true);
        assert_eq!(v["ready"], false);
        assert_eq!(v["backend"], "cpu");
        assert_eq!(v["model_path"], "test-model");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_shutdown_requires_action_header() {
        let (app, dir) = test_router("shutdown");
        // CSRF hardening: no header (or a wrong value) is a 400.
        let (status, v) = send(&app, "POST", "/api/shutdown", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("X-Rpchat-Action"));
        let (status, _) =
            send_with_header(&app, "POST", "/api/shutdown", "x-rpchat-action", "reboot").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // The expected header acknowledges without exiting under `cfg(test)`.
        let (status, v) =
            send_with_header(&app, "POST", "/api/shutdown", "x-rpchat-action", "shutdown").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["ok"], true);
        let (status, _) = send(&app, "GET", "/api/shutdown", None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_character_crud_roundtrip() {
        let (app, dir) = test_router("characters");
        let (status, v) = send(
            &app,
            "POST",
            "/api/characters",
            Some(json!({"character": {"name": "Mira", "persona": "soft-spoken"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["character"]["id"], "mira");
        // Upsert under the same id replaces.
        let (status, _) = send(
            &app,
            "POST",
            "/api/characters",
            Some(json!({"character": {"id": "mira", "name": "Mira", "setting": "docks"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, v) = send(&app, "GET", "/api/characters", None).await;
        assert_eq!(status, StatusCode::OK);
        let chars = v["characters"].as_array().unwrap();
        assert_eq!(chars.len(), 1);
        assert_eq!(chars[0]["setting"], "docks");
        // Persisted on disk, not just in memory.
        assert!(character_path(&dir, "mira").is_file());
        let (status, v) = send(&app, "DELETE", "/api/characters/mira", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["id"], "mira");
        assert!(!character_path(&dir, "mira").exists());
        let (status, _) = send(&app, "DELETE", "/api/characters/mira", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_session_create_get_list_delete() {
        let (app, dir) = test_router("sessions");
        let (status, v) = send(
            &app,
            "POST",
            "/api/session",
            Some(json!({
                "character": {"name": "Mira"},
                "prompt_extras": {"identity": "You are Ada.", "style": "Terse."}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let id = v["session_id"].as_str().unwrap().to_string();
        assert!(id.starts_with("s-"));
        assert!(session_path(&dir, &id).is_file());
        let (status, v) = send(&app, "GET", "/api/sessions", None).await;
        assert_eq!(status, StatusCode::OK);
        let sessions = v["sessions"].as_array().unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0]["name"], "Mira");
        assert_eq!(sessions[0]["messages"], 0);
        let (status, v) = send(&app, "GET", &format!("/api/session/{id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["messages"].as_array().unwrap().len(), 0);
        // Prompt extras are part of the session view and the persisted file.
        assert_eq!(v["prompt_extras"]["identity"], "You are Ada.");
        let on_disk: StoredSession =
            serde_json::from_str(&std::fs::read_to_string(session_path(&dir, &id)).unwrap()).unwrap();
        assert_eq!(on_disk.prompt_extras.style, "Terse.");
        let (status, _) = send(&app, "GET", "/api/session/unknown", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, v) = send(&app, "DELETE", &format!("/api/session/{id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["session_id"], id);
        assert!(!session_path(&dir, &id).exists());
        let (status, _) = send(&app, "GET", &format!("/api/session/{id}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_import_truncate_reset_and_delete_body() {
        let (app, dir) = test_router("import");
        let (status, v) = send(
            &app,
            "POST",
            "/api/session/import",
            Some(json!({
                "character": {"name": "Mira"},
                "messages": [
                    {"role": "system", "content": "ignored"},
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two"},
                    {"role": "user", "content": "three"}
                ]
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let id = v["session_id"].as_str().unwrap().to_string();
        let (_, v) = send(&app, "GET", &format!("/api/session/{id}"), None).await;
        // The stored system message is stripped; the card is the system.
        assert_eq!(v["messages"].as_array().unwrap().len(), 3);
        // Truncate keeps the first N non-system messages and persists it.
        let (status, v) = send(
            &app,
            "POST",
            "/api/chat/truncate",
            Some(json!({"session_id": id.clone(), "keep_messages": 1})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
        let (_, v) = send(&app, "GET", &format!("/api/session/{id}"), None).await;
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat/truncate",
            Some(json!({"session_id": "unknown", "keep_messages": 1})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        // Reset clears the history but keeps the session.
        let (status, _) = send(
            &app,
            "POST",
            "/api/reset",
            Some(json!({"session_id": id.clone()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (_, v) = send(&app, "GET", &format!("/api/session/{id}"), None).await;
        assert_eq!(v["messages"].as_array().unwrap().len(), 0);
        // Legacy delete-with-body.
        let (status, v) = send(
            &app,
            "DELETE",
            "/api/session",
            Some(json!({"session_id": id.clone()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["ok"], true);
        let (status, _) = send(
            &app,
            "POST",
            "/api/reset",
            Some(json!({"session_id": id})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_chat_validates_before_generation() {
        let (app, dir) = test_router("chat-validate");
        // Empty message -> 400 before the engine is ever touched.
        let (status, v) = send(
            &app,
            "POST",
            "/api/chat",
            Some(json!({"message": "   "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("message"));
        // Empty session id on the gen actions -> 400 as well.
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat/regenerate",
            Some(json!({"session_id": ""})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat/continue",
            Some(json!({"session_id": "  "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_rejects_hostile_session_ids() {
        let (app, dir) = test_router("hostile-ids");
        for id in ["../evil", "a/b", "a\\b", "..", "a..b", "a\u{0007}b"] {
            let (status, _) = send(
                &app,
                "POST",
                "/api/chat/truncate",
                Some(json!({"session_id": id, "keep_messages": 1})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "truncate {id:?}");
            let (status, _) = send(
                &app,
                "POST",
                "/api/reset",
                Some(json!({"session_id": id})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "reset {id:?}");
            let (status, _) = send(
                &app,
                "DELETE",
                "/api/session",
                Some(json!({"session_id": id})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "delete {id:?}");
        }
        // Client-supplied ids on /api/chat and the gen actions are
        // validated before the engine is touched.
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat",
            Some(json!({"message": "hi", "session_id": "../evil"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat/regenerate",
            Some(json!({"session_id": "a/b"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_rejects_non_loopback_host_header() {
        let (app, dir) = test_router("host-guard");
        for ok in ["localhost:8787", "127.0.0.1:8787", "[::1]:8787", "localhost"] {
            assert_eq!(
                send_host(&app, "/api/health", ok).await,
                StatusCode::OK,
                "host {ok}"
            );
        }
        for bad in ["evil.example:8787", "192.168.1.5:8787", "0.0.0.0"] {
            assert_eq!(
                send_host(&app, "/api/health", bad).await,
                StatusCode::FORBIDDEN,
                "host {bad}"
            );
        }
        // --allow-remote disables the guard (operator opted in).
        let (mut state, dir2) = test_state("host-guard-remote");
        state.allow_remote = true;
        let app = build_router(state, Some(dir2.join("frontend")));
        assert_eq!(
            send_host(&app, "/api/health", "evil.example:8787").await,
            StatusCode::OK
        );
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(dir2);
    }

    #[test]
    fn loopback_host_and_host_header_parsing() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.1.2.3"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host(" LocalHost "));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.5"));
        assert!(!is_loopback_host("example.com"));
        assert!(!is_loopback_host(""));

        assert_eq!(host_header_name("127.0.0.1:8787"), "127.0.0.1");
        assert_eq!(host_header_name("localhost"), "localhost");
        assert_eq!(host_header_name("localhost:80"), "localhost");
        assert_eq!(host_header_name("[::1]:8787"), "::1");
        assert_eq!(host_header_name("::1"), "::1");
        assert_eq!(host_header_name("evil.example:8787"), "evil.example");
        assert_eq!(host_header_name("[::1]"), "::1");
        // A non-numeric suffix is not a port.
        assert_eq!(host_header_name("host:abc"), "host:abc");
    }

    #[test]
    fn write_json_atomic_replaces_in_place_and_cleans_tmp() {
        let dir = test_dir("atomic");
        let path = dir.join("sessions").join("x.json");
        write_json_atomic(&path, &json!({"v": 1})).unwrap();
        // Second write replaces the existing destination (no delete-first
        // window) and leaves no temp file behind.
        write_json_atomic(&path, &json!({"v": 2})).unwrap();
        let back: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back["v"], 2);
        assert!(!path.with_extension("json.tmp").exists());
        // Parent directories are created on demand.
        let nested = dir.join("a").join("b").join("y.json");
        write_json_atomic(&nested, &json!({"n": true})).unwrap();
        assert!(nested.is_file());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn generate_max_tokens_default_cap_and_precedence() {
        assert_eq!(generate_max_tokens(None, None), 320);
        assert_eq!(generate_max_tokens(Some(64), None), 64);
        assert_eq!(generate_max_tokens(Some(0), None), 0); // rejected by the handler
        assert_eq!(generate_max_tokens(Some(4096), None), 1024);
        // A sampler-level value is honored when the top-level field is absent.
        let sampler = SamplerInput {
            max_tokens: Some(128),
            ..SamplerInput::default()
        };
        assert_eq!(generate_max_tokens(None, Some(&sampler)), 128);
        assert_eq!(generate_max_tokens(Some(16), Some(&sampler)), 16);
        // ...and capped too.
        let sampler = SamplerInput {
            max_tokens: Some(9999),
            ..SamplerInput::default()
        };
        assert_eq!(generate_max_tokens(None, Some(&sampler)), 1024);
    }

    #[test]
    fn cancel_on_drop_sets_flag() {
        let flag = Arc::new(AtomicBool::new(false));
        {
            let _guard = CancelOnDrop(flag.clone());
            assert!(!flag.load(Ordering::Relaxed));
        }
        assert!(flag.load(Ordering::Relaxed));
    }

    #[test]
    fn gen_failure_maps_request_to_400_and_internal_to_500() {
        let request = GenFailure::from_engine(EngineError::request("invalid top_p 0"));
        assert_eq!(request.status, StatusCode::BAD_REQUEST);
        assert_eq!(request.message, "invalid top_p 0");
        let internal = GenFailure::from_engine(EngineError::internal("decode prompt: boom"));
        assert_eq!(internal.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(internal.message, "decode prompt: boom");
        assert_eq!(
            GenFailure::internal("generation task failed").status,
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[tokio::test]
    async fn http_generation_without_engine_is_500_not_panic() {
        let (app, dir) = test_router("no-engine");
        // Valid request shapes reach the engine lookup; a router test
        // state has none, which is a 500 (the real server always has one)
        // rather than a panic.
        let (status, v) = send(
            &app,
            "POST",
            "/api/generate",
            Some(json!({"prompt": "hi"})),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(v["error"].as_str().unwrap().contains("engine"));
        let (status, _) = send(&app, "POST", "/api/chat", Some(json!({"message": "hi"}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let (status, _) = send(
            &app,
            "POST",
            "/api/chat/regenerate",
            Some(json!({"session_id": "s-x"})),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn http_generate_validates_before_generation() {
        let (app, dir) = test_router("generate-validate");
        // Empty / whitespace-only prompt -> 400 before the engine is touched.
        for prompt in ["", "   "] {
            let (status, v) = send(
                &app,
                "POST",
                "/api/generate",
                Some(json!({"prompt": prompt})),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "prompt {prompt:?}");
            assert!(v["error"].as_str().unwrap().contains("prompt"));
        }
        // max_tokens 0 is invalid (core requires > 0); oversized values are
        // capped, which the pure helper test covers.
        let (status, v) = send(
            &app,
            "POST",
            "/api/generate",
            Some(json!({"prompt": "hi", "max_tokens": 0})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"].as_str().unwrap().contains("max_tokens"));
        // Missing required field -> axum JSON rejection.
        let (status, _) = send(&app, "POST", "/api/generate", Some(json!({}))).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        // Only POST is routed.
        let (status, _) = send(&app, "GET", "/api/generate", None).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Happy path needs a real model: router tests run with `engine: None`.
    /// Mirrors the core's ignored model tests - set RPCHAT_TEST_MODEL to a
    /// GGUF path and run `cargo test --release -- --ignored`.
    #[tokio::test]
    #[ignore = "needs a GGUF model via RPCHAT_TEST_MODEL"]
    async fn http_generate_happy_path_needs_model() {
        let Ok(path) = std::env::var("RPCHAT_TEST_MODEL") else {
            return;
        };
        let engine: &'static Engine = Box::leak(Box::new(
            Engine::load(Path::new(&path), 2048, Some(4), 0).expect("load model"),
        ));
        let (mut state, dir) = test_state("generate-happy");
        state.engine = Some(engine);
        let app = build_router(state, Some(dir.join("frontend")));
        let (status, v) = send(
            &app,
            "POST",
            "/api/generate",
            Some(json!({
                "prompt": "Name one color.",
                "system": "Answer with one word.",
                "max_tokens": 8,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(v["reply"].is_string());
        let stats = &v["stats"];
        assert!(stats["gen_tokens"].as_u64().unwrap() > 0);
        assert!(stats["fed_tokens"].as_u64().unwrap() > 0);
        assert!(stats["tok_per_sec"].is_number());
        assert!(stats["elapsed_ms"].is_number());
        // No session is created or persisted by /api/generate.
        let (_, sessions) = send(&app, "GET", "/api/sessions", None).await;
        assert_eq!(sessions["sessions"].as_array().unwrap().len(), 0);
        // Request-shaped core errors stay 400 (sampler range here).
        let (status, _) = send(
            &app,
            "POST",
            "/api/generate",
            Some(json!({"prompt": "hi", "sampler": {"top_p": 0.0}})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // ...and a prompt that cannot fit n_ctx is a 400 too.
        let (status, _) = send(
            &app,
            "POST",
            "/api/generate",
            Some(json!({"prompt": "word ".repeat(4000), "max_tokens": 8})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let _ = std::fs::remove_dir_all(dir);
    }
}
