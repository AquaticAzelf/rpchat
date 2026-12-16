//! rpchat-server: axum HTTP server for rpchat-core (phase 3b).
//!
//! Endpoints:
//! - `GET /api/health` -> `{ok, model_path, ctx}`
//! - `POST /api/chat` `{session_id?, character{name,persona,setting},
//!   message, sampler{temp,top_p,min_p,max_tokens}}` -> SSE events
//!   `token{text}`, `done{session_id, reply, stats{gen_tokens,
//!   fed_tokens, cached_tokens, tok_per_sec, elapsed_ms}}`,
//!   `error{message, session_id}`.
//! - `POST /api/reset` `{session_id}` -> `Session::reset` (keep system).
//! - `DELETE /api/session` `{session_id}` -> drop the session.
//! - Static frontend via `tower_http::ServeDir` (index.html at `/`).
//!
//! Sessions: one `rpchat_core::Session` per chat id, created on the
//! first chat turn for that id with the character rendered to a system
//! prompt (see [`render_system_prompt`]). Later turns for an existing
//! session ignore the `character` field. Sessions live in memory only
//! and are lost on restart. Generation is serialized MVP-wide through
//! a gate mutex: at most one `chat_turn` runs at a time, because the
//! engine is CPU-bound and one blocking thread runs the decode loop.
//!
//! Stop limitation: rpchat-core's generation loop has no cancel hook.
//! Closing the SSE stream (the frontend's Stop button) stops tokens
//! reaching the browser but does NOT stop generation: the blocking
//! task runs `chat_turn` to completion. Per core semantics the user
//! message commits before decode and the assistant reply is appended
//! to history only when `chat_turn` returns Ok, so a disconnected but
//! completed turn still commits to history and the next turn stays
//! coherent. The token channel send errors are ignored on disconnect.
//!
//! While a generation for a session is in flight that session is
//! temporarily removed from the map, so `/api/reset` or
//! `DELETE /api/session` for it during generation returns 404.
//!
//! Frontend dir resolution: `--frontend DIR` if given (must contain
//! `index.html`); otherwise the first existing candidate among
//! cwd-relative and exe-relative paths (see
//! [`frontend_candidates`]). If none exists the server exits with a
//! clear error listing what it tried — no embedded fallback page, so
//! the frontend stays the single source of truth in `app/frontend/`.
//!
//! Session ids: no `uuid` crate — ids are
//! `{unix_nanos:x}-{pid}-{counter}` from system time, process id and a
//! per-process atomic counter (see [`make_session_id`]). Cheap,
//! unique enough for a local single-process server, and testable.
//!
//! Engine lifetime: core's `Session<'e>` borrows its `Engine`, and a
//! hash map of sessions next to an `Arc<Engine>` would be
//! self-referential. The server loads exactly one engine for the
//! whole process lifetime, so it leaks that one `Box<Engine>` to get
//! a `&'static Engine` and stores `Session<'static>` values. The
//! leak is intentional and bounded to a single allocation.

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use rpchat_core::{Engine, GenStats, SamplerParams, Session};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc::{channel, Sender};
use tokio::sync::Mutex as TokioMutex;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::services::ServeDir;

type Sessions = Arc<Mutex<HashMap<String, Session<'static>>>>;

#[derive(Clone)]
struct AppState {
    engine: &'static Engine,
    model_path: String,
    sessions: Sessions,
    /// Serializes generation across all sessions (one decode at a time).
    gate: Arc<TokioMutex<()>>,
    id_counter: Arc<AtomicU64>,
}

fn lock_sessions<'a>(map: &'a Mutex<HashMap<String, Session<'static>>>) -> MutexGuard<'a, HashMap<String, Session<'static>>> {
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
    threads: u32,
    frontend: Option<PathBuf>,
    help: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: None,
            port: 8787,
            host: "127.0.0.1".to_string(),
            ctx: 16384,
            threads: 0,
            frontend: None,
            help: false,
        }
    }
}

fn usage() -> &'static str {
    "usage: rpchat-server --model PATH [--port N] [--host ADDR] [--ctx N] [--threads N] [--frontend DIR]\n\
     \x20 defaults: --port 8787 --host 127.0.0.1 --ctx 16384 --threads 0 (core default)\n\
     \x20 --frontend defaults to a cwd/exe-relative search for app/frontend (see source docs)"
}

/// Parse CLI args (excluding argv[0]). Supports `--flag value` and
/// `--flag=value`. Hand-rolled on purpose: four flags do not need a
/// derive-macro dependency, and the parser stays unit-testable.
fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let (flag, inline_val): (&str, Option<String>) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (arg.as_str(), None),
        };
        let mut take_value = |cfg: &Config| -> Result<String, String> {
            let _ = cfg;
            if let Some(v) = &inline_val {
                Ok(v.clone())
            } else {
                i += 1;
                args.get(i)
                    .cloned()
                    .ok_or_else(|| format!("missing value for {flag}"))
            }
        };
        match flag {
            "--help" | "-h" => cfg.help = true,
            "--model" => cfg.model = Some(PathBuf::from(take_value(&cfg)?)),
            "--frontend" => cfg.frontend = Some(PathBuf::from(take_value(&cfg)?)),
            "--host" => cfg.host = take_value(&cfg)?,
            "--port" => {
                let v = take_value(&cfg)?;
                cfg.port = v.parse().map_err(|_| format!("invalid --port value: {v}"))?;
            }
            "--ctx" => {
                let v = take_value(&cfg)?;
                cfg.ctx = v.parse().map_err(|_| format!("invalid --ctx value: {v}"))?;
            }
            "--threads" => {
                let v = take_value(&cfg)?;
                cfg.threads = v
                    .parse()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

// ------------------------------------------------------- frontend dir

/// Ordered candidate dirs for the static frontend. Pure (no IO) so the
/// resolution order is testable; [`resolve_frontend`] picks the first
/// candidate that contains `index.html`.
fn frontend_candidates(explicit: Option<&Path>, cwd: &Path, exe_dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut push = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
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

fn resolve_frontend(explicit: Option<&Path>, cwd: &Path, exe_dir: &Path) -> Result<PathBuf, String> {
    // An explicit --frontend is authoritative: use it or fail clearly
    // rather than silently serving a different directory.
    if let Some(p) = explicit {
        if p.join("index.html").is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "frontend not found at --frontend path {} (no index.html there)",
            p.display()
        ));
    }
    let candidates = frontend_candidates(None, cwd, exe_dir);
    for c in &candidates {
        if c.join("index.html").is_file() {
            return Ok(c.clone());
        }
    }
    let tried = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "frontend not found (no index.html); tried: {tried}",
    ))
}

// ------------------------------------------------------------- helpers

/// Render a character card to the session system prompt. Simple and
/// fixed format (documented, unit-tested):
/// - if `name` is non-empty and `persona` does not already contain it,
///   prefix `You are {name}.` followed by a blank line;
/// - then the persona text;
/// - then, if `setting` is non-empty, a blank line and
///   `Setting: {setting}`.
/// All inputs trimmed; returns "" when every part is empty (caller
/// then creates the session with no system message).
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

// ------------------------------------------------------------- requests

#[derive(Debug, Clone, Default, Deserialize)]
struct CharacterInput {
    #[serde(default)]
    name: String,
    #[serde(default)]
    persona: String,
    #[serde(default)]
    setting: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct SamplerInput {
    temp: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    seed: Option<u32>,
}

/// Build core sampler params from the (fully optional) wire input.
/// Defaults are the spec RP preset: temp 0.8, top_p 0.95, min_p 0.05,
/// max_tokens 256. Range validation stays in rpchat-core and surfaces
/// to the client as an SSE `error` event.
fn sampler_from_input(input: Option<&SamplerInput>) -> SamplerParams {
    let d = SamplerParams::default();
    let (temp, top_p, min_p, max_tokens, seed) = match input {
        Some(s) => (
            s.temp.unwrap_or(d.temperature),
            s.top_p.unwrap_or(d.top_p),
            s.min_p.unwrap_or(d.min_p),
            s.max_tokens.unwrap_or(d.max_tokens),
            s.seed.unwrap_or(d.seed),
        ),
        None => (d.temperature, d.top_p, d.min_p, d.max_tokens, d.seed),
    };
    SamplerParams {
        temperature: temp,
        top_p,
        min_p,
        seed,
        max_tokens,
        stop_seqs: Vec::new(),
    }
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    character: Option<CharacterInput>,
    message: String,
    #[serde(default)]
    sampler: Option<SamplerInput>,
}

#[derive(Debug, Deserialize)]
struct SessionIdRequest {
    session_id: String,
}

// -------------------------------------------------------------- events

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

// ------------------------------------------------------------ handlers

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "model_path": state.model_path,
        "ctx": state.engine.config().n_ctx,
    }))
}

fn err_response(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<Value>) {
    (status, Json(json!({ "error": message.into() })))
}

/// Run one turn on the blocking pool: take (or create) the session,
/// stream token pieces into the channel, put the session back even on
/// error (core keeps messages and invalidates its KV cache on error).
fn run_turn(
    engine: &'static Engine,
    sessions: Sessions,
    session_id: String,
    system: Option<String>,
    message: String,
    sampler: SamplerParams,
    token_tx: Sender<GenEvent>,
) -> Result<(String, GenStats), String> {
    let mut session = {
        let mut map = lock_sessions(&sessions);
        match map.remove(&session_id) {
            Some(s) => s,
            None => engine
                .new_session_with_system(system.as_deref())
                .map_err(|e| e.to_string())?,
        }
    };
    let result = session.chat_turn(&message, &sampler, |piece| {
        // Receiver gone (client disconnected): generation continues to
        // completion anyway; see module docs (Stop limitation).
        let _ = token_tx.blocking_send(GenEvent::Token(piece.to_string()));
    });
    lock_sessions(&sessions).insert(session_id, session);
    result.map_err(|e| e.to_string())
}

async fn chat(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<impl axum::response::IntoResponse, (StatusCode, Json<Value>)> {
    if req.message.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "message must not be empty"));
    }
    let session_id = match req.session_id.as_deref().map(str::trim) {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => {
            let counter = state.id_counter.fetch_add(1, Ordering::Relaxed);
            make_session_id(now_nanos(), std::process::id(), counter)
        }
    };
    let (system, has_system) = match &req.character {
        Some(c) => {
            let rendered = render_system_prompt(&c.name, &c.persona, &c.setting);
            let has = !rendered.is_empty();
            (Some(rendered), has)
        }
        None => (None, false),
    };
    // Character applies only when the session is created; for an
    // existing session run_turn ignores `system` entirely.
    let system = if has_system { system } else { None };
    let sampler = sampler_from_input(req.sampler.as_ref());
    let message = req.message;

    // Bounded channel: the blocking generation thread uses
    // `blocking_send`, which only the bounded sender offers; a slow
    // client backpressures generation instead of buffering unboundedly.
    let (tx, rx) = channel::<GenEvent>(64);
    let gate = state.gate.clone();
    let sessions = state.sessions.clone();
    let engine = state.engine;
    let block_tx = tx.clone();
    let sid_for_task = session_id.clone();
    tokio::spawn(async move {
        let _gate = gate.lock().await;
        let sid = sid_for_task;
        let sid_for_turn = sid.clone();
        let joined = tokio::task::spawn_blocking(move || {
            run_turn(engine, sessions, sid_for_turn, system, message, sampler, block_tx)
        })
        .await;
        let ev = match joined {
            Ok(Ok((reply, stats))) => GenEvent::Done {
                session_id: sid,
                reply,
                stats: stats_json(&stats),
            },
            Ok(Err(msg)) => GenEvent::Error { session_id: sid, message: msg },
            Err(e) => GenEvent::Error {
                session_id: sid,
                message: format!("generation task failed: {e}"),
            },
        };
        let _ = tx.send(ev).await;
    });

    let stream = ReceiverStream::new(rx).map(|ev| Ok::<Event, Infallible>(event_to_sse(ev)));
    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    ))
}

async fn reset_session(
    State(state): State<AppState>,
    Json(req): Json<SessionIdRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.session_id.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let mut map = lock_sessions(&state.sessions);
    match map.get_mut(&req.session_id) {
        Some(session) => {
            session.reset();
            Ok(Json(json!({ "ok": true, "session_id": req.session_id })))
        }
        None => Err(err_response(StatusCode::NOT_FOUND, "unknown session_id")),
    }
}

async fn delete_session(
    State(state): State<AppState>,
    Json(req): Json<SessionIdRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if req.session_id.trim().is_empty() {
        return Err(err_response(StatusCode::BAD_REQUEST, "session_id must not be empty"));
    }
    let removed = lock_sessions(&state.sessions).remove(&req.session_id).is_some();
    if removed {
        Ok(Json(json!({ "ok": true, "session_id": req.session_id })))
    } else {
        Err(err_response(StatusCode::NOT_FOUND, "unknown session_id"))
    }
}

// ---------------------------------------------------------------- main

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

    let threads = if cfg.threads == 0 {
        None // core/llama.cpp default (physical cores - 1 per llama.cpp)
    } else {
        Some(cfg.threads as i32)
    };
    let engine = match Engine::load(&model_path, cfg.ctx, threads, 0) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: load model {}: {e}", model_path.display());
            std::process::exit(1);
        }
    };
    // One engine for the process lifetime; leak it so sessions can be
    // Session<'static> (see module docs).
    let engine: &'static Engine = Box::leak(Box::new(engine));

    let state = AppState {
        engine,
        model_path: model_path.display().to_string(),
        sessions: Arc::new(Mutex::new(HashMap::new())),
        gate: Arc::new(TokioMutex::new(())),
        id_counter: Arc::new(AtomicU64::new(0)),
    };

    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/chat", post(chat))
        .route("/api/reset", post(reset_session))
        .route("/api/session", delete(delete_session))
        .fallback_service(ServeDir::new(&frontend_dir).append_index_html_on_directories(true))
        .with_state(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "rpchat-server listening on http://{addr} (model {}, ctx {}, frontend {})",
        model_path.display(),
        cfg.ctx,
        frontend_dir.display()
    );
    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("error: serve: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_defaults() {
        let cfg = parse_args(&["--model".into(), "m.gguf".into()]).unwrap();
        assert_eq!(cfg.model, Some(PathBuf::from("m.gguf")));
        assert_eq!(cfg.port, 8787);
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.ctx, 16384);
        assert_eq!(cfg.threads, 0);
        assert_eq!(cfg.frontend, None);
        assert!(!cfg.help);
    }

    #[test]
    fn parse_args_equals_form_and_help() {
        let cfg = parse_args(&["--model=m.gguf".into(), "--port=9000".into(), "--ctx=4096".into()])
            .unwrap();
        assert_eq!(cfg.model, Some(PathBuf::from("m.gguf")));
        assert_eq!(cfg.port, 9000);
        assert_eq!(cfg.ctx, 4096);
        assert!(parse_args(&["--help".into()]).unwrap().help);
    }

    #[test]
    fn parse_args_rejects_unknown_and_missing_values() {
        assert!(parse_args(&["--nope".into()]).is_err());
        assert!(parse_args(&["--model".into()]).is_err());
        assert!(parse_args(&["--port".into(), "abc".into()]).is_err());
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
        // Persona already names the character: no synthetic prefix.
        assert_eq!(
            render_system_prompt("Mira", "Mira speaks softly.", ""),
            "Mira speaks softly."
        );
        assert_eq!(render_system_prompt("", "  A drifter. ", "  The docks. "), "A drifter.\n\nSetting: The docks.");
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
        assert_eq!((d.temperature, d.top_p, d.min_p, d.max_tokens), (0.8, 0.95, 0.05, 256));
        let input = SamplerInput {
            temp: Some(1.2),
            top_p: None,
            min_p: Some(0.1),
            max_tokens: Some(64),
            seed: None,
        };
        let s = sampler_from_input(Some(&input));
        assert_eq!((s.temperature, s.top_p, s.min_p, s.max_tokens), (1.2, 0.95, 0.1, 64));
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
        // No duplicates.
        let mut deduped = all.clone();
        deduped.sort();
        deduped.dedup();
        assert_eq!(all.len(), deduped.len());
    }

    #[test]
    fn chat_request_deserializes_with_optional_fields() {
        let req: ChatRequest = serde_json::from_str(
            r#"{"message":"hi","character":{"name":"Mira"},"sampler":{"temp":1.0}}"#,
        )
        .unwrap();
        assert_eq!(req.message, "hi");
        assert_eq!(req.session_id, None);
        assert_eq!(req.character.unwrap().name, "Mira");
        let req2: ChatRequest = serde_json::from_str(r#"{"message":"hi"}"#).unwrap();
        assert!(req2.character.is_none() && req2.sampler.is_none());
    }
}
