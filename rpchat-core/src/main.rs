//! rpchat-test: CLI for rpchat-core (phase-2 single-shot + phase-3a
//! streaming / chat REPL).
//!
//! Single-shot (default, unchanged output shape):
//!   rpchat-test --model PATH --prompt TEXT [--max-tokens N=64] [--ctx N]
//!               [--threads N] [--gpu-layers N] [--temp F] [--top-p F]
//!               [--min-p F] [--seed N] [--stop TEXT ...]
//! Tokens stream to stdout as generated; stats follow on stdout,
//! llama.cpp's own logs and load info on stderr.
//!
//! Chat REPL:
//!   rpchat-test --model PATH --chat [--system TEXT] [...]
//! Reads lines from stdin (one `Session`, incremental KV across turns),
//! streams each reply to stdout (flushed per token), stats per turn to
//! stderr. `/reset` clears the session, `/quit` or EOF exits. Empty
//! lines are skipped. Default `--max-tokens` in chat mode is 256.
//!
//! Bench (P1):
//!   rpchat-test --model PATH --bench [--bench-runs N=2] [--max-tokens 64]
//!               [--ubatch N] [--batch N] [--flash-attn auto|on|off]
//!               [--kv-type f16|q8_0|f32] [--offload-kqv BOOL] [--mlock BOOL]
//! Runs a fixed short (~300 token) and long (~2000 token) RP prompt N
//! times each (the last run is the warm one) and prints one JSON line per
//! prompt to stdout with prompt-processing (pp_tok_s) and generation
//! (tg_tok_s) rates.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rpchat_core::{Engine, EngineConfig, FlashAttn, KvType, SamplerParams, SpeculativeParams};

const USAGE: &str = "usage: rpchat-test --model PATH (--prompt TEXT | --prompt-file PATH | --chat | --bench) \
[--system TEXT] [--max-tokens N] [--ctx N] [--threads N] [--gpu-layers N] \
[--batch N] [--ubatch N] [--flash-attn auto|on|off] [--kv-type f16|q8_0|f32] \
[--offload-kqv true|false] [--mlock true|false] [--bench-runs N] [--speculative N] \
[--temp F] [--top-p F] [--min-p F] [--seed N] [--stop TEXT ...] \
[--repeat-penalty F] [--repeat-last-n N] [--freq-penalty F] [--present-penalty F] \
[--dry-multiplier F] [--dry-base F] [--dry-allowed-len N]";

struct Args {
    model: PathBuf,
    prompt: Option<String>,
    chat: bool,
    bench: bool,
    bench_runs: usize,
    system: Option<String>,
    engine: EngineConfig,
    sampler: SamplerParams,
}

fn parse_bool(value: &str, name: &str) -> Result<bool, String> {
    match value {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("{name} must be true or false")),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut chat = false;
    let mut bench = false;
    let mut bench_runs: usize = 2;
    let mut system: Option<String> = None;
    let mut max_tokens: Option<usize> = None;
    let mut engine = EngineConfig {
        n_ctx: 2048,
        ..EngineConfig::default()
    };
    let mut sampler = SamplerParams::default();

    // Normalize `--flag=value` to `--flag value` up front; the match arms
    // below only need the space-separated form.
    let mut argv: Vec<String> = Vec::new();
    for a in std::env::args().skip(1) {
        if a.starts_with("--") {
            if let Some((name, value)) = a.split_once('=') {
                argv.push(name.to_string());
                argv.push(value.to_string());
                continue;
            }
        }
        argv.push(a);
    }
    let mut it = argv.into_iter();

    while let Some(arg) = it.next() {
        let mut take_value = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} requires a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(take_value("--model")?)),
            "--prompt" => prompt = Some(take_value("--prompt")?),
            "--prompt-file" => {
                let path = take_value("--prompt-file")?;
                let body = std::fs::read_to_string(&path)
                    .map_err(|e| format!("read --prompt-file {path}: {e}"))?;
                prompt = Some(body.trim_end_matches(['\r', '\n']).to_string());
            }
            "--chat" => chat = true,
            "--bench" => bench = true,
            "--bench-runs" => {
                bench_runs = take_value("--bench-runs")?
                    .parse()
                    .map_err(|_| "--bench-runs must be a positive integer".to_string())?
            }
            "--system" => system = Some(take_value("--system")?),
            "--max-tokens" => {
                max_tokens = Some(
                    take_value("--max-tokens")?
                        .parse()
                        .map_err(|_| "--max-tokens must be a non-negative integer".to_string())?,
                )
            }
            "--ctx" => {
                engine.n_ctx = take_value("--ctx")?
                    .parse()
                    .map_err(|_| "--ctx must be a positive integer".to_string())?
            }
            "--threads" => {
                let n: i32 = take_value("--threads")?
                    .parse()
                    .map_err(|_| "--threads must be an integer".to_string())?;
                engine.n_threads = Some(n);
                engine.n_threads_batch = Some(n);
            }
            "--gpu-layers" => {
                engine.gpu_layers = take_value("--gpu-layers")?
                    .parse()
                    .map_err(|_| "--gpu-layers must be a non-negative integer".to_string())?
            }
            "--batch" => {
                engine.n_batch = take_value("--batch")?
                    .parse()
                    .map_err(|_| "--batch must be a positive integer".to_string())?
            }
            "--ubatch" => {
                engine.n_ubatch = take_value("--ubatch")?
                    .parse()
                    .map_err(|_| "--ubatch must be a positive integer".to_string())?
            }
            "--flash-attn" => engine.flash_attn = FlashAttn::parse(&take_value("--flash-attn")?)?,
            "--kv-type" => {
                let t = KvType::parse(&take_value("--kv-type")?)?;
                engine.type_k = t;
                engine.type_v = t;
            }
            "--offload-kqv" => {
                engine.offload_kqv = parse_bool(&take_value("--offload-kqv")?, "--offload-kqv")?
            }
            "--mlock" => engine.use_mlock = parse_bool(&take_value("--mlock")?, "--mlock")?,
            "--speculative" => {
                let n: usize = take_value("--speculative")?
                    .parse()
                    .map_err(|_| "--speculative must be a positive integer".to_string())?;
                sampler.speculative = Some(SpeculativeParams {
                    max_draft: n,
                    ..SpeculativeParams::default()
                });
            }
            "--temp" => {
                sampler.temperature = take_value("--temp")?
                    .parse()
                    .map_err(|_| "--temp must be a number".to_string())?
            }
            "--top-p" => {
                sampler.top_p = take_value("--top-p")?
                    .parse()
                    .map_err(|_| "--top-p must be a number".to_string())?
            }
            "--min-p" => {
                sampler.min_p = take_value("--min-p")?
                    .parse()
                    .map_err(|_| "--min-p must be a number".to_string())?
            }
            "--seed" => {
                sampler.seed = take_value("--seed")?
                    .parse()
                    .map_err(|_| "--seed must be a non-negative integer".to_string())?
            }
            "--stop" => sampler.stop_seqs.push(take_value("--stop")?),
            "--repeat-penalty" => {
                sampler.repeat_penalty = take_value("--repeat-penalty")?
                    .parse()
                    .map_err(|_| "--repeat-penalty must be a number".to_string())?
            }
            "--repeat-last-n" => {
                sampler.repeat_last_n = take_value("--repeat-last-n")?
                    .parse()
                    .map_err(|_| "--repeat-last-n must be an integer".to_string())?
            }
            "--freq-penalty" => {
                sampler.freq_penalty = take_value("--freq-penalty")?
                    .parse()
                    .map_err(|_| "--freq-penalty must be a number".to_string())?
            }
            "--present-penalty" => {
                sampler.present_penalty = take_value("--present-penalty")?
                    .parse()
                    .map_err(|_| "--present-penalty must be a number".to_string())?
            }
            "--dry-multiplier" => {
                sampler.dry_multiplier = take_value("--dry-multiplier")?
                    .parse()
                    .map_err(|_| "--dry-multiplier must be a number".to_string())?
            }
            "--dry-base" => {
                sampler.dry_base = take_value("--dry-base")?
                    .parse()
                    .map_err(|_| "--dry-base must be a number".to_string())?
            }
            "--dry-allowed-len" => {
                sampler.dry_allowed_len = take_value("--dry-allowed-len")?
                    .parse()
                    .map_err(|_| "--dry-allowed-len must be an integer".to_string())?
            }
            "-h" | "--help" => return Err(USAGE.to_string()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }

    let model = model.ok_or_else(|| format!("missing --model\n{USAGE}"))?;
    if bench {
        // The long bench prompt (~2000 tokens) plus 64 generated tokens
        // needs a context bigger than the single-shot default.
        engine.n_ctx = engine.n_ctx.max(4096);
    } else if !chat && prompt.is_none() {
        return Err(format!(
            "missing --prompt/--prompt-file (or use --chat/--bench)\n{USAGE}"
        ));
    }
    if engine.n_ctx == 0 {
        return Err("--ctx must be > 0".to_string());
    }
    let max_tokens = max_tokens.unwrap_or(if chat { 256 } else { 64 });
    sampler.max_tokens = max_tokens;
    Ok(Args {
        model,
        prompt,
        chat,
        bench,
        bench_runs: bench_runs.max(1),
        system,
        engine,
        sampler,
    })
}

fn print_streamed(piece: &str) {
    print!("{piece}");
    let _ = io::stdout().flush();
}

fn run_single(engine: &Engine, args: &Args) -> ExitCode {
    let prompt = args.prompt.as_deref().unwrap_or("");
    match engine.generate_stream(prompt, &args.sampler, print_streamed) {
        Ok(stats) => {
            println!();
            println!("---");
            println!("prompt_tokens: {}", stats.prompt_tokens);
            println!("gen_tokens: {}", stats.gen_tokens);
            println!("prompt_tok_s: {:.2}", stats.prompt_tokens_per_sec());
            println!("gen_tok_s: {:.2}", stats.gen_tokens_per_sec());
            println!("elapsed_s: {:.3}", stats.elapsed.as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_chat(engine: &Engine, args: &Args) -> ExitCode {
    if args.prompt.is_some() {
        eprintln!("warning: --prompt is ignored in --chat mode");
    }
    let mut session = match engine.new_session_with_system(args.system.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("chat mode: one message per line, /reset to reset, /quit or EOF to exit");

    let stdin = io::stdin();
    let mut lines = stdin.lock();
    loop {
        eprint!("you> ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        match lines.read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {}
            Err(e) => {
                eprintln!("error reading stdin: {e}");
                return ExitCode::FAILURE;
            }
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        match text {
            "/reset" => {
                session.reset();
                eprintln!("(session reset)");
                continue;
            }
            "/quit" | "/exit" => break,
            _ => {}
        }

        eprint!("assistant> ");
        let _ = io::stderr().flush();
        let result = session.chat_turn(text, &args.sampler, print_streamed);
        println!();
        let _ = io::stdout().flush();
        match result {
            Ok((_reply, stats)) => {
                eprintln!(
                    "[gen_tokens={} prompt_fed={} cached={} prompt_tok_s={:.2} gen_tok_s={:.2} elapsed_s={:.3}]",
                    stats.gen_tokens,
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    stats.prompt_tokens_per_sec(),
                    stats.gen_tokens_per_sec(),
                    stats.elapsed.as_secs_f64()
                );
            }
            Err(e) => eprintln!("error: {e}"),
        }
    }
    ExitCode::SUCCESS
}

/// Fixed RP-ish paragraph for the bench prompts; repeated to reach the
/// target length (short ~300 tokens, long ~2000 tokens with the Qwen
/// tokenizer).
const BENCH_PARA: &str = "The tavern smelled of woodsmoke and wet wool. Mira wiped the same cup for the third time, watching rain streak the windows. A stranger in a grey cloak set a silver coin on the counter and asked, without looking up, whether the road north was still open. She said it was, though she did not believe it. Something moved in the dark beyond the fence, patient and slow, and the dogs would not stop growling. She poured two cups and left the third empty.";

/// Bench prompt: the paragraph repeated 3x (short ~300 tokens) or
/// 20x (long ~2000 tokens).
fn bench_prompt(long: bool) -> String {
    let reps = if long { 20 } else { 3 };
    let mut out = String::new();
    for i in 0..reps {
        if i > 0 {
            out.push_str("\n\n");
        }
        out.push_str(BENCH_PARA);
    }
    out
}

/// JSON bench: one line per prompt with every run plus the warm (last)
/// pp_tok_s / tg_tok_s, so the matrix can be parsed mechanically.
fn run_bench(engine: &Engine, args: &Args) -> ExitCode {
    let mut sp = args.sampler.clone();
    sp.temperature = 0.8;
    sp.top_p = 0.95;
    sp.min_p = 0.05;
    sp.seed = 1234;
    for (name, long) in [("short", false), ("long", true)] {
        let prompt = bench_prompt(long);
        let mut runs: Vec<(usize, usize, f64, f64)> = Vec::new();
        for _ in 0..args.bench_runs {
            match engine.generate(&prompt, args.sampler.max_tokens, &sp) {
                Ok((_text, stats)) => runs.push((
                    stats.prompt_tokens,
                    stats.gen_tokens,
                    stats.prompt_tokens_per_sec(),
                    stats.gen_tokens_per_sec(),
                )),
                Err(e) => {
                    eprintln!("error: bench {name}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let (pt, gt, _, _) = runs[0];
        let (_, _, pp, tg) = *runs.last().expect("bench_runs >= 1");
        let runs_json: Vec<String> = runs
            .iter()
            .map(|(_, _, pp, tg)| format!("{{\"pp_tok_s\":{pp:.2},\"tg_tok_s\":{tg:.2}}}"))
            .collect();
        println!(
            "{{\"prompt\":\"{name}\",\"prompt_tokens\":{pt},\"gen_tokens\":{gt},\"runs\":[{}],\"pp_tok_s\":{pp:.2},\"tg_tok_s\":{tg:.2}}}",
            runs_json.join(",")
        );
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let t_load = Instant::now();
    let engine = match Engine::load_with_config(&args.model, args.engine.clone()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "loaded {} (n_ctx_train={}) in {:.3}s",
        args.model.display(),
        engine.n_ctx_train(),
        t_load.elapsed().as_secs_f64()
    );

    if args.bench {
        run_bench(&engine, &args)
    } else if args.chat {
        run_chat(&engine, &args)
    } else {
        run_single(&engine, &args)
    }
}
