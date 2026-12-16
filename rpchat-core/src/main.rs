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

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rpchat_core::{Engine, SamplerParams};

const USAGE: &str = "usage: rpchat-test --model PATH (--prompt TEXT | --prompt-file PATH | --chat) \
[--system TEXT] [--max-tokens N] [--ctx N] [--threads N] [--gpu-layers N] \
[--temp F] [--top-p F] [--min-p F] [--seed N] [--stop TEXT ...] \
[--repeat-penalty F] [--repeat-last-n N] [--freq-penalty F] [--present-penalty F] \
[--dry-multiplier F] [--dry-base F] [--dry-allowed-len N]";

struct Args {
    model: PathBuf,
    prompt: Option<String>,
    chat: bool,
    system: Option<String>,
    ctx: u32,
    threads: Option<i32>,
    gpu_layers: u32,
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
    let mut system: Option<String> = None;
    let mut max_tokens: Option<usize> = None;
    let mut ctx: u32 = 2048;
    let mut threads: Option<i32> = None;
    let mut gpu_layers: u32 = 0;
    let mut sampler = SamplerParams::default();

    let mut it = std::env::args().skip(1).peekable();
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
            "--system" => system = Some(take_value("--system")?),
            "--max-tokens" => {
                max_tokens = Some(
                    take_value("--max-tokens")?
                        .parse()
                        .map_err(|_| "--max-tokens must be a non-negative integer".to_string())?,
                )
            }
            "--ctx" => {
                ctx = take_value("--ctx")?
                    .parse()
                    .map_err(|_| "--ctx must be a positive integer".to_string())?
            }
            "--threads" => {
                threads = Some(
                    take_value("--threads")?
                        .parse()
                        .map_err(|_| "--threads must be an integer".to_string())?,
                )
            }
            "--gpu-layers" => {
                gpu_layers = take_value("--gpu-layers")?
                    .parse()
                    .map_err(|_| "--gpu-layers must be a non-negative integer".to_string())?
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
            other => {
                if let Some((name, value)) = other.split_once('=') {
                    // --name=value form: re-inject as two tokens by recursion-free
                    // handling through a tiny pre-pass is overkill; accept the
                    // common spellings directly.
                    match name {
                        "--model" => model = Some(PathBuf::from(value)),
                        "--prompt" => prompt = Some(value.to_string()),
                        "--prompt-file" => {
                            let body = std::fs::read_to_string(value)
                                .map_err(|e| format!("read --prompt-file {value}: {e}"))?;
                            prompt = Some(body.trim_end_matches(['\r', '\n']).to_string());
                        }
                        "--chat" => chat = parse_bool(value, "--chat")?,
                        "--system" => system = Some(value.to_string()),
                        "--max-tokens" => {
                            max_tokens = Some(value.parse().map_err(|_| {
                                "--max-tokens must be a non-negative integer".to_string()
                            })?)
                        }
                        "--ctx" => {
                            ctx = value
                                .parse()
                                .map_err(|_| "--ctx must be a positive integer".to_string())?
                        }
                        "--threads" => {
                            threads = Some(
                                value
                                    .parse()
                                    .map_err(|_| "--threads must be an integer".to_string())?,
                            )
                        }
                        "--gpu-layers" => {
                            gpu_layers = value.parse().map_err(|_| {
                                "--gpu-layers must be a non-negative integer".to_string()
                            })?
                        }
                        "--temp" => {
                            sampler.temperature = value
                                .parse()
                                .map_err(|_| "--temp must be a number".to_string())?
                        }
                        "--top-p" => {
                            sampler.top_p = value
                                .parse()
                                .map_err(|_| "--top-p must be a number".to_string())?
                        }
                        "--min-p" => {
                            sampler.min_p = value
                                .parse()
                                .map_err(|_| "--min-p must be a number".to_string())?
                        }
                        "--seed" => {
                            sampler.seed = value.parse().map_err(|_| {
                                "--seed must be a non-negative integer".to_string()
                            })?
                        }
                        "--stop" => sampler.stop_seqs.push(value.to_string()),
                        "--repeat-penalty" => {
                            sampler.repeat_penalty = value.parse().map_err(|_| {
                                "--repeat-penalty must be a number".to_string()
                            })?
                        }
                        "--repeat-last-n" => {
                            sampler.repeat_last_n = value.parse().map_err(|_| {
                                "--repeat-last-n must be an integer".to_string()
                            })?
                        }
                        "--freq-penalty" => {
                            sampler.freq_penalty = value
                                .parse()
                                .map_err(|_| "--freq-penalty must be a number".to_string())?
                        }
                        "--present-penalty" => {
                            sampler.present_penalty = value.parse().map_err(|_| {
                                "--present-penalty must be a number".to_string()
                            })?
                        }
                        "--dry-multiplier" => {
                            sampler.dry_multiplier = value.parse().map_err(|_| {
                                "--dry-multiplier must be a number".to_string()
                            })?
                        }
                        "--dry-base" => {
                            sampler.dry_base = value
                                .parse()
                                .map_err(|_| "--dry-base must be a number".to_string())?
                        }
                        "--dry-allowed-len" => {
                            sampler.dry_allowed_len = value.parse().map_err(|_| {
                                "--dry-allowed-len must be an integer".to_string()
                            })?
                        }
                        _ => return Err(format!("unknown argument {other}\n{USAGE}")),
                    }
                } else {
                    return Err(format!("unknown argument {other}\n{USAGE}"));
                }
            }
        }
    }

    let model = model.ok_or_else(|| format!("missing --model\n{USAGE}"))?;
    if !chat && prompt.is_none() {
        return Err(format!("missing --prompt/--prompt-file (or use --chat)\n{USAGE}"));
    }
    if ctx == 0 {
        return Err("--ctx must be > 0".to_string());
    }
    let max_tokens = max_tokens.unwrap_or(if chat { 256 } else { 64 });
    sampler.max_tokens = max_tokens;
    Ok(Args {
        model,
        prompt,
        chat,
        system,
        ctx,
        threads,
        gpu_layers,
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

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let t_load = Instant::now();
    let engine = match Engine::load(&args.model, args.ctx, args.threads, args.gpu_layers) {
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

    if args.chat {
        run_chat(&engine, &args)
    } else {
        run_single(&engine, &args)
    }
}
