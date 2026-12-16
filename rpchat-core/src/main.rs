//! rpchat-test: phase-2 CLI spike for rpchat-core.
//!
//! Usage:
//!   rpchat-test --model PATH --prompt TEXT [--max-tokens N] [--ctx N]
//!               [--threads N] [--temp F] [--top-p F] [--min-p F] [--seed N]
//!
//! Generated text and token/s stats go to stdout; llama.cpp's own logs go
//! to stderr. Load time is reported on stderr as well.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rpchat_core::{Engine, EngineConfig, SamplerParams};

const USAGE: &str = "usage: rpchat-test --model PATH --prompt TEXT [--max-tokens N] \
[--ctx N] [--threads N] [--temp F] [--top-p F] [--min-p F] [--seed N]";

struct Args {
    model: PathBuf,
    prompt: String,
    max_tokens: usize,
    ctx: u32,
    threads: Option<i32>,
    sampler: SamplerParams,
}

fn parse_args() -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 64;
    let mut ctx: u32 = 2048;
    let mut threads: Option<i32> = None;
    let mut sampler = SamplerParams::default();

    let mut it = std::env::args().skip(1).peekable();
    while let Some(arg) = it.next() {
        let mut take_value = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} requires a value"))
        };
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(take_value("--model")?)),
            "--prompt" => prompt = Some(take_value("--prompt")?),
            "--max-tokens" => {
                max_tokens = take_value("--max-tokens")?
                    .parse()
                    .map_err(|_| "--max-tokens must be a non-negative integer".to_string())?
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
            "-h" | "--help" => return Err(USAGE.to_string()),
            other => {
                if let Some((name, value)) = other.split_once('=') {
                    // --name=value form: re-inject as two tokens by recursion-free
                    // handling through a tiny pre-pass is overkill; accept the
                    // common spellings directly.
                    match name {
                        "--model" => model = Some(PathBuf::from(value)),
                        "--prompt" => prompt = Some(value.to_string()),
                        "--max-tokens" => {
                            max_tokens = value.parse().map_err(|_| {
                                "--max-tokens must be a non-negative integer".to_string()
                            })?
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
                        _ => return Err(format!("unknown argument {other}\n{USAGE}")),
                    }
                } else {
                    return Err(format!("unknown argument {other}\n{USAGE}"));
                }
            }
        }
    }

    let model = model.ok_or_else(|| format!("missing --model\n{USAGE}"))?;
    let prompt = prompt.ok_or_else(|| format!("missing --prompt\n{USAGE}"))?;
    if ctx == 0 {
        return Err("--ctx must be > 0".to_string());
    }
    Ok(Args {
        model,
        prompt,
        max_tokens,
        ctx,
        threads,
        sampler,
    })
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let config = EngineConfig {
        n_ctx: args.ctx,
        n_threads: args.threads,
        n_threads_batch: args.threads,
    };
    let t_load = Instant::now();
    let engine = match Engine::load(&args.model, config) {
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

    match engine.generate(&args.prompt, args.max_tokens, &args.sampler) {
        Ok((text, stats)) => {
            print!("{text}");
            if !text.ends_with('\n') {
                println!();
            }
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
