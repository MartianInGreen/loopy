use anyhow::{ensure, Result};
use clap::{Parser, Subcommand};
use loopy_core::{greedy_argmax, CpuInkling2Model};
use loopy_gguf::{
    format_inkling2_chat_with_effort, strip_inkling2_thinking, ChatMessage, GgufFile, Tokenizer,
};
use loopy_vulkan::Vulkan;
use std::{
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

#[path = "../../loopy-cli/src/inspect.rs"]
mod inspect;
#[path = "../../loopy-cli/src/models.rs"]
mod models;
#[path = "../../loopy-cli/src/pack.rs"]
mod pack;
#[path = "../../loopy-cli/src/sys.rs"]
mod sys;

/// Experimental Loopy Inkling 2 runner with native Vulkan projections.
#[derive(Parser)]
#[command(name = "loopy", bin_name = "loopy", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Pull(models::PullArgs),
    Models(models::ModelsArgs),
    Inspect(inspect::InspectArgs),
    Pack(pack::PackArgs),
    /// Measure single-stream token generation after weight upload and warmup.
    Bench {
        model: PathBuf,
        #[arg(long, short = 'n', default_value_t = 32)]
        tokens: usize,
        #[arg(long, short = 'r', default_value_t = 2)]
        repetitions: usize,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Greedy generation. Without a prompt, start an interactive chat.
    Run {
        #[arg(required_unless_present = "model", conflicts_with = "model")]
        path: Option<PathBuf>,
        #[arg(short, long)]
        model: Option<PathBuf>,
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(long)]
        chat: bool,
        /// Use raw text instead of the Inkling chat template.
        #[arg(long, conflicts_with = "chat", requires = "prompt")]
        raw: bool,
        #[arg(long, short = 'n', default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0)]
        device: usize,
        #[arg(long, default_value_t = 0.)]
        effort: f32,
    },
}
fn bench(path: PathBuf, tokens: usize, repetitions: usize, device: usize) -> Result<()> {
    ensure!(tokens > 0 && repetitions > 0, "-n and -r must be positive");
    let gguf = Arc::new(GgufFile::open(models::resolve_model_arg(&path)?)?);
    let model = CpuInkling2Model::from_gguf(gguf.clone())?;
    let gpu = Arc::new(Vulkan::new(gguf, device)?);
    let model = model.with_projections(gpu.clone());
    let mut state = model.new_state();
    model.forward_token(0, 0, &mut state)?;
    let mut sum = 0.;
    for r in 1..=repetitions {
        state.reset();
        let mut id = 0;
        let start = Instant::now();
        for pos in 0..tokens {
            id = greedy_argmax(&model.forward_token(id, pos, &mut state)?.logits);
        }
        let rate = tokens as f64 / start.elapsed().as_secs_f64();
        println!("tg{tokens} run {r}: {rate:.2} tok/s");
        sum += rate;
    }
    println!("tg{tokens} mean: {:.2} tok/s", sum / repetitions as f64);
    Ok(())
}

fn main() -> Result<()> {
    let (path, mut prompt, chat, raw, max_tokens, device, effort) = match Cli::parse().command {
        Command::Bench {
            model,
            tokens,
            repetitions,
            device,
        } => return bench(model, tokens, repetitions, device),
        Command::Pull(a) => return models::execute_pull(a),
        Command::Models(a) => return models::execute_models(a),
        Command::Inspect(a) => return inspect::execute(a),
        Command::Pack(a) => return pack::execute(a),
        Command::Run {
            path,
            model,
            prompt,
            chat,
            raw,
            max_tokens,
            device,
            effort,
        } => (
            models::resolve_model_arg(&path.or(model).unwrap())?,
            prompt,
            chat,
            raw,
            max_tokens,
            device,
            effort,
        ),
    };
    ensure!(
        max_tokens > 0 && (0.0..=0.99).contains(&effort),
        "use -n > 0 and effort in 0..=0.99"
    );
    let gguf = Arc::new(GgufFile::open(path)?);
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let model = CpuInkling2Model::from_gguf(gguf.clone())?;
    let gpu = Arc::new(Vulkan::new(gguf, device)?);
    let model = model.with_projections(gpu.clone());
    let interactive = chat || prompt.is_none();
    let mut history = Vec::new();
    let mut state = model.new_state();
    loop {
        let text = if let Some(s) = prompt.take() {
            s
        } else {
            print!("> ");
            io::stdout().flush()?;
            let mut s = String::new();
            if io::stdin().read_line(&mut s)? == 0 || s.trim() == "/exit" {
                break;
            }
            if s.trim().is_empty() {
                continue;
            }
            s.trim_end().to_owned()
        };
        let formatted = if raw {
            text
        } else {
            history.push(ChatMessage::user(text));
            format_inkling2_chat_with_effort(&history, effort)
        };
        let tokens = tokenizer.encode(&formatted, tokenizer.add_bos_token())?;
        ensure!(!tokens.is_empty(), "empty prompt");
        // Reuse a matching KV prefix; the template can strip previous thinking.
        if !tokens[..tokens.len() - 1].starts_with(state.token_history()) {
            state.reset();
        }
        let start = Instant::now();
        let calls = gpu.stats().0;
        for &id in &tokens[state.seq_len()..tokens.len() - 1] {
            model.forward_token_no_logits(id, state.seq_len(), &mut state)?;
        }
        let mut logits = model
            .forward_token(*tokens.last().unwrap(), state.seq_len(), &mut state)?
            .logits;
        let ttft = start.elapsed();
        let decode = Instant::now();
        let mut decoder = tokenizer.stream_decoder(true);
        let mut generated = Vec::new();
        let mut steps = 0;
        let mut thinking = false;
        for i in 0..max_tokens {
            let id = greedy_argmax(&logits);
            if tokenizer.is_stop_token(id) || tokenizer.is_eog_token(id) {
                break;
            }
            generated.push(id);
            match tokenizer.token_str(id) {
                Some("<|content_thinking|>") => thinking = true,
                Some("<|end_message|>" | "<|content_text|>") => thinking = false,
                _ if !thinking => {
                    print!("{}", decoder.push(id));
                    io::stdout().flush()?;
                }
                _ => {}
            }
            if i + 1 < max_tokens {
                logits = model.forward_token(id, state.seq_len(), &mut state)?.logits;
                steps += 1;
            }
        }
        println!("{}", decoder.finish());
        if thinking {
            eprintln!("Reached the token limit during thinking; increase -n.");
        }
        let (total, bytes) = gpu.stats();
        eprintln!(
            "TTFT {:.2}s | {steps} decode steps, {:.2} tok/s | {} Vulkan dispatches, {} packed weights | peak RSS {}",
            ttft.as_secs_f64(), steps as f64 / decode.elapsed().as_secs_f64(), total - calls,
            sys::format_bytes(bytes as u64), sys::format_bytes(sys::peak_rss_bytes())
        );
        if !interactive {
            break;
        }
        history.push(ChatMessage::assistant(strip_inkling2_thinking(
            &tokenizer.decode(&generated, false)?,
        )));
    }
    Ok(())
}
