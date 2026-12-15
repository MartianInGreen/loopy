#[cfg(feature = "native")]
mod bench;
#[cfg(feature = "native")]
mod common;
#[cfg(feature = "native")]
mod compare;
mod inspect;
mod models;
mod pack;
#[cfg(feature = "native")]
mod reference;
#[cfg(feature = "native")]
mod run;
#[cfg(feature = "native")]
mod serve;
mod sys;
#[cfg(not(feature = "native"))]
mod vulkan;
#[cfg(not(feature = "native"))]
use vulkan::{run, serve};
#[cfg(not(any(feature = "native", feature = "vulkan")))]
compile_error!("Select the native or vulkan feature");

use clap::{Parser, Subcommand, ValueEnum};

/// Loopy: high-throughput local LLM inference engine for CUDA and Apple Silicon Metal.
#[derive(Debug, Parser)]
#[command(
    name = "loopy",
    version,
    about = if cfg!(feature = "native") { "High-throughput local LLM inference engine for CUDA and Apple Silicon Metal" } else { "Loopy with Vulkan inference via llama.cpp" }
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Download a built-in model alias, Hugging Face URI, or URL to the local model cache.
    Pull(models::PullArgs),
    /// List downloaded models and built-in aliases.
    Models(models::ModelsArgs),
    /// Inspect GGUF metadata, quant counts, active parameters, and throughput estimates.
    Inspect(inspect::InspectArgs),
    /// Run single-shot or interactive chat inference on a GGUF model.
    Run(run::RunArgs),
    /// Start an OpenAI- and Anthropic-compatible local HTTP server.
    Serve(serve::ServeArgs),
    /// Run standardized microbenchmarks and prompt suite evaluations.
    #[cfg(feature = "native")]
    Bench(bench::BenchArgs),
    /// Run or display side-by-side comparison benchmarks against llama.cpp.
    #[cfg(feature = "native")]
    Compare(compare::CompareArgs),
    /// Prebuild or inspect a 16 KiB aligned .loopy-pack weight cache.
    Pack(pack::PackArgs),
    /// Qwen4 or Inkling 2 high-precision reference (CPU, or for Qwen4 the f64 CUDA kernels with
    /// --device gpu; the Inkling 2 path is CPU only and slow): greedy
    /// tokens and top-2 margins for a prompt suite.
    #[cfg(feature = "native")]
    Reference(reference::ReferenceArgs),
}

/// Speculative decoding strategy shared across run, serve, and bench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecArg {
    Auto,
    Mtp,
    Suffix,
    Off,
}

impl SpecArg {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecArg::Auto => "auto",
            SpecArg::Mtp => "mtp",
            SpecArg::Suffix => "suffix",
            SpecArg::Off => "off",
        }
    }
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Pull(args) => models::execute_pull(args),
        Commands::Models(args) => models::execute_models(args),
        Commands::Inspect(args) => inspect::execute(args),
        Commands::Run(args) => run::execute(args),
        Commands::Serve(args) => serve::execute(args),
        #[cfg(feature = "native")]
        Commands::Bench(args) => bench::execute(args),
        #[cfg(feature = "native")]
        Commands::Compare(args) => compare::execute(args),
        Commands::Pack(args) => pack::execute(args),
        #[cfg(feature = "native")]
        Commands::Reference(args) => reference::execute(args),
    }
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands() {
        let c1 = Cli::try_parse_from(["loopy", "inspect", "model.gguf", "--json"]).unwrap();
        assert!(matches!(c1.command, Commands::Inspect(_)));

        let c2 = Cli::try_parse_from([
            "loopy",
            "run",
            "--model",
            "model.gguf",
            "--assistant",
            "mtp.gguf",
            "--prompt",
            "hi",
            "--chat-template",
            "--max-tokens",
            "128",
            "--temp",
            "0.6",
            "--top-k",
            "40",
            "--top-p",
            "0.9",
            "--spec",
            "mtp",
            "--draft-len",
            "3",
            "--profile",
            "--fp16-acc",
            "--dump-tokens-json",
            "out.json",
        ])
        .unwrap();
        assert!(matches!(c2.command, Commands::Run(_)));

        let c3 = Cli::try_parse_from([
            "loopy", "serve", "--model", "m.gguf", "--port", "9090", "--host", "0.0.0.0",
        ])
        .unwrap();
        assert!(matches!(c3.command, Commands::Serve(_)));

        let c3b = Cli::try_parse_from([
            "loopy",
            "serve",
            "qwen4-35b",
            "--api-key",
            "secret",
            "--ctx-size",
            "8192",
            "--no-ui",
        ])
        .unwrap();
        assert!(matches!(c3b.command, Commands::Serve(_)));

        let c7 = Cli::try_parse_from(["loopy", "pull", "qwen4-35b", "--dry-run"]).unwrap();
        assert!(matches!(c7.command, Commands::Pull(_)));

        let c8 = Cli::try_parse_from(["loopy", "models", "--json"]).unwrap();
        assert!(matches!(c8.command, Commands::Models(_)));

        let c4 = Cli::try_parse_from([
            "loopy",
            "bench",
            "--model",
            "m.gguf",
            "--prompts-json",
            "bench/prompts.json",
            "--spec",
            "suffix",
            "--batch",
            "4,8",
            "--no-pack",
            "--draft-conf",
            "0.7",
            "--draft-shortlist",
            "8192",
            "--json",
            "--profile",
        ])
        .unwrap();
        assert!(matches!(c4.command, Commands::Bench(_)));

        let c5 = Cli::try_parse_from(["loopy", "compare", "--cached"]).unwrap();
        assert!(matches!(c5.command, Commands::Compare(_)));

        let c6 = Cli::try_parse_from(["loopy", "pack", "model.gguf", "--force", "--json"]).unwrap();
        assert!(matches!(c6.command, Commands::Pack(_)));
    }
}
