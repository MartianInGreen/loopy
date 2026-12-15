//! CUDA-free Linux frontend. Replace the process so signals and exit status reach the backend.
use anyhow::{Context, Result};
use clap::Args;
use std::{env, os::unix::process::CommandExt, path::PathBuf, process::Command};

#[derive(Debug, Args)]
struct Inference {
    #[arg(
        value_name = "MODEL",
        required_unless_present = "model",
        conflicts_with = "model"
    )]
    path: Option<PathBuf>,
    #[arg(short, long)]
    model: Option<PathBuf>,
    /// Device index from llama-server --list-devices (Vulkan0 by default).
    #[arg(long, default_value_t = 0)]
    vulkan_device: u32,
    #[arg(long, default_value_t = 4096)]
    ctx_size: usize,
    #[arg(long, default_value = "off", value_parser = ["on", "off", "auto"])]
    reasoning: String,
}

impl Inference {
    fn command(self, tool: &str) -> Result<Command> {
        let raw = self.path.or(self.model).context("missing model")?;
        let model = crate::models::resolve_model_arg(&raw)?.canonicalize()?;
        let bin = env::var_os("LOOPY_LLAMA_BIN")
            .map(PathBuf::from)
            .unwrap_or_default();
        let mut cmd = Command::new(bin.join(tool));
        cmd.arg("--model")
            .arg(model)
            .arg("--device")
            .arg(format!("Vulkan{}", self.vulkan_device))
            .args(["--gpu-layers", "all"])
            .arg("--ctx-size")
            .arg(self.ctx_size.to_string())
            .arg("--reasoning")
            .arg(self.reasoning);
        Ok(cmd)
    }
}

fn launch(mut cmd: Command) -> Result<()> {
    Err(cmd.exec()).with_context(|| {
        format!(
            "Cannot launch {:?}; set LOOPY_LLAMA_BIN to the Vulkan llama.cpp bin directory",
            cmd.get_program()
        )
    })
}

pub mod run {
    use super::*;

    #[derive(Debug, Args)]
    pub struct RunArgs {
        #[command(flatten)]
        inference: Inference,
        #[arg(short, long, conflicts_with = "prompt_file")]
        prompt: Option<String>,
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Keep chatting after the first response (automatic when no prompt is given).
        #[arg(long)]
        chat: bool,
        #[arg(long)]
        system: Option<String>,
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
    }

    pub fn execute(args: RunArgs) -> Result<()> {
        let mut cmd = args.inference.command("llama-cli")?;
        cmd.arg("--no-escape")
            .arg("--predict")
            .arg(args.max_tokens.to_string())
            .arg("--temp")
            .arg(args.temp.to_string());
        if !args.chat && (args.prompt.is_some() || args.prompt_file.is_some()) {
            cmd.args(["--single-turn", "--simple-io"]);
        }
        if let Some(prompt) = args.prompt {
            cmd.arg("--prompt").arg(prompt);
        }
        if let Some(file) = args.prompt_file {
            cmd.arg("--file").arg(file);
        }
        if let Some(system) = args.system {
            cmd.arg("--system-prompt").arg(system);
        }
        launch(cmd)
    }
}

pub mod serve {
    use super::*;

    #[derive(Debug, Args)]
    pub struct ServeArgs {
        #[command(flatten)]
        inference: Inference,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 1)]
        parallel: usize,
        #[arg(long)]
        model_alias: Option<String>,
        #[arg(long)]
        no_ui: bool,
    }

    pub fn execute(args: ServeArgs) -> Result<()> {
        let mut cmd = args.inference.command("llama-server")?;
        cmd.arg("--host")
            .arg(args.host)
            .arg("--port")
            .arg(args.port.to_string())
            .arg("--parallel")
            .arg(args.parallel.to_string());
        if let Some(alias) = args.model_alias {
            cmd.arg("--alias").arg(alias);
        }
        if args.no_ui {
            cmd.arg("--no-ui");
        }
        if let Some(key) = env::var_os("LOOPY_API_KEY") {
            cmd.env("LLAMA_API_KEY", key);
        }
        launch(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn requires_exactly_one_model() {
        for action in ["run", "serve"] {
            assert!(crate::Cli::try_parse_from(["loopy", action]).is_err());
            assert!(crate::Cli::try_parse_from(["loopy", action, "a", "--model", "b"]).is_err());
            assert!(crate::Cli::try_parse_from(["loopy", action, "--model", "b"]).is_ok());
        }
    }

    #[test]
    fn selects_vulkan_explicitly() {
        let args = Inference {
            path: Some("Cargo.toml".into()),
            model: None,
            vulkan_device: 2,
            ctx_size: 1024,
            reasoning: "off".into(),
        };
        let cmd = args.command("llama-cli").unwrap();
        let flags: Vec<_> = cmd.get_args().map(|arg| arg.to_str().unwrap()).collect();
        assert!(flags.windows(2).any(|pair| pair == ["--device", "Vulkan2"]));
        assert!(flags.windows(2).any(|pair| pair == ["--gpu-layers", "all"]));
    }
}
