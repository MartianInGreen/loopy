//! Built-in model registry, cache resolution, `loopy pull`, and `loopy models`.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::Context;
use clap::Args;
use loopy_gguf::GgufFile;
use serde::Serialize;

use crate::sys::format_bytes;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub filename: &'static str,
    pub url: &'static str,
    pub env_url_override: Option<&'static str>,
    pub expected_bytes: Option<u64>,
    pub description: &'static str,
}

pub const BUILTIN_MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "qwen4-35b",
        aliases: &["qwen4", "qwen4-35b-a3b", "qwen4-35b-q4_k_m"],
        filename: "Qwen4-35B-A3B-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf",
        env_url_override: Some("LOOPY_QWEN4_URL"),
        expected_bytes: Some(37_308_182_816),
        description: "Qwen4-35B-A3B Q4_K_M MoE (CUDA RTX 5090, MTP + continuous batching)",
    },
    ModelSpec {
        name: "gemma4-26b",
        aliases: &["gemma4", "gemma4-26b-q4_0"],
        filename: "gemma-4-26B_q4_0-it.gguf",
        url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main/gemma-4-26B_q4_0-it.gguf",
        env_url_override: None,
        expected_bytes: None,
        description: "Gemma 4 26B-A4B MoE QAT Q4_0 (Apple Silicon Metal + CUDA)",
    },
    ModelSpec {
        name: "gemma4-26b-q2k",
        aliases: &["gemma4-q2k"],
        filename: "google_gemma-4-26B-A4B-it-Q2_K.gguf",
        url: "https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/resolve/main/google_gemma-4-26B-A4B-it-Q2_K.gguf",
        env_url_override: None,
        expected_bytes: None,
        description: "Gemma 4 26B-A4B MoE Q2_K compact build",
    },
    ModelSpec {
        name: "gemma4-26b-mtp",
        aliases: &["gemma4-mtp"],
        filename: "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        env_url_override: None,
        expected_bytes: None,
        description: "Gemma 4 26B-A4B MTP draft head (Q8_0)",
    },
    ModelSpec {
        name: "inkling2-mini",
        aliases: &["inkling2", "inkling2-mini-nvfp4"],
        filename: "Inkling-2-Mini-NVFP4.gguf",
        url: "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-NVFP4.gguf",
        env_url_override: Some("LOOPY_INKLING2_URL"),
        expected_bytes: Some(17_627_963_488),
        description: "Inkling 2 Mini NVFP4 looped MoE (CUDA RTX 5090 + Metal)",
    },
    ModelSpec {
        name: "inkling2-mini-dspark",
        aliases: &["inkling2-dspark", "dspark-inkling2"],
        filename: "dspark-Inkling-2-Mini-Q8_0.gguf",
        url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf",
        env_url_override: Some("LOOPY_INKLING2_DSPARK_URL"),
        expected_bytes: Some(503_889_952),
        description: "Inkling 2 Mini DSpark speculative drafter (Q8_0)",
    },
];

/// Returns the local cache directory where Loopy stores and searches for GGUF models.
pub fn default_models_dir() -> PathBuf {
    for var in ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                return PathBuf::from(val);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        return PathBuf::from(home).join(".cache").join("loopy").join("models");
    }
    PathBuf::from(".loopy/models")
}

/// Finds a built-in model entry by canonical name or alias (case-insensitive).
pub fn lookup_builtin_spec(name: &str) -> Option<&'static ModelSpec> {
    let key = name.trim().to_ascii_lowercase();
    BUILTIN_MODELS.iter().find(|spec| {
        spec.name == key
            || spec.aliases.iter().any(|a| *a == key)
            || spec.filename.eq_ignore_ascii_case(&key)
    })
}

/// Resolves a CLI `--model` argument that may be a path, a built-in alias, or a filename inside `default_models_dir()`.
pub fn resolve_model_arg(raw: &Path) -> anyhow::Result<PathBuf> {
    if raw.exists() {
        return Ok(raw.to_path_buf());
    }

    let raw_str = raw.to_string_lossy();
    let is_bare_name = !raw_str.contains('/') && !raw_str.contains('\\');
    let models_dir = default_models_dir();

    if is_bare_name {
        if let Some(spec) = lookup_builtin_spec(&raw_str) {
            let candidate = models_dir.join(spec.filename);
            if candidate.exists() {
                return Ok(candidate);
            }
            let local_candidate = PathBuf::from(spec.filename);
            if local_candidate.exists() {
                return Ok(local_candidate);
            }
            anyhow::bail!(
                "Model '{}' ({}) was not found at {}. Run `loopy pull {}` or pass a path to a local .gguf file.",
                spec.name,
                spec.filename,
                candidate.display(),
                spec.name
            );
        }

        for candidate_name in [raw_str.as_ref(), &format!("{raw_str}.gguf")] {
            let candidate = models_dir.join(candidate_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }

    anyhow::bail!("Model file not found: {}", raw.display());
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDownload {
    pub url: String,
    pub filename: String,
    pub expected_bytes: Option<u64>,
    pub canonical_name: Option<String>,
}

/// Parses a pull source (built-in alias, `hf://...`, or `https://...`) into a download URL and filename.
pub fn parse_pull_source(
    source: &str,
    custom_filename: Option<&str>,
) -> anyhow::Result<ResolvedDownload> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Model source cannot be empty");
    }

    if let Some(spec) = lookup_builtin_spec(trimmed) {
        let url = spec
            .env_url_override
            .and_then(|env_name| std::env::var(env_name).ok())
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| spec.url.to_string());
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| spec.filename.to_string());
        return Ok(ResolvedDownload {
            url,
            filename,
            expected_bytes: spec.expected_bytes,
            canonical_name: Some(spec.name.to_string()),
        });
    }

    if let Some(rest) = trimmed.strip_prefix("hf://") {
        // Supports:
        //   hf://owner/repo/path/to/file.gguf
        //   hf://owner/repo:path/to/file.gguf
        let (repo_and_file, explicit_colon) = if let Some((repo, file)) = rest.split_once(':') {
            (Some((repo, file)), true)
        } else {
            (None, false)
        };
        let (owner_repo, file_path) = if let Some((repo, file)) = repo_and_file {
            (repo.trim_matches('/'), file.trim_start_matches('/'))
        } else {
            let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
            if parts.len() < 3 {
                anyhow::bail!(
                    "Invalid Hugging Face URI '{trimmed}'. Expected `hf://owner/repo/file.gguf` or `hf://owner/repo:file.gguf`."
                );
            }
            let prefix_len = parts[0].len() + 1 + parts[1].len() + 1;
            let trimmed_rest = rest.trim_start_matches('/');
            let repo = &trimmed_rest[..parts[0].len() + 1 + parts[1].len()];
            let file = &trimmed_rest[prefix_len..];
            (repo, file)
        };

        if owner_repo.split('/').filter(|s| !s.is_empty()).count() != 2 || file_path.is_empty() {
            let hint = if explicit_colon {
                "hf://owner/repo:file.gguf"
            } else {
                "hf://owner/repo/file.gguf"
            };
            anyhow::bail!("Invalid Hugging Face URI '{trimmed}'. Expected `{hint}`.");
        }

        let basename = Path::new(file_path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("Cannot determine filename from '{trimmed}'"))?;
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| basename.to_string());

        return Ok(ResolvedDownload {
            url: format!("https://huggingface.co/{owner_repo}/resolve/main/{file_path}"),
            filename,
            expected_bytes: None,
            canonical_name: None,
        });
    }

    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
        let inferred = Path::new(without_query)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty());
        let filename = custom_filename
            .map(|f| f.trim().to_string())
            .filter(|f| !f.is_empty())
            .or_else(|| inferred.map(|s| s.to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Cannot infer destination filename from URL '{trimmed}'. Pass `--filename <name.gguf>`."
                )
            })?;
        return Ok(ResolvedDownload {
            url: trimmed.to_string(),
            filename,
            expected_bytes: None,
            canonical_name: None,
        });
    }

    let known: Vec<&str> = BUILTIN_MODELS.iter().map(|m| m.name).collect();
    anyhow::bail!(
        "Unknown model source '{trimmed}'. Pass a built-in alias ({}) or `hf://owner/repo/file.gguf` or an `https://` URL.",
        known.join(", ")
    );
}

#[derive(Debug, Args)]
pub struct PullArgs {
    /// Model alias (e.g. `qwen4-35b`, `gemma4-26b`), `hf://owner/repo/file.gguf`, or direct URL.
    pub source: String,
    /// Override destination directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Override the saved filename.
    #[arg(long)]
    pub filename: Option<String>,
    /// Re-download even if the target file already exists.
    #[arg(long)]
    pub force: bool,
    /// Print the resolved download URL and destination path without downloading.
    #[arg(long)]
    pub dry_run: bool,
}

fn check_gguf_magic(path: &Path) -> anyhow::Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic)?;
    Ok(n == 4 && &magic == b"GGUF")
}

pub fn execute_pull(args: PullArgs) -> anyhow::Result<()> {
    let resolved = parse_pull_source(&args.source, args.filename.as_deref())?;
    let dest_dir = args.dir.unwrap_or_else(default_models_dir);
    let dest_path = dest_dir.join(&resolved.filename);
    let part_path = dest_dir.join(format!("{}.part", resolved.filename));

    if args.dry_run {
        println!("source: {}", args.source);
        println!("url: {}", resolved.url);
        println!("destination: {}", dest_path.display());
        if let Some(bytes) = resolved.expected_bytes {
            println!("expected_size: {} ({bytes} bytes)", format_bytes(bytes));
        }
        return Ok(());
    }

    if dest_path.exists() && !args.force {
        let meta = std::fs::metadata(&dest_path)?;
        let size_ok = resolved
            .expected_bytes
            .map(|exp| meta.len() >= exp)
            .unwrap_or(meta.len() > 0);
        if size_ok {
            eprintln!(
                "Model already present at {} ({}). Pass `--force` to re-download.",
                dest_path.display(),
                format_bytes(meta.len())
            );
            return Ok(());
        }
    }

    std::fs::create_dir_all(&dest_dir)
        .with_context(|| format!("failed to create models dir {}", dest_dir.display()))?;

    if args.force && part_path.exists() {
        let _ = std::fs::remove_file(&part_path);
    }

    eprintln!("Downloading {}", resolved.url);
    eprintln!("Destination {}", dest_path.display());

    let mut cmd = Command::new("curl");
    cmd.arg("--fail")
        .arg("--location")
        .arg("--continue-at")
        .arg("-")
        .arg("--output")
        .arg(&part_path);

    if let Ok(token) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
    {
        if !token.trim().is_empty() && resolved.url.contains("huggingface.co") {
            cmd.arg("-H").arg(format!("Authorization: Bearer {}", token.trim()));
        }
    }
    cmd.arg(&resolved.url)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    let status = cmd
        .status()
        .context("failed to spawn `curl` (install curl to use `loopy pull`)")?;
    if !status.success() {
        anyhow::bail!(
            "`curl` failed with exit status {status} while downloading {}",
            resolved.url
        );
    }

    let meta = std::fs::metadata(&part_path)
        .with_context(|| format!("downloaded file missing at {}", part_path.display()))?;
    if meta.len() == 0 {
        let _ = std::fs::remove_file(&part_path);
        anyhow::bail!("Downloaded file was empty ({})", resolved.url);
    }
    if resolved
        .filename
        .to_ascii_lowercase()
        .ends_with(".gguf")
        && !check_gguf_magic(&part_path)?
    {
        let _ = std::fs::remove_file(&part_path);
        anyhow::bail!(
            "Downloaded file is not a valid GGUF binary (missing GGUF magic bytes). If the Hugging Face repository requires authentication, export `HF_TOKEN` and retry."
        );
    }
    if let Some(expected) = resolved.expected_bytes {
        if meta.len() < expected {
            anyhow::bail!(
                "Incomplete download: got {} bytes, expected {expected} bytes. Re-run `loopy pull {}` to resume.",
                meta.len(),
                args.source
            );
        }
    }

    if dest_path.exists() {
        std::fs::remove_file(&dest_path)?;
    }
    std::fs::rename(&part_path, &dest_path)?;

    eprintln!(
        "Saved {} ({}) to {}",
        resolved.filename,
        format_bytes(meta.len()),
        dest_path.display()
    );
    Ok(())
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// Override models cache directory (defaults to `$LOOPY_MODELS_DIR` or `~/.cache/loopy/models`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Emit machine-readable JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct LocalModelEntry {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub size_human: String,
    pub format: String,
    pub architecture: Option<String>,
    pub builtin_alias: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct BuiltinModelStatus {
    pub name: String,
    pub aliases: Vec<String>,
    pub filename: String,
    pub description: String,
    pub downloaded: bool,
    pub path: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelsReport {
    pub models_dir: String,
    pub local_models: Vec<LocalModelEntry>,
    pub catalog: Vec<BuiltinModelStatus>,
}

pub fn collect_models_report(dir: &Path) -> ModelsReport {
    let mut local_models = Vec::new();

    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("gguf") | Some("lpack")
                    )
            })
            .collect();
        paths.sort();

        for path in paths {
            let canon = path.display().to_string();
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("gguf")
                .to_ascii_lowercase();
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let arch = if ext == "gguf" {
                GgufFile::open(&path)
                    .ok()
                    .and_then(|g| g.get_str("general.architecture").map(|s| s.to_string()))
            } else {
                None
            };
            let builtin_alias = BUILTIN_MODELS
                .iter()
                .find(|spec| spec.filename == filename)
                .map(|spec| spec.name.to_string());
            local_models.push(LocalModelEntry {
                name: filename,
                path: canon,
                size_bytes,
                size_human: format_bytes(size_bytes),
                format: ext,
                architecture: arch,
                builtin_alias,
            });
        }
    }

    let catalog = BUILTIN_MODELS
        .iter()
        .map(|spec| {
            let candidate = dir.join(spec.filename);
            let exists = candidate.exists();
            BuiltinModelStatus {
                name: spec.name.to_string(),
                aliases: spec.aliases.iter().map(|s| s.to_string()).collect(),
                filename: spec.filename.to_string(),
                description: spec.description.to_string(),
                downloaded: exists,
                path: exists.then(|| candidate.display().to_string()),
            }
        })
        .collect();

    ModelsReport {
        models_dir: dir.display().to_string(),
        local_models,
        catalog,
    }
}

pub fn execute_models(args: ModelsArgs) -> anyhow::Result<()> {
    let dir = args.dir.unwrap_or_else(default_models_dir);
    let report = collect_models_report(&dir);

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Models directory: {}", report.models_dir);
    println!();
    if report.local_models.is_empty() {
        println!("No downloaded GGUF files found yet.");
    } else {
        println!(
            "Downloaded models:\n  {:<34} {:<10} {:<10} Path",
            "Filename", "Size", "Arch"
        );
        for item in &report.local_models {
            println!(
                "  {:<34} {:<10} {:<10} {}",
                item.name,
                item.size_human,
                item.architecture.as_deref().unwrap_or(&item.format),
                item.path
            );
        }
    }

    println!("\nBuilt-in catalog (`loopy pull <name>`):");
    println!(
        "  {:<18} {:<11} {:<32} Description",
        "Name", "Status", "Filename"
    );
    for entry in &report.catalog {
        println!(
            "  {:<18} {:<11} {:<32} {}",
            entry.name,
            if entry.downloaded { "ready" } else { "available" },
            entry.filename,
            entry.description
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_builtin_aliases_and_urls() {
        let qwen = parse_pull_source("qwen4", None).unwrap();
        assert_eq!(qwen.canonical_name.as_deref(), Some("qwen4-35b"));
        assert_eq!(qwen.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");
        assert!(qwen.url.contains("Qwen4-35B-A3B-Q4_K_M.gguf"));

        let gemma = parse_pull_source("gemma4-26b", Some("custom.gguf")).unwrap();
        assert_eq!(gemma.filename, "custom.gguf");
        assert!(gemma.url.contains("gemma-4-26B_q4_0-it.gguf"));
    }

    #[test]
    fn resolves_hf_and_https_sources() {
        let slash = parse_pull_source("hf://bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf", None)
            .unwrap();
        assert_eq!(
            slash.url,
            "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M.gguf"
        );
        assert_eq!(slash.filename, "Qwen4-35B-A3B-Q4_K_M.gguf");

        let colon = parse_pull_source("hf://unsloth/test-repo:weights/model.gguf", None).unwrap();
        assert_eq!(
            colon.url,
            "https://huggingface.co/unsloth/test-repo/resolve/main/weights/model.gguf"
        );
        assert_eq!(colon.filename, "model.gguf");

        let https = parse_pull_source("https://example.com/path/model.gguf?download=1", None).unwrap();
        assert_eq!(https.filename, "model.gguf");
    }

    #[test]
    fn rejects_invalid_sources() {
        assert!(parse_pull_source("hf://only-owner", None).is_err());
        assert!(parse_pull_source("unknown-alias-xyz", None).is_err());
        assert!(parse_pull_source("", None).is_err());
    }

    #[test]
    fn resolves_local_model_from_custom_dir() {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("loopy_models_test_{uniq}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("local-test.gguf");
        std::fs::write(&file, b"GGUFtest").unwrap();

        let direct = resolve_model_arg(&file).unwrap();
        assert_eq!(direct, file);

        let report = collect_models_report(&dir);
        assert_eq!(report.local_models.len(), 1);
        assert_eq!(report.local_models[0].name, "local-test.gguf");
        assert!(!report.catalog.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
