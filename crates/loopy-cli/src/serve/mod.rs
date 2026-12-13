//! Production OpenAI-, Anthropic-, and Web-UI-enabled HTTP server.

pub mod engine_pool;
pub mod parser;
pub mod protocol;
pub mod web;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use clap::Args;
use loopy_core::ModelArch;
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    warmup_dspark, BatchInkling2Engine, BatchQwen4Engine, CudaDSparkDrafter, CudaInkling2Engine,
    CudaQwen4Engine, DSparkCudaOptions, Device, EngineConfig, Inkling2Weights, Qwen4Weights,
    INKLING2_MAX_BATCH_SEQS,
};
use loopy_engine::{BatchEngineConfig, BatchGemma4Engine, MAX_BATCH_SEQS};
#[cfg(not(target_os = "macos"))]
use loopy_gguf::GgufFile;
use loopy_gguf::{ReasoningEffort, Tokenizer};
use tokio::sync::Mutex;

#[cfg(not(target_os = "macos"))]
use crate::common::{resolve_inkling2_repack, resolve_spec_mode_for_arch};
use crate::common::{
    detect_model_arch, open_weights, LoadedRuntime, RuntimeOpts,
};
use crate::models::{lookup_builtin_spec, resolve_model_arg};
use crate::SpecArg;

use self::engine_pool::{spawn_gemma_batch_worker, ServeBackend, ServerMetrics};
#[cfg(not(target_os = "macos"))]
use self::engine_pool::{spawn_inkling2_hybrid_worker, spawn_qwen4_hybrid_worker};

/// Start a self-hosted OpenAI- and Anthropic-compatible HTTP server with built-in Web UI.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Model path, alias (e.g. `qwen4-35b`), or GGUF filename in `$LOOPY_MODELS_DIR`.
    #[arg(value_name = "MODEL", conflicts_with = "model_flag")]
    pub model_pos: Option<PathBuf>,

    /// Path or alias of the main GGUF model file (flag form).
    #[arg(short = 'm', long = "model", value_name = "PATH", conflicts_with = "model_pos")]
    pub model_flag: Option<PathBuf>,

    /// Optional path to the MTP assistant GGUF model (Gemma 4).
    #[arg(long)]
    pub assistant: Option<PathBuf>,

    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Speculative decoding strategy (single-user path).
    #[arg(long, value_enum, default_value_t = SpecArg::Auto)]
    pub spec: SpecArg,

    /// Draft length K for speculative decoding.
    #[arg(long)]
    pub draft_len: Option<usize>,

    /// Default max tokens when omitted by the client.
    #[arg(long, default_value_t = 2048)]
    pub max_tokens: usize,

    /// Enable FP16 accumulation paths where supported.
    #[arg(long)]
    pub fp16_acc: bool,

    /// Maximum concurrent request slots for continuous batching (defaults to 8 without --assistant, 1 with --assistant).
    #[arg(long, alias = "batch")]
    pub parallel: Option<usize>,

    /// Public model identifier reported in `/v1/models` and responses (defaults to GGUF file stem).
    #[arg(long)]
    pub model_alias: Option<String>,

    /// Maximum total prompt + completion token budget per request.
    #[arg(long, default_value_t = 16384)]
    pub ctx_size: usize,

    /// Require Bearer or `x-api-key` authentication on `/v1/*` and `/metrics` (also reads `LOOPY_API_KEY`).
    #[arg(long)]
    pub api_key: Option<String>,

    /// Allowed CORS `Access-Control-Allow-Origin` header value.
    #[arg(long, default_value = "*")]
    pub cors_origin: String,

    /// Maximum queued requests waiting for slots before returning HTTP 429.
    #[arg(long, default_value_t = 64)]
    pub max_queue: usize,

    /// Per-request generation timeout in seconds.
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,

    /// Default reasoning mode when the client omits `reasoning_effort` (`off`, `low`, `high`, `xhigh`).
    #[arg(long, default_value = "off")]
    pub default_reasoning_effort: String,

    /// Disable the built-in browser Web UI at `/` and `/assets/*`.
    #[arg(long)]
    pub no_ui: bool,

    #[command(flatten)]
    pub runtime_opts: RuntimeOpts,
}

impl ServeArgs {
    pub fn model_input(&self) -> anyhow::Result<PathBuf> {
        self.model_flag
            .clone()
            .or_else(|| self.model_pos.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Missing model path or alias. Usage: `loopy serve qwen4-35b` or `loopy serve --model <path.gguf>`."
                )
            })
    }
}

#[derive(Clone)]
pub struct AppState {
    pub model_id: String,
    pub model_aliases: Vec<String>,
    pub assistant_id: Option<String>,
    pub arch: ModelArch,
    pub spec_name: String,
    pub max_batch: usize,
    pub default_max_tokens: usize,
    pub ctx_size: usize,
    pub max_queue: usize,
    pub timeout_secs: u64,
    pub default_reasoning_effort: ReasoningEffort,
    pub api_key: Option<String>,
    pub cors_origin: String,
    pub no_ui: bool,
    pub created_unix: u64,
    pub req_counter: Arc<AtomicU64>,
    pub metrics: Arc<ServerMetrics>,
    pub tokenizer: Arc<Tokenizer>,
    pub backend: ServeBackend,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_client_api_key(req: &Request) -> Option<String> {
    if let Some(auth_val) = req.headers().get(header::AUTHORIZATION) {
        if let Ok(s) = auth_val.to_str() {
            let trimmed = s.trim();
            if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                return Some(trimmed[7..].trim().to_string());
            }
        }
    }
    if let Some(xkey) = req.headers().get("x-api-key") {
        if let Ok(s) = xkey.to_str() {
            return Some(s.trim().to_string());
        }
    }
    None
}

fn apply_cors_and_req_id(resp: &mut Response, cors_origin: &str, req_id: &str) {
    let headers = resp.headers_mut();
    if let Ok(origin) = HeaderValue::from_str(cors_origin) {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type, X-Api-Key, Anthropic-Version, X-Request-Id"),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("X-Request-Id, X-Loopy-TTFT-Ms, X-Loopy-Decode-Tok-S"),
    );
    headers.insert(header::VARY, HeaderValue::from_static("Origin"));
    if let Ok(val) = HeaderValue::from_str(req_id) {
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
}

async fn request_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let req_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.is_ascii())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            let n = state.req_counter.fetch_add(1, Ordering::Relaxed);
            format!("req_loopy_{n}")
        });

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_and_req_id(&mut resp, &state.cors_origin, &req_id);
        return resp;
    }

    let path = req.uri().path();
    let protected = path.starts_with("/v1/") || path == "/metrics";
    if protected {
        if let Some(ref expected) = state.api_key {
            if !expected.is_empty() {
                let authorized = extract_client_api_key(&req)
                    .map(|tok| constant_time_eq(tok.as_bytes(), expected.as_bytes()))
                    .unwrap_or(false);
                if !authorized {
                    let mut resp = if path == "/v1/messages" {
                        protocol::anthropic_error(
                            StatusCode::UNAUTHORIZED,
                            "authentication_error",
                            "Invalid or missing API key.",
                        )
                    } else {
                        protocol::openai_error(
                            StatusCode::UNAUTHORIZED,
                            "authentication_error",
                            "invalid_api_key",
                            "Invalid or missing Bearer token or x-api-key header.",
                        )
                    };
                    apply_cors_and_req_id(&mut resp, &state.cors_origin, &req_id);
                    return resp;
                }
            }
        }
    }

    let mut resp = next.run(req).await;
    apply_cors_and_req_id(&mut resp, &state.cors_origin, &req_id);
    resp
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(web::serve_index))
        .route("/assets/{name}", get(web::serve_asset))
        .route("/health", get(protocol::health))
        .route("/ready", get(protocol::ready))
        .route("/metrics", get(protocol::metrics_prom))
        .route("/v1/status", get(protocol::status_json))
        .route("/v1/models", get(protocol::list_models))
        .route("/v1/models/{id}", get(protocol::get_model))
        .route("/v1/chat/completions", post(protocol::chat_completions))
        .route("/v1/completions", post(protocol::completions))
        .route("/v1/messages", post(protocol::anthropic_messages))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            request_middleware,
        ))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(state)
}

async fn shutdown_signal(metrics: Arc<ServerMetrics>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
    metrics.ready.store(false, Ordering::Relaxed);
}

fn build_model_ids(
    args: &ServeArgs,
    raw_input: &std::path::Path,
    resolved_path: &std::path::Path,
) -> (String, Vec<String>) {
    let file_stem = resolved_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("loopy-model")
        .to_string();
    let file_name = resolved_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_string);

    let mut aliases = Vec::new();
    let push_alias = |aliases: &mut Vec<String>, primary: &str, candidate: &str| {
        if !candidate.is_empty() && candidate != primary && !aliases.iter().any(|a| a == candidate) {
            aliases.push(candidate.to_string());
        }
    };

    let primary = if let Some(ref custom) = args.model_alias {
        let p = custom.trim().to_string();
        if !p.is_empty() { p } else { file_stem.clone() }
    } else {
        file_stem.clone()
    };

    push_alias(&mut aliases, &primary, &file_stem);
    if let Some(ref fname) = file_name {
        push_alias(&mut aliases, &primary, fname);
        if let Some(spec) = lookup_builtin_spec(fname) {
            push_alias(&mut aliases, &primary, spec.name);
        }
    }
    let raw_s = raw_input.to_string_lossy();
    if let Some(spec) = lookup_builtin_spec(&raw_s) {
        push_alias(&mut aliases, &primary, spec.name);
    }

    (primary, aliases)
}

#[tokio::main]
pub async fn execute(args: ServeArgs) -> anyhow::Result<()> {
    let default_effort = ReasoningEffort::from_str_opt(&args.default_reasoning_effort)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --default-reasoning-effort '{}'. Expected one of: off, low, high, xhigh.",
                args.default_reasoning_effort
            )
        })?;

    let raw_model = args.model_input()?;
    let model_path = resolve_model_arg(&raw_model)?;
    if let Some(ref assistant) = args.assistant {
        if !assistant.exists() {
            anyhow::bail!("Assistant GGUF file not found: {}", assistant.display());
        }
    }

    let (model_id, model_aliases) = build_model_ids(&args, &raw_model, &model_path);
    let assistant_id = args
        .assistant
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let arch = detect_model_arch(&model_path)?;
    args.runtime_opts.reject_kv_offload("the server")?;
    let metrics = Arc::new(ServerMetrics::new());

    let (tokenizer, backend, max_batch, spec_name): (Arc<Tokenizer>, ServeBackend, usize, String) =
        match arch {
            ModelArch::Inkling2 => {
                #[cfg(not(target_os = "macos"))]
                {
                    let repack_mode = resolve_inkling2_repack(&args.runtime_opts);
                    let device = Device::system_default()?;
                    let weights = Arc::new(Inkling2Weights::load_from_gguf_with_repack(
                        device,
                        &model_path,
                        repack_mode,
                    )?);
                    let tokenizer = Arc::new(Tokenizer::from_gguf(weights.gguf())?);
                    let mut single_engine = CudaInkling2Engine::new(
                        Arc::clone(&weights),
                        EngineConfig {
                            fp16_acc: args.fp16_acc,
                            profile: false,
                            ..EngineConfig::default()
                        },
                    )?;
                    single_engine.warmup()?;
                    let dspark = match args.assistant.as_deref() {
                        Some(path) => {
                            let gguf = Arc::new(GgufFile::open(path)?);
                            let dopts = DSparkCudaOptions::for_engine(
                                &single_engine,
                                args.runtime_opts.draft_shortlist_or(0),
                            );
                            let mut drafter = CudaDSparkDrafter::load(&single_engine, gguf, &dopts)?;
                            warmup_dspark(&mut single_engine, &mut drafter)?;
                            Some(drafter)
                        }
                        None => None,
                    };
                    let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                        ModelArch::Inkling2,
                        args.spec,
                        args.draft_len,
                        dspark.is_some(),
                    )?;
                    let req_parallel = args
                        .parallel
                        .unwrap_or(if dspark.is_some() { 1 } else { 8 })
                        .clamp(1, INKLING2_MAX_BATCH_SEQS);
                    let batch_engine = if req_parallel > 1 {
                        let mut be = BatchInkling2Engine::from_weights(
                            Arc::clone(&weights),
                            BatchEngineConfig {
                                max_batch: req_parallel,
                                initial_full_kv_capacity: 2048.min(args.ctx_size.max(256)),
                                fp16_acc: args.fp16_acc,
                                ..BatchEngineConfig::default()
                            },
                        )?;
                        be.warmup()?;
                        Some(be)
                    } else {
                        None
                    };
                    let eff_batch = batch_engine
                        .as_ref()
                        .map(|b| b.max_batch())
                        .unwrap_or(1);
                    let spec_label = if eff_batch > 1 {
                        format!("{}+batch", spec_mode.name())
                    } else {
                        spec_mode.name().to_string()
                    };
                    let tx = spawn_inkling2_hybrid_worker(
                        single_engine,
                        dspark,
                        batch_engine,
                        Arc::clone(&tokenizer),
                        spec_mode,
                        draft_len,
                        args.runtime_opts.clone(),
                        Arc::clone(&metrics),
                    );
                    (
                        tokenizer,
                        ServeBackend::Inkling2Hybrid { tx },
                        eff_batch,
                        spec_label,
                    )
                }
                #[cfg(target_os = "macos")]
                {
                    let _ = &metrics;
                    anyhow::bail!(crate::common::INKLING2_METAL_WIP_MSG);
                }
            }
            ModelArch::Qwen4 => {
                #[cfg(not(target_os = "macos"))]
                {
                    if args.assistant.is_some() {
                        anyhow::bail!(
                            "Qwen4 uses its built-in MTP head automatically; omit --assistant."
                        );
                    }
                    let req_parallel = args.parallel.unwrap_or(8).clamp(1, MAX_BATCH_SEQS);
                    let device = Device::system_default()?;
                    let weights = Arc::new(Qwen4Weights::load_from_gguf(device, &model_path)?);
                    let tokenizer = Arc::new(Tokenizer::from_gguf(weights.gguf())?);
                    let single_engine = CudaQwen4Engine::new(
                        Arc::clone(&weights),
                        EngineConfig {
                            fp16_acc: args.fp16_acc,
                            profile: false,
                            ..EngineConfig::default()
                        },
                    )?;
                    let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                        ModelArch::Qwen4,
                        args.spec,
                        args.draft_len,
                        single_engine.has_mtp(),
                    )?;
                    let batch_engine = if req_parallel > 1 {
                        Some(BatchQwen4Engine::from_weights(
                            Arc::clone(&weights),
                            BatchEngineConfig {
                                max_batch: req_parallel,
                                initial_full_kv_capacity: 2048.min(args.ctx_size.max(256)),
                                fp16_acc: args.fp16_acc,
                                ..BatchEngineConfig::default()
                            },
                        )?)
                    } else {
                        None
                    };
                    let eff_batch = batch_engine
                        .as_ref()
                        .map(|b| b.max_batch())
                        .unwrap_or(1);
                    let spec_label = if eff_batch > 1 {
                        format!("{}+batch", spec_mode.name())
                    } else {
                        spec_mode.name().to_string()
                    };
                    let tx = spawn_qwen4_hybrid_worker(
                        single_engine,
                        batch_engine,
                        Arc::clone(&tokenizer),
                        spec_mode,
                        draft_len,
                        args.runtime_opts.clone(),
                        Arc::clone(&metrics),
                    );
                    (
                        tokenizer,
                        ServeBackend::Qwen4Hybrid { tx },
                        eff_batch,
                        spec_label,
                    )
                }
                #[cfg(target_os = "macos")]
                {
                    let _ = &metrics;
                    anyhow::bail!(
                        "Qwen4 (`qwen4exp`) serving is supported on CUDA (Linux); use Gemma 4 on macOS."
                    );
                }
            }
            ModelArch::Gemma4 => {
                let parallel = args
                    .parallel
                    .unwrap_or(if args.assistant.is_some() { 1 } else { 8 })
                    .clamp(1, MAX_BATCH_SEQS);

                if parallel > 1 && args.assistant.is_none() {
                    let lw = open_weights(&model_path, args.runtime_opts.no_pack)?;
                    let batch_engine = BatchGemma4Engine::from_weights(
                        lw.weights,
                        BatchEngineConfig {
                            max_batch: parallel,
                            fp16_acc: args.fp16_acc,
                            ..BatchEngineConfig::default()
                        },
                    )?;
                    let max_batch = batch_engine.max_batch();
                    let tokenizer = Arc::new(lw.tokenizer);
                    let tx = spawn_gemma_batch_worker(
                        batch_engine,
                        Arc::clone(&tokenizer),
                        Arc::clone(&metrics),
                    );
                    (
                        tokenizer,
                        ServeBackend::Batch { tx },
                        max_batch,
                        "batch".to_string(),
                    )
                } else {
                    if args.parallel.unwrap_or(1) > 1 && args.assistant.is_some() {
                        eprintln!(
                            "[serve] --assistant provided; running single-stream MTP (max_batch=1)"
                        );
                    }
                    let rt = LoadedRuntime::load(
                        &model_path,
                        args.assistant.as_deref(),
                        args.fp16_acc,
                        false,
                        None,
                        &args.runtime_opts,
                    )?;
                    let (spec_mode, draft_len) = rt.resolve_spec(args.spec, args.draft_len)?;
                    let tok = Arc::new(Tokenizer::from_gguf(rt.engine.weights().gguf())?);
                    let spec_label = spec_mode.name().to_string();
                    (
                        tok,
                        ServeBackend::Single {
                            runtime: Arc::new(Mutex::new(rt)),
                            spec_mode,
                            draft_len,
                        },
                        1,
                        spec_label,
                    )
                }
            }
        };

    let api_key = args
        .api_key
        .or_else(|| std::env::var("LOOPY_API_KEY").ok())
        .filter(|k| !k.trim().is_empty());
    let auth_enabled = api_key.is_some();

    let state = AppState {
        model_id: model_id.clone(),
        model_aliases,
        assistant_id,
        arch,
        spec_name: spec_name.clone(),
        max_batch,
        default_max_tokens: args.max_tokens.max(1),
        ctx_size: args.ctx_size.max(256),
        max_queue: args.max_queue.max(1),
        timeout_secs: args.timeout_secs.max(1),
        default_reasoning_effort: default_effort,
        api_key,
        cors_origin: args.cors_origin,
        no_ui: args.no_ui,
        created_unix: protocol::unix_timestamp(),
        req_counter: Arc::new(AtomicU64::new(1)),
        metrics: Arc::clone(&metrics),
        tokenizer,
        backend,
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let app = build_router(state);

    eprintln!(
        "loopy server ready on http://{addr}\n  model:   {model_id}\n  backend: {} (arch={}, spec={}, max_batch={}, ctx_size={})\n  auth:    {}\n  ui:      {}",
        protocol::backend_name(),
        protocol::arch_name(arch),
        spec_name,
        max_batch,
        args.ctx_size,
        if auth_enabled { "Bearer / x-api-key enabled" } else { "open (set --api-key or LOOPY_API_KEY to lock)" },
        if args.no_ui { "disabled (--no-ui)" } else { "http://<host>:<port>/" }
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(metrics))
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_engine::{Device, EngineConfig, Gemma4Engine, ModelWeights, SpecMode};
    use loopy_gguf::{build_mini_gemma4_moe_gguf, GgufFile, MiniGemma4MoeSpec};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn test_single_state(api_key: Option<&str>) -> AppState {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let rt_tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let device = Device::system_default().unwrap();
        let weights = ModelWeights::from_gguf(device, Arc::clone(&gguf)).unwrap();
        let engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
        let runtime = LoadedRuntime {
            engine,
            assistant: None,
            tokenizer: rt_tokenizer,
            model_load_ms: 0.0,
            runtime_opts: RuntimeOpts::default(),
            default_draft_len: None,
        };
        AppState {
            model_id: "gemma-4-mini".to_string(),
            model_aliases: vec!["gemma4-mini-alias".to_string()],
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec_name: "off".to_string(),
            max_batch: 1,
            default_max_tokens: 8,
            ctx_size: 256,
            max_queue: 16,
            timeout_secs: 30,
            default_reasoning_effort: ReasoningEffort::Off,
            api_key: api_key.map(|s| s.to_string()),
            cors_origin: "*".to_string(),
            no_ui: false,
            created_unix: 1_700_000_000,
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics: Arc::new(ServerMetrics::new()),
            tokenizer,
            backend: ServeBackend::Single {
                runtime: Arc::new(Mutex::new(runtime)),
                spec_mode: SpecMode::Off,
                draft_len: 0,
            },
        }
    }

    fn test_batch_state(max_batch: usize) -> AppState {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let device = Device::system_default().unwrap();
        let weights = ModelWeights::from_gguf(device, Arc::clone(&gguf)).unwrap();
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let metrics = Arc::new(ServerMetrics::new());
        let batch_engine = BatchGemma4Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch,
                ..BatchEngineConfig::default()
            },
        )
        .unwrap();
        let tx = spawn_gemma_batch_worker(
            batch_engine,
            Arc::clone(&tokenizer),
            Arc::clone(&metrics),
        );
        AppState {
            model_id: "gemma-4-mini-batch".to_string(),
            model_aliases: vec![],
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec_name: "batch".to_string(),
            max_batch,
            default_max_tokens: 8,
            ctx_size: 256,
            max_queue: 16,
            timeout_secs: 30,
            default_reasoning_effort: ReasoningEffort::Off,
            api_key: None,
            cors_origin: "*".to_string(),
            no_ui: false,
            created_unix: 1_700_000_000,
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics,
            tokenizer,
            backend: ServeBackend::Batch { tx },
        }
    }

    async fn send_http_with_headers(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        req.push_str("Connection: close\r\n\r\n");
        if let Some(b) = body {
            req.push_str(b);
        }
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    async fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> String {
        send_http_with_headers(addr, method, path, &[], body).await
    }

    #[tokio::test]
    async fn server_routes_streaming_ui_and_metrics_work_end_to_end() {
        let state = test_single_state(None);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ui = send_http(addr, "GET", "/", None).await;
        assert!(ui.contains("200 OK") && ui.contains("<title>loopy</title>"), "{ui}");

        let asset = send_http(addr, "GET", "/assets/markdown.js", None).await;
        assert!(asset.contains("200 OK") && asset.contains("LoopyMarkdown"), "{asset}");

        let opt = send_http(addr, "OPTIONS", "/v1/chat/completions", None).await;
        assert!(opt.contains("204 No Content"), "{opt}");
        assert!(opt.to_ascii_lowercase().contains("access-control-allow-origin: *"));

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("200 OK") && health.contains("gemma-4-mini"), "{health}");

        let ready = send_http(addr, "GET", "/ready", None).await;
        assert!(ready.contains("200 OK") && ready.contains("\"ready\":true"), "{ready}");

        let models = send_http(addr, "GET", "/v1/models", None).await;
        assert!(models.contains("200 OK") && models.contains("gemma4-mini-alias"), "{models}");

        let one_model = send_http(addr, "GET", "/v1/models/gemma4-mini-alias", None).await;
        assert!(one_model.contains("200 OK") && one_model.contains("max_context_length"), "{one_model}");

        let missing_model = send_http(addr, "GET", "/v1/models/does-not-exist", None).await;
        assert!(missing_model.contains("404 Not Found") && missing_model.contains("model_not_found"));

        let oai_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let oai_resp = send_http(addr, "POST", "/v1/chat/completions", Some(oai_body)).await;
        assert!(oai_resp.contains("200 OK") && oai_resp.contains("chat.completion"), "{oai_resp}");
        assert!(oai_resp.to_ascii_lowercase().contains("x-loopy-ttft-ms"), "{oai_resp}");

        let oai_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}],"max_tokens":4,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true}}"#;
        let oai_stream = send_http(addr, "POST", "/v1/chat/completions", Some(oai_stream_body)).await;
        assert!(oai_stream.contains("200 OK") && oai_stream.contains("chat.completion.chunk"), "{oai_stream}");
        assert!(oai_stream.contains("[DONE]"), "{oai_stream}");

        let cmpl_body = r#"{"model":"gemma-4-mini","prompt":"Once upon a time","max_tokens":4,"stream":false}"#;
        let cmpl_resp = send_http(addr, "POST", "/v1/completions", Some(cmpl_body)).await;
        assert!(cmpl_resp.contains("200 OK") && cmpl_resp.contains("text_completion"), "{cmpl_resp}");

        let cmpl_stream_body = r#"{"model":"gemma-4-mini","prompt":"Hello","max_tokens":4,"stream":true,"stream_options":{"include_usage":true}}"#;
        let cmpl_stream = send_http(addr, "POST", "/v1/completions", Some(cmpl_stream_body)).await;
        assert!(cmpl_stream.contains("200 OK") && cmpl_stream.contains("[DONE]"), "{cmpl_stream}");

        let ant_body = r#"{"model":"gemma-4-mini","system":"concise","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let ant_resp = send_http(addr, "POST", "/v1/messages", Some(ant_body)).await;
        assert!(ant_resp.contains("200 OK") && ant_resp.contains("\"type\":\"message\""), "{ant_resp}");

        let ant_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let ant_stream = send_http(addr, "POST", "/v1/messages", Some(ant_stream_body)).await;
        assert!(ant_stream.contains("200 OK"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_stop"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_delta"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_stop"), "{ant_stream}");

        let status_resp = send_http(addr, "GET", "/v1/status", None).await;
        assert!(status_resp.contains("200 OK") && status_resp.contains("\"total_requests\":"), "{status_resp}");

        let metrics_resp = send_http(addr, "GET", "/metrics", None).await;
        assert!(metrics_resp.contains("200 OK") && metrics_resp.contains("loopy_requests_total"), "{metrics_resp}");

        server.abort();
    }

    #[tokio::test]
    async fn server_enforces_api_key_auth_context_and_queue_limits() {
        let mut state = test_single_state(Some("secret-token-123"));
        state.ctx_size = 64;
        let metrics = Arc::clone(&state.metrics);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Public endpoints remain reachable without auth.
        assert!(send_http(addr, "GET", "/health", None).await.contains("200 OK"));
        assert!(send_http(addr, "GET", "/ready", None).await.contains("200 OK"));
        assert!(send_http(addr, "GET", "/", None).await.contains("200 OK"));

        // Protected endpoints reject missing/wrong tokens.
        assert!(send_http(addr, "GET", "/v1/models", None).await.contains("401 Unauthorized"));
        assert!(send_http(addr, "GET", "/metrics", None).await.contains("401 Unauthorized"));
        let bad = send_http_with_headers(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer wrong")],
            None,
        )
        .await;
        assert!(bad.contains("401 Unauthorized"), "{bad}");

        // Valid Bearer and x-api-key succeed.
        let good_bearer = send_http_with_headers(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer secret-token-123")],
            None,
        )
        .await;
        assert!(good_bearer.contains("200 OK"), "{good_bearer}");

        let good_xkey = send_http_with_headers(
            addr,
            "GET",
            "/metrics",
            &[("x-api-key", "secret-token-123")],
            None,
        )
        .await;
        assert!(good_xkey.contains("200 OK"), "{good_xkey}");

        // Context length overflow returns 400 context_length_exceeded.
        let long_text = "word ".repeat(64);
        let long_body = serde_json::json!({
            "model": "gemma-4-mini",
            "messages": [{"role": "user", "content": long_text}],
            "max_tokens": 4
        })
        .to_string();
        let ctx_err = send_http_with_headers(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer secret-token-123")],
            Some(&long_body),
        )
        .await;
        assert!(
            ctx_err.contains("400 Bad Request") && ctx_err.contains("context_length_exceeded"),
            "{ctx_err}"
        );

        // Queue limit returns 429 rate_limit_exceeded.
        metrics.queued_requests.store(16, Ordering::Relaxed);
        let ok_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        let busy = send_http_with_headers(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer secret-token-123")],
            Some(ok_body),
        )
        .await;
        assert!(busy.contains("429 Too Many Requests") && busy.contains("rate_limit_exceeded"), "{busy}");

        server.abort();
    }

    #[tokio::test]
    async fn server_continuous_batch_handles_concurrent_requests() {
        let state = test_batch_state(4);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("\"max_batch\":4"), "{health}");

        let body1 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"alpha"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let body2 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"beta"}],"max_tokens":5,"temperature":0.0,"stream":true}"#;
        let body3 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"gamma"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let body4 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"delta"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;

        let (r1, r2, r3, r4) = tokio::join!(
            send_http(addr, "POST", "/v1/chat/completions", Some(body1)),
            send_http(addr, "POST", "/v1/chat/completions", Some(body2)),
            send_http(addr, "POST", "/v1/messages", Some(body3)),
            send_http(addr, "POST", "/v1/chat/completions", Some(body4)),
        );
        assert!(r1.contains("200 OK") && r1.contains("chat.completion"), "{r1}");
        assert!(r2.contains("200 OK") && r2.contains("[DONE]"), "{r2}");
        assert!(r3.contains("200 OK") && r3.contains("\"type\":\"message\""), "{r3}");
        assert!(r4.contains("200 OK") && r4.contains("chat.completion"), "{r4}");

        let followup = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"alpha"},{"role":"assistant","content":"hi"},{"role":"user","content":"again"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let rf = send_http(addr, "POST", "/v1/chat/completions", Some(followup)).await;
        assert!(rf.contains("200 OK") && rf.contains("chat.completion"), "{rf}");

        server.abort();
    }
}
