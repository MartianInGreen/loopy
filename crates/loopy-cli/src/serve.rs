use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Args;
use loopy_core::{ModelArch, SamplingParams};
use loopy_engine::{
    BatchEngineConfig, BatchGemma4Engine, EngineConfig, SamplingMode, SpecMode, SpeculativeSession,
    StopReason, MAX_BATCH_SEQS,
};
use loopy_gguf::{ChatFormatOptions, ChatMessage, ChatRole, Tokenizer};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::Mutex;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[cfg(not(target_os = "macos"))]
use crate::common::{resolve_spec_mode_for_arch, LoadedQwen4Runtime};
use crate::common::{
    detect_model_arch, format_chat_for_arch, open_weights, prepare_prefix_cache_safe,
    resolve_spec_mode, LoadedRuntime, RuntimeOpts,
};
use crate::SpecArg;

/// Start a local OpenAI- and Anthropic-compatible HTTP server.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Path to the main GGUF model file.
    #[arg(short = 'm', long)]
    pub model: PathBuf,

    /// Optional path to the MTP assistant GGUF model.
    #[arg(long)]
    pub assistant: Option<PathBuf>,

    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Speculative decoding strategy (used in single-stream mode when --parallel 1 or with --assistant).
    #[arg(long, value_enum, default_value_t = SpecArg::Auto)]
    pub spec: SpecArg,

    /// Draft length K for speculative decoding.
    #[arg(long)]
    pub draft_len: Option<usize>,

    /// Default max tokens when omitted by the client.
    #[arg(long, default_value_t = 1024)]
    pub max_tokens: usize,

    /// Enable FP16 accumulation paths where supported.
    #[arg(long)]
    pub fp16_acc: bool,

    /// Maximum concurrent request slots for continuous batched serving (defaults to 8 without --assistant, 1 with --assistant).
    #[arg(long, alias = "batch")]
    pub parallel: Option<usize>,

    #[command(flatten)]
    pub runtime_opts: RuntimeOpts,
}

#[derive(Clone)]
pub enum ServeBackend {
    Single {
        runtime: Arc<Mutex<LoadedRuntime>>,
        spec_mode: SpecMode,
        draft_len: usize,
    },
    #[cfg(not(target_os = "macos"))]
    Qwen4Single {
        runtime: Arc<Mutex<LoadedQwen4Runtime>>,
        spec_mode: SpecMode,
        draft_len: usize,
    },
    Batch {
        tx: mpsc::Sender<BatchJob>,
    },
}

#[derive(Clone)]
pub struct AppState {
    pub model_id: String,
    pub assistant_id: Option<String>,
    pub arch: ModelArch,
    pub spec: SpecArg,
    pub max_batch: usize,
    pub default_max_tokens: usize,
    pub req_counter: Arc<AtomicU64>,
    pub tokenizer: Arc<Tokenizer>,
    pub backend: ServeBackend,
}

/// Buffers streamed text only as needed to detect multi-token stop sequences cleanly.
pub struct StopBuffer {
    stops: Vec<String>,
    pending: String,
}

impl StopBuffer {
    pub fn new(stops: Vec<String>) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            pending: String::new(),
        }
    }

    /// Pushes a decoded text delta and returns `(emittable_text, matched_stop_sequence)`.
    pub fn push(&mut self, delta: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (delta.to_string(), None);
        }
        self.pending.push_str(delta);

        let mut earliest: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(idx) = self.pending.find(s.as_str()) {
                match earliest {
                    Some((best_idx, _)) if idx >= best_idx => {}
                    _ => earliest = Some((idx, s.as_str())),
                }
            }
        }
        if let Some((idx, matched)) = earliest {
            let emit = self.pending[..idx].to_string();
            let matched = matched.to_string();
            self.pending.clear();
            return (emit, Some(matched));
        }

        let mut hold_bytes = 0usize;
        for s in &self.stops {
            let max_check = s.len().saturating_sub(1).min(self.pending.len());
            for len in (1..=max_check).rev() {
                if s.is_char_boundary(len) && self.pending.ends_with(&s[..len]) {
                    hold_bytes = hold_bytes.max(len);
                    break;
                }
            }
        }
        let mut emit_end = self.pending.len().saturating_sub(hold_bytes);
        while emit_end > 0 && !self.pending.is_char_boundary(emit_end) {
            emit_end -= 1;
        }
        if emit_end == 0 {
            return (String::new(), None);
        }
        let emit = self.pending[..emit_end].to_string();
        self.pending.drain(..emit_end);
        (emit, None)
    }

    /// Flushes any held-back suffix when generation ends without hitting a stop sequence.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

// ---------------------------------------------------------------------------
// Health and OpenAI /v1/models schemas
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    assistant: Option<String>,
    backend: &'static str,
    spec_mode: &'static str,
    max_batch: usize,
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelCard>,
}

#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

// ---------------------------------------------------------------------------
// OpenAI /v1/chat/completions schemas
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum TextOrParts {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl TextOrParts {
    pub fn to_plain_text(&self) -> String {
        match self {
            TextOrParts::Text(s) => s.clone(),
            TextOrParts::Parts(parts) => parts
                .iter()
                .filter(|p| p.kind == "text" || p.kind == "input_text")
                .filter_map(|p| p.text.as_deref())
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OaiMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
pub struct OaiMessage {
    pub role: String,
    pub content: Option<TextOrParts>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Many(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) if !s.is_empty() => vec![s],
            StopParam::Single(_) => Vec::new(),
            StopParam::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: OaiUsage,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: OaiAssistantMessage,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct OaiAssistantMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize, Clone)]
struct OaiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OaiUsage>,
}

#[derive(Serialize)]
struct ChatChunkChoice {
    index: usize,
    delta: ChatChunkDelta,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

// ---------------------------------------------------------------------------
// Anthropic /v1/messages schemas
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<TextOrParts>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: TextOrParts,
}

/// Converts OpenAI chat messages into `loopy_gguf::ChatMessage` entries.
pub fn messages_from_openai(messages: &[OaiMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|m| {
            let role = ChatRole::from_str_lossy(&m.role);
            let text = m
                .content
                .as_ref()
                .map(TextOrParts::to_plain_text)
                .unwrap_or_default();
            ChatMessage::new(role, text)
        })
        .collect()
}

/// Converts Anthropic system prompt and messages into `loopy_gguf::ChatMessage` entries.
pub fn messages_from_anthropic(
    system: Option<&TextOrParts>,
    messages: &[AnthropicMessage],
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + usize::from(system.is_some()));
    if let Some(sys) = system {
        let text = sys.to_plain_text();
        if !text.is_empty() {
            out.push(ChatMessage::system(text));
        }
    }
    for m in messages {
        out.push(ChatMessage::new(
            ChatRole::from_str_lossy(&m.role),
            m.content.to_plain_text(),
        ));
    }
    out
}

#[derive(Serialize)]
struct AnthropicMessageResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<AnthropicTextBlock>,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Serialize)]
struct AnthropicTextBlock {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Serialize)]
struct AnthropicUsage {
    input_tokens: usize,
    output_tokens: usize,
}

// ---------------------------------------------------------------------------
// Shared single-stream and continuous-batch generation plumbing
// ---------------------------------------------------------------------------

struct GenerationParams {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    sampling: SamplingParams,
    stops: Vec<String>,
}

struct GenerationOutcome {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    stop_reason: StopReason,
    matched_stop: Option<String>,
}

enum StreamEvent {
    Delta(String),
    Finished(GenerationOutcome),
    Error(String),
}

pub struct BatchJob {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    stops: Vec<String>,
    tx: UnboundedSender<StreamEvent>,
}

struct GenerationStreamState<'a> {
    decoder: loopy_gguf::TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    full_text: String,
    completion_tokens: usize,
    matched_stop: Option<String>,
    disconnected: bool,
}

impl<'a> GenerationStreamState<'a> {
    fn new(decoder: loopy_gguf::TokenStreamDecoder<'a>, stops: Vec<String>) -> Self {
        Self {
            decoder,
            stop_buf: StopBuffer::new(stops),
            full_text: String::new(),
            completion_tokens: 0,
            matched_stop: None,
            disconnected: false,
        }
    }

    fn push_tokens(&mut self, tokens: &[u32], on_delta: &mut impl FnMut(&str) -> bool) {
        for &tok in tokens {
            self.completion_tokens += 1;
            let piece = self.decoder.push(tok);
            if piece.is_empty() {
                continue;
            }
            let (emit, hit) = self.stop_buf.push(&piece);
            if !emit.is_empty() {
                self.full_text.push_str(&emit);
                if !on_delta(&emit) {
                    self.disconnected = true;
                    return;
                }
            }
            if hit.is_some() {
                self.matched_stop = hit;
                return;
            }
        }
    }

    fn finish(&mut self, on_delta: &mut impl FnMut(&str) -> bool) {
        if self.disconnected || self.matched_stop.is_some() {
            return;
        }
        let tail = self.decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = self.stop_buf.push(&tail);
            if !emit.is_empty() {
                self.full_text.push_str(&emit);
                if !on_delta(&emit) {
                    self.disconnected = true;
                    return;
                }
            }
            self.matched_stop = hit;
        }
        if !self.disconnected && self.matched_stop.is_none() {
            let rem = self.stop_buf.finish();
            if !rem.is_empty() {
                self.full_text.push_str(&rem);
                let _ = on_delta(&rem);
            }
        }
    }
}

fn run_single_generation(
    rt: &mut LoadedRuntime,
    spec_mode: SpecMode,
    draft_len: usize,
    params: GenerationParams,
    tx: &UnboundedSender<StreamEvent>,
) -> anyhow::Result<GenerationOutcome> {
    let prompt_len = params.prompt_tokens.len();
    prepare_prefix_cache_safe(&mut rt.engine, &params.prompt_tokens);

    let cfg = rt.generate_config(
        params.max_tokens,
        params.sampling,
        spec_mode,
        draft_len,
        true,
    );

    let (mut session, _prefill_out, _reused, initial) =
        SpeculativeSession::start(&mut rt.engine, &params.prompt_tokens, cfg)?;

    let mut state = GenerationStreamState::new(rt.tokenizer.stream_decoder(true), params.stops);
    let mut emit_delta = |delta: &str| tx.send(StreamEvent::Delta(delta.to_string())).is_ok();
    state.push_tokens(&initial.tokens, &mut emit_delta);

    while !state.disconnected && state.matched_stop.is_none() && !session.is_finished() {
        let step = session.next_step(&mut rt.engine, rt.assistant.as_mut())?;
        if !step.tokens.is_empty() {
            state.push_tokens(&step.tokens, &mut emit_delta);
        }
    }

    state.finish(&mut emit_delta);

    Ok(GenerationOutcome {
        text: state.full_text,
        prompt_tokens: prompt_len,
        completion_tokens: state.completion_tokens,
        stop_reason: session.stop_reason(),
        matched_stop: state.matched_stop,
    })
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn pick_best_free_slot(
    active: &[Option<ActiveBatchSlot<'_>>],
    slot_cached: &[Vec<u32>],
    prompt_tokens: &[u32],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (slot, occ) in active.iter().enumerate() {
        if occ.is_some() {
            continue;
        }
        let lcp = common_prefix_len(&slot_cached[slot], prompt_tokens);
        match best {
            None => best = Some((slot, lcp)),
            Some((_, best_lcp)) if lcp > best_lcp => best = Some((slot, lcp)),
            _ => {}
        }
    }
    best
}

struct ActiveBatchSlot<'a> {
    prompt_len: usize,
    max_tokens: usize,
    pending_tok: u32,
    stop_reason: StopReason,
    stream: GenerationStreamState<'a>,
    tx: UnboundedSender<StreamEvent>,
}

fn spawn_batch_worker(
    mut engine: BatchGemma4Engine,
    tokenizer: Arc<Tokenizer>,
) -> mpsc::Sender<BatchJob> {
    let (job_tx, job_rx) = mpsc::channel::<BatchJob>();

    std::thread::Builder::new()
        .name("loopy-batch-worker".to_string())
        .spawn(move || {
            let max_batch = engine.max_batch();
            let eos_id = Some(tokenizer.eos_token_id());
            let eog_ids = tokenizer.eog_token_ids().to_vec();
            let swa_window = engine.weights().config().sliding_window;
            let swa_slack = engine.kv().swa_slot_capacity().saturating_sub(swa_window);

            let mut slot_cached: Vec<Vec<u32>> = vec![Vec::new(); max_batch];
            let mut slot_active: Vec<Option<ActiveBatchSlot<'_>>> =
                (0..max_batch).map(|_| None).collect();
            let mut pending: VecDeque<BatchJob> = VecDeque::new();

            let check_stop = |tok: u32| -> Option<StopReason> {
                if eos_id == Some(tok) {
                    Some(StopReason::Eos)
                } else if eog_ids.contains(&tok) {
                    Some(StopReason::Stop)
                } else {
                    None
                }
            };

            loop {
                let any_active = slot_active.iter().any(Option::is_some);
                if !any_active && pending.is_empty() {
                    match job_rx.recv() {
                        Ok(job) => pending.push_back(job),
                        Err(_) => break,
                    }
                }
                while let Ok(job) = job_rx.try_recv() {
                    pending.push_back(job);
                }

                // Admit queued requests whenever any KV slot is free.
                while let Some(job) = pending.front() {
                    let Some((slot, mut lcp)) =
                        pick_best_free_slot(&slot_active, &slot_cached, &job.prompt_tokens)
                    else {
                        break;
                    };
                    let job = pending.pop_front().expect("front exists");
                    if job.prompt_tokens.is_empty() {
                        let _ = job
                            .tx
                            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                        continue;
                    }

                    let cur_slot_len = engine.slot_len(slot);
                    lcp = lcp.min(cur_slot_len).min(job.prompt_tokens.len());
                    if lcp == job.prompt_tokens.len() && lcp > 0 {
                        lcp -= 1;
                    }
                    if swa_window > 0
                        && cur_slot_len > swa_window + swa_slack
                        && cur_slot_len.saturating_sub(lcp) > swa_slack
                    {
                        lcp = 0;
                    }

                    let prefill_res = engine.prefill_slot_at(
                        slot,
                        &job.prompt_tokens[lcp..],
                        lcp,
                        EngineConfig::default().default_chunk_size,
                        SamplingMode::Greedy,
                    );
                    let pre_out = match prefill_res {
                        Ok(out) => out,
                        Err(err) => {
                            let _ = engine.reset_slot(slot);
                            slot_cached[slot].clear();
                            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                            continue;
                        }
                    };
                    slot_cached[slot] = job.prompt_tokens.clone();

                    let first_tok = pre_out.next_token_id;
                    let mut stream =
                        GenerationStreamState::new(tokenizer.stream_decoder(true), job.stops);
                    let mut emit_delta =
                        |delta: &str| job.tx.send(StreamEvent::Delta(delta.to_string())).is_ok();

                    if job.max_tokens == 0 {
                        let _ = job.tx.send(StreamEvent::Finished(GenerationOutcome {
                            text: String::new(),
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: 0,
                            stop_reason: StopReason::Length,
                            matched_stop: None,
                        }));
                        continue;
                    }

                    stream.push_tokens(&[first_tok], &mut emit_delta);
                    let hit_eog = check_stop(first_tok);
                    let finished = stream.disconnected
                        || stream.matched_stop.is_some()
                        || hit_eog.is_some()
                        || stream.completion_tokens >= job.max_tokens;
                    let stop_reason = hit_eog.unwrap_or(StopReason::Length);

                    if finished {
                        stream.finish(&mut emit_delta);
                        let _ = job.tx.send(StreamEvent::Finished(GenerationOutcome {
                            text: stream.full_text,
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: stream.completion_tokens,
                            stop_reason,
                            matched_stop: stream.matched_stop,
                        }));
                    } else {
                        slot_active[slot] = Some(ActiveBatchSlot {
                            prompt_len: job.prompt_tokens.len(),
                            max_tokens: job.max_tokens,
                            pending_tok: first_tok,
                            stop_reason,
                            stream,
                            tx: job.tx,
                        });
                    }

                    while let Ok(new_job) = job_rx.try_recv() {
                        pending.push_back(new_job);
                    }
                }

                let active_pairs: Vec<(usize, u32)> = slot_active
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, st)| st.as_ref().map(|s| (slot, s.pending_tok)))
                    .collect();
                if active_pairs.is_empty() {
                    continue;
                }

                let step = match engine.step_batch(&active_pairs) {
                    Ok(s) => s,
                    Err(err) => {
                        let msg = err.to_string();
                        for (slot, _) in active_pairs {
                            if let Some(st) = slot_active[slot].take() {
                                let _ = st.tx.send(StreamEvent::Error(msg.clone()));
                            }
                            let _ = engine.reset_slot(slot);
                            slot_cached[slot].clear();
                        }
                        continue;
                    }
                };

                for (slot, next_tok) in step.slot_tokens {
                    let st = slot_active[slot].as_mut().expect("active slot present");
                    slot_cached[slot].push(st.pending_tok);

                    let tx = st.tx.clone();
                    let mut emit_delta =
                        |delta: &str| tx.send(StreamEvent::Delta(delta.to_string())).is_ok();
                    st.stream.push_tokens(&[next_tok], &mut emit_delta);

                    let hit_eog = check_stop(next_tok);
                    let finished = st.stream.disconnected
                        || st.stream.matched_stop.is_some()
                        || hit_eog.is_some()
                        || st.stream.completion_tokens >= st.max_tokens;

                    if finished {
                        let mut st = slot_active[slot].take().expect("active slot present");
                        st.stop_reason = hit_eog.unwrap_or(StopReason::Length);
                        let tx_fin = st.tx.clone();
                        let mut emit_fin =
                            |delta: &str| tx_fin.send(StreamEvent::Delta(delta.to_string())).is_ok();
                        st.stream.finish(&mut emit_fin);
                        let _ = st.tx.send(StreamEvent::Finished(GenerationOutcome {
                            text: st.stream.full_text,
                            prompt_tokens: st.prompt_len,
                            completion_tokens: st.stream.completion_tokens,
                            stop_reason: st.stop_reason,
                            matched_stop: st.stream.matched_stop,
                        }));
                    } else {
                        st.pending_tok = next_tok;
                    }
                }
            }
        })
        .expect("spawn loopy-batch-worker");

    job_tx
}

#[cfg(not(target_os = "macos"))]
fn run_qwen4_single_generation(
    rt: &mut LoadedQwen4Runtime,
    spec_mode: SpecMode,
    draft_len: usize,
    params: GenerationParams,
    tx: &UnboundedSender<StreamEvent>,
) -> anyhow::Result<GenerationOutcome> {
    let prompt_len = params.prompt_tokens.len();
    let cfg = rt.generate_config(
        params.max_tokens,
        params.sampling,
        spec_mode,
        draft_len,
        false,
    );
    let mut state = GenerationStreamState::new(rt.tokenizer.stream_decoder(true), params.stops);
    let mut emit_delta = |delta: &str| tx.send(StreamEvent::Delta(delta.to_string())).is_ok();
    let out = rt
        .engine
        .generate_with_callback(&params.prompt_tokens, &cfg, |toks| {
            state.push_tokens(toks, &mut emit_delta);
            !state.disconnected && state.matched_stop.is_none()
        })?;
    state.finish(&mut emit_delta);
    Ok(GenerationOutcome {
        text: state.full_text,
        prompt_tokens: prompt_len,
        completion_tokens: state.completion_tokens,
        stop_reason: out.stop_reason,
        matched_stop: state.matched_stop,
    })
}

fn dispatch_generation(
    state: &AppState,
    params: GenerationParams,
) -> UnboundedReceiver<StreamEvent> {
    let (tx, rx) = unbounded_channel::<StreamEvent>();
    match &state.backend {
        ServeBackend::Single {
            runtime,
            spec_mode,
            draft_len,
        } => {
            let runtime = Arc::clone(runtime);
            let spec_mode = *spec_mode;
            let draft_len = *draft_len;
            tokio::task::spawn_blocking(move || {
                let mut rt = runtime.blocking_lock();
                match run_single_generation(&mut rt, spec_mode, draft_len, params, &tx) {
                    Ok(out) => {
                        let _ = tx.send(StreamEvent::Finished(out));
                    }
                    Err(err) => {
                        let _ = tx.send(StreamEvent::Error(err.to_string()));
                    }
                }
            });
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Qwen4Single {
            runtime,
            spec_mode,
            draft_len,
        } => {
            let runtime = Arc::clone(runtime);
            let spec_mode = *spec_mode;
            let draft_len = *draft_len;
            tokio::task::spawn_blocking(move || {
                let mut rt = runtime.blocking_lock();
                match run_qwen4_single_generation(&mut rt, spec_mode, draft_len, params, &tx) {
                    Ok(out) => {
                        let _ = tx.send(StreamEvent::Finished(out));
                    }
                    Err(err) => {
                        let _ = tx.send(StreamEvent::Error(err.to_string()));
                    }
                }
            });
        }
        ServeBackend::Batch { tx: job_tx } => {
            let job = BatchJob {
                prompt_tokens: params.prompt_tokens,
                max_tokens: params.max_tokens,
                stops: params.stops,
                tx: tx.clone(),
            };
            if let Err(err) = job_tx.send(job) {
                let _ = tx.send(StreamEvent::Error(format!(
                    "batch worker unavailable: {err}"
                )));
            }
        }
    }
    rx
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: state.model_id,
        assistant: state.assistant_id,
        backend: "metal",
        spec_mode: state.spec.as_str(),
        max_batch: state.max_batch,
    })
}

async fn list_models(State(state): State<AppState>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: vec![ModelCard {
            id: state.model_id,
            object: "model",
            created: unix_timestamp(),
            owned_by: "loopy",
        }],
    })
}

fn openai_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": message.into(),
            "type": err_type
        }
    });
    (status, Json(body)).into_response()
}

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message.into()
        }
    });
    (status, Json(body)).into_response()
}

pub fn sse_data_event(payload: &impl Serialize) -> Event {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    Event::default().data(data)
}

pub fn sse_named_event(event_name: &str, payload: &impl Serialize) -> Event {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    Event::default().event(event_name).data(data)
}

fn openai_finish_reason(stop_reason: StopReason, matched_stop: &Option<String>) -> &'static str {
    if matched_stop.is_some() {
        "stop"
    } else {
        match stop_reason {
            StopReason::Length => "length",
            StopReason::Eos | StopReason::Stop => "stop",
        }
    }
}

fn anthropic_stop_reason(stop_reason: StopReason, matched_stop: &Option<String>) -> &'static str {
    if matched_stop.is_some() {
        "stop_sequence"
    } else {
        match stop_reason {
            StopReason::Length => "max_tokens",
            StopReason::Eos | StopReason::Stop => "end_turn",
        }
    }
}

async fn collect_non_streaming(
    mut rx: UnboundedReceiver<StreamEvent>,
) -> std::result::Result<GenerationOutcome, String> {
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(_) => {}
            StreamEvent::Finished(out) => return Ok(out),
            StreamEvent::Error(err) => return Err(err),
        }
    }
    Err("generation stream ended unexpectedly".to_string())
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be non-empty",
        );
    }

    let chat_messages = messages_from_openai(&req.messages);
    let formatted = format_chat_for_arch(state.arch, &chat_messages, ChatFormatOptions::default());
    let prompt_tokens = match state
        .tokenizer
        .encode(&formatted, state.tokenizer.add_bos_token())
    {
        Ok(toks) => toks,
        Err(err) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", err.to_string())
        }
    };

    let req_num = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let completion_id = format!("chatcmpl-{req_num}");
    let created = unix_timestamp();
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(state.default_max_tokens);
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(64),
        top_p: req.top_p.unwrap_or(0.95),
        min_p: 0.0,
        seed: req.seed.unwrap_or(0x5EED_1009),
    };
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(false);

    let mut rx = dispatch_generation(
        &state,
        GenerationParams {
            prompt_tokens,
            max_tokens,
            sampling,
            stops,
        },
    );

    if stream {
        let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let role_chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatChunkDelta {
                        role: Some("assistant"),
                        content: Some(String::new()),
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if sse_tx.send(Ok(sse_data_event(&role_chunk))).is_err() {
                return;
            }

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Delta(delta) => {
                        let chunk = ChatCompletionChunk {
                            id: completion_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_name.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatChunkDelta {
                                    role: None,
                                    content: Some(delta),
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if sse_tx.send(Ok(sse_data_event(&chunk))).is_err() {
                            return;
                        }
                    }
                    StreamEvent::Finished(out) => {
                        let finish_reason = openai_finish_reason(out.stop_reason, &out.matched_stop);
                        let usage = if include_usage {
                            Some(OaiUsage {
                                prompt_tokens: out.prompt_tokens,
                                completion_tokens: out.completion_tokens,
                                total_tokens: out.prompt_tokens + out.completion_tokens,
                            })
                        } else {
                            None
                        };
                        let final_chunk = ChatCompletionChunk {
                            id: completion_id,
                            object: "chat.completion.chunk",
                            created,
                            model: model_name,
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatChunkDelta {
                                    role: None,
                                    content: None,
                                },
                                finish_reason: Some(finish_reason),
                            }],
                            usage,
                        };
                        let _ = sse_tx.send(Ok(sse_data_event(&final_chunk)));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        return;
                    }
                    StreamEvent::Error(err) => {
                        let err_payload = serde_json::json!({
                            "error": {
                                "message": err,
                                "type": "server_error"
                            }
                        });
                        let _ = sse_tx.send(Ok(sse_data_event(&err_payload)));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        return;
                    }
                }
            }
        });

        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    match collect_non_streaming(rx).await {
        Ok(out) => {
            let finish_reason = openai_finish_reason(out.stop_reason, &out.matched_stop);
            Json(ChatCompletionResponse {
                id: completion_id,
                object: "chat.completion",
                created,
                model: model_name,
                choices: vec![ChatChoice {
                    index: 0,
                    message: OaiAssistantMessage {
                        role: "assistant",
                        content: out.text,
                    },
                    finish_reason,
                }],
                usage: OaiUsage {
                    prompt_tokens: out.prompt_tokens,
                    completion_tokens: out.completion_tokens,
                    total_tokens: out.prompt_tokens + out.completion_tokens,
                },
            })
            .into_response()
        }
        Err(err) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err),
    }
}

async fn anthropic_messages(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if req.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must be non-empty",
        );
    }

    let chat_messages = messages_from_anthropic(req.system.as_ref(), &req.messages);
    let formatted = format_chat_for_arch(state.arch, &chat_messages, ChatFormatOptions::default());
    let prompt_tokens = match state
        .tokenizer
        .encode(&formatted, state.tokenizer.add_bos_token())
    {
        Ok(toks) => toks,
        Err(err) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err.to_string())
        }
    };
    let input_tokens = prompt_tokens.len();

    let req_num = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_{req_num}");
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let max_tokens = req.max_tokens.unwrap_or(state.default_max_tokens);
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(64),
        top_p: req.top_p.unwrap_or(0.95),
        min_p: 0.0,
        seed: 0x5EED_1009,
    };
    let stops = req.stop_sequences.unwrap_or_default();
    let stream = req.stream.unwrap_or(false);

    let mut rx = dispatch_generation(
        &state,
        GenerationParams {
            prompt_tokens,
            max_tokens,
            sampling,
            stops,
        },
    );

    if stream {
        let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let start_evt = serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 0
                    }
                }
            });
            if sse_tx
                .send(Ok(sse_named_event("message_start", &start_evt)))
                .is_err()
            {
                return;
            }

            let block_start = serde_json::json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "text",
                    "text": ""
                }
            });
            if sse_tx
                .send(Ok(sse_named_event("content_block_start", &block_start)))
                .is_err()
            {
                return;
            }

            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::Delta(delta) => {
                        let evt = serde_json::json!({
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {
                                "type": "text_delta",
                                "text": delta
                            }
                        });
                        if sse_tx
                            .send(Ok(sse_named_event("content_block_delta", &evt)))
                            .is_err()
                        {
                            return;
                        }
                    }
                    StreamEvent::Finished(out) => {
                        let stop_reason = anthropic_stop_reason(out.stop_reason, &out.matched_stop);
                        let block_stop = serde_json::json!({
                            "type": "content_block_stop",
                            "index": 0
                        });
                        let _ = sse_tx.send(Ok(sse_named_event("content_block_stop", &block_stop)));

                        let msg_delta = serde_json::json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": out.matched_stop
                            },
                            "usage": {
                                "output_tokens": out.completion_tokens
                            }
                        });
                        let _ = sse_tx.send(Ok(sse_named_event("message_delta", &msg_delta)));

                        let msg_stop = serde_json::json!({ "type": "message_stop" });
                        let _ = sse_tx.send(Ok(sse_named_event("message_stop", &msg_stop)));
                        return;
                    }
                    StreamEvent::Error(err) => {
                        let err_evt = serde_json::json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": err
                            }
                        });
                        let _ = sse_tx.send(Ok(sse_named_event("error", &err_evt)));
                        return;
                    }
                }
            }
        });

        return Sse::new(UnboundedReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    match collect_non_streaming(rx).await {
        Ok(out) => {
            let stop_reason = anthropic_stop_reason(out.stop_reason, &out.matched_stop);
            Json(AnthropicMessageResponse {
                id: msg_id,
                kind: "message",
                role: "assistant",
                model: model_name,
                content: vec![AnthropicTextBlock {
                    kind: "text",
                    text: out.text,
                }],
                stop_reason,
                stop_sequence: out.matched_stop,
                usage: AnthropicUsage {
                    input_tokens: out.prompt_tokens,
                    output_tokens: out.completion_tokens,
                },
            })
            .into_response()
        }
        Err(err) => anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", err),
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .with_state(state)
}

pub fn execute(args: ServeArgs) -> anyhow::Result<()> {
    if !args.model.exists() {
        anyhow::bail!("Model file not found: {}", args.model.display());
    }
    if let Some(ref assistant) = args.assistant {
        if !assistant.exists() {
            anyhow::bail!("Assistant GGUF file not found: {}", assistant.display());
        }
    }

    let model_id = args
        .model
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("loopy-model")
        .to_string();
    let assistant_id = args
        .assistant
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(str::to_string);

    let arch = detect_model_arch(&args.model)?;
    if arch == ModelArch::Inkling2 {
        anyhow::bail!(crate::common::INKLING2_METAL_WIP_MSG);
    }
    let effective_parallel = if arch == ModelArch::Qwen4 {
        1
    } else {
        match args.parallel {
            Some(n) => n.clamp(1, MAX_BATCH_SEQS),
            None => {
                if args.assistant.is_some() {
                    1
                } else {
                    8
                }
            }
        }
    };

    let (tokenizer, backend, load_ms, packed) = if arch == ModelArch::Qwen4 {
        #[cfg(not(target_os = "macos"))]
        {
            let runtime = LoadedQwen4Runtime::load(
                &args.model,
                args.fp16_acc,
                false,
                &args.runtime_opts,
            )?;
            let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                ModelArch::Qwen4,
                args.spec,
                args.draft_len,
                runtime.engine.has_mtp(),
            )?;
            let load_ms = runtime.model_load_ms;
            let tokenizer = Arc::new(Tokenizer::from_gguf(runtime.engine.weights().gguf())?);
            (
                tokenizer,
                ServeBackend::Qwen4Single {
                    runtime: Arc::new(Mutex::new(runtime)),
                    spec_mode,
                    draft_len,
                },
                load_ms,
                true,
            )
        }
        #[cfg(target_os = "macos")]
        {
            anyhow::bail!(
                "Qwen4-35B-A3B (`qwen4exp`) serving is currently supported on CUDA (Linux); use `loopy inspect` on macOS"
            );
        }
    } else if effective_parallel > 1 {
        let lw = open_weights(&args.model, args.runtime_opts.no_pack)?;
        let is_packed = lw.weights.is_packed();
        let load_ms = lw.load_ms;
        let tokenizer = Arc::new(lw.tokenizer);
        let batch_engine = BatchGemma4Engine::from_weights(
            lw.weights,
            BatchEngineConfig {
                max_batch: effective_parallel,
                fp16_acc: args.fp16_acc,
                ..BatchEngineConfig::default()
            },
        )?;
        let tx = spawn_batch_worker(batch_engine, Arc::clone(&tokenizer));
        (tokenizer, ServeBackend::Batch { tx }, load_ms, is_packed)
    } else {
        let runtime = LoadedRuntime::load(
            &args.model,
            args.assistant.as_deref(),
            args.fp16_acc,
            false,
            &args.runtime_opts,
        )?;
        let (spec_mode, draft_len) =
            resolve_spec_mode(args.spec, args.draft_len, runtime.assistant.is_some())?;
        let is_packed = runtime.engine.weights().is_packed();
        let load_ms = runtime.model_load_ms;
        let tokenizer = Arc::new(Tokenizer::from_gguf(runtime.engine.weights().gguf())?);
        (
            tokenizer,
            ServeBackend::Single {
                runtime: Arc::new(Mutex::new(runtime)),
                spec_mode,
                draft_len,
            },
            load_ms,
            is_packed,
        )
    };

    eprintln!(
        "Loaded {} in {:.1} ms (packed={}, max_batch={}, spec={})",
        model_id,
        load_ms,
        packed,
        effective_parallel,
        args.spec.as_str()
    );

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let state = AppState {
            model_id,
            assistant_id,
            arch,
            spec: args.spec,
            max_batch: effective_parallel,
            default_max_tokens: args.max_tokens,
            req_counter: Arc::new(AtomicU64::new(1)),
            tokenizer,
            backend,
        };
        let app = build_router(state);
        let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("loopy server listening on http://{addr}");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_engine::{Device, EngineConfig, Gemma4Engine, ModelWeights};
    use loopy_gguf::{build_mini_gemma4_moe_gguf, GgufFile, MiniGemma4MoeSpec};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn test_single_state() -> AppState {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let device = Device::system_default().unwrap();
        let weights = ModelWeights::from_gguf(device, Arc::clone(&gguf)).unwrap();
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
        let runtime = LoadedRuntime {
            engine,
            assistant: None,
            tokenizer: Tokenizer::from_gguf(&gguf).unwrap(),
            model_load_ms: 1.0,
            runtime_opts: RuntimeOpts::default(),
        };
        AppState {
            model_id: "gemma-4-mini".to_string(),
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec: SpecArg::Off,
            max_batch: 1,
            default_max_tokens: 8,
            req_counter: Arc::new(AtomicU64::new(1)),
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
        let batch_engine = BatchGemma4Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch,
                ..BatchEngineConfig::default()
            },
        )
        .unwrap();
        let tx = spawn_batch_worker(batch_engine, Arc::clone(&tokenizer));
        AppState {
            model_id: "gemma-4-mini-batch".to_string(),
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec: SpecArg::Off,
            max_batch,
            default_max_tokens: 8,
            req_counter: Arc::new(AtomicU64::new(1)),
            tokenizer,
            backend: ServeBackend::Batch { tx },
        }
    }

    async fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    #[test]
    fn stop_buffer_handles_split_stop_sequences() {
        let mut sb = StopBuffer::new(vec!["<end>".to_string(), "STOP".to_string()]);
        assert_eq!(sb.push("Hello <en"), ("Hello ".to_string(), None));
        assert_eq!(sb.push("d> trailing"), ("".to_string(), Some("<end>".to_string())));

        let mut sb2 = StopBuffer::new(vec!["XYZ".to_string()]);
        assert_eq!(sb2.push("abcX"), ("abc".to_string(), None));
        assert_eq!(sb2.push("123"), ("X123".to_string(), None));
        assert_eq!(sb2.finish(), "");
    }

    #[tokio::test]
    async fn server_routes_and_streaming_work_end_to_end() {
        let state = test_single_state();
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("200 OK"));
        assert!(health.contains("gemma-4-mini"));

        let models = send_http(addr, "GET", "/v1/models", None).await;
        assert!(models.contains("200 OK"));
        assert!(models.contains("\"object\":\"list\""));

        let oai_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let oai_resp = send_http(addr, "POST", "/v1/chat/completions", Some(oai_body)).await;
        assert!(oai_resp.contains("200 OK"), "{oai_resp}");
        assert!(oai_resp.contains("chat.completion"));

        let oai_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}],"max_tokens":4,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true}}"#;
        let oai_stream = send_http(addr, "POST", "/v1/chat/completions", Some(oai_stream_body)).await;
        assert!(oai_stream.contains("200 OK"), "{oai_stream}");
        assert!(oai_stream.contains("chat.completion.chunk"));
        assert!(oai_stream.contains("[DONE]"));

        let ant_body = r#"{"model":"gemma-4-mini","system":"concise","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let ant_resp = send_http(addr, "POST", "/v1/messages", Some(ant_body)).await;
        assert!(ant_resp.contains("200 OK"), "{ant_resp}");
        assert!(ant_resp.contains("\"type\":\"message\""));

        let ant_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let ant_stream = send_http(addr, "POST", "/v1/messages", Some(ant_stream_body)).await;
        assert!(ant_stream.contains("200 OK"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_stop"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_delta"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_stop"), "{ant_stream}");
        assert!(ant_stream.contains("\"output_tokens\":"), "{ant_stream}");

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

        // Follow-up turn exercising per-slot prefix caching.
        let followup = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"alpha"},{"role":"assistant","content":"hi"},{"role":"user","content":"again"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let rf = send_http(addr, "POST", "/v1/chat/completions", Some(followup)).await;
        assert!(rf.contains("200 OK") && rf.contains("chat.completion"), "{rf}");

        server.abort();
    }
}
