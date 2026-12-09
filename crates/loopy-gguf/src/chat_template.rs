use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Model,
    Tool,
}

impl ChatRole {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" => Self::System,
            "developer" => Self::Developer,
            "assistant" => Self::Assistant,
            "model" => Self::Model,
            "tool" => Self::Tool,
            _ => Self::User,
        }
    }

    pub fn gemma_turn_name(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "system",
            Self::User => "user",
            Self::Assistant | Self::Model => "model",
            Self::Tool => "tool",
        }
    }

    pub fn qwen4_turn_name(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "system",
            Self::User => "user",
            Self::Assistant | Self::Model => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChatFormatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// When true, prepends literal `<bos>` string. Default is `false` because
    /// `Tokenizer::encode(..., add_bos=true)` prepends `bos_token_id` directly.
    pub include_bos_token: bool,
}

impl Default for ChatFormatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: false,
            include_bos_token: false,
        }
    }
}

/// Strips `<|channel>...<channel|>` reasoning blocks from assistant history turns,
/// matching the canonical Google Gemma 4 `strip_thinking` Jinja macro.
pub fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") {
            result.push_str(before);
        } else {
            result.push_str(part);
        }
    }
    result.trim().to_string()
}

/// Formats chat turns using the canonical Google Gemma 4 chat template (`<|turn>role\n...<turn|>\n`).
pub fn format_gemma4_chat(messages: &[ChatMessage], opts: ChatFormatOptions) -> String {
    let mut out = String::new();
    if opts.include_bos_token {
        out.push_str("<bos>");
    }

    let mut start_idx = 0usize;
    let first_is_system = messages
        .first()
        .is_some_and(|m| matches!(m.role, ChatRole::System | ChatRole::Developer));

    if opts.enable_thinking || first_is_system {
        out.push_str("<|turn>system\n");
        if opts.enable_thinking {
            out.push_str("<|think|>\n");
        }
        if first_is_system {
            out.push_str(messages[0].content.trim());
            start_idx = 1;
        }
        out.push_str("<turn|>\n");
    }

    let mut prev_non_tool_role: Option<ChatRole> = None;
    let loop_slice = &messages[start_idx..];

    for (idx, msg) in loop_slice.iter().enumerate() {
        if msg.role == ChatRole::Tool {
            continue;
        }
        let role_name = msg.role.gemma_turn_name();
        let continue_same_model_turn = role_name == "model"
            && prev_non_tool_role.is_some_and(|r| matches!(r, ChatRole::Assistant | ChatRole::Model));

        if !continue_same_model_turn {
            out.push_str("<|turn>");
            out.push_str(role_name);
            out.push('\n');
        }

        if role_name == "model" {
            out.push_str(&strip_thinking(&msg.content));
        } else {
            out.push_str(msg.content.trim());
        }

        let next_non_tool = loop_slice[idx + 1..]
            .iter()
            .find(|m| m.role != ChatRole::Tool);
        let continues_into_next = role_name == "model"
            && next_non_tool.is_some_and(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Model));

        if !continues_into_next {
            out.push_str("<turn|>\n");
        }
        prev_non_tool_role = Some(msg.role);
    }

    if opts.add_generation_prompt {
        out.push_str("<|turn>model\n");
        if !opts.enable_thinking {
            out.push_str("<|channel>thought\n<channel|>");
        }
    }

    out
}

/// Strips `<think>...</think>` reasoning blocks from Qwen4 assistant turns.
pub fn strip_qwen4_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("</think>") {
        if let Some((before, _)) = part.split_once("<think>") {
            result.push_str(before);
        } else {
            result.push_str(part);
        }
    }
    result.trim().to_string()
}

/// Formats chat turns using the Qwen4 ChatML template (`<|im_start|>role\n...<|im_end|>\n`)
/// with `<think>` generation prompt control.
pub fn format_qwen4_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    format_qwen4_chat_with_options(
        messages,
        ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking,
            include_bos_token: false,
        },
    )
}

/// Formats chat turns using the Qwen4 ChatML template with explicit `ChatFormatOptions`.
pub fn format_qwen4_chat_with_options(
    messages: &[ChatMessage],
    opts: ChatFormatOptions,
) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(msg.role.qwen4_turn_name());
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }

    if opts.add_generation_prompt {
        if opts.enable_thinking {
            out.push_str("<|im_start|>assistant\n<think>");
        } else {
            out.push_str("<|im_start|>assistant\n<think></think>");
        }
    }

    out
}

/// Reasoning effort the Inkling 2 template uses when the caller does not give one.
pub const INKLING2_DEFAULT_REASONING_EFFORT: f32 = 0.9;
/// Largest effort the Inkling 2 template accepts.
pub const INKLING2_MAX_REASONING_EFFORT: f32 = 0.99;

const INKLING2_END_MESSAGE: &str = "<|end_message|>";
const INKLING2_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const INKLING2_MODEL_HEADER: &str = "<|message_model|>";
const INKLING2_CONTENT_THINKING: &str = "<|content_thinking|>";
const INKLING2_CONTENT_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// Block kinds whose body counts as visible assistant content.
const INKLING2_CONTENT_KINDS: [&str; 3] = [
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
];

impl ChatRole {
    pub fn inkling2_role_token(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "<|message_system|>",
            Self::User => "<|message_user|>",
            Self::Assistant | Self::Model => INKLING2_MODEL_HEADER,
            Self::Tool => "<|message_tool|>",
        }
    }
}

/// Maps the template's named effort levels to their numeric value.
pub fn inkling2_effort_from_name(name: &str) -> Option<f32> {
    match name.trim() {
        "none" => Some(0.0),
        "minimal" => Some(0.1),
        "low" => Some(0.2),
        "medium" => Some(0.7),
        "high" => Some(0.9),
        "xhigh" | "max" => Some(0.99),
        _ => None,
    }
}

fn push_inkling2_effort(out: &mut String, effort: f32) {
    let effort = if effort.is_finite() {
        effort.clamp(0.0, INKLING2_MAX_REASONING_EFFORT)
    } else {
        INKLING2_DEFAULT_REASONING_EFFORT
    };
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if effort == 0.0 {
        out.push('0');
    } else {
        out.push_str(&effort.to_string());
    }
    out.push_str(INKLING2_END_MESSAGE);
}

/// Formats chat turns with the Inkling 2 template (`chat_template.jinja` of
/// `thinkingmachines/Inkling-2-Mini`, which the ggml-org and unsloth GGUFs embed unchanged).
///
/// Every turn is `<role token><|content_text|>text<|end_message|>` and assistant turns also
/// end with `<|content_model_end_sampling|>`. A system line `Thinking effort level: N` goes
/// in front of the first non-system message, or at the end when there is none.
///
/// The template has no generation prompt. The model writes its own `<|message_model|>`
/// header, so `add_generation_prompt` changes nothing. `include_bos_token` is also ignored
/// because the model has no BOS token. `enable_thinking = true` gives the template default
/// effort of 0.9 and `false` gives 0, the template's `none` level. Use
/// [`format_inkling2_chat_with_effort`] for any other level.
pub fn format_inkling2_chat(messages: &[ChatMessage], opts: ChatFormatOptions) -> String {
    let effort = if opts.enable_thinking {
        INKLING2_DEFAULT_REASONING_EFFORT
    } else {
        0.0
    };
    format_inkling2_chat_with_effort(messages, effort)
}

/// Inkling 2 chat formatting with an explicit reasoning effort in `0.0..=0.99`. Values outside
/// that range are clamped (the Jinja template raises an error for them).
pub fn format_inkling2_chat_with_effort(messages: &[ChatMessage], effort: f32) -> String {
    let mut out = String::new();
    let mut effort_emitted = false;
    for msg in messages {
        let is_system = matches!(msg.role, ChatRole::System | ChatRole::Developer);
        if !effort_emitted && !is_system {
            push_inkling2_effort(&mut out, effort);
            effort_emitted = true;
        }
        let is_assistant = matches!(msg.role, ChatRole::Assistant | ChatRole::Model);
        out.push_str(msg.role.inkling2_role_token());
        out.push_str("<|content_text|>");
        if is_assistant {
            out.push_str(&strip_inkling2_thinking(&msg.content));
        } else {
            out.push_str(&msg.content);
        }
        out.push_str(INKLING2_END_MESSAGE);
        if is_assistant {
            out.push_str(INKLING2_END_SAMPLING);
        }
    }
    if !effort_emitted {
        push_inkling2_effort(&mut out, effort);
    }
    out
}

/// Splits raw Inkling 2 assistant output into `(reasoning, content)`.
///
/// The model writes a list of blocks, each `<|message_model|>NAME?<|content_KIND|>body<|end_message|>`,
/// and ends with `<|content_model_end_sampling|>`. Thinking bodies go to `reasoning`. Text,
/// tool error and tool text bodies go to `content`. Tool call JSON blocks are dropped. Bodies
/// are joined without a separator and are not trimmed, like the `response_template` in
/// `tokenizer_config.json`. A block cut off by the token limit keeps what it has. Text with
/// no block markers (decoded without special tokens) comes back unchanged as content.
pub fn split_inkling2_response(raw: &str) -> (String, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut rest = raw;
    loop {
        let mut next: Option<(usize, &str)> = None;
        for marker in INKLING2_CONTENT_KINDS
            .iter()
            .copied()
            .chain([INKLING2_CONTENT_THINKING, INKLING2_CONTENT_TOOL_JSON])
        {
            if let Some(pos) = rest.find(marker) {
                if next.is_none_or(|(best, _)| pos < best) {
                    next = Some((pos, marker));
                }
            }
        }
        let Some((pos, marker)) = next else {
            push_inkling2_outside_text(&mut content, rest);
            break;
        };
        push_inkling2_outside_text(&mut content, &rest[..pos]);
        let after = &rest[pos + marker.len()..];
        let (body, tail) = match (after.find(INKLING2_END_MESSAGE), after.find(INKLING2_END_SAMPLING)) {
            (Some(e), Some(s)) if s < e => (&after[..s], &after[s..]),
            (Some(e), _) => (&after[..e], &after[e + INKLING2_END_MESSAGE.len()..]),
            (None, Some(s)) => (&after[..s], &after[s..]),
            (None, None) => (after, ""),
        };
        if marker == INKLING2_CONTENT_THINKING {
            reasoning.push_str(body);
        } else if marker != INKLING2_CONTENT_TOOL_JSON {
            content.push_str(body);
        }
        rest = tail;
    }
    (reasoning, content)
}

/// Text between blocks is only block headers and end markers. Anything else is kept.
fn push_inkling2_outside_text(content: &mut String, outside: &str) {
    let visible = match outside.find(INKLING2_MODEL_HEADER) {
        Some(pos) => &outside[..pos],
        None => outside,
    };
    for part in visible.split(INKLING2_END_SAMPLING) {
        for piece in part.split(INKLING2_END_MESSAGE) {
            content.push_str(piece);
        }
    }
}

/// Removes thinking blocks and block markers from raw Inkling 2 assistant output and returns
/// the visible content. See [`split_inkling2_response`].
pub fn strip_inkling2_thinking(text: &str) -> String {
    split_inkling2_response(text).1
}
