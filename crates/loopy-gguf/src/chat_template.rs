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
