//! Ingress dialects: each API's request parser, unary response renderer and SSE renderer,
//! translating to and from the engine's IR.
//!
//! Requests: every field the IR can carry is mapped; input the IR cannot carry is rejected
//! with a 400 rather than dropped, except provider-native items (server tool calls, MCP items),
//! which become [`ContentBlock::Opaque`](connectllm_core::ContentBlock::Opaque) blocks the
//! engine replays to an upstream of the same protocol.
//!
//! Responses: the unary renderers and the SSE renderers produce the same objects, so the
//! official SDKs' stream accumulators rebuild exactly the unary response (see
//! `src/tests/dialect_sdk_shapes.rs`).

mod anthropic;
mod chat;
mod content;
pub(crate) mod envelope;
mod gemini;
mod responses;

pub(crate) use anthropic::anthropic_messages_value;
#[cfg(test)]
pub(crate) use anthropic::parse_anthropic_messages;
pub(crate) use chat::openai_chat_value;
#[cfg(test)]
pub(crate) use chat::parse_openai_chat;
pub(crate) use gemini::gemini_generate_value;
#[cfg(test)]
pub(crate) use gemini::parse_gemini_generate;
pub(crate) use responses::open_responses_value;
#[cfg(test)]
pub(crate) use responses::parse_open_responses;

use crate::error::GatewayError;
use connectllm_core::{
    CacheControl, ChatRequest, ChatResponse, ReasoningEffort, ResponseFormat, StreamEvent,
    ToolChoice, WireProtocol,
};
use serde_json::{Value, json};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IngressDialect {
    OpenResponses,
    OpenAiChat,
    AnthropicMessages,
    GeminiGenerate,
}

impl IngressDialect {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::OpenResponses => "open_responses",
            Self::OpenAiChat => "openai_chat",
            Self::AnthropicMessages => "anthropic_messages",
            Self::GeminiGenerate => "gemini_generate",
        }
    }

    pub(crate) fn wire_protocol(self) -> WireProtocol {
        match self {
            Self::OpenResponses => WireProtocol::OpenResponses,
            Self::OpenAiChat => WireProtocol::OpenAiChat,
            Self::AnthropicMessages => WireProtocol::AnthropicMessages,
            Self::GeminiGenerate => WireProtocol::GeminiGenerate,
        }
    }

    /// The protocol name opaque blocks and tokens from this dialect's API carry (see
    /// [`OpaqueToken::protocol`](connectllm_core::OpaqueToken::protocol)).
    pub(crate) fn opaque_protocol(self) -> &'static str {
        match self {
            Self::OpenResponses => "open_responses",
            Self::OpenAiChat => "openai_chat",
            Self::AnthropicMessages => "anthropic",
            Self::GeminiGenerate => "gemini",
        }
    }
}

pub(crate) struct ParsedIngressRequest {
    pub request: ChatRequest,
    pub stream: bool,
    pub dialect: IngressDialect,
    /// Set when the request holds input only the upstream that issued it can resolve, such as
    /// a Responses `item_reference`: the reason it cannot be translated. Such a request is
    /// served only by native pass-through.
    pub native_only: Option<String>,
}

impl ParsedIngressRequest {
    fn new(request: ChatRequest, stream: bool, dialect: IngressDialect) -> Self {
        Self {
            request,
            stream,
            dialect,
            native_only: None,
        }
    }
}

pub(super) fn parse_openai_response_format(fmt: &Value) -> Option<ResponseFormat> {
    match fmt.get("type").and_then(Value::as_str) {
        Some("json_object") => Some(ResponseFormat::JsonObject),
        Some("json_schema") => {
            let js = fmt.get("json_schema").unwrap_or(fmt);
            Some(ResponseFormat::JsonSchema {
                name: js
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("output")
                    .into(),
                description: js
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                schema: js
                    .get("schema")
                    .cloned()
                    .unwrap_or(json!({"type":"object"})),
                strict: js.get("strict").and_then(Value::as_bool).unwrap_or(true),
            })
        }
        _ => None,
    }
}

/// A wire effort name, such as OpenAI's `minimal` or `xhigh`.
pub(super) fn parse_effort(raw: &str) -> Option<ReasoningEffort> {
    raw.parse().ok()
}

pub(super) fn parse_cache_control(val: Option<&Value>) -> Option<CacheControl> {
    let v = val?;
    match v.get("ttl").and_then(Value::as_str) {
        Some("1h") => Some(CacheControl::ephemeral_1h()),
        _ => Some(CacheControl::ephemeral_5m()),
    }
}

/// A string field as an owned string.
pub(super) fn str_field(val: &Value, field: &str) -> Option<String> {
    val.get(field).and_then(Value::as_str).map(str::to_string)
}

/// Lets the model call only the function tools named in `allowed`: keeps just those tools and
/// sets the tool choice to call one of them when `required`, else to let the model decide.
///
/// This is the IR form of Gemini `ANY` with `allowedFunctionNames` and the Responses
/// `allowed_tools` choice. One name with `required` forces that tool by name.
pub(super) fn restrict_tools(req: &mut ChatRequest, allowed: &[String], required: bool) {
    req.tools.retain(|tool| allowed.contains(&tool.name));
    req.tool_choice = Some(match (required, allowed) {
        (true, [only]) => ToolChoice::Named { name: only.clone() },
        (true, _) => ToolChoice::Required,
        (false, _) => ToolChoice::Auto,
    });
}

pub(crate) fn render_response(dialect: IngressDialect, resp: &ChatResponse) -> Value {
    match dialect {
        IngressDialect::OpenResponses => responses::render_open_responses(resp),
        IngressDialect::OpenAiChat => chat::render_openai_chat(resp),
        IngressDialect::AnthropicMessages => anthropic::render_anthropic_messages(resp),
        IngressDialect::GeminiGenerate => gemini::render_gemini_generate(resp),
    }
}

/// A random id: `prefix` then 24 lowercase hex digits.
pub(super) fn random_id(prefix: &str) -> String {
    use aws_lc_rs::rand::{SecureRandom, SystemRandom};
    use std::fmt::Write as _;
    let mut bytes = [0u8; 12];
    if SystemRandom::new().fill(&mut bytes).is_err() {
        // Ids only need to be unique, so fall back to the clock and a counter.
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        bytes[..8].copy_from_slice(&nanos.to_le_bytes());
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        bytes[8..].copy_from_slice(&n.to_le_bytes());
    }
    let mut id = String::with_capacity(prefix.len() + 24);
    id.push_str(prefix);
    for b in bytes {
        let _ = write!(id, "{b:02x}");
    }
    id
}

/// Seconds since the Unix epoch.
pub(super) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Logs a provider-native block that the client's dialect cannot represent and drops it.
pub(super) fn drop_opaque(provider: &str, dialect: IngressDialect) {
    tracing::warn!(
        provider,
        dialect = dialect.as_str(),
        "dropped a provider-native block the client's API cannot represent"
    );
}

/// Turns streamed reasoning into one text for dialects without summary parts (Chat
/// Completions, Anthropic, Gemini). Puts [`ReasoningBlock::SUMMARY_PART_SEPARATOR`] where a new
/// summary part starts, so the streamed text reads as [`ReasoningBlock::summary_text`] does in
/// a unary response.
///
/// [`ReasoningBlock::SUMMARY_PART_SEPARATOR`]: connectllm_core::ReasoningBlock::SUMMARY_PART_SEPARATOR
/// [`ReasoningBlock::summary_text`]: connectllm_core::ReasoningBlock::summary_text
#[derive(Default)]
pub(super) struct ReasoningFlattener {
    /// The engine block and summary part of the last summary text sent.
    last: Option<(usize, usize)>,
    /// The summary parts streamed so far, by engine block, for the envelope that carries them
    /// back to the provider.
    parts: std::collections::HashMap<usize, Vec<String>>,
}

impl ReasoningFlattener {
    /// The text to send for a `ReasoningDelta`, empty when there is none.
    pub(super) fn text(
        &mut self,
        block_index: usize,
        text_delta: Option<&str>,
        summary_delta: Option<&str>,
        summary_index: usize,
    ) -> String {
        if let Some(text) = text_delta {
            return text.to_string();
        }
        let Some(delta) = summary_delta else {
            return String::new();
        };
        let parts = self.parts.entry(block_index).or_default();
        if parts.len() <= summary_index {
            parts.resize(summary_index + 1, String::new());
        }
        parts[summary_index].push_str(delta);
        if delta.is_empty() {
            return String::new();
        }
        let new_part = matches!(
            self.last,
            Some((block, part)) if block == block_index && part != summary_index
        );
        self.last = Some((block_index, summary_index));
        if new_part {
            format!(
                "{}{delta}",
                connectllm_core::ReasoningBlock::SUMMARY_PART_SEPARATOR
            )
        } else {
            delta.to_string()
        }
    }

    /// The summary parts streamed so far for engine block `block_index`.
    pub(super) fn summary(&self, block_index: usize) -> &[String] {
        self.parts.get(&block_index).map_or(&[], Vec::as_slice)
    }
}

/// A tool call whose arguments are complete.
pub(super) struct BufferedTool {
    /// The call's `block_index` in the engine's stream.
    pub source: usize,
    pub id: String,
    pub name: String,
    /// The arguments, always a JSON object.
    pub args: Value,
    /// The arguments exactly as streamed.
    pub raw_args: String,
}

struct PendingTool {
    source: usize,
    ended: bool,
    id: String,
    name: String,
    args: String,
}

/// Buffers streamed tool calls until their arguments are complete, for dialects that must
/// send each call whole and in start order (Gemini parts, Anthropic blocks with contiguous
/// indexes). Parallel calls whose deltas interleave come out one after another.
#[derive(Default)]
pub(super) struct ToolBuffer {
    pending: VecDeque<PendingTool>,
    buffered_bytes: usize,
}

impl ToolBuffer {
    const MAX_BYTES: usize = 8 * 1024 * 1024;
    const MAX_CALLS: usize = 128;

    pub(super) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Feeds a tool event. Returns the calls now complete, in start order, or `None` when the
    /// sequence is impossible (a delta or end for a call never started, arguments that are not
    /// a JSON object) or exceeds the buffer limits.
    pub(super) fn push(&mut self, ev: &StreamEvent) -> Option<Vec<BufferedTool>> {
        let mut done = Vec::new();
        match ev {
            StreamEvent::ToolUseStart {
                block_index,
                id,
                name,
                ..
            } => {
                if self.pending.len() >= Self::MAX_CALLS
                    || self.pending.iter().any(|t| t.source == *block_index)
                {
                    return None;
                }
                self.buffered_bytes += id.len() + name.len();
                if self.buffered_bytes > Self::MAX_BYTES {
                    return None;
                }
                self.pending.push_back(PendingTool {
                    source: *block_index,
                    ended: false,
                    id: id.clone(),
                    name: name.clone(),
                    args: String::new(),
                });
            }
            StreamEvent::ToolUseInputDelta {
                block_index,
                partial_json,
            } => {
                self.buffered_bytes += partial_json.len();
                if self.buffered_bytes > Self::MAX_BYTES {
                    return None;
                }
                self.pending
                    .iter_mut()
                    .find(|t| t.source == *block_index && !t.ended)?
                    .args
                    .push_str(partial_json);
            }
            StreamEvent::ToolUseEnd { block_index } => {
                self.pending
                    .iter_mut()
                    .find(|t| t.source == *block_index && !t.ended)?
                    .ended = true;
                while self.pending.front().is_some_and(|t| t.ended) {
                    let tool = self.pending.pop_front()?;
                    self.buffered_bytes -= tool.id.len() + tool.name.len() + tool.args.len();
                    let args: Value = if tool.args.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&tool.args).ok()?
                    };
                    if !args.is_object() {
                        return None;
                    }
                    done.push(BufferedTool {
                        source: tool.source,
                        id: tool.id,
                        name: tool.name,
                        args,
                        raw_args: tool.args,
                    });
                }
            }
            _ => return None,
        }
        Some(done)
    }
}

enum Renderer {
    Responses(Box<responses::ResponsesSse>),
    Chat(chat::ChatSse),
    Anthropic(Box<anthropic::AnthropicSse>),
    Gemini(gemini::GeminiSse),
}

/// Stateful per-stream SSE renderer that turns engine events into the client dialect's
/// stream: Responses output items with sequence numbers, Chat completion chunks with 0-based
/// tool indexes, Anthropic content blocks with contiguous indexes, and Gemini chunks whose
/// thought signatures sit on the parts they belong to.
pub(crate) struct SseDialectRenderer {
    dialect: IngressDialect,
    renderer: Renderer,
    failed: bool,
}

impl SseDialectRenderer {
    pub(crate) fn new(dialect: IngressDialect) -> Self {
        Self::with_id(dialect, None)
    }

    /// A renderer whose response id is `id` (generated when `None`), for tests that compare a
    /// stream with the unary rendering of the same response.
    pub(crate) fn with_id(dialect: IngressDialect, id: Option<String>) -> Self {
        let renderer = match dialect {
            IngressDialect::OpenResponses => {
                Renderer::Responses(Box::new(responses::ResponsesSse::new(id)))
            }
            IngressDialect::OpenAiChat => Renderer::Chat(chat::ChatSse::new(id)),
            IngressDialect::AnthropicMessages => {
                Renderer::Anthropic(Box::new(anthropic::AnthropicSse::new(id)))
            }
            IngressDialect::GeminiGenerate => Renderer::Gemini(gemini::GeminiSse::default()),
        };
        Self {
            dialect,
            renderer,
            failed: false,
        }
    }

    pub(crate) fn render(&mut self, ev: &StreamEvent) -> Vec<String> {
        if self.failed {
            return Vec::new();
        }
        let frames = match &mut self.renderer {
            Renderer::Responses(r) => r.render(ev),
            Renderer::Chat(r) => Some(r.render(ev)),
            Renderer::Anthropic(r) => r.render(ev),
            Renderer::Gemini(r) => r.render(ev),
        };
        frames.unwrap_or_else(|| {
            self.render_error(&GatewayError::UpstreamProtocol(
                "invalid or oversized upstream tool call sequence".into(),
            ))
        })
    }

    /// Ends the stream with `err` in the dialect's stream error shape; nothing renders after
    /// it.
    pub(crate) fn render_error(&mut self, err: &GatewayError) -> Vec<String> {
        if self.failed {
            return Vec::new();
        }
        self.failed = true;
        match &mut self.renderer {
            Renderer::Responses(r) => r.error(err),
            _ => vec![format!(
                "event: error\ndata: {}\n\n",
                err.shape().body(self.dialect.into())
            )],
        }
    }

    pub(crate) fn failed(&self) -> bool {
        self.failed
    }
}

/// Ends a native (pass-through) stream the gateway relays byte for byte when it must stop
/// it mid-stream (upstream transport error, idle timeout, shutdown, or an upstream that closed
/// before its terminal event), with the same terminal frames a translated stream gets.
///
/// For Responses that is an `error` event and `response.failed`, numbered after the last
/// upstream event and carrying the response id, model and output items seen so far, so an SDK
/// accumulator ends on a failed response instead of an unknown event. The other APIs end with
/// an `error` event in their error shape, as translated streams do.
pub(crate) struct NativeStreamTail {
    dialect: IngressDialect,
    responses: Option<Box<responses::ResponsesSse>>,
}

impl NativeStreamTail {
    pub(crate) fn new(dialect: IngressDialect) -> Self {
        let responses = (dialect == IngressDialect::OpenResponses)
            .then(|| Box::new(responses::ResponsesSse::new(None)));
        Self { dialect, responses }
    }

    /// Notes one upstream event (its JSON data) as it is relayed.
    pub(crate) fn observe(&mut self, event: &Value) {
        if let Some(r) = &mut self.responses {
            r.observe_native(event);
        }
    }

    /// The frames that end the stream with `err`.
    pub(crate) fn render_error(&mut self, err: &GatewayError) -> Vec<String> {
        match &mut self.responses {
            Some(r) => r.error(err),
            None => vec![format!(
                "event: error\ndata: {}\n\n",
                err.shape().body(self.dialect.into())
            )],
        }
    }
}

pub(super) fn sse_data(val: &Value) -> String {
    format!(
        "data: {}\n\n",
        serde_json::to_string(val).unwrap_or_default()
    )
}

pub(super) fn sse_named(event: &str, val: &Value) -> String {
    format!(
        "event: {event}\ndata: {}\n\n",
        serde_json::to_string(val).unwrap_or_default()
    )
}
