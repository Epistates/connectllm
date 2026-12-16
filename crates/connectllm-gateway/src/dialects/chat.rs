//! OpenAI Chat Completions (`/v1/chat/completions`): request parsing, the completion object
//! and the completion chunks.

use super::content::{openai_content, openai_tool_output, required_str};
use super::responses::parse_verbosity;
use super::{
    IngressDialect, ParsedIngressRequest, ReasoningFlattener, drop_opaque, parse_effort,
    parse_openai_response_format, random_id, sse_data, str_field, unix_now,
};
use connectllm_core::{
    BuiltinTool, ChatRequest, ChatResponse, ContentBlock, FinishReason, Message, ReasoningConfig,
    Role, StreamEvent, ToolChoice, ToolDefinition, Usage,
};
use serde_json::{Value, json};
use std::collections::HashMap;

#[cfg(test)]
pub(crate) fn parse_openai_chat(body: &[u8]) -> Result<ParsedIngressRequest, String> {
    let val: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid OpenAI Chat JSON: {e}"))?;
    openai_chat_value(&val)
}

pub(crate) fn openai_chat_value(val: &Value) -> Result<ParsedIngressRequest, String> {
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .ok_or("OpenAI Chat payload missing `model`")?
        .to_string();
    let stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let msg_arr = val
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("OpenAI Chat payload missing `messages`")?;
    let mut messages = Vec::with_capacity(msg_arr.len());

    for (n, m) in msg_arr.iter().enumerate() {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("system") => Role::System,
            Some("developer") => Role::Developer,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            Some("user") | None => Role::User,
            Some(other) => return Err(format!("messages[{n}]: unsupported role `{other}`")),
        };
        if role == Role::Tool {
            let call_id = required_str(m, "tool_call_id", "tool message")?;
            let content =
                openai_tool_output(m.get("content")).map_err(|e| format!("messages[{n}]: {e}"))?;
            messages.push(Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: call_id.to_string(),
                    is_error: false,
                    content,
                    cache_control: None,
                }],
            ));
            continue;
        }
        let mut blocks =
            openai_content(m.get("content")).map_err(|e| format!("messages[{n}]: {e}"))?;
        // An assistant turn's refusal is part of what the model said.
        if let Some(refusal) = m.get("refusal").and_then(Value::as_str) {
            blocks.push(ContentBlock::text(refusal));
        }
        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let f = tc.get("function").unwrap_or(&Value::Null);
                let name = f
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input = f
                    .get("arguments")
                    .and_then(Value::as_str)
                    .ok_or("missing tool argument string")
                    .and_then(|s| {
                        serde_json::from_str(s).map_err(|_| "invalid tool argument JSON")
                    })?;
                blocks.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    provider_item_id: None,
                    extra: Default::default(),
                });
            }
        }
        let mut message = Message::new(role, blocks);
        message.name = str_field(m, "name");
        messages.push(message);
    }

    let mut req = ChatRequest::new(model, messages);
    req.max_output_tokens = val
        .get("max_completion_tokens")
        .or_else(|| val.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "token limit out of range")?;
    req.temperature = val
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    req.top_p = val.get("top_p").and_then(Value::as_f64).map(|f| f as f32);
    req.cache_affinity_key = str_field(val, "prompt_cache_key");
    req.prompt_cache_retention = str_field(val, "prompt_cache_retention");
    req.verbosity = parse_verbosity(val.get("verbosity"))?;
    req.store = val.get("store").and_then(Value::as_bool);
    req.parallel_tool_calls = val.get("parallel_tool_calls").and_then(Value::as_bool);
    req.service_tier = str_field(val, "service_tier");
    // `user` is the deprecated predecessor of `safety_identifier`.
    req.safety_identifier = str_field(val, "safety_identifier").or_else(|| str_field(val, "user"));
    if let Some(fmt) = val.get("response_format") {
        req.response_format = parse_openai_response_format(fmt);
    }
    if val
        .get("logprobs")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let top = u8::try_from(val.get("top_logprobs").and_then(Value::as_u64).unwrap_or(1))
            .map_err(|_| "top_logprobs out of range")?;
        req = req.with_logprobs(top);
    }
    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for t in tools {
            match (t.get("type").and_then(Value::as_str), t.get("function")) {
                (Some("function") | None, Some(f)) => {
                    let mut tool = ToolDefinition::new(
                        required_str(f, "name", "function tool")?,
                        f.get("parameters")
                            .cloned()
                            .unwrap_or(json!({"type":"object"})),
                    );
                    tool.description = str_field(f, "description");
                    tool.strict = f.get("strict").and_then(Value::as_bool).unwrap_or(false);
                    req.tools.push(tool);
                }
                // Custom (free-form) tools: only a Chat Completions upstream can run them.
                (Some(_), _) => req.builtin_tools.push(BuiltinTool::Provider {
                    provider: IngressDialect::OpenAiChat.opaque_protocol().into(),
                    spec: t.clone(),
                }),
                _ => return Err("tool is missing its `type`".into()),
            }
        }
    }
    if let Some(tc) = val.get("tool_choice") {
        req.tool_choice = match tc {
            Value::String(s) => match s.as_str() {
                "auto" => Some(ToolChoice::Auto),
                "none" => Some(ToolChoice::None),
                "required" => Some(ToolChoice::Required),
                other => return Err(format!("unsupported tool_choice `{other}`")),
            },
            Value::Object(_) => tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(|n| ToolChoice::Named { name: n.into() }),
            _ => None,
        };
    }
    match val.get("stop") {
        Some(Value::String(s)) => req.stop_sequences.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    req.stop_sequences.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    if let Some(eff) = val
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(parse_effort)
    {
        req.reasoning = Some({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(eff);
            reasoning.include_thoughts = Some(true);
            reasoning
        });
    }

    Ok(ParsedIngressRequest::new(
        req,
        stream,
        IngressDialect::OpenAiChat,
    ))
}

fn openai_chat_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::ContentFilter | FinishReason::Refusal => "content_filter",
        _ => "stop",
    }
}

/// The Chat Completions `usage` object, with cache reads and writes in
/// `prompt_tokens_details`.
pub(super) fn chat_usage(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens(),
        "prompt_tokens_details": {
            "cached_tokens": usage.cached_input_tokens.unwrap_or(0),
            "cache_write_tokens": usage.cache_write_tokens.unwrap_or(0),
        },
        "completion_tokens_details": {
            "reasoning_tokens": usage.reasoning_tokens.unwrap_or(0)
        }
    })
}

fn completion_id(provider_id: Option<&str>) -> String {
    provider_id
        .filter(|id| id.starts_with("chatcmpl"))
        .map_or_else(|| random_id("chatcmpl-"), str::to_string)
}

pub(super) fn render_openai_chat(resp: &ChatResponse) -> Value {
    let finish = openai_chat_finish_reason(resp.finish_reason);
    let tool_calls: Vec<Value> = resp
        .tool_uses()
        .into_iter()
        .map(|(id, name, input)| {
            json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": connectllm_engine::protocols::tool_arguments_string(input),
                }
            })
        })
        .collect();
    for block in &resp.message.content {
        if let ContentBlock::Opaque { provider, .. } = block {
            drop_opaque(provider, IngressDialect::OpenAiChat);
        }
    }
    let text = resp.text();
    let mut msg = json!({
        "role": "assistant",
        "content": if text.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(text) },
    });
    if let Some(reasoning) = resp.reasoning_text() {
        msg["reasoning_content"] = Value::String(reasoning);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
    }
    json!({
        "id": completion_id(resp.meta.provider_response_id.as_deref()),
        "object": "chat.completion",
        "created": unix_now(),
        "model": resp.meta.resolved_model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish,
        }],
        "usage": chat_usage(&resp.usage),
    })
}

/// Streaming state for one Chat Completions stream: the chunk id, the 0-based index each
/// tool call gets in `delta.tool_calls`, and whether any text was sent.
///
/// The first chunk opens the message with `content: null`, so a reply with only tool calls
/// accumulates to `content: null` as in the unary completion; a reply with neither text nor
/// tool calls gets an empty `content` before its final chunk, as the unary one has.
pub(super) struct ChatSse {
    id: String,
    created: u64,
    model: String,
    tool_indices: HashMap<usize, usize>,
    sent_text: bool,
    reasoning: ReasoningFlattener,
}

impl ChatSse {
    pub(super) fn new(id: Option<String>) -> Self {
        Self {
            id: id.unwrap_or_else(|| random_id("chatcmpl-")),
            created: unix_now(),
            model: String::new(),
            tool_indices: HashMap::new(),
            sent_text: false,
            reasoning: ReasoningFlattener::default(),
        }
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> String {
        sse_data(&self.chunk_value(delta, finish_reason))
    }

    fn chunk_value(&self, delta: Value, finish_reason: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]
        })
    }

    fn tool_index(&mut self, block_index: usize) -> usize {
        let next = self.tool_indices.len();
        *self.tool_indices.entry(block_index).or_insert(next)
    }

    pub(super) fn render(&mut self, ev: &StreamEvent) -> Vec<String> {
        match ev {
            StreamEvent::MessageStart { model, .. } => {
                self.model.clone_from(model);
                vec![self.chunk(json!({ "role": "assistant", "content": null }), None)]
            }
            StreamEvent::ReasoningDelta {
                block_index,
                text_delta,
                summary_delta,
                summary_index,
            } => {
                let txt = self.reasoning.text(
                    *block_index,
                    text_delta.as_deref(),
                    summary_delta.as_deref(),
                    *summary_index,
                );
                if txt.is_empty() {
                    return Vec::new();
                }
                vec![self.chunk(json!({ "reasoning_content": txt }), None)]
            }
            StreamEvent::TextDelta { text, .. } => {
                self.sent_text = true;
                vec![self.chunk(json!({ "content": text }), None)]
            }
            StreamEvent::ToolUseStart {
                block_index,
                id,
                name,
                ..
            } => {
                let idx = self.tool_index(*block_index);
                vec![self.chunk(
                    json!({
                        "tool_calls": [{
                            "index": idx,
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": "" }
                        }]
                    }),
                    None,
                )]
            }
            StreamEvent::ToolUseInputDelta {
                block_index,
                partial_json,
            } => {
                let idx = self.tool_index(*block_index);
                vec![self.chunk(
                    json!({
                        "tool_calls": [{
                            "index": idx,
                            "function": { "arguments": partial_json }
                        }]
                    }),
                    None,
                )]
            }
            StreamEvent::OpaqueBlock { provider, .. } => {
                drop_opaque(provider, IngressDialect::OpenAiChat);
                Vec::new()
            }
            StreamEvent::MessageEnd {
                finish_reason,
                usage,
                meta,
            } => {
                if !meta.resolved_model.is_empty() {
                    self.model.clone_from(&meta.resolved_model);
                }
                let mut frames = Vec::new();
                if !self.sent_text && self.tool_indices.is_empty() {
                    frames.push(self.chunk(json!({ "content": "" }), None));
                }
                let mut last =
                    self.chunk_value(json!({}), Some(openai_chat_finish_reason(*finish_reason)));
                last["usage"] = chat_usage(usage);
                frames.extend([sse_data(&last), "data: [DONE]\n\n".to_string()]);
                frames
            }
            _ => Vec::new(),
        }
    }
}
