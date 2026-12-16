//! Gemini `generateContent` and `streamGenerateContent`: request parsing, the response and
//! the response chunks.
//!
//! Thought signatures follow the engine's Gemini codec in both directions. On ingress a
//! signature on a `functionCall` or text part becomes a signature-only
//! [`ReasoningBlock`](connectllm_core::ReasoningBlock) just before the block for that part, and
//! a signed thought part keeps its signature on its reasoning block. On egress a signature-only
//! reasoning block puts its signature back on the next part, so the signature lands on the
//! part it came from rather than on a separate thought part.

use super::content::{decode_base64, media_kind, string_list};
use super::{
    IngressDialect, ParsedIngressRequest, ReasoningFlattener, ToolBuffer, drop_opaque, envelope,
    parse_effort, restrict_tools, sse_data, str_field,
};
use connectllm_core::{
    BuiltinTool, ChatRequest, ChatResponse, ContentBlock, FinishReason, MediaSource, Message,
    OpaqueToken, ReasoningBlock, ReasoningConfig, ReasoningEffort, ResponseFormat, Role,
    StreamEvent, ToolChoice, ToolDefinition, ToolResultContent, Usage,
};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};

/// The protocol name of Gemini opaque parts and thought signatures.
const PROTOCOL: &str = "gemini";

#[cfg(test)]
pub(crate) fn parse_gemini_generate(
    model: &str,
    stream: bool,
    body: &[u8],
) -> Result<ParsedIngressRequest, String> {
    let val: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid Gemini JSON: {e}"))?;
    gemini_generate_value(model, stream, &val)
}

/// The reasoning state in a `thoughtSignature`: a Gemini thought signature, or another
/// provider's state the gateway sent in an envelope, with whether its block was redacted.
fn thought_signature(raw: &str) -> (OpaqueToken, envelope::Wrapped) {
    let (token, wrapped) = envelope::parse(PROTOCOL, raw);
    (token, wrapped.unwrap_or_default())
}

fn signature_only((sig, wrapped): (OpaqueToken, envelope::Wrapped)) -> ContentBlock {
    ContentBlock::Reasoning({
        let mut block = ReasoningBlock::default();
        block.signature = Some(sig);
        block.redacted = wrapped.redacted;
        envelope::restore_summary(&mut block, wrapped.summary);
        block
    })
}

/// An id for a call that has none: unique within the request and valid for every provider
/// (letters, digits, `_` and `-`).
fn call_id(name: &str, content: usize, n: usize) -> String {
    let name: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("call_{name}_{content}_{n}")
}

/// An `inlineData` or `fileData` part as a media block.
fn media_part(p: &Value) -> Result<Option<ContentBlock>, String> {
    let (mime, source) = if let Some(inline) = p.get("inlineData") {
        let mime = inline
            .get("mimeType")
            .and_then(Value::as_str)
            .unwrap_or("application/octet-stream");
        let data = inline
            .get("data")
            .and_then(Value::as_str)
            .ok_or("inlineData is missing `data`")?;
        (
            mime,
            MediaSource::Bytes {
                mime_type: mime.to_string(),
                data: decode_base64(data, "inlineData")?,
            },
        )
    } else if let Some(file) = p.get("fileData") {
        let mime = file
            .get("mimeType")
            .and_then(Value::as_str)
            .unwrap_or("application/octet-stream");
        let uri = file
            .get("fileUri")
            .and_then(Value::as_str)
            .ok_or("fileData is missing `fileUri`")?;
        (
            mime,
            MediaSource::Url {
                url: uri.to_string(),
                mime_type: Some(mime.to_string()),
            },
        )
    } else {
        return Ok(None);
    };
    Ok(Some(ContentBlock::Media {
        extra: Default::default(),
        kind: media_kind(mime),
        source,
        detail: None,
        cache_control: None,
    }))
}

pub(crate) fn gemini_generate_value(
    model: &str,
    stream: bool,
    val: &Value,
) -> Result<ParsedIngressRequest, String> {
    let mut messages = Vec::new();

    if let Some(parts) = val
        .get("systemInstruction")
        .and_then(|s| s.get("parts"))
        .and_then(Value::as_array)
    {
        let text = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        if !text.is_empty() {
            messages.push(Message::system(text));
        }
    }

    let contents = val
        .get("contents")
        .and_then(Value::as_array)
        .ok_or("Gemini payload missing `contents`")?;
    // Ids of the latest model turn's calls by name, so responses without ids answer the calls
    // in order even when several calls share a function name.
    let mut open_calls: HashMap<String, VecDeque<String>> = HashMap::new();
    for (ci, c) in contents.iter().enumerate() {
        let role = match c.get("role").and_then(Value::as_str) {
            Some("model") => Role::Assistant,
            _ => Role::User,
        };
        if role == Role::Assistant {
            open_calls.clear();
        }
        let mut blocks = Vec::new();
        let mut results = Vec::new();
        let mut calls = 0;
        for p in c
            .get("parts")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            let sig = p
                .get("thoughtSignature")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(thought_signature);
            let thought = p.get("thought").and_then(Value::as_bool).unwrap_or(false);
            if let Some(fc) = p.get("functionCall") {
                blocks.extend(sig.map(signature_only));
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("functionCall is missing `name`")?
                    .to_string();
                calls += 1;
                let id = fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| call_id(&name, ci, calls), str::to_string);
                open_calls
                    .entry(name.clone())
                    .or_default()
                    .push_back(id.clone());
                blocks.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input: fc.get("args").cloned().unwrap_or(json!({})),
                    provider_item_id: None,
                    extra: Default::default(),
                });
            } else if let Some(fr) = p.get("functionResponse") {
                let name = fr.get("name").and_then(Value::as_str).unwrap_or_default();
                let by_order = open_calls.get_mut(name).and_then(VecDeque::pop_front);
                let id = fr
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or(by_order)
                    .unwrap_or_else(|| name.to_string());
                let mut content = vec![ToolResultContent::Json {
                    value: fr.get("response").cloned().unwrap_or(json!({})),
                }];
                for part in fr
                    .get("parts")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default()
                {
                    match media_part(part)? {
                        Some(ContentBlock::Media { kind, source, .. }) => {
                            content.push(ToolResultContent::Media {
                                extra: Default::default(),
                                kind,
                                source,
                            });
                        }
                        _ => {
                            return Err(
                                "functionResponse parts must be inlineData or fileData".into()
                            );
                        }
                    }
                }
                results.push(ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: id,
                    is_error: false,
                    content,
                    cache_control: None,
                });
            } else if thought {
                blocks.push(ContentBlock::Reasoning({
                    let mut block = ReasoningBlock::default();
                    block.text = str_field(p, "text");
                    if let Some((sig, wrapped)) = sig {
                        block.signature = Some(sig);
                        block.redacted = wrapped.redacted;
                        envelope::restore_summary(&mut block, wrapped.summary);
                    }
                    block
                }));
            } else if let Some(t) = p.get("text").and_then(Value::as_str) {
                blocks.extend(sig.map(signature_only));
                blocks.push(ContentBlock::text(t));
            } else if let Some(media) = media_part(p)? {
                blocks.extend(sig.map(signature_only));
                blocks.push(media);
            } else {
                // Executable code, code results and other parts the IR does not model; the
                // part keeps its own signature.
                blocks.push(ContentBlock::opaque(PROTOCOL, p.clone()));
            }
        }
        if !results.is_empty() {
            messages.push(Message::new(Role::Tool, results));
        }
        if !blocks.is_empty() {
            messages.push(Message::new(role, blocks));
        }
    }

    let mut req = ChatRequest::new(model.to_string(), messages);
    if let Some(gc) = val.get("generationConfig") {
        req.max_output_tokens = gc
            .get("maxOutputTokens")
            .and_then(Value::as_u64)
            .map(u32::try_from)
            .transpose()
            .map_err(|_| "token limit out of range")?;
        req.temperature = gc
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|f| f as f32);
        req.top_p = gc.get("topP").and_then(Value::as_f64).map(|f| f as f32);
        req.stop_sequences = string_list(gc.get("stopSequences"), "`stopSequences`")?;
        if let Some(tc) = gc.get("thinkingConfig") {
            // A budget of 0 turns thinking off; -1 asks for a dynamic budget.
            let raw_budget = tc.get("thinkingBudget").and_then(Value::as_i64);
            let budget = raw_budget
                .filter(|b| *b > 0)
                .map(u32::try_from)
                .transpose()
                .map_err(|_| "token limit out of range")?;
            let effort = tc
                .get("thinkingLevel")
                .and_then(Value::as_str)
                .and_then(parse_effort)
                .or((raw_budget == Some(0)).then_some(ReasoningEffort::None));
            let inc = tc.get("includeThoughts").and_then(Value::as_bool);
            if budget.is_some() || effort.is_some() || inc.is_some() {
                req.reasoning = Some({
                    let mut reasoning = ReasoningConfig::default();
                    reasoning.effort = effort;
                    reasoning.budget_tokens = budget;
                    reasoning.include_thoughts = inc;
                    reasoning
                });
            }
        }
        if let Some(schema) = gc
            .get("responseJsonSchema")
            .or_else(|| gc.get("responseSchema"))
        {
            req.response_format = Some(ResponseFormat::JsonSchema {
                name: "gemini_schema".into(),
                description: None,
                schema: schema.clone(),
                strict: true,
            });
        } else if gc.get("responseMimeType").and_then(Value::as_str) == Some("application/json") {
            req.response_format = Some(ResponseFormat::JsonObject);
        }
        if gc.get("responseLogprobs").and_then(Value::as_bool) == Some(true) {
            let top = gc.get("logprobs").and_then(Value::as_u64).unwrap_or(0);
            req = req.with_logprobs(u8::try_from(top).map_err(|_| "logprobs out of range")?);
        }
    }
    req.service_tier = str_field(val, "serviceTier").or_else(|| str_field(val, "service_tier"));
    req.store = val.get("store").and_then(Value::as_bool);
    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for group in tools {
            tool_group(group, &mut req)?;
        }
    }
    if let Some(fc_cfg) = val
        .get("toolConfig")
        .and_then(|tc| tc.get("functionCallingConfig"))
    {
        let allowed = string_list(fc_cfg.get("allowedFunctionNames"), "`allowedFunctionNames`")?;
        match fc_cfg.get("mode").and_then(Value::as_str) {
            Some("AUTO") => req.tool_choice = Some(ToolChoice::Auto),
            Some("NONE") => req.tool_choice = Some(ToolChoice::None),
            Some("ANY") if allowed.is_empty() => req.tool_choice = Some(ToolChoice::Required),
            Some("ANY") => restrict_tools(&mut req, &allowed, true),
            Some("VALIDATED") if !allowed.is_empty() => restrict_tools(&mut req, &allowed, false),
            Some("VALIDATED") => req.tool_choice = Some(ToolChoice::Auto),
            _ => {}
        }
    }

    let mut parsed = ParsedIngressRequest::new(req, stream, IngressDialect::GeminiGenerate);
    if val.get("cachedContent").is_some_and(Value::is_string) {
        parsed.native_only = Some("`cachedContent` names a cache stored on the upstream, so only native pass-through to a Gemini endpoint can serve it".into());
    }
    Ok(parsed)
}

/// One `tools` entry. Function declarations become tool definitions; Google Search, code
/// execution and URL context become [`BuiltinTool`]s when the IR carries their settings; any
/// other tool is passed through verbatim for a Gemini upstream.
fn tool_group(group: &Value, req: &mut ChatRequest) -> Result<(), String> {
    let Some(map) = group.as_object() else {
        return Err("each `tools` entry must be an object".into());
    };
    for (key, value) in map {
        let empty = value.as_object().is_some_and(Map::is_empty);
        match key.as_str() {
            "functionDeclarations" => {
                for d in value.as_array().map(Vec::as_slice).unwrap_or_default() {
                    let mut tool = ToolDefinition::new(
                        d.get("name")
                            .and_then(Value::as_str)
                            .ok_or("function declaration is missing `name`")?,
                        d.get("parametersJsonSchema")
                            .or_else(|| d.get("parameters"))
                            .cloned()
                            .unwrap_or(json!({"type":"object"})),
                    );
                    tool.description = str_field(d, "description");
                    req.tools.push(tool);
                }
            }
            "googleSearch" if empty => req.builtin_tools.push(BuiltinTool::web_search()),
            "codeExecution" if empty => req.builtin_tools.push(BuiltinTool::CodeExecution {}),
            "urlContext" if empty => req.builtin_tools.push(BuiltinTool::UrlContext {}),
            _ => req.builtin_tools.push(BuiltinTool::Provider {
                provider: PROTOCOL.into(),
                spec: json!({ key.clone(): value }),
            }),
        }
    }
    Ok(())
}

fn gemini_finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "MAX_TOKENS",
        FinishReason::ContentFilter | FinishReason::Refusal => "SAFETY",
        FinishReason::Error => "OTHER",
        _ => "STOP",
    }
}

fn usage_metadata(usage: &Usage) -> Value {
    let thoughts = usage.reasoning_tokens.unwrap_or(0);
    json!({
        "promptTokenCount": usage.input_tokens,
        "candidatesTokenCount": usage.output_tokens.saturating_sub(thoughts),
        "thoughtsTokenCount": thoughts,
        "cachedContentTokenCount": usage.cached_input_tokens.unwrap_or(0),
        "totalTokenCount": usage.total_tokens()
    })
}

/// The `thoughtSignature` for a reasoning block or signature event: a Gemini thought
/// signature as is, or another provider's reasoning state (with the block's summary parts) in
/// an envelope.
fn signature_value(
    sig: Option<&OpaqueToken>,
    redacted: bool,
    summary: &[String],
) -> Option<String> {
    let sig = sig?;
    if sig.protocol == PROTOCOL && redacted {
        return None;
    }
    envelope::render(PROTOCOL, sig, redacted, summary)
}

fn function_call_part(id: &str, name: &str, input: &Value) -> Value {
    let mut part = json!({"functionCall": {"name": name, "args": input}});
    if !id.is_empty() {
        part["functionCall"]["id"] = json!(id);
    }
    part
}

fn with_signature(mut part: Value, sig: Option<String>) -> Value {
    if let Some(sig) = sig {
        part["thoughtSignature"] = json!(sig);
    }
    part
}

/// The parts of a model turn, with each pending signature on the part after it.
#[derive(Default)]
struct PartWriter {
    parts: Vec<Value>,
    pending: Option<String>,
}

impl PartWriter {
    fn push(&mut self, part: Value) {
        let part = with_signature(part, self.pending.take());
        self.parts.push(part);
    }

    fn signature(&mut self, sig: &str) {
        if let Some(prev) = self.pending.replace(sig.to_string()) {
            self.parts
                .push(json!({"text": "", "thoughtSignature": prev}));
        }
    }

    /// A signature left at the end goes on the last text part when it has none (Gemini puts
    /// a turn's final signature on its last part), else on an empty text part.
    fn finish(mut self) -> Vec<Value> {
        if let Some(sig) = self.pending.take() {
            match self.parts.last_mut() {
                Some(last)
                    if last.get("text").is_some()
                        && last.get("thought").is_none()
                        && last.get("thoughtSignature").is_none() =>
                {
                    last["thoughtSignature"] = json!(sig);
                }
                _ => self
                    .parts
                    .push(json!({"text": "", "thoughtSignature": sig})),
            }
        }
        self.parts
    }
}

pub(super) fn render_gemini_generate(resp: &ChatResponse) -> Value {
    let mut writer = PartWriter::default();
    for block in &resp.message.content {
        match block {
            ContentBlock::Reasoning(rb) => {
                let text = rb
                    .text
                    .clone()
                    .or_else(|| rb.summary_text())
                    .filter(|t| !t.is_empty());
                match (
                    text,
                    signature_value(rb.signature.as_ref(), rb.redacted, &rb.summary),
                ) {
                    (Some(text), sig) => {
                        if let Some(prev) = writer.pending.take() {
                            writer
                                .parts
                                .push(json!({"text": "", "thoughtSignature": prev}));
                        }
                        let part = json!({"thought": true, "text": text});
                        writer.parts.push(with_signature(part, sig));
                    }
                    (None, Some(sig)) => writer.signature(&sig),
                    (None, None) => {}
                }
            }
            ContentBlock::Text { text, .. } => writer.push(json!({ "text": text })),
            ContentBlock::ToolUse {
                id, name, input, ..
            } => writer.push(function_call_part(id, name, input)),
            ContentBlock::Opaque { provider, item } if provider == PROTOCOL => {
                writer.parts.push(item.clone());
            }
            ContentBlock::Opaque { provider, .. } => {
                drop_opaque(provider, IngressDialect::GeminiGenerate);
            }
            _ => {}
        }
    }
    json!({
        "modelVersion": resp.meta.resolved_model,
        "candidates": [{
            "index": 0,
            "finishReason": gemini_finish_reason(resp.finish_reason),
            "content": { "role": "model", "parts": writer.finish() }
        }],
        "usageMetadata": usage_metadata(&resp.usage)
    })
}

/// Streaming state for one Gemini stream: buffered tool calls (a `functionCall` part is sent
/// whole), the signature waiting for the next part, and which engine blocks carried thought
/// text.
#[derive(Default)]
pub(super) struct GeminiSse {
    tools: ToolBuffer,
    pending: Option<String>,
    thought_blocks: HashSet<usize>,
    reasoning: ReasoningFlattener,
}

fn chunk(parts: Vec<Value>) -> String {
    sse_data(&json!({
        "candidates": [{ "index": 0, "content": { "role": "model", "parts": parts } }]
    }))
}

impl GeminiSse {
    fn part(&mut self, part: Value) -> String {
        chunk(vec![with_signature(part, self.pending.take())])
    }

    pub(super) fn render(&mut self, ev: &StreamEvent) -> Option<Vec<String>> {
        let mut frames = Vec::new();
        match ev {
            StreamEvent::ToolUseStart { .. }
            | StreamEvent::ToolUseInputDelta { .. }
            | StreamEvent::ToolUseEnd { .. } => {
                for tool in self.tools.push(ev)? {
                    frames.push(self.part(function_call_part(&tool.id, &tool.name, &tool.args)));
                }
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
                if !txt.is_empty() {
                    if let Some(prev) = self.pending.take() {
                        frames.push(chunk(vec![json!({"text": "", "thoughtSignature": prev})]));
                    }
                    self.thought_blocks.insert(*block_index);
                    frames.push(chunk(vec![json!({"thought": true, "text": txt})]));
                }
            }
            StreamEvent::ReasoningSignature {
                block_index,
                signature,
                redacted,
            } => {
                let summary = self.reasoning.summary(*block_index);
                if let Some(value) = signature_value(Some(signature), *redacted, summary) {
                    if self.thought_blocks.contains(block_index) {
                        // Closes the thought part it signs.
                        frames.push(chunk(vec![json!({
                            "thought": true,
                            "text": "",
                            "thoughtSignature": value,
                        })]));
                    } else if let Some(prev) = self.pending.replace(value) {
                        frames.push(chunk(vec![json!({"text": "", "thoughtSignature": prev})]));
                    }
                }
            }
            StreamEvent::TextDelta { text, .. } => {
                frames.push(self.part(json!({ "text": text })));
            }
            StreamEvent::OpaqueBlock { provider, item, .. } => {
                if provider == PROTOCOL {
                    frames.push(chunk(vec![item.clone()]));
                } else {
                    drop_opaque(provider, IngressDialect::GeminiGenerate);
                }
            }
            StreamEvent::MessageEnd {
                finish_reason,
                usage,
                meta,
            } => {
                if !self.tools.is_empty() {
                    return None;
                }
                let parts: Vec<Value> = self
                    .pending
                    .take()
                    .map(|sig| json!({"text": "", "thoughtSignature": sig}))
                    .into_iter()
                    .collect();
                frames.push(sse_data(&json!({
                    "modelVersion": meta.resolved_model,
                    "candidates": [{
                        "index": 0,
                        "finishReason": gemini_finish_reason(*finish_reason),
                        "content": { "role": "model", "parts": parts }
                    }],
                    "usageMetadata": usage_metadata(usage)
                })));
            }
            _ => {}
        }
        Some(frames)
    }
}
