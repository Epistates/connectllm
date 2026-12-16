//! OpenAI Responses (`/v1/responses`): request parsing, the response object and the
//! streaming events, per the Responses API reference.
//!
//! Unary and streamed responses carry the same output items with the same ids: an item's id
//! is derived from the response id and its output index unless the upstream gave one (`fc_`
//! function call ids, `rs_` reasoning ids). Output indexes count output items, not engine
//! blocks, so they are contiguous.

use super::content::{only_keys, openai_content, openai_tool_output, required_str, string_list};
use super::{
    IngressDialect, ParsedIngressRequest, drop_opaque, envelope, parse_effort,
    parse_openai_response_format, random_id, restrict_tools, sse_named, str_field, unix_now,
};
use crate::error::GatewayError;
use connectllm_core::{
    BuiltinTool, ChatRequest, ChatResponse, Citation, ContentBlock, FinishReason, McpServerConfig,
    Message, OpaqueToken, ReasoningBlock, ReasoningConfig, Role, StreamEvent, TokenLogProb,
    ToolChoice, ToolDefinition, Usage, Verbosity,
};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// The protocol name of Responses opaque blocks and tokens.
const PROTOCOL: &str = "open_responses";

#[cfg(test)]
pub(crate) fn parse_open_responses(body: &[u8]) -> Result<ParsedIngressRequest, String> {
    let val: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid OpenResponses JSON: {e}"))?;
    open_responses_value(&val)
}

pub(crate) fn open_responses_value(val: &Value) -> Result<ParsedIngressRequest, String> {
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .ok_or("OpenResponses payload missing `model`")?
        .to_string();
    let stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let mut messages = Vec::new();
    let mut native_only = None;
    if let Some(inst) = val.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        messages.push(Message::system(inst));
    }

    match val.get("input") {
        Some(Value::String(s)) => messages.push(Message::user(s.clone())),
        Some(Value::Array(items)) => {
            for item in items {
                input_item(item, &mut messages, &mut native_only)?;
            }
        }
        _ => return Err("OpenResponses payload missing `input`".into()),
    }

    let mut req = ChatRequest::new(model, messages);
    req.max_output_tokens = val
        .get("max_output_tokens")
        .and_then(Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "token limit out of range")?;
    req.temperature = val
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    req.top_p = val.get("top_p").and_then(Value::as_f64).map(|f| f as f32);
    req.previous_response_id = str_field(val, "previous_response_id");
    req.cache_affinity_key = str_field(val, "prompt_cache_key");
    // `prompt_cache_options.ttl` (30m, 12h) supersedes the deprecated `prompt_cache_retention`.
    req.prompt_cache_retention = val
        .pointer("/prompt_cache_options/ttl")
        .and_then(Value::as_str)
        .or_else(|| val.get("prompt_cache_retention").and_then(Value::as_str))
        .map(str::to_string);
    req.store = val.get("store").and_then(Value::as_bool);
    req.service_tier = str_field(val, "service_tier");
    req.parallel_tool_calls = val.get("parallel_tool_calls").and_then(Value::as_bool);
    // `user` is the deprecated predecessor of `safety_identifier`.
    req.safety_identifier = str_field(val, "safety_identifier").or_else(|| str_field(val, "user"));

    if let Some(text) = val.get("text") {
        if let Some(fmt) = text.get("format") {
            req.response_format = parse_openai_response_format(fmt);
        }
        req.verbosity = parse_verbosity(text.get("verbosity"))?;
    }
    if let Some(top) = val.get("top_logprobs").and_then(Value::as_u64) {
        req = req.with_logprobs(u8::try_from(top).map_err(|_| "top_logprobs out of range")?);
    }
    // The engine asks for encrypted reasoning whenever reasoning is configured; the other
    // output-shaping includes (search sources, interpreter outputs) only apply on native
    // pass-through, where the body is forwarded as sent.
    let include = string_list(val.get("include"), "`include`")?;
    if include.iter().any(|i| i == "message.output_text.logprobs") && req.logprobs.is_none() {
        req = req.with_logprobs(0);
    }
    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for t in tools {
            responses_tool(t, &mut req)?;
        }
    }
    if let Some(tc) = val.get("tool_choice") {
        match tc {
            Value::String(s) => {
                req.tool_choice = Some(match s.as_str() {
                    "auto" => ToolChoice::Auto,
                    "none" => ToolChoice::None,
                    "required" => ToolChoice::Required,
                    other => return Err(format!("unsupported tool_choice `{other}`")),
                });
            }
            Value::Object(_) => match tc.get("type").and_then(Value::as_str) {
                Some("function") => {
                    req.tool_choice = Some(ToolChoice::Named {
                        name: required_str(tc, "name", "function tool_choice")?.into(),
                    });
                }
                Some("allowed_tools") => {
                    let names: Vec<String> = tc
                        .get("tools")
                        .and_then(Value::as_array)
                        .ok_or("allowed_tools tool_choice needs `tools`")?
                        .iter()
                        .filter(|t| t.get("type").and_then(Value::as_str) == Some("function"))
                        .filter_map(|t| str_field(t, "name"))
                        .collect();
                    let required = tc.get("mode").and_then(Value::as_str) == Some("required");
                    restrict_tools(&mut req, &names, required);
                }
                // Forcing a hosted tool has no IR form; the provider decides.
                _ => {}
            },
            _ => {}
        }
    }
    if let Some(r) = val.get("reasoning").filter(|r| r.is_object()) {
        let effort = r
            .get("effort")
            .and_then(Value::as_str)
            .and_then(parse_effort);
        let summary = ["summary", "generate_summary"]
            .iter()
            .any(|k| r.get(*k).is_some_and(|v| !v.is_null()));
        if effort.is_some() || summary {
            req.reasoning = Some({
                let mut reasoning = ReasoningConfig::default();
                reasoning.effort = effort;
                reasoning.include_thoughts = summary.then_some(true);
                reasoning
            });
        }
    }
    if val.get("background").and_then(Value::as_bool) == Some(true) {
        // The provider runs the response after the call returns, and the gateway can only fetch,
        // cancel or resume it on the endpoint that holds it.
        native_only = Some("`background` responses run on the provider, so only native pass-through to an OpenAI Responses endpoint can serve them (and the follow-up `GET /v1/responses/{id}` and `POST /v1/responses/{id}/cancel`); send the request without `background`, or route it to such an endpoint".into());
    }
    if val.get("conversation").is_some_and(|c| !c.is_null()) {
        native_only = Some("`conversation` names state stored on the upstream, so only native pass-through to an OpenAI Responses endpoint can serve it; send the conversation items inline instead".into());
    }

    let mut parsed = ParsedIngressRequest::new(req, stream, IngressDialect::OpenResponses);
    parsed.native_only = native_only;
    Ok(parsed)
}

pub(super) fn parse_verbosity(val: Option<&Value>) -> Result<Option<Verbosity>, String> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_str() {
            Some("low") => Ok(Some(Verbosity::Low)),
            Some("medium") => Ok(Some(Verbosity::Medium)),
            Some("high") => Ok(Some(Verbosity::High)),
            _ => Err(format!("unsupported verbosity {v}")),
        },
    }
}

/// Appends `blocks` as a `role` turn. Consecutive model items (reasoning, calls, messages) and
/// consecutive tool outputs merge into one turn, as the providers that group them expect.
fn push_turn(messages: &mut Vec<Message>, role: Role, blocks: Vec<ContentBlock>) {
    match messages.last_mut() {
        Some(last) if last.role == role && matches!(role, Role::Assistant | Role::Tool) => {
            last.content.extend(blocks);
        }
        _ => messages.push(Message::new(role, blocks)),
    }
}

fn input_item(
    item: &Value,
    messages: &mut Vec<Message>,
    native_only: &mut Option<String>,
) -> Result<(), String> {
    match item.get("type").and_then(Value::as_str) {
        None | Some("message") => {
            let role = match item.get("role").and_then(Value::as_str) {
                Some("system") => Role::System,
                Some("developer") => Role::Developer,
                Some("assistant") => Role::Assistant,
                Some("user") | None => Role::User,
                Some(other) => return Err(format!("unsupported message role `{other}`")),
            };
            let mut blocks = openai_content(item.get("content"))?;
            // `phase` and any other item field go back with the text. The item's `id` and
            // `status` are this gateway's, so they are not kept.
            let fields = item_fields(item);
            for block in &mut blocks {
                if let ContentBlock::Text { provider_item, .. } = block {
                    provider_item.clone_from(&fields);
                }
            }
            push_turn(messages, role, blocks);
        }
        Some("compaction") => {
            let token = connectllm_engine::protocols::compaction_token(item)
                .filter(|token| !token.value.is_empty())
                .ok_or("compaction requires encrypted_content")?;
            push_turn(
                messages,
                Role::Assistant,
                vec![ContentBlock::Compaction { token }],
            );
        }
        Some("reasoning") => {
            let texts = |field: &str| {
                item.get(field)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|part| {
                        part.get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string()
                    })
                    .collect::<Vec<_>>()
            };
            let mut block = ReasoningBlock::default();
            // Summary parts stay separate, so a Responses upstream gets them back as sent.
            block.summary = texts("summary");
            block.text = Some(texts("content").join("\n")).filter(|s| !s.is_empty());
            block.signature = connectllm_engine::protocols::reasoning_token(item);
            // Another provider's reasoning state the gateway sent in an envelope goes back to
            // that provider as it was, with its own item id (if any) instead of this item's.
            if let Some(enc) = item.get("encrypted_content").and_then(Value::as_str)
                && let Some((token, wrapped)) = envelope::open(enc)
            {
                // This API carries the summary parts itself, so the envelope holds none.
                block.signature = Some(token);
                block.redacted = wrapped.redacted;
            }
            push_turn(
                messages,
                Role::Assistant,
                vec![ContentBlock::Reasoning(block)],
            );
        }
        Some("function_call") => {
            let id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let args = item
                .get("arguments")
                .and_then(Value::as_str)
                .ok_or("missing tool argument string")
                .and_then(|s| serde_json::from_str(s).map_err(|_| "invalid tool argument JSON"))?;
            push_turn(
                messages,
                Role::Assistant,
                vec![ContentBlock::ToolUse {
                    id,
                    name,
                    input: args,
                    provider_item_id: str_field(item, "id"),
                    extra: Default::default(),
                }],
            );
        }
        Some("function_call_output") => {
            let call_id = required_str(item, "call_id", "function_call_output")?;
            let content = openai_tool_output(item.get("output"))
                .map_err(|e| format!("function_call_output `{call_id}`: {e}"))?;
            push_turn(
                messages,
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: call_id.to_string(),
                    is_error: false,
                    content,
                    cache_control: None,
                }],
            );
        }
        Some("item_reference") => {
            *native_only = Some("`item_reference` input items name items stored on the upstream, so only native pass-through to an OpenAI Responses endpoint can serve them; send the referenced items inline instead".into());
        }
        // Hosted tool calls and their outputs (web search, MCP, code interpreter, computer
        // use, custom tools, approvals): kept verbatim for a Responses upstream.
        Some(other) => {
            let role = if other.ends_with("_output") || other.ends_with("_response") {
                Role::User
            } else {
                Role::Assistant
            };
            push_turn(
                messages,
                role,
                vec![ContentBlock::opaque(PROTOCOL, item.clone())],
            );
        }
    }
    Ok(())
}

/// One entry of `tools`. Function tools become tool definitions; hosted tools become
/// [`BuiltinTool`]s when the IR carries all their settings and are passed through verbatim
/// for a Responses upstream otherwise. None becomes a client function.
fn responses_tool(t: &Value, req: &mut ChatRequest) -> Result<(), String> {
    let ty = t
        .get("type")
        .and_then(Value::as_str)
        .ok_or("tool is missing its `type`")?;
    match ty {
        "function" => {
            let mut tool = ToolDefinition::new(
                required_str(t, "name", "function tool")?,
                t.get("parameters")
                    .cloned()
                    .unwrap_or(json!({"type":"object"})),
            );
            tool.description = str_field(t, "description");
            tool.strict = t.get("strict").and_then(Value::as_bool).unwrap_or(false);
            req.tools.push(tool);
        }
        "web_search"
        | "web_search_preview"
        | "web_search_2025_08_26"
        | "web_search_preview_2025_03_11"
            if only_keys(t, &["type", "user_location", "filters"])
                && t.get("filters")
                    .is_none_or(|f| f.is_null() || only_keys(f, &["allowed_domains"])) =>
        {
            req.builtin_tools.push(BuiltinTool::WebSearch {
                max_uses: None,
                allowed_domains: string_list(
                    t.pointer("/filters/allowed_domains"),
                    "web_search `filters.allowed_domains`",
                )?,
                blocked_domains: Vec::new(),
                user_location: t.get("user_location").filter(|v| !v.is_null()).cloned(),
            });
        }
        "file_search" if only_keys(t, &["type", "vector_store_ids", "max_num_results"]) => {
            req.builtin_tools.push(BuiltinTool::FileSearch {
                vector_store_ids: string_list(
                    t.get("vector_store_ids"),
                    "file_search `vector_store_ids`",
                )?,
                max_num_results: t
                    .get("max_num_results")
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok()),
            });
        }
        "code_interpreter"
            if only_keys(t, &["type", "container"])
                && t.get("container")
                    .is_none_or(|c| *c == json!({"type": "auto"})) =>
        {
            req.builtin_tools.push(BuiltinTool::CodeExecution {});
        }
        "mcp" if portable_mcp(t) => {
            let mut server = McpServerConfig::new(
                required_str(t, "server_label", "mcp tool")?,
                required_str(t, "server_url", "mcp tool")?,
            )
            .with_allowed_tools(string_list(t.get("allowed_tools"), "mcp `allowed_tools`")?);
            if let Some(token) = t.get("authorization").and_then(Value::as_str) {
                server = server.with_authorization_token(token);
            }
            if let Some(mode) = t.get("require_approval").and_then(Value::as_str) {
                server = server.with_require_approval(mode);
            }
            for (name, value) in t
                .get("headers")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
            {
                server = server.with_header(name, value.as_str().unwrap_or_default());
            }
            req.mcp_servers.push(server);
        }
        _ => req.builtin_tools.push(BuiltinTool::Provider {
            provider: PROTOCOL.into(),
            spec: t.clone(),
        }),
    }
    Ok(())
}

/// A Responses `mcp` tool that [`McpServerConfig`] carries without loss: a server URL (not a
/// connector), a plain list of allowed tools, string headers and a single approval mode.
fn portable_mcp(t: &Value) -> bool {
    only_keys(
        t,
        &[
            "type",
            "server_label",
            "server_url",
            "allowed_tools",
            "headers",
            "authorization",
            "require_approval",
        ],
    ) && t.get("server_url").is_some_and(Value::is_string)
        && t.get("allowed_tools")
            .is_none_or(|v| v.as_array().is_some_and(|a| a.iter().all(Value::is_string)))
        && t.get("require_approval").is_none_or(Value::is_string)
        && t.get("headers").is_none_or(|h| {
            h.as_object()
                .is_some_and(|m| m.values().all(Value::is_string))
        })
}

/// How a response ended: its `status`, `incomplete_details` and `error`.
fn terminal(reason: FinishReason) -> (&'static str, Value, Value) {
    match reason {
        FinishReason::Length => (
            "incomplete",
            json!({"reason": "max_output_tokens"}),
            Value::Null,
        ),
        FinishReason::ContentFilter => (
            "incomplete",
            json!({"reason": "content_filter"}),
            Value::Null,
        ),
        FinishReason::Error => (
            "failed",
            Value::Null,
            json!({"code": "server_error", "message": "the upstream provider ended the response with an error"}),
        ),
        _ => ("completed", Value::Null, Value::Null),
    }
}

pub(super) fn responses_usage(usage: &Usage) -> Value {
    json!({
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens(),
        "input_tokens_details": {
            "cached_tokens": usage.cached_input_tokens.unwrap_or(0),
            "cache_write_tokens": usage.cache_write_tokens.unwrap_or(0),
        },
        "output_tokens_details": {
            "reasoning_tokens": usage.reasoning_tokens.unwrap_or(0)
        }
    })
}

/// The id of output item `index` of response `response_id`.
fn item_id(prefix: &str, response_id: &str, index: usize) -> String {
    let base = response_id.strip_prefix("resp_").unwrap_or(response_id);
    format!("{prefix}_{base}_{index}")
}

fn text_part(text: &str, logprobs: &[Value], annotations: &[Value]) -> Value {
    json!({"type": "output_text", "text": text, "annotations": annotations, "logprobs": logprobs})
}

/// A message output item with `fields` from the text's [`provider_item`] besides its own id
/// and status.
///
/// [`provider_item`]: connectllm_core::ContentBlock::Text::provider_item
fn message_item(id: &str, status: &str, parts: Vec<Value>, fields: &Map<String, Value>) -> Value {
    let mut item = item_fields_of(fields);
    item.insert("id".into(), json!(id));
    item.insert("type".into(), json!("message"));
    item.insert("status".into(), json!(status));
    item.insert("role".into(), json!("assistant"));
    item.insert("content".into(), Value::Array(parts));
    Value::Object(item)
}

/// The fields of a message item a client sees and sends back besides its content (`phase`):
/// all but `type`, `role`, `content`, `id` and `status`.
fn item_fields_of(fields: &Map<String, Value>) -> Map<String, Value> {
    fields
        .iter()
        .filter(|(key, _)| !matches!(key.as_str(), "type" | "role" | "content" | "id" | "status"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// [`item_fields_of`] for a message item from the client.
fn item_fields(item: &Value) -> Map<String, Value> {
    item.as_object().map(item_fields_of).unwrap_or_default()
}

/// A reasoning item's `encrypted_content`: a Responses upstream's encrypted reasoning as is,
/// or another provider's reasoning state in an envelope.
fn encrypted_content(signature: Option<&OpaqueToken>, redacted: bool) -> Option<String> {
    signature.and_then(|sig| envelope::render(PROTOCOL, sig, redacted, &[]))
}

/// A Responses upstream's reasoning state: its encrypted content, or (for a stored response)
/// just the item's `rs_` id.
fn native_reasoning(signature: Option<&OpaqueToken>) -> Option<&OpaqueToken> {
    signature
        .filter(|sig| sig.protocol == PROTOCOL && (!sig.value.is_empty() || sig.item_id.is_some()))
}

/// The reasoning item's id: the upstream's `rs_` id when it gave one, else `fallback`.
fn reasoning_id(signature: Option<&OpaqueToken>, fallback: &str) -> String {
    signature
        .filter(|sig| sig.protocol == PROTOCOL)
        .and_then(|sig| sig.item_id.clone())
        .unwrap_or_else(|| fallback.to_string())
}

/// A reasoning item with one `summary_text` part per string in `summary`.
fn reasoning_item(id: &str, status: &str, summary: &[String], encrypted: Option<&str>) -> Value {
    let summary: Vec<Value> = summary
        .iter()
        .map(|text| json!({"type": "summary_text", "text": text}))
        .collect();
    let mut item = json!({"id": id, "type": "reasoning", "status": status, "summary": summary});
    if let Some(encrypted) = encrypted {
        item["encrypted_content"] = json!(encrypted);
    }
    item
}

/// The function call item's id: the upstream's `fc_` id when it gave one, else `fallback`.
fn function_call_id(provider_item_id: Option<&str>, fallback: String) -> String {
    provider_item_id
        .filter(|id| id.starts_with("fc_"))
        .map_or(fallback, str::to_string)
}

fn function_call_item(id: &str, status: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "id": id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

fn compaction_item(token: &OpaqueToken) -> Value {
    let mut item = json!({"type":"compaction","encrypted_content":token.value});
    if let Some(id) = &token.item_id {
        item["id"] = json!(id);
    }
    item
}

fn logprob_json(lp: &TokenLogProb) -> Value {
    let bytes = |token: &str, bytes: &Option<Vec<u8>>| {
        bytes.clone().unwrap_or_else(|| token.as_bytes().to_vec())
    };
    json!({
        "token": lp.token,
        "logprob": lp.logprob,
        "bytes": bytes(&lp.token, &lp.bytes),
        "top_logprobs": lp.top_logprobs.iter().map(|t| json!({
            "token": t.token,
            "logprob": t.logprob,
            "bytes": bytes(&t.token, &t.bytes),
        })).collect::<Vec<_>>(),
    })
}

fn response_object(
    id: &str,
    created_at: u64,
    model: &str,
    reason: Option<FinishReason>,
    output: Vec<Value>,
    usage: Option<&Usage>,
) -> Value {
    let (status, incomplete_details, error) = match reason {
        Some(reason) => terminal(reason),
        None => ("in_progress", Value::Null, Value::Null),
    };
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output,
        "usage": usage.map(responses_usage),
    })
}

/// Marks the last output item incomplete when the response is: the item the limit cut off.
fn mark_last_incomplete(output: &mut [Value], reason: FinishReason) {
    if terminal(reason).0 == "incomplete"
        && let Some(last) = output.last_mut()
        && matches!(
            last.get("type").and_then(Value::as_str),
            Some("message" | "reasoning" | "function_call")
        )
    {
        last["status"] = json!("incomplete");
    }
}

pub(super) fn render_open_responses(resp: &ChatResponse) -> Value {
    let id = resp
        .meta
        .provider_response_id
        .as_deref()
        .filter(|id| id.starts_with("resp_"))
        .map_or_else(|| random_id("resp_"), str::to_string);
    let mut output: Vec<Value> = Vec::new();
    // Consecutive text blocks of one output item are the parts of one message item.
    type Building = (usize, Vec<Value>, Map<String, Value>);
    let mut message: Option<Building> = None;
    let flush = |output: &mut Vec<Value>, message: &mut Option<Building>| {
        if let Some((index, parts, fields)) = message.take() {
            output[index] = message_item(&item_id("msg", &id, index), "completed", parts, &fields);
        }
    };
    let logprobs: Vec<Value> = resp.logprobs.iter().map(logprob_json).collect();
    let mut logprobs = Some(logprobs);
    for block in &resp.message.content {
        if let ContentBlock::Text {
            text,
            citations,
            provider_item,
            ..
        } = block
        {
            let fields = item_fields_of(provider_item);
            if message.as_ref().is_some_and(|(_, _, open)| *open != fields) {
                flush(&mut output, &mut message);
            }
            let (_, parts, _) = message.get_or_insert_with(|| {
                output.push(Value::Null);
                (output.len() - 1, Vec::new(), fields)
            });
            // A Responses upstream's annotations, as it sent them; other citations are dropped.
            let annotations = Citation::list_to_wire(PROTOCOL, citations);
            parts.push(text_part(
                text,
                &logprobs.take().unwrap_or_default(),
                &annotations,
            ));
            continue;
        }
        flush(&mut output, &mut message);
        let index = output.len();
        let item = match block {
            ContentBlock::Reasoning(rb) => {
                // Another provider's reasoning text reads as a one-part summary.
                let summary = if rb.summary.is_empty() {
                    rb.text.iter().filter(|t| !t.is_empty()).cloned().collect()
                } else {
                    rb.summary.clone()
                };
                let native = native_reasoning(rb.signature.as_ref());
                let encrypted = encrypted_content(rb.signature.as_ref(), rb.redacted);
                if summary.is_empty() && native.is_none() && encrypted.is_none() {
                    continue;
                }
                let rs_id = reasoning_id(native, &item_id("rs", &id, index));
                reasoning_item(&rs_id, "completed", &summary, encrypted.as_deref())
            }
            ContentBlock::ToolUse {
                id: call_id,
                name,
                input,
                provider_item_id,
                ..
            } => function_call_item(
                &function_call_id(provider_item_id.as_deref(), item_id("fc", &id, index)),
                "completed",
                call_id,
                name,
                &connectllm_engine::protocols::tool_arguments_string(input),
            ),
            ContentBlock::Compaction { token } if token.protocol == PROTOCOL => {
                compaction_item(token)
            }
            ContentBlock::Opaque { provider, item } if provider == PROTOCOL => item.clone(),
            ContentBlock::Opaque { provider, .. } => {
                drop_opaque(provider, IngressDialect::OpenResponses);
                continue;
            }
            _ => continue,
        };
        output.push(item);
    }
    flush(&mut output, &mut message);
    mark_last_incomplete(&mut output, resp.finish_reason);
    response_object(
        &id,
        unix_now(),
        &resp.meta.resolved_model,
        Some(resp.finish_reason),
        output,
        Some(&resp.usage),
    )
}

struct OpenMessage {
    index: usize,
    id: String,
    block: usize,
    /// The content parts; the last part is the one receiving deltas.
    parts: Vec<OpenPart>,
    /// Item fields from the upstream (`phase`), see [`item_fields_of`].
    fields: Map<String, Value>,
}

/// One `output_text` part as it streams.
#[derive(Default)]
struct OpenPart {
    text: String,
    logprobs: Vec<Value>,
    annotations: Vec<Value>,
}

impl OpenPart {
    fn json(&self) -> Value {
        text_part(&self.text, &self.logprobs, &self.annotations)
    }
}

struct OpenReasoning {
    index: usize,
    id: String,
    block: usize,
    /// Text of each summary part so far, by `summary_index`.
    summary: Vec<String>,
    /// The part receiving deltas, between its `part.added` and `part.done`.
    open_part: Option<usize>,
    /// The item's `encrypted_content`, once its signature arrived.
    encrypted: Option<String>,
}

struct OpenCall {
    index: usize,
    id: String,
    block: usize,
    call_id: String,
    name: String,
    arguments: String,
}

/// Numbers and frames events.
struct Events {
    next: u64,
}

impl Events {
    fn push(&mut self, out: &mut Vec<String>, mut event: Value) {
        event["sequence_number"] = json!(self.next);
        self.next += 1;
        let name = event["type"].as_str().unwrap_or("message").to_string();
        out.push(sse_named(&name, &event));
    }
}

/// Streaming state for one Responses stream: the open message, reasoning and function call
/// items, and every item's final shape for `response.completed`.
pub(super) struct ResponsesSse {
    id: String,
    created_at: u64,
    model: String,
    started: bool,
    events: Events,
    /// Each output item's latest shape, by output index.
    output: Vec<Value>,
    message: Option<OpenMessage>,
    reasoning: Option<OpenReasoning>,
    calls: Vec<OpenCall>,
    /// Item fields the upstream sent for engine blocks, see [`item_fields_of`].
    text_items: HashMap<usize, Map<String, Value>>,
}

impl ResponsesSse {
    pub(super) fn new(id: Option<String>) -> Self {
        Self {
            id: id.unwrap_or_else(|| random_id("resp_")),
            created_at: unix_now(),
            model: String::new(),
            started: false,
            events: Events { next: 0 },
            output: Vec::new(),
            message: None,
            reasoning: None,
            calls: Vec::new(),
            text_items: HashMap::new(),
        }
    }

    pub(super) fn render(&mut self, ev: &StreamEvent) -> Option<Vec<String>> {
        let mut out = Vec::new();
        if let StreamEvent::MessageStart { model, .. } = ev
            && !self.started
        {
            self.model.clone_from(model);
        }
        self.start(&mut out);
        match ev {
            StreamEvent::TextDelta {
                block_index,
                text,
                logprob,
            } => {
                self.close_reasoning("completed", &mut out);
                self.text(*block_index, text, logprob.as_ref(), &mut out);
            }
            StreamEvent::ReasoningDelta {
                block_index,
                text_delta,
                summary_delta,
                summary_index,
            } => {
                // Another provider's reasoning text streams as summary part 0.
                let (delta, part) = match (summary_delta, text_delta) {
                    (Some(delta), _) => (delta.as_str(), *summary_index),
                    (None, Some(delta)) => (delta.as_str(), 0),
                    (None, None) => ("", 0),
                };
                self.close_message("completed", &mut out);
                self.reasoning_delta(*block_index, part, delta, &mut out);
            }
            StreamEvent::ReasoningSignature {
                block_index,
                signature,
                redacted,
            } => {
                // A Responses upstream's encrypted reasoning as is, another provider's state
                // in an envelope.
                let native = native_reasoning(Some(signature));
                let encrypted = encrypted_content(Some(signature), *redacted);
                if native.is_some() || encrypted.is_some() {
                    if self
                        .reasoning
                        .as_ref()
                        .is_none_or(|r| r.block != *block_index)
                    {
                        self.close_message("completed", &mut out);
                        self.close_reasoning("completed", &mut out);
                        let upstream = native.and_then(|sig| sig.item_id.as_deref());
                        self.open_reasoning(*block_index, upstream, &mut out);
                    }
                    if let Some(r) = &mut self.reasoning {
                        r.encrypted = encrypted;
                    }
                    // The signature is the last thing a reasoning item gets.
                    self.close_reasoning("completed", &mut out);
                }
            }
            StreamEvent::ReasoningStart {
                block_index,
                item_id,
            } => {
                // The item gets its final id now, so `added`, the deltas and `done` agree.
                if self
                    .reasoning
                    .as_ref()
                    .is_none_or(|r| r.block != *block_index)
                {
                    self.close_message("completed", &mut out);
                    self.close_reasoning("completed", &mut out);
                    let upstream = item_id.as_deref().filter(|id| id.starts_with("rs_"));
                    self.open_reasoning(*block_index, upstream, &mut out);
                }
            }
            StreamEvent::ToolUseStart {
                block_index,
                id,
                name,
                provider_item_id,
            } => {
                if self.calls.iter().any(|c| c.block == *block_index) {
                    return None;
                }
                self.close_message("completed", &mut out);
                self.close_reasoning("completed", &mut out);
                let index = self.output.len();
                let item_id =
                    function_call_id(provider_item_id.as_deref(), item_id("fc", &self.id, index));
                let item = function_call_item(&item_id, "in_progress", id, name, "");
                self.output.push(item.clone());
                self.events.push(
                    &mut out,
                    json!({"type": "response.output_item.added", "output_index": index, "item": item}),
                );
                self.calls.push(OpenCall {
                    index,
                    id: item_id,
                    block: *block_index,
                    call_id: id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                });
            }
            StreamEvent::ToolUseInputDelta {
                block_index,
                partial_json,
            } => {
                let call = self.calls.iter_mut().find(|c| c.block == *block_index)?;
                call.arguments.push_str(partial_json);
                let event = json!({
                    "type": "response.function_call_arguments.delta",
                    "item_id": call.id,
                    "output_index": call.index,
                    "delta": partial_json,
                });
                self.events.push(&mut out, event);
            }
            StreamEvent::ToolUseEnd { block_index } => {
                let pos = self.calls.iter().position(|c| c.block == *block_index)?;
                let call = self.calls.remove(pos);
                self.close_call(call, "completed", &mut out);
            }
            StreamEvent::Compaction { token, .. } if token.protocol == PROTOCOL => {
                self.whole_item(compaction_item(token), &mut out);
            }
            StreamEvent::OpaqueBlock { provider, item, .. } => {
                if provider == PROTOCOL {
                    self.whole_item(item.clone(), &mut out);
                } else {
                    drop_opaque(provider, IngressDialect::OpenResponses);
                }
            }
            StreamEvent::MessageEnd {
                finish_reason,
                usage,
                meta,
            } => {
                let incomplete = terminal(*finish_reason).0 == "incomplete";
                let status = if incomplete {
                    "incomplete"
                } else {
                    "completed"
                };
                self.close_message(status, &mut out);
                self.close_reasoning(status, &mut out);
                for call in std::mem::take(&mut self.calls) {
                    self.close_call(call, status, &mut out);
                }
                if !meta.resolved_model.is_empty() {
                    self.model.clone_from(&meta.resolved_model);
                }
                let response = response_object(
                    &self.id,
                    self.created_at,
                    &self.model,
                    Some(*finish_reason),
                    std::mem::take(&mut self.output),
                    Some(usage),
                );
                let event = format!(
                    "response.{}",
                    response["status"].as_str().unwrap_or("completed")
                );
                self.events
                    .push(&mut out, json!({"type": event, "response": response}));
            }
            StreamEvent::Citation {
                block_index,
                citation: Some(citation),
                ..
            } => self.annotation(*block_index, citation, &mut out),
            StreamEvent::TextItem { block_index, item } => {
                // Read when the block's message opens; it opens with its first text.
                self.text_items
                    .entry(*block_index)
                    .or_default()
                    .extend(item_fields_of(item));
            }
            _ => {}
        }
        Some(out)
    }

    /// Takes the state of a native Responses stream from one of its events, so
    /// [`error`](Self::error) can end it: the response id, creation time and model, the next
    /// sequence number, and each output item as last added or done.
    pub(super) fn observe_native(&mut self, ev: &Value) {
        if let Some(seq) = ev.get("sequence_number").and_then(Value::as_u64) {
            self.events.next = self.events.next.max(seq.saturating_add(1));
        }
        match ev.get("type").and_then(Value::as_str) {
            Some("response.created" | "response.queued" | "response.in_progress") => {
                let response = &ev["response"];
                if let Some(id) = response.get("id").and_then(Value::as_str) {
                    self.id = id.to_string();
                }
                if let Some(created) = response.get("created_at").and_then(Value::as_u64) {
                    self.created_at = created;
                }
                if let Some(model) = response.get("model").and_then(Value::as_str) {
                    self.model = model.to_string();
                }
                self.started = true;
            }
            Some("response.output_item.added" | "response.output_item.done") => {
                if let (Some(index), Some(item)) = (
                    ev.get("output_index")
                        .and_then(Value::as_u64)
                        .and_then(|i| usize::try_from(i).ok()),
                    ev.get("item"),
                ) && index <= self.output.len()
                {
                    if index == self.output.len() {
                        self.output.push(item.clone());
                    } else {
                        self.output[index] = item.clone();
                    }
                }
            }
            _ => {}
        }
    }

    /// `error` and `response.failed`, ending the stream.
    pub(super) fn error(&mut self, err: &GatewayError) -> Vec<String> {
        let mut out = Vec::new();
        self.start(&mut out);
        let shape = err.shape();
        self.events.push(
            &mut out,
            json!({"type": "error", "code": shape.code, "message": shape.message, "param": null}),
        );
        let mut response = response_object(
            &self.id,
            self.created_at,
            &self.model,
            None,
            std::mem::take(&mut self.output),
            None,
        );
        response["status"] = json!("failed");
        response["error"] = json!({"code": shape.code, "message": shape.message});
        self.events.push(
            &mut out,
            json!({"type": "response.failed", "response": response}),
        );
        out
    }

    fn start(&mut self, out: &mut Vec<String>) {
        if self.started {
            return;
        }
        self.started = true;
        for event in ["response.created", "response.in_progress"] {
            let response = response_object(
                &self.id,
                self.created_at,
                &self.model,
                None,
                Vec::new(),
                None,
            );
            self.events
                .push(out, json!({"type": event, "response": response}));
        }
    }

    /// An item that arrives complete: `output_item.added` then `output_item.done`.
    fn whole_item(&mut self, item: Value, out: &mut Vec<String>) {
        self.close_message("completed", out);
        self.close_reasoning("completed", out);
        let index = self.output.len();
        self.output.push(item.clone());
        for event in ["response.output_item.added", "response.output_item.done"] {
            self.events.push(
                out,
                json!({"type": event, "output_index": index, "item": item}),
            );
        }
    }

    fn text(
        &mut self,
        block: usize,
        text: &str,
        logprob: Option<&TokenLogProb>,
        out: &mut Vec<String>,
    ) {
        let fields = self.text_items.get(&block).cloned().unwrap_or_default();
        if self
            .message
            .as_ref()
            .is_some_and(|m| m.block != block && m.fields != fields)
        {
            // Text of another upstream output item is another message.
            self.close_message("completed", out);
        }
        match &mut self.message {
            Some(m) if m.block == block => {}
            Some(m) => {
                // A new text block continues the message as its next content part.
                Self::finish_part(&mut self.events, m, out);
                m.block = block;
                m.parts.push(OpenPart::default());
                let event = json!({
                    "type": "response.content_part.added",
                    "item_id": m.id,
                    "output_index": m.index,
                    "content_index": m.parts.len() - 1,
                    "part": text_part("", &[], &[]),
                });
                self.events.push(out, event);
            }
            None => {
                let index = self.output.len();
                let id = item_id("msg", &self.id, index);
                let item = message_item(&id, "in_progress", Vec::new(), &fields);
                self.output.push(item.clone());
                self.events.push(
                    out,
                    json!({"type": "response.output_item.added", "output_index": index, "item": item}),
                );
                self.events.push(
                    out,
                    json!({
                        "type": "response.content_part.added",
                        "item_id": id,
                        "output_index": index,
                        "content_index": 0,
                        "part": text_part("", &[], &[]),
                    }),
                );
                self.message = Some(OpenMessage {
                    index,
                    id,
                    block,
                    parts: vec![OpenPart::default()],
                    fields,
                });
            }
        }
        let Some(m) = &mut self.message else {
            return;
        };
        let content_index = m.parts.len() - 1;
        let part = &mut m.parts[content_index];
        part.text.push_str(text);
        let delta_logprobs: Vec<Value> = logprob.map(logprob_json).into_iter().collect();
        part.logprobs.extend(delta_logprobs.iter().cloned());
        let event = json!({
            "type": "response.output_text.delta",
            "item_id": m.id,
            "output_index": m.index,
            "content_index": content_index,
            "delta": text,
            "logprobs": delta_logprobs,
        });
        self.events.push(out, event);
    }

    /// Adds a Responses upstream's annotation to the text part streaming engine block `block`.
    /// Other protocols' citations, and one for a block that is not streaming, are dropped.
    fn annotation(&mut self, block: usize, citation: &Citation, out: &mut Vec<String>) {
        if citation.protocol != PROTOCOL {
            return;
        }
        let Some(m) = self.message.as_mut().filter(|m| m.block == block) else {
            return;
        };
        let content_index = m.parts.len() - 1;
        let part = &mut m.parts[content_index];
        let annotation = citation.to_wire();
        part.annotations.push(annotation.clone());
        let event = json!({
            "type": "response.output_text.annotation.added",
            "item_id": m.id,
            "output_index": m.index,
            "content_index": content_index,
            "annotation_index": part.annotations.len() - 1,
            "annotation": annotation,
        });
        self.events.push(out, event);
    }

    /// `output_text.done` and `content_part.done` for the message's last part.
    fn finish_part(events: &mut Events, m: &OpenMessage, out: &mut Vec<String>) {
        let content_index = m.parts.len() - 1;
        let part = &m.parts[content_index];
        events.push(
            out,
            json!({
                "type": "response.output_text.done",
                "item_id": m.id,
                "output_index": m.index,
                "content_index": content_index,
                "text": part.text,
                "logprobs": part.logprobs,
            }),
        );
        events.push(
            out,
            json!({
                "type": "response.content_part.done",
                "item_id": m.id,
                "output_index": m.index,
                "content_index": content_index,
                "part": part.json(),
            }),
        );
    }

    fn close_message(&mut self, status: &str, out: &mut Vec<String>) {
        let Some(m) = self.message.take() else {
            return;
        };
        Self::finish_part(&mut self.events, &m, out);
        let parts = m.parts.iter().map(OpenPart::json).collect();
        let item = message_item(&m.id, status, parts, &m.fields);
        self.output[m.index] = item.clone();
        self.events.push(
            out,
            json!({"type": "response.output_item.done", "output_index": m.index, "item": item}),
        );
    }

    /// Adds a reasoning item for engine block `block`. Its id is `upstream_id` when the
    /// upstream named the item as it opened, else derived from the response id; it never
    /// changes afterwards, since SDK accumulators match `done` to `added` by it.
    fn open_reasoning(&mut self, block: usize, upstream_id: Option<&str>, out: &mut Vec<String>) {
        let index = self.output.len();
        let id = upstream_id.map_or_else(|| item_id("rs", &self.id, index), str::to_string);
        let item = reasoning_item(&id, "in_progress", &[], None);
        self.output.push(item.clone());
        self.events.push(
            out,
            json!({"type": "response.output_item.added", "output_index": index, "item": item}),
        );
        self.reasoning = Some(OpenReasoning {
            index,
            id,
            block,
            summary: Vec::new(),
            open_part: None,
            encrypted: None,
        });
    }

    /// Streams `delta` into summary part `part` of the reasoning item for engine block
    /// `block`. A new part index closes the open part and opens that one; an empty delta only
    /// opens it.
    fn reasoning_delta(&mut self, block: usize, part: usize, delta: &str, out: &mut Vec<String>) {
        if self.reasoning.as_ref().is_some_and(|r| r.block != block) {
            self.close_reasoning("completed", out);
        }
        if self.reasoning.is_none() {
            if delta.is_empty() {
                return;
            }
            self.open_reasoning(block, None, out);
        }
        if self
            .reasoning
            .as_ref()
            .is_some_and(|r| r.open_part != Some(part))
        {
            self.close_summary_part(out);
            let Some(r) = &mut self.reasoning else {
                return;
            };
            // SDKs index parts by position, so fill any skipped index with an empty part.
            while r.summary.len() <= part {
                let index = r.summary.len();
                r.summary.push(String::new());
                let event = json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": r.id,
                    "output_index": r.index,
                    "summary_index": index,
                    "part": {"type": "summary_text", "text": ""},
                });
                self.events.push(out, event);
            }
            r.open_part = Some(part);
        }
        let Some(r) = &mut self.reasoning else {
            return;
        };
        if delta.is_empty() {
            return;
        }
        r.summary[part].push_str(delta);
        let event = json!({
            "type": "response.reasoning_summary_text.delta",
            "item_id": r.id,
            "output_index": r.index,
            "summary_index": part,
            "delta": delta,
        });
        self.events.push(out, event);
    }

    /// Sends `text.done` and `part.done` for the open summary part, if any.
    fn close_summary_part(&mut self, out: &mut Vec<String>) {
        let Some(r) = &mut self.reasoning else {
            return;
        };
        let Some(part) = r.open_part.take() else {
            return;
        };
        let text = r.summary[part].clone();
        let (id, index) = (r.id.clone(), r.index);
        self.events.push(
            out,
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": id,
                "output_index": index,
                "summary_index": part,
                "text": text,
            }),
        );
        self.events.push(
            out,
            json!({
                "type": "response.reasoning_summary_part.done",
                "item_id": id,
                "output_index": index,
                "summary_index": part,
                "part": {"type": "summary_text", "text": text},
            }),
        );
    }

    fn close_reasoning(&mut self, status: &str, out: &mut Vec<String>) {
        self.close_summary_part(out);
        let Some(r) = self.reasoning.take() else {
            return;
        };
        let item = reasoning_item(&r.id, status, &r.summary, r.encrypted.as_deref());
        self.output[r.index] = item.clone();
        self.events.push(
            out,
            json!({"type": "response.output_item.done", "output_index": r.index, "item": item}),
        );
    }

    fn close_call(&mut self, call: OpenCall, status: &str, out: &mut Vec<String>) {
        self.events.push(
            out,
            json!({
                "type": "response.function_call_arguments.done",
                "item_id": call.id,
                "output_index": call.index,
                "name": call.name,
                "arguments": call.arguments,
            }),
        );
        let item = function_call_item(&call.id, status, &call.call_id, &call.name, &call.arguments);
        self.output[call.index] = item.clone();
        self.events.push(
            out,
            json!({"type": "response.output_item.done", "output_index": call.index, "item": item}),
        );
    }
}
