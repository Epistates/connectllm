//! Anthropic Messages (`/v1/messages`): request parsing, the message object and the message
//! stream events.

use super::content::{decode_base64, media_kind, only_keys, required_str, string_list};
use super::{
    BufferedTool, IngressDialect, ParsedIngressRequest, ReasoningFlattener, ToolBuffer,
    drop_opaque, envelope, parse_cache_control, parse_effort, parse_openai_response_format,
    random_id, sse_named, str_field,
};
use connectllm_core::{
    BuiltinTool, ChatRequest, ChatResponse, Citation, ClearAt, CompactionRequest, ContentBlock,
    ContextEdit, ContextTrigger, FallbackModel, FinishReason, InputTransformation, McpServerConfig,
    MediaKind, MediaSource, Message, OpaqueToken, PrefixMismatchBehavior, ReasoningBlock,
    ReasoningConfig, ReasoningEffort, RefusalFallbacks, ResponseMeta, Role, StreamEvent,
    ThinkingKeep, ToolChoice, ToolDefinition, ToolOffer, ToolReference, ToolResultContent, Usage,
};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// The protocol name of Anthropic opaque blocks and signatures.
const PROTOCOL: &str = "anthropic";

#[cfg(test)]
pub(crate) fn parse_anthropic_messages(body: &[u8]) -> Result<ParsedIngressRequest, String> {
    let val: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid Anthropic JSON: {e}"))?;
    anthropic_messages_value(&val)
}

pub(crate) fn anthropic_messages_value(val: &Value) -> Result<ParsedIngressRequest, String> {
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .ok_or("Anthropic payload missing `model`")?
        .to_string();
    let stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let mut messages = Vec::new();
    match val.get("system") {
        Some(Value::String(s)) if !s.is_empty() => messages.push(Message::system(s.clone())),
        Some(Value::Array(arr)) => {
            let mut blocks = Vec::new();
            for item in arr {
                blocks.push(ContentBlock::Text {
                    text: required_str(item, "text", "system block")?.to_string(),
                    cache_control: parse_cache_control(item.get("cache_control")),
                    citations: Vec::new(),
                    extra: Default::default(),
                    provider_item: Default::default(),
                });
            }
            if !blocks.is_empty() {
                messages.push(Message::new(Role::System, blocks));
            }
        }
        _ => {}
    }

    let msg_arr = val
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("Anthropic payload missing `messages`")?;
    for (n, m) in msg_arr.iter().enumerate() {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("assistant") => Role::Assistant,
            Some("user") | None => Role::User,
            // Mid-conversation operator instructions.
            Some("system") => Role::System,
            Some(other) => return Err(format!("messages[{n}]: unsupported role `{other}`")),
        };
        let blocks = match m.get("content") {
            Some(Value::String(s)) => vec![ContentBlock::text(s.clone())],
            Some(Value::Array(arr)) => arr
                .iter()
                .map(content_block)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("messages[{n}]: {e}"))?,
            None | Some(Value::Null) => Vec::new(),
            Some(_) => {
                return Err(format!(
                    "messages[{n}]: content must be a string or an array of blocks"
                ));
            }
        };
        let mut message = Message::new(role, blocks);
        if role == Role::System {
            // Mid-conversation: it keeps its place when the upstream is Anthropic.
            message.clear_at = Some(match m.get("clear_at").and_then(Value::as_str) {
                None | Some("never") => ClearAt::Never,
                Some("next_user_message") => ClearAt::NextUserMessage,
                Some(other) => {
                    return Err(format!(
                        "messages[{n}]: `clear_at` must be `never` or `next_user_message`, not `{other}`"
                    ));
                }
            });
        }
        messages.push(message);
    }

    let mut req = ChatRequest::new(model, messages);
    req.max_output_tokens = val
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "token limit out of range")?;
    req.temperature = val
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|f| f as f32);
    req.top_p = val.get("top_p").and_then(Value::as_f64).map(|f| f as f32);
    req.stop_sequences = string_list(val.get("stop_sequences"), "`stop_sequences`")?;
    req.speed = str_field(val, "speed");
    req.inference_geo = str_field(val, "inference_geo");
    req.service_tier = str_field(val, "service_tier");
    req.safety_identifier = val
        .pointer("/metadata/user_id")
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Some(fmt) = val.get("output_config").and_then(|o| o.get("format")) {
        req.response_format = parse_openai_response_format(fmt);
    }
    if let Some(tools) = val.get("tools").and_then(Value::as_array) {
        for t in tools {
            anthropic_tool(t, &mut req)?;
        }
    }
    if let Some(servers) = val.get("mcp_servers").and_then(Value::as_array) {
        for s in servers {
            req.mcp_servers.push(mcp_server(s)?);
        }
    }
    if let Some(tc) = val.get("tool_choice") {
        req.tool_choice = match tc.get("type").and_then(Value::as_str) {
            Some("auto") => Some(ToolChoice::Auto),
            Some("none") => Some(ToolChoice::None),
            Some("any") => Some(ToolChoice::Required),
            Some("tool") => tc
                .get("name")
                .and_then(Value::as_str)
                .map(|n| ToolChoice::Named { name: n.into() }),
            _ => None,
        };
        if tc.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true) {
            req.parallel_tool_calls = Some(false);
        }
    }
    req.reasoning = reasoning(val)?;
    if let Some(edits) = val.pointer("/context_management/edits") {
        req.context_edits = edits
            .as_array()
            .ok_or("`context_management.edits` must be an array")?
            .iter()
            .map(context_edit)
            .collect::<Result<_, _>>()?;
    }
    if let Some(compaction) = val.get("compaction").filter(|c| !c.is_null()) {
        req.compaction = Some(compaction_request(compaction)?);
    }
    if let Some(fallbacks) = val.get("fallbacks").filter(|f| !f.is_null()) {
        req.refusal_fallbacks = Some(refusal_fallbacks(fallbacks)?);
    }

    Ok(ParsedIngressRequest::new(
        req,
        stream,
        IngressDialect::AnthropicMessages,
    ))
}

/// The reasoning `thinking` and `output_config.effort` in `val` (a request or a fallback
/// entry) ask for.
fn reasoning(val: &Value) -> Result<Option<ReasoningConfig>, String> {
    let output_effort = val
        .get("output_config")
        .and_then(|o| o.get("effort"))
        .and_then(Value::as_str)
        .and_then(parse_effort);
    let thinking = val.get("thinking");
    // `display: "omitted"` thinks without returning the text; `summarized` and `updates`
    // return it.
    let display = thinking
        .and_then(|t| t.get("display"))
        .and_then(Value::as_str)
        .map(|d| d != "omitted");
    let thinking_type = thinking.and_then(|t| t.get("type")).and_then(Value::as_str);
    let behavior = match thinking
        .and_then(|t| t.pointer("/block_binding/prefix_mismatch_behavior"))
        .filter(|b| !b.is_null())
    {
        None => None,
        Some(Value::String(b)) if b == "error" => Some(PrefixMismatchBehavior::Error),
        Some(Value::String(b)) if b == "drop_block" => Some(PrefixMismatchBehavior::DropBlock),
        Some(_) => {
            return Err(
                "`thinking.block_binding.prefix_mismatch_behavior` must be `error` or `drop_block`"
                    .into(),
            );
        }
    };
    if behavior.is_some() && matches!(thinking_type, Some("disabled" | "between_tools")) {
        return Err("`thinking.block_binding` needs thinking on".into());
    }
    let mut config = match thinking_type {
        Some("enabled") => Some({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = output_effort.or(Some(ReasoningEffort::Medium));
            reasoning.budget_tokens = thinking
                .and_then(|t| t.get("budget_tokens"))
                .and_then(Value::as_u64)
                .map(u32::try_from)
                .transpose()
                .map_err(|_| "token limit out of range")?;
            reasoning.include_thoughts = display.or(Some(true));
            reasoning
        }),
        Some("adaptive") => Some({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = output_effort;
            reasoning.include_thoughts = display.or(Some(true));
            reasoning
        }),
        _ => output_effort.map(|eff| {
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(eff);
            reasoning
        }),
    };
    if let Some(behavior) = behavior {
        config
            .get_or_insert_with(ReasoningConfig::default)
            .prefix_mismatch_behavior = Some(behavior);
    }
    Ok(config)
}

/// A `context_management.edits` entry. Edits in the documented shapes map to their
/// [`ContextEdit`]; any other (a newer type or option) is kept verbatim for an Anthropic
/// upstream.
fn context_edit(edit: &Value) -> Result<ContextEdit, String> {
    let ty = edit
        .get("type")
        .and_then(Value::as_str)
        .ok_or("context edit missing `type`")?;
    Ok(
        typed_context_edit(ty, edit).unwrap_or_else(|| ContextEdit::Provider {
            provider: PROTOCOL.into(),
            spec: edit.clone(),
        }),
    )
}

fn typed_context_edit(ty: &str, edit: &Value) -> Option<ContextEdit> {
    // `{"type": kind, "value": n}`, with `n` a u32.
    let counted = |field: &str, kind: &str| -> Option<Option<u32>> {
        match edit.get(field) {
            None => Some(None),
            Some(v) if only_keys(v, &["type", "value"]) && v["type"] == kind => v["value"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some),
            Some(_) => None,
        }
    };
    let flag = |field: &str| match edit.get(field) {
        None => Some(false),
        Some(v) => v.as_bool(),
    };
    Some(match ty {
        "compact_20260112" => {
            if !only_keys(
                edit,
                &["type", "trigger", "instructions", "pause_after_compaction"],
            ) {
                return None;
            }
            ContextEdit::Compact {
                trigger_input_tokens: counted("trigger", "input_tokens")?,
                instructions: match edit.get("instructions") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(v.as_str()?.to_string()),
                },
                pause_after_compaction: flag("pause_after_compaction")?,
            }
        }
        "clear_tool_uses_20250919" => {
            if !only_keys(
                edit,
                &[
                    "type",
                    "trigger",
                    "keep",
                    "clear_at_least",
                    "exclude_tools",
                    "clear_tool_inputs",
                ],
            ) {
                return None;
            }
            let trigger = match edit
                .get("trigger")
                .map(|t| t.get("type").and_then(Value::as_str))
            {
                None => None,
                Some(Some("input_tokens")) => Some(ContextTrigger::InputTokens(counted(
                    "trigger",
                    "input_tokens",
                )??)),
                Some(Some("tool_uses")) => {
                    Some(ContextTrigger::ToolUses(counted("trigger", "tool_uses")??))
                }
                Some(_) => return None,
            };
            ContextEdit::ClearToolUses {
                trigger,
                keep_tool_uses: counted("keep", "tool_uses")?,
                clear_at_least_input_tokens: counted("clear_at_least", "input_tokens")?,
                exclude_tools: string_list(edit.get("exclude_tools"), "`exclude_tools`").ok()?,
                clear_tool_inputs: flag("clear_tool_inputs")?,
            }
        }
        "clear_thinking_20251015" => {
            if !only_keys(edit, &["type", "keep"]) {
                return None;
            }
            let keep = match edit.get("keep") {
                None => None,
                Some(Value::String(all)) if all == "all" => Some(ThinkingKeep::All),
                Some(_) => Some(ThinkingKeep::Turns(counted("keep", "thinking_turns")??)),
            };
            ContextEdit::ClearThinking { keep }
        }
        _ => return None,
    })
}

/// The on-demand `compaction` request (`{"type": "summarize", "instructions"?}`).
fn compaction_request(val: &Value) -> Result<CompactionRequest, String> {
    if val.get("type").and_then(Value::as_str) != Some("summarize") {
        return Err("`compaction.type` must be `summarize`".into());
    }
    let mut request = CompactionRequest::new();
    request.instructions = val
        .get("instructions")
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok(request)
}

/// `fallbacks`: `"default"` or a list of `{model, max_tokens?, thinking?, output_config?,
/// speed?}`.
fn refusal_fallbacks(val: &Value) -> Result<RefusalFallbacks, String> {
    match val {
        Value::String(s) if s == "default" => Ok(RefusalFallbacks::Default),
        Value::Array(entries) => entries
            .iter()
            .map(|entry| {
                let mut fallback =
                    FallbackModel::new(required_str(entry, "model", "fallbacks entry")?);
                fallback.max_output_tokens = entry
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .map(u32::try_from)
                    .transpose()
                    .map_err(|_| "token limit out of range")?;
                fallback.reasoning = reasoning(entry)?;
                fallback.speed = str_field(entry, "speed");
                Ok(fallback)
            })
            .collect::<Result<_, String>>()
            .map(RefusalFallbacks::Models),
        _ => Err("`fallbacks` must be `\"default\"` or an array of models".into()),
    }
}

/// The reasoning state in a thinking block's `field`: an Anthropic signature, or another
/// provider's state the gateway sent in an envelope (with whether its block was redacted).
/// `None` when the field is empty (an unsigned block).
fn signature(item: &Value, field: &str) -> Option<(OpaqueToken, Option<envelope::Wrapped>)> {
    item.get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| envelope::parse(PROTOCOL, s))
}

/// A reasoning block from a `thinking` or `redacted_thinking` block.
fn reasoning_block(item: &Value, field: &str, redacted: bool) -> ReasoningBlock {
    let mut block = ReasoningBlock::default();
    block.redacted = redacted;
    if !redacted {
        block.text = str_field(item, "thinking");
    }
    if let Some((token, wrapped)) = signature(item, field) {
        if let Some(wrapped) = wrapped {
            // Restored as the other provider produced it: redacted or not, its summary parts,
            // and without the empty text a thinking block needs but the original did not have.
            block.redacted = wrapped.redacted;
            block.text = block.text.filter(|t| !t.is_empty());
            envelope::restore_summary(&mut block, wrapped.summary);
        }
        block.signature = Some(token);
    }
    block
}

/// One content block of a message. Blocks the IR does not model (server tool calls and
/// results, MCP calls, search results, containers) are kept verbatim as opaque blocks.
fn content_block(item: &Value) -> Result<ContentBlock, String> {
    let ty = item
        .get("type")
        .and_then(Value::as_str)
        .ok_or("content block is missing its `type`")?;
    Ok(match ty {
        "text" => {
            // Citations and any other field the client got from the API and sends back:
            // an assistant turn that differs from the response invalidates the thinking
            // after it on models with preserved thinking.
            let mut extra = ContentBlock::extra_from_wire(
                item,
                &["type", "text", "citations", "cache_control"],
            );
            let citations = item
                .get("citations")
                .map(|c| Citation::list_from_wire(PROTOCOL, c))
                .unwrap_or_default();
            if citations.is_empty()
                && let Some(c) = item.get("citations")
            {
                extra.insert("citations".into(), c.clone());
            }
            ContentBlock::Text {
                text: required_str(item, "text", "text block")?.to_string(),
                cache_control: parse_cache_control(item.get("cache_control")),
                citations,
                extra,
                provider_item: Default::default(),
            }
        }
        "thinking" => ContentBlock::Reasoning(reasoning_block(item, "signature", false)),
        "redacted_thinking" => ContentBlock::Reasoning(reasoning_block(item, "data", true)),
        "tool_use" => ContentBlock::ToolUse {
            id: required_str(item, "id", "tool_use block")?.into(),
            name: required_str(item, "name", "tool_use block")?.into(),
            input: item.get("input").cloned().unwrap_or(json!({})),
            provider_item_id: None,
            extra: ContentBlock::extra_from_wire(item, &["type", "id", "name", "input"]),
        },
        "tool_result" => {
            let id = required_str(item, "tool_use_id", "tool_result block")?;
            let content = match item.get("content") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::String(s)) => vec![ToolResultContent::Text { text: s.clone() }],
                Some(Value::Array(parts)) => parts
                    .iter()
                    .map(tool_result_part)
                    .collect::<Result<_, _>>()
                    .map_err(|e| format!("tool_result `{id}`: {e}"))?,
                Some(_) => {
                    return Err(format!(
                        "tool_result `{id}`: content must be a string or an array of blocks"
                    ));
                }
            };
            ContentBlock::ToolResult {
                tool_use_id: id.to_string(),
                is_error: item
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                content,
                cache_control: parse_cache_control(item.get("cache_control")),
                // Whatever else the client sent beside the result goes back with it.
                extra: ContentBlock::extra_from_wire(
                    item,
                    &[
                        "type",
                        "tool_use_id",
                        "is_error",
                        "content",
                        "cache_control",
                    ],
                ),
            }
        }
        "image" | "document" => match media(item, ty)? {
            Some((kind, source)) => ContentBlock::Media {
                kind,
                source,
                detail: None,
                cache_control: parse_cache_control(item.get("cache_control")),
                // `title`, `context`, `citations` and the like.
                extra: ContentBlock::extra_from_wire(item, &["type", "source", "cache_control"]),
            },
            // A source the IR has no form for (`content`, a custom-content document) stays
            // as it came, for an Anthropic upstream.
            None => ContentBlock::opaque(PROTOCOL, item.clone()),
        },
        "tool_addition" => ContentBlock::ToolAddition {
            tool: tool_offer(item.get("tool"))?,
        },
        "tool_removal" => ContentBlock::ToolRemoval {
            tool: item.get("tool").and_then(ToolReference::from_wire).ok_or(
                "tool_removal needs a `tool` that is a tool, MCP tool or MCP toolset reference",
            )?,
        },
        _ => ContentBlock::opaque(PROTOCOL, item.clone()),
    })
}

/// The `tool` of a `tool_addition`: a reference, or a `tool_definition`. A definition that is a
/// plain custom tool becomes a [`ToolDefinition`]; any other (`mcp_toolset`, extra fields) is
/// kept as sent.
fn tool_offer(tool: Option<&Value>) -> Result<ToolOffer, String> {
    let tool = tool.ok_or("tool_addition is missing its `tool`")?;
    if let Some(reference) = ToolReference::from_wire(tool) {
        return Ok(ToolOffer::Reference { tool: reference });
    }
    if tool.get("type").and_then(Value::as_str) != Some("tool_definition") {
        return Err("tool_addition `tool` must be a tool reference or a `tool_definition`".into());
    }
    let definition = tool
        .get("definition")
        .filter(|d| d.is_object())
        .ok_or("tool_definition is missing its `definition`")?;
    const KNOWN: [&str; 7] = [
        "name",
        "description",
        "input_schema",
        "strict",
        "cache_control",
        "defer_loading",
        "type",
    ];
    let plain = only_keys(definition, &KNOWN)
        && definition
            .get("type")
            .is_none_or(|t| t.as_str() == Some("custom"))
        && definition.get("input_schema").is_some();
    if !plain {
        return Ok(ToolOffer::Raw {
            definition: definition.clone(),
        });
    }
    let mut def = ToolDefinition::new(
        required_str(definition, "name", "tool_definition")?,
        definition["input_schema"].clone(),
    );
    def.description = str_field(definition, "description");
    def.strict = definition
        .get("strict")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    def.cache_control = parse_cache_control(definition.get("cache_control"));
    def.defer_loading = definition
        .get("defer_loading")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(ToolOffer::Definition { definition: def })
}

/// An `image` or `document` block's kind and source, or `None` for a source type the IR does
/// not model.
fn media(item: &Value, ty: &str) -> Result<Option<(MediaKind, MediaSource)>, String> {
    let default_kind = if ty == "document" {
        MediaKind::Document
    } else {
        MediaKind::Image
    };
    let src = item
        .get("source")
        .ok_or_else(|| format!("{ty} block is missing `source`"))?;
    let what = format!("{ty} block");
    let source = match src.get("type").and_then(Value::as_str) {
        Some("base64") => MediaSource::Bytes {
            mime_type: required_str(src, "media_type", &what)?.to_string(),
            data: decode_base64(required_str(src, "data", &what)?, &what)?,
        },
        Some("text") => MediaSource::Bytes {
            mime_type: src
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("text/plain")
                .to_string(),
            data: required_str(src, "data", &what)?
                .to_string()
                .into_bytes()
                .into(),
        },
        Some("url") => MediaSource::Url {
            url: required_str(src, "url", &what)?.to_string(),
            mime_type: None,
        },
        Some("file") => MediaSource::ProviderFileRef {
            provider: PROTOCOL.into(),
            file_id: required_str(src, "file_id", &what)?.to_string(),
            mime_type: None,
        },
        Some(_) => return Ok(None),
        None => return Err(format!("{what}: source is missing its `type`")),
    };
    let kind = match &source {
        MediaSource::Bytes { mime_type, .. } if ty == "image" => media_kind(mime_type),
        _ => default_kind,
    };
    Ok(Some((kind, source)))
}

/// One block of a `tool_result`'s content.
fn tool_result_part(part: &Value) -> Result<ToolResultContent, String> {
    match part.get("type").and_then(Value::as_str) {
        Some("text") => Ok(ToolResultContent::Text {
            text: required_str(part, "text", "text block")?.to_string(),
        }),
        Some(ty @ ("image" | "document")) => Ok(match media(part, ty)? {
            Some((kind, source)) => ToolResultContent::Media {
                kind,
                source,
                extra: ContentBlock::extra_from_wire(part, &["type", "source"]),
            },
            None => ToolResultContent::Opaque {
                provider: PROTOCOL.into(),
                item: part.clone(),
            },
        }),
        // Parts the IR does not model stay as they came, for an Anthropic upstream.
        Some("search_result" | "tool_reference") => Ok(ToolResultContent::Opaque {
            provider: PROTOCOL.into(),
            item: part.clone(),
        }),
        Some(other) => Err(format!("unsupported tool_result block type `{other}`")),
        None => Err("tool_result block is missing its `type`".into()),
    }
}

/// One entry of `tools`. Custom tools become tool definitions. Anthropic server tools become
/// [`BuiltinTool`]s when the IR carries all their settings and are passed through verbatim for
/// an Anthropic upstream otherwise; none becomes a client function.
fn anthropic_tool(t: &Value, req: &mut ChatRequest) -> Result<(), String> {
    let ty = t.get("type").and_then(Value::as_str).unwrap_or("custom");
    let domains = |field: &str| string_list(t.get(field), &format!("{ty} `{field}`"));
    let max_uses = t
        .get("max_uses")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    const COMMON: [&str; 3] = ["type", "name", "cache_control"];
    let allows = |extra: &[&str]| {
        let keys: Vec<&str> = COMMON.iter().chain(extra).copied().collect();
        only_keys(t, &keys)
    };
    if ty == "custom" {
        let mut tool = ToolDefinition::new(
            required_str(t, "name", "tool")?,
            t.get("input_schema")
                .cloned()
                .unwrap_or(json!({"type":"object"})),
        );
        tool.description = str_field(t, "description");
        tool.strict = t.get("strict").and_then(Value::as_bool).unwrap_or(false);
        tool.cache_control = parse_cache_control(t.get("cache_control"));
        tool.defer_loading = t
            .get("defer_loading")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        req.tools.push(tool);
    } else if ty.starts_with("web_search_")
        && allows(&[
            "max_uses",
            "allowed_domains",
            "blocked_domains",
            "user_location",
        ])
    {
        req.builtin_tools.push(BuiltinTool::WebSearch {
            max_uses,
            allowed_domains: domains("allowed_domains")?,
            blocked_domains: domains("blocked_domains")?,
            user_location: t.get("user_location").filter(|v| !v.is_null()).cloned(),
        });
    } else if ty.starts_with("web_fetch_")
        && allows(&["max_uses", "allowed_domains", "blocked_domains"])
    {
        req.builtin_tools.push(BuiltinTool::WebFetch {
            max_uses,
            allowed_domains: domains("allowed_domains")?,
            blocked_domains: domains("blocked_domains")?,
        });
    } else if ty.starts_with("code_execution_") && allows(&[]) {
        req.builtin_tools.push(BuiltinTool::CodeExecution {});
    } else {
        req.builtin_tools.push(BuiltinTool::Provider {
            provider: PROTOCOL.into(),
            spec: t.clone(),
        });
    }
    Ok(())
}

/// An `mcp_servers` entry (`{type: "url", url, name, authorization_token, tool_configuration}`).
fn mcp_server(s: &Value) -> Result<McpServerConfig, String> {
    let mut server = McpServerConfig::new(
        required_str(s, "name", "mcp_servers entry")?,
        required_str(s, "url", "mcp_servers entry")?,
    )
    .with_allowed_tools(string_list(
        s.pointer("/tool_configuration/allowed_tools"),
        "mcp_servers `tool_configuration.allowed_tools`",
    )?);
    if let Some(token) = s.get("authorization_token").and_then(Value::as_str) {
        server = server.with_authorization_token(token);
    }
    Ok(server)
}

fn anthropic_stop_reason(reason: FinishReason, meta: &ResponseMeta) -> &'static str {
    match reason {
        FinishReason::Stop if meta.stop_sequence.is_some() => "stop_sequence",
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::ContentFilter | FinishReason::Refusal => "refusal",
        FinishReason::PauseTurn => "pause_turn",
        FinishReason::Compaction => "compaction",
        _ => "end_turn",
    }
}

/// `stop_sequence`: the stop sequence that ended a turn, or null.
fn stop_sequence(reason: FinishReason, meta: &ResponseMeta) -> Value {
    match (reason, &meta.stop_sequence) {
        (FinishReason::Stop, Some(seq)) => Value::String(seq.clone()),
        _ => Value::Null,
    }
}

/// `stop_details` for a refusal, when the upstream gave them.
fn stop_details(reason: FinishReason, meta: &ResponseMeta) -> Value {
    match reason {
        FinishReason::Refusal | FinishReason::ContentFilter => {
            meta.stop_details.clone().unwrap_or(Value::Null)
        }
        _ => Value::Null,
    }
}

/// A thinking block: the text (or summary) and the signature, Anthropic's own or another
/// provider's reasoning state in an envelope. A block with neither is not rendered; a redacted
/// block needs a signature.
fn thinking_block(rb: &ReasoningBlock) -> Option<Value> {
    let sig = rb
        .signature
        .as_ref()
        .and_then(|s| envelope::render(PROTOCOL, s, rb.redacted, &rb.summary));
    if rb.redacted {
        return sig.map(|data| json!({"type": "redacted_thinking", "data": data}));
    }
    let text = rb.text.clone().or_else(|| rb.summary_text());
    if text.as_deref().is_none_or(str::is_empty) && sig.is_none() {
        return None;
    }
    Some(json!({
        "type": "thinking",
        "thinking": text.unwrap_or_default(),
        "signature": sig.unwrap_or_default(),
    }))
}

/// A `tool_use` block: the call and the provider fields kept beside it (`caller`).
fn tool_use_block(id: &str, name: &str, input: &Value, extra: &Map<String, Value>) -> Value {
    let mut obj = extra.clone();
    obj.insert("type".into(), json!("tool_use"));
    obj.insert("id".into(), json!(id));
    obj.insert("name".into(), json!(name));
    obj.insert("input".into(), input.clone());
    Value::Object(obj)
}

/// A `text` block: the text, its Anthropic citations and the provider fields kept beside it.
fn text_block(text: &str, citations: &[Citation], extra: &Map<String, Value>) -> Value {
    let mut obj = extra.clone();
    obj.insert("type".into(), json!("text"));
    obj.insert("text".into(), json!(text));
    let cited = Citation::list_to_wire(PROTOCOL, citations);
    if !cited.is_empty() {
        obj.insert("citations".into(), Value::Array(cited));
    }
    Value::Object(obj)
}

pub(super) fn render_anthropic_messages(resp: &ChatResponse) -> Value {
    let mut content = Vec::new();
    for block in &resp.message.content {
        match block {
            ContentBlock::Reasoning(rb) => content.extend(thinking_block(rb)),
            ContentBlock::Text {
                text,
                citations,
                extra,
                ..
            } => content.push(text_block(text, citations, extra)),
            ContentBlock::ToolUse {
                id,
                name,
                input,
                extra,
                ..
            } => content.push(tool_use_block(id, name, input, extra)),
            ContentBlock::Opaque { provider, item } if provider == PROTOCOL => {
                content.push(item.clone());
            }
            ContentBlock::Opaque { provider, .. } => {
                drop_opaque(provider, IngressDialect::AnthropicMessages);
            }
            _ => {}
        }
    }
    let mut message = json!({
        "id": message_id(resp.meta.provider_response_id.as_deref()),
        "type": "message",
        "role": "assistant",
        "model": resp.meta.resolved_model,
        "content": content,
        "stop_reason": anthropic_stop_reason(resp.finish_reason, &resp.meta),
        "stop_sequence": stop_sequence(resp.finish_reason, &resp.meta),
        "usage": anthropic_usage(&resp.usage),
    });
    let details = stop_details(resp.finish_reason, &resp.meta);
    if !details.is_null() {
        message["stop_details"] = details;
    }
    if let Some(applied) = context_management(&resp.meta) {
        message["context_management"] = applied;
    }
    if let Some(list) = input_transformations(&resp.meta) {
        message["input_transformations"] = list;
    }
    message
}

/// The `input_transformations` array, when the upstream reported any.
fn input_transformations(meta: &ResponseMeta) -> Option<Value> {
    (!meta.input_transformations.is_empty()).then(|| {
        Value::Array(
            meta.input_transformations
                .iter()
                .map(InputTransformation::to_value)
                .collect(),
        )
    })
}

/// `context_management.applied_edits`, when context editing cleared anything.
fn context_management(meta: &ResponseMeta) -> Option<Value> {
    if meta.applied_context_edits.is_empty() {
        return None;
    }
    let edits: Vec<Value> = meta
        .applied_context_edits
        .iter()
        .map(|edit| {
            let mut out = json!({
                "type": edit.kind,
                "cleared_input_tokens": edit.cleared_input_tokens,
            });
            if let Some(n) = edit.cleared_tool_uses {
                out["cleared_tool_uses"] = json!(n);
            }
            if let Some(n) = edit.cleared_thinking_turns {
                out["cleared_thinking_turns"] = json!(n);
            }
            out
        })
        .collect();
    Some(json!({ "applied_edits": edits }))
}

fn message_id(provider_id: Option<&str>) -> String {
    provider_id
        .filter(|id| id.starts_with("msg_"))
        .map_or_else(|| random_id("msg_"), str::to_string)
}

/// The Anthropic `usage` object. `input_tokens` excludes cache reads and writes, which have
/// their own fields; writes are split by TTL in `cache_creation`, with writes of unknown TTL
/// counted as 5-minute writes.
pub(super) fn anthropic_usage(u: &Usage) -> Value {
    let cached = u.cached_input_tokens.unwrap_or(0);
    let write = u.cache_write_tokens.unwrap_or(0);
    let write_1h = u.cache_write_1h_tokens.unwrap_or(0).min(write);
    let write_5m = u
        .cache_write_5m_tokens
        .unwrap_or(write - write_1h)
        .min(write - write_1h);
    let mut val = json!({
        "input_tokens": u.input_tokens.saturating_sub(cached).saturating_sub(write),
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": write,
        "cache_creation": {
            "ephemeral_5m_input_tokens": write_5m,
            "ephemeral_1h_input_tokens": write_1h,
        },
    });
    let searches = u.server_tool_calls.get("web_search").copied();
    let fetches = u.server_tool_calls.get("web_fetch").copied();
    if searches.is_some() || fetches.is_some() {
        val["server_tool_use"] = json!({
            "web_search_requests": searches.unwrap_or(0),
            "web_fetch_requests": fetches.unwrap_or(0),
        });
    }
    for (field, value) in [
        ("service_tier", &u.service_tier),
        ("speed", &u.speed),
        ("inference_geo", &u.inference_geo),
    ] {
        if let Some(value) = value {
            val[field] = json!(value);
        }
    }
    if !u.iterations.is_empty() {
        val["iterations"] = u
            .iterations
            .iter()
            .map(|it| {
                let mut entry = anthropic_usage(&it.usage);
                entry["type"] = json!(it.kind);
                if let Some(model) = &it.model {
                    entry["model"] = json!(model);
                }
                entry
            })
            .collect();
    }
    val
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Thinking,
    Text,
}

/// The content block being streamed: its index in the message, its kind and the engine block
/// it renders.
struct OpenBlock {
    index: u32,
    kind: BlockKind,
    source: usize,
}

/// Streaming state for one Anthropic message stream. Content blocks get contiguous indexes in
/// the order they start; tool calls are buffered until their input is complete, so parallel
/// calls never interleave.
pub(super) struct AnthropicSse {
    id: String,
    started: bool,
    open: Option<OpenBlock>,
    next_index: u32,
    tools: ToolBuffer,
    /// Provider fields for blocks that have not opened yet, by the engine's block index.
    extras: HashMap<usize, Map<String, Value>>,
    reasoning: ReasoningFlattener,
}

impl AnthropicSse {
    pub(super) fn new(id: Option<String>) -> Self {
        Self {
            id: id.unwrap_or_else(|| random_id("msg_")),
            started: false,
            open: None,
            next_index: 0,
            tools: ToolBuffer::default(),
            extras: HashMap::new(),
            reasoning: ReasoningFlattener::default(),
        }
    }

    fn start(&mut self, model: &str, frames: &mut Vec<String>) {
        if self.started {
            return;
        }
        self.started = true;
        frames.push(sse_named(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": anthropic_usage(&Usage::default()),
                }
            }),
        ));
        frames.push(sse_named("ping", &json!({"type": "ping"})));
    }

    fn close_block(&mut self, frames: &mut Vec<String>) {
        if let Some(open) = self.open.take() {
            frames.push(sse_named(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": open.index }),
            ));
        }
    }

    /// Starts block `content_block`, closing the open one, and returns its index.
    fn open_block(&mut self, content_block: Value, frames: &mut Vec<String>) -> u32 {
        self.close_block(frames);
        let index = self.next_index;
        self.next_index += 1;
        frames.push(sse_named(
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": index,
                "content_block": content_block,
            }),
        ));
        index
    }

    /// The index of the open `kind` block rendering engine block `source`, opening one if
    /// needed.
    fn streaming_block(&mut self, kind: BlockKind, source: usize, frames: &mut Vec<String>) -> u32 {
        if let Some(open) = &self.open
            && open.kind == kind
            && open.source == source
        {
            return open.index;
        }
        let start = match kind {
            BlockKind::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
            BlockKind::Text => {
                let extra = self.extras.remove(&source).unwrap_or_default();
                text_block("", &[], &extra)
            }
        };
        let index = self.open_block(start, frames);
        self.open = Some(OpenBlock {
            index,
            kind,
            source,
        });
        index
    }

    fn delta(index: u32, delta: Value) -> String {
        sse_named(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": index, "delta": delta}),
        )
    }

    fn whole_block(&mut self, block: Value, frames: &mut Vec<String>) {
        self.open_block(block, frames);
        self.open = None;
        let index = self.next_index - 1;
        frames.push(sse_named(
            "content_block_stop",
            &json!({ "type": "content_block_stop", "index": index }),
        ));
    }

    fn tool(&mut self, tool: BufferedTool, frames: &mut Vec<String>) {
        let extra = self.extras.remove(&tool.source).unwrap_or_default();
        let index = self.open_block(
            tool_use_block(&tool.id, &tool.name, &json!({}), &extra),
            frames,
        );
        if !tool.raw_args.is_empty() {
            frames.push(Self::delta(
                index,
                json!({"type": "input_json_delta", "partial_json": tool.raw_args}),
            ));
        }
        frames.push(sse_named(
            "content_block_stop",
            &json!({ "type": "content_block_stop", "index": index }),
        ));
    }

    pub(super) fn render(&mut self, ev: &StreamEvent) -> Option<Vec<String>> {
        let mut frames = Vec::new();
        let model = match ev {
            StreamEvent::MessageStart { model, .. } => model.as_str(),
            StreamEvent::MessageEnd { meta, .. } => meta.resolved_model.as_str(),
            _ => "",
        };
        self.start(model, &mut frames);
        match ev {
            StreamEvent::ToolUseStart { .. }
            | StreamEvent::ToolUseInputDelta { .. }
            | StreamEvent::ToolUseEnd { .. } => {
                for tool in self.tools.push(ev)? {
                    self.tool(tool, &mut frames);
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
                    let index =
                        self.streaming_block(BlockKind::Thinking, *block_index, &mut frames);
                    frames.push(Self::delta(
                        index,
                        json!({"type": "thinking_delta", "thinking": txt}),
                    ));
                }
            }
            StreamEvent::ReasoningSignature {
                block_index,
                signature,
                redacted,
            } => {
                // Another provider's state goes in an envelope, so it can be replayed to it.
                let summary = self.reasoning.summary(*block_index);
                if let Some(value) = envelope::render(PROTOCOL, signature, *redacted, summary) {
                    if *redacted {
                        self.close_block(&mut frames);
                        self.whole_block(
                            json!({"type": "redacted_thinking", "data": value}),
                            &mut frames,
                        );
                    } else {
                        let index =
                            self.streaming_block(BlockKind::Thinking, *block_index, &mut frames);
                        frames.push(Self::delta(
                            index,
                            json!({"type": "signature_delta", "signature": value}),
                        ));
                    }
                }
            }
            StreamEvent::TextDelta {
                block_index, text, ..
            } => {
                let index = self.streaming_block(BlockKind::Text, *block_index, &mut frames);
                frames.push(Self::delta(
                    index,
                    json!({"type": "text_delta", "text": text}),
                ));
            }
            StreamEvent::BlockExtra { block_index, extra } => {
                self.extras
                    .entry(*block_index)
                    .or_default()
                    .extend(extra.clone());
            }
            StreamEvent::Citation {
                block_index,
                citation: Some(citation),
                ..
            } if citation.protocol == PROTOCOL => {
                let index = self.streaming_block(BlockKind::Text, *block_index, &mut frames);
                frames.push(Self::delta(
                    index,
                    json!({"type": "citations_delta", "citation": citation.to_wire()}),
                ));
            }
            StreamEvent::OpaqueBlock { provider, item, .. } => {
                if provider == PROTOCOL {
                    self.whole_block(item.clone(), &mut frames);
                } else {
                    drop_opaque(provider, IngressDialect::AnthropicMessages);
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
                self.close_block(&mut frames);
                let mut delta = json!({
                    "stop_reason": anthropic_stop_reason(*finish_reason, meta),
                    "stop_sequence": stop_sequence(*finish_reason, meta),
                });
                let details = stop_details(*finish_reason, meta);
                if !details.is_null() {
                    delta["stop_details"] = details;
                }
                let mut event = json!({"type": "message_delta", "delta": delta, "usage": anthropic_usage(usage)});
                if let Some(applied) = context_management(meta) {
                    event["context_management"] = applied;
                }
                // The array reaches this stream with the last event, not `message_start`, which
                // was sent before the upstream said anything.
                if let Some(list) = input_transformations(meta) {
                    event["input_transformations"] = list;
                }
                frames.push(sse_named("message_delta", &event));
                frames.push(sse_named(
                    "message_stop",
                    &json!({ "type": "message_stop" }),
                ));
            }
            _ => {}
        }
        Some(frames)
    }
}
