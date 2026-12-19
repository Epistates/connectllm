use crate::protocols::anthropic_context;
use crate::protocols::claude::{
    BLOCK_BINDING_BETA, CLEAR_AT_BETA, ClaudeRules, DEFAULT_MAX_TOKENS, FAST_MODE_BETA, FastMode,
    INLINE_TOOLS_BETA, MCP_CLIENT_BETA, TOOL_CHANGES_BETA, apply_block_binding, degrade,
    downgrade_forced_tool_choice, drop_prefill, enforce_claude_sampling, excess_cache_breakpoints,
    map_claude_stop_reason, parse_claude_model, plan_claude_thinking,
    strip_thinking_incompatible_sampling,
};
use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{
    MAX_DISCOVERY_PAGES, StreamMeta, append_query_pair, check_discovery_cancelled, json_body,
    unknown_input,
};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::time::parse_rfc3339_epoch_secs;
use crate::transport::{
    HttpTransport, RawHttpEndpoint, extract_rate_limits, extract_request_id, forward_raw_transport,
};
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, BuiltinTool, CacheControl, CacheTtl, CallContext,
    CapabilityLevel, ChatModel, ChatRequest, ChatResponse, Citation, ClearAt, ContentBlock,
    DiscoveredModel, ErrorProvenance, FinishReason, InputTransformation, LlmError, MediaKind,
    MediaSource, Message, ModelCapabilities, ModelDiscovery, OpaqueToken, RawHttpRequest,
    ReasoningBlock, ResponseMeta, Role, StreamEvent, TokenCountInput, TokenCountModel,
    TokenCountRequest, TokenCountResponse, ToolChoice, ToolDefinition, ToolOffer,
    ToolResultContent, Usage, UsageIteration, WireProtocol,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Adapter for the Anthropic Messages API (`POST /v1/messages`).
///
/// Implements chat (unary and SSE streaming), token counting (`/v1/messages/count_tokens`),
/// model discovery (`/v1/models`) and raw pass-through. Every request carries
/// `anthropic-version: 2023-06-01`; `anthropic-beta` flags are added for features the request
/// uses (MCP servers, fast mode on models where it is a research preview, context editing,
/// compaction, refusal fallbacks, `prefix_mismatch_behavior`, turn-scoped system messages) after
/// any set with
/// [`with_beta_headers`](Self::with_beta_headers).
///
/// [`ChatRequest::context_edits`] map to `context_management`, [`ChatRequest::compaction`] to
/// on-demand `compaction` and [`ChatRequest::refusal_fallbacks`] to `fallbacks`. Compaction
/// and `fallback` blocks come back as [`ContentBlock::Opaque`] and are sent back verbatim;
/// before the last `fallback` block of a turn, what the declined model produced (thinking,
/// client tool calls, unanswered server tool calls) is left out, as the API requires.
/// [`Usage::iterations`] reports each compaction pass and fallback attempt with its model,
/// [`ResponseMeta::served_by_fallback`] and the served model in
/// [`ResponseMeta::resolved_model`] say a fallback answered, and
/// [`ResponseMeta::applied_context_edits`] what context editing cleared.
///
/// Requests follow each Claude model's published rules (sampling, forced tool choice,
/// thinking modes and effort levels, prefill, Priority Tier, fast mode), adjusting or
/// rejecting what a model would refuse according to the call's
/// [`DegradationPolicy`](connectllm_core::DegradationPolicy). Server tool calls and results
/// (web search, web fetch, code execution, MCP) come back as
/// [`ContentBlock::Opaque`] blocks and are replayed verbatim on the next request.
#[derive(Clone)]
pub struct AnthropicAdapter {
    pub(crate) endpoint_id: String,
    pub(crate) base_url: String,
    pub(crate) transport: HttpTransport,
    pub(crate) signer: Arc<dyn AuthSigner>,
    capabilities: BTreeMap<String, ModelCapabilities>,
    beta_headers: Vec<String>,
}

impl AnthropicAdapter {
    /// Builds an adapter for the Anthropic Messages API at `base_url` (for example
    /// `https://api.anthropic.com`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer`; the transport rejects any URL whose host the signer's
    /// host policy does not allow, before and after signing.
    pub fn new(
        endpoint_id: impl Into<String>,
        base_url: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        Self {
            endpoint_id: endpoint_id.into(),
            base_url: base_url.into(),
            transport,
            signer,
            capabilities: BTreeMap::new(),
            beta_headers: Vec::new(),
        }
    }

    /// Whether `base_url` is Anthropic's own API rather than a proxy or a compatible host.
    fn is_first_party(&self) -> bool {
        url::Url::parse(&self.base_url)
            .ok()
            .and_then(|u| {
                u.host_str()
                    .map(|h| h.eq_ignore_ascii_case("api.anthropic.com"))
            })
            .unwrap_or(false)
    }

    /// Overrides the capabilities reported for `model`.
    ///
    /// Models without an override get the built-in defaults: native streaming, tools,
    /// reasoning, prompt caching and vision, and native or emulated JSON schema depending on
    /// the model family.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
    }

    /// Sets `anthropic-beta` flags sent on chat, token-count and batch requests, replacing any
    /// set before.
    ///
    /// Flags are trimmed, empty ones are dropped and duplicates of the flags the adapter adds
    /// itself are sent once.
    pub fn with_beta_headers(mut self, betas: Vec<String>) -> Self {
        self.beta_headers = betas;
        self
    }

    pub(crate) fn collect_betas(&self, req: &ChatRequest, out: &mut Vec<String>) {
        let mut push_unique = |val: &str| {
            let trimmed = val.trim();
            if !trimmed.is_empty() && !out.iter().any(|b| b == trimmed) {
                out.push(trimmed.to_string());
            }
        };
        // A configured value may itself be a comma-separated list. The request's own flags
        // follow the adapter's.
        let configured: Vec<&str> = self
            .beta_headers
            .iter()
            .chain(&req.provider_betas)
            .flat_map(|b| b.split(','))
            .map(str::trim)
            .collect();
        for beta in &configured {
            push_unique(beta);
        }
        // A configured fallback beta (`server-side-fallback-2026-06-01`) is the caller's
        // choice; the API rejects any other.
        let has_fallback_beta = configured
            .iter()
            .any(|b| b.starts_with("server-side-fallback-"));
        for beta in anthropic_context::context_betas(req) {
            if !(has_fallback_beta && beta == anthropic_context::REFUSAL_FALLBACK_BETA) {
                push_unique(beta);
            }
        }
        // A newer MCP connector beta (`mcp-client-2026-09-15`) includes the one added here.
        let has_mcp_beta = configured.iter().any(|b| b.starts_with("mcp-client-"));
        if !has_mcp_beta
            && (!req.mcp_servers.is_empty() || req.extra_params.contains_key("mcp_servers"))
        {
            push_unique("mcp-client-2025-11-20");
        }
        if req
            .reasoning
            .as_ref()
            .is_some_and(|r| r.prefix_mismatch_behavior.is_some())
        {
            push_unique(BLOCK_BINDING_BETA);
        }
        let rules = ClaudeRules::for_model(&req.model);
        if req.messages.iter().any(|m| {
            m.role == Role::System
                && m.clear_at == Some(ClearAt::NextUserMessage)
                && rules.is_none_or(|r| r.mid_conversation_system)
        }) {
            push_unique(CLEAR_AT_BETA);
        }
        // A tool change needs `inline-tools-2026-09-15` when it defines a tool in the message
        // and `mid-conversation-tool-changes-2026-07-01` when it only names declared tools. A
        // newer beta of either family that the caller configured includes the one added here.
        if rules.is_none_or(|r| r.mid_conversation_system) {
            let mut defines = false;
            let mut mcp_toolset = false;
            let mut names = false;
            for block in req
                .messages
                .iter()
                .filter(|m| m.role == Role::System)
                .flat_map(|m| &m.content)
            {
                match block {
                    ContentBlock::ToolAddition {
                        tool: ToolOffer::Definition { .. },
                    } => defines = true,
                    ContentBlock::ToolAddition {
                        tool: ToolOffer::Raw { definition },
                    } => {
                        defines = true;
                        mcp_toolset |=
                            definition.get("type").and_then(Value::as_str) == Some("mcp_toolset");
                    }
                    ContentBlock::ToolAddition { .. } | ContentBlock::ToolRemoval { .. } => {
                        names = true
                    }
                    _ => {}
                }
            }
            let has = |prefix: &str| configured.iter().any(|b| b.starts_with(prefix));
            if defines && !has("inline-tools-") {
                push_unique(INLINE_TOOLS_BETA);
            } else if names
                && !defines
                && !has("inline-tools-")
                && !has("mid-conversation-tool-changes-")
            {
                push_unique(TOOL_CHANGES_BETA);
            }
            if mcp_toolset && !has("mcp-client-") {
                push_unique(MCP_CLIENT_BETA);
            }
        }
        // The Files API and one-hour cache TTLs are generally available and need no beta.
        if req.speed.as_deref() == Some("fast")
            && ClaudeRules::for_model(&req.model).is_some_and(|r| r.fast_mode == FastMode::Beta)
        {
            push_unique(FAST_MODE_BETA);
        }
    }

    pub(crate) fn base_headers(&self) -> Vec<(String, String)> {
        vec![("anthropic-version".into(), ANTHROPIC_VERSION.into())]
    }

    pub(crate) fn request_headers(&self, req: &ChatRequest) -> Vec<(String, String)> {
        let mut headers = self.base_headers();
        let mut betas = Vec::new();
        self.collect_betas(req, &mut betas);
        if !betas.is_empty() {
            headers.push(("anthropic-beta".into(), betas.join(",")));
        }
        headers
    }

    fn chat_req_for_count_tokens(&self, req: &TokenCountRequest) -> Result<ChatRequest, LlmError> {
        match &req.input {
            TokenCountInput::Chat(chat_req) => {
                let mut cloned = (**chat_req).clone();
                if !req.model.is_empty() {
                    cloned.model = req.model.clone();
                }
                Ok(cloned)
            }
            TokenCountInput::Text { text } => Ok(ChatRequest::new(
                req.model.clone(),
                vec![Message::user(text.clone())],
            )),
            _ => Err(unknown_input(
                "token count input",
                &self.endpoint_id,
                &req.model,
            )),
        }
    }

    pub(crate) fn build_count_tokens_body(
        &self,
        ctx: &CallContext,
        req: &TokenCountRequest,
    ) -> Result<(Value, Vec<String>), LlmError> {
        let chat_req = self.chat_req_for_count_tokens(req)?;
        let (mut body, _emulated, warnings) = self.build_request_body(ctx, &chat_req, false)?;
        if let Some(obj) = body.as_object_mut() {
            for key in [
                "max_tokens",
                "stream",
                "temperature",
                "top_p",
                "top_k",
                "stop_sequences",
                "service_tier",
                "metadata",
                "speed",
                "inference_geo",
                // The token counter ignores `compaction`, and fallbacks only change who answers.
                "compaction",
                "fallbacks",
            ] {
                obj.remove(key);
            }
        }
        Ok((body, warnings))
    }

    pub(crate) fn parse_count_tokens_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<TokenCountResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid Anthropic count_tokens JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        let input_tokens = val
            .get("input_tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| LlmError::InvalidRequest {
                message: "Anthropic count_tokens response missing `input_tokens`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            })?;
        let cached_input_tokens = val.get("cache_read_input_tokens").and_then(Value::as_u64);

        Ok({
            let mut resp = TokenCountResponse::default();
            resp.input_tokens = input_tokens;
            resp.cached_input_tokens = cached_input_tokens;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "anthropic_messages".into();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta
            };
            resp
        })
    }

    pub(crate) fn build_request_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<(Value, Option<String>, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let derived_caps = self.capabilities(&req.model);
        let schema_plan = preflight_response_format(
            WireProtocol::AnthropicMessages,
            &self.endpoint_id,
            &req.model,
            derived_caps.as_ref(),
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;

        let rules = ClaudeRules::for_model_or_legacy(&req.model);
        let known_model = ClaudeRules::for_model(&req.model).is_some();
        // A model that takes no system message in the middle of a conversation gets the tool
        // changes as part of its tool list and the other messages as user messages in place.
        let (folded, in_place) = if known_model && !rules.mid_conversation_system {
            let folded = crate::protocols::tool_changes::fold_tool_changes(
                ctx,
                &self.endpoint_id,
                "Anthropic Messages on this model",
                req,
                &mut warnings,
            )?;
            let in_place = crate::protocols::tool_changes::in_place_system_as_user(
                ctx,
                &self.endpoint_id,
                "Anthropic Messages on this model",
                folded.as_ref().unwrap_or(req),
                &mut warnings,
            )?;
            (folded, in_place)
        } else {
            (None, None)
        };
        let req = in_place.as_ref().or(folded.as_ref()).unwrap_or(req);
        if let Some(bad) = req.misplaced_system_messages().first() {
            return Err(LlmError::invalid_request(format!(
                "messages[{}]: {}",
                bad.index, bad.reason
            )));
        }
        if req.logprobs.is_some() {
            match ctx.degradation {
                connectllm_core::DegradationPolicy::WarnAndDrop => {
                    warnings.push("Anthropic Messages does not support logprobs; dropped".into());
                }
                // Strict, Emulate (nothing emulates logprobs), and any newer policy.
                _ => {
                    return Err(LlmError::unsupported(
                        "logprobs",
                        self.endpoint_id.clone(),
                        req.model.clone(),
                    ));
                }
            }
        }

        let mut system_blocks: Vec<Value> = Vec::new();
        let mut messages: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System
                    if msg.clear_at.is_some()
                        || crate::protocols::tool_changes::has_tool_change(msg) =>
                {
                    if let Some(entry) = self.encode_in_place_system(msg, &mut warnings)? {
                        // Never merged with a neighbour: it keeps its place in the prompt.
                        messages.push(entry);
                    }
                }
                Role::System | Role::Developer => {
                    for block in &msg.content {
                        if let ContentBlock::Text {
                            text,
                            cache_control,
                            ..
                        } = block
                        {
                            let mut obj = json!({ "type": "text", "text": text });
                            if let Some(cc) = cache_control {
                                obj["cache_control"] = encode_cache_control(cc);
                            }
                            system_blocks.push(obj);
                        }
                    }
                }
                Role::User | Role::Assistant | Role::Tool => {
                    let role_str = match msg.role {
                        Role::Assistant => "assistant",
                        Role::User | Role::Tool => "user",
                        _ => unreachable!(),
                    };
                    let mut content_arr: Vec<Value> = Vec::new();
                    for block in &msg.content {
                        match block {
                            ContentBlock::Text {
                                text,
                                cache_control,
                                citations,
                                extra,
                                ..
                            } => {
                                // Whatever the API returned beside the text goes back with it:
                                // an assistant turn that differs from the response invalidates
                                // the thinking after it on models with preserved thinking.
                                let mut obj = extra.clone();
                                obj.insert("type".into(), json!("text"));
                                obj.insert("text".into(), json!(text));
                                let cited = Citation::list_to_wire("anthropic", citations);
                                if !cited.is_empty() {
                                    obj.insert("citations".into(), Value::Array(cited));
                                }
                                let mut obj = Value::Object(obj);
                                if let Some(cc) = cache_control {
                                    obj["cache_control"] = encode_cache_control(cc);
                                }
                                content_arr.push(obj);
                            }
                            ContentBlock::Reasoning(rb) => {
                                if let Some(sig) = &rb.signature
                                    && sig.protocol == "anthropic"
                                {
                                    if rb.redacted {
                                        content_arr.push(json!({
                                            "type": "redacted_thinking",
                                            "data": sig.value,
                                        }));
                                    } else {
                                        // Empty text is valid: models with thinking
                                        // `display: "omitted"` return only the signature.
                                        content_arr.push(json!({
                                            "type": "thinking",
                                            "thinking": rb.text.as_deref().unwrap_or_default(),
                                            "signature": sig.value,
                                        }));
                                    }
                                }
                            }
                            ContentBlock::ToolUse {
                                id,
                                name,
                                input,
                                extra,
                                ..
                            } => {
                                // `caller` and any other field the API returned beside the call.
                                let mut obj = extra.clone();
                                obj.insert("type".into(), json!("tool_use"));
                                obj.insert("id".into(), json!(id));
                                obj.insert("name".into(), json!(name));
                                obj.insert("input".into(), input.clone());
                                content_arr.push(Value::Object(obj));
                            }
                            ContentBlock::ToolResult {
                                extra,
                                tool_use_id,
                                is_error,
                                content,
                                cache_control,
                            } => {
                                let mut parts: Vec<Value> = Vec::with_capacity(content.len());
                                for c in content {
                                    match c {
                                        ToolResultContent::Text { text } => {
                                            parts.push(json!({ "type": "text", "text": text }));
                                        }
                                        ToolResultContent::Json { value } => parts.push(json!({
                                            "type": "text",
                                            "text": serde_json::to_string(value).unwrap_or_default()
                                        })),
                                        ToolResultContent::Media {
                                            extra,
                                            kind,
                                            source,
                                        } => {
                                            if let Some(part) = self.encode_media_block(
                                                ctx,
                                                req,
                                                *kind,
                                                source,
                                                extra,
                                                &mut warnings,
                                            )? {
                                                parts.push(part);
                                            }
                                        }
                                        ToolResultContent::Opaque { provider, item } => {
                                            if let Some(item) = crate::protocols::replay_opaque(
                                                "anthropic",
                                                provider,
                                                item,
                                                &mut warnings,
                                            ) {
                                                parts.push(item.clone());
                                            }
                                        }
                                        _ => {
                                            return Err(unknown_input(
                                                "tool result content",
                                                &self.endpoint_id,
                                                &req.model,
                                            ));
                                        }
                                    }
                                }
                                // Fields the API or the client put beside the result go back
                                // with it.
                                let mut obj = extra.clone();
                                obj.insert("type".into(), json!("tool_result"));
                                obj.insert("tool_use_id".into(), json!(tool_use_id));
                                obj.insert("is_error".into(), json!(is_error));
                                obj.insert("content".into(), Value::Array(parts));
                                let mut obj = Value::Object(obj);
                                if let Some(cc) = cache_control {
                                    obj["cache_control"] = encode_cache_control(cc);
                                }
                                content_arr.push(obj);
                            }
                            ContentBlock::Media {
                                kind,
                                source,
                                cache_control,
                                extra,
                                ..
                            } => {
                                if let Some(mut obj) = self.encode_media_block(
                                    ctx,
                                    req,
                                    *kind,
                                    source,
                                    extra,
                                    &mut warnings,
                                )? {
                                    if let Some(cc) = cache_control {
                                        obj["cache_control"] = encode_cache_control(cc);
                                    }
                                    content_arr.push(obj);
                                }
                            }
                            ContentBlock::Compaction { .. } => {}
                            ContentBlock::ToolAddition { .. }
                            | ContentBlock::ToolRemoval { .. } => {
                                return Err(LlmError::invalid_request(
                                    "tool changes belong in a system message; a user or assistant message cannot hold one",
                                ));
                            }
                            ContentBlock::Opaque { provider, item } => {
                                if let Some(item) = crate::protocols::replay_opaque(
                                    "anthropic",
                                    provider,
                                    item,
                                    &mut warnings,
                                ) {
                                    content_arr.push(item.clone());
                                }
                            }
                            _ => {
                                return Err(unknown_input(
                                    "content block",
                                    &self.endpoint_id,
                                    &req.model,
                                ));
                            }
                        }
                    }
                    crate::protocols::push_merging_role(
                        &mut messages,
                        role_str,
                        "content",
                        content_arr,
                    );
                }
                _ => {
                    return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                }
            }
        }

        anthropic_context::drop_blocks_before_fallback(&mut messages, &mut warnings);

        if messages.last().is_some_and(is_prefill)
            && drop_prefill(
                ctx,
                &self.endpoint_id,
                &req.model,
                &rules,
                "Anthropic",
                &mut warnings,
            )?
        {
            messages.pop();
        }

        let mut body = Map::new();
        body.insert("model".into(), Value::String(req.model.clone()));
        body.insert(
            "max_tokens".into(),
            json!(req.max_output_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
        );
        body.insert("messages".into(), Value::Array(messages));
        if stream {
            body.insert("stream".into(), Value::Bool(true));
        }
        if let Some(temp) = req.temperature {
            body.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = req.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if !req.stop_sequences.is_empty() {
            body.insert("stop_sequences".into(), json!(req.stop_sequences));
        }

        // Eager input streaming turns off the API's own input validation, and proxies or
        // Anthropic-compatible hosts can reject the field, so it is only sent to Anthropic's
        // own API, and never for `strict` tools, whose schema guarantee it would void.
        let eager_input_streaming = stream && self.is_first_party();
        let mut tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut tool = encode_tool_definition(t);
                // Stream tool arguments as they are generated rather than in one burst.
                if eager_input_streaming && !t.strict {
                    tool["eager_input_streaming"] = Value::Bool(true);
                }
                tool
            })
            .collect();

        let mut output_config = Map::new();
        let mut emulated_tool_name: Option<String> = None;
        let mut tool_choice: Option<Value> = None;
        match schema_plan {
            SchemaPlan::EmulatedTool {
                name,
                description,
                schema,
            } => {
                let mut tool = json!({
                    "name": name,
                    "input_schema": schema,
                });
                if let Some(desc) = description {
                    tool["description"] = Value::String(desc);
                }
                tools.push(tool);
                tool_choice = Some(json!({ "type": "tool", "name": name }));
                emulated_tool_name = Some(name);
            }
            SchemaPlan::NativeSchema(schema) => {
                output_config.insert(
                    "format".into(),
                    json!({ "type": "json_schema", "schema": schema }),
                );
            }
            SchemaPlan::PromptHint(schema) => {
                system_blocks.push(json!({
                    "type": "text",
                    "text": crate::schema::prompt_hint(&schema),
                }));
            }
            SchemaPlan::JsonObject | SchemaPlan::NoSchema => {
                if let Some(choice) = &req.tool_choice {
                    tool_choice = Some(match choice {
                        ToolChoice::Auto => json!({ "type": "auto" }),
                        ToolChoice::None => json!({ "type": "none" }),
                        ToolChoice::Required => json!({ "type": "any" }),
                        ToolChoice::Named { name } => json!({ "type": "tool", "name": name }),
                        _ => {
                            return Err(unknown_input(
                                "tool choice",
                                &self.endpoint_id,
                                &req.model,
                            ));
                        }
                    });
                }
            }
        }
        if is_forced_choice(tool_choice.as_ref())
            && downgrade_forced_tool_choice(
                ctx,
                &self.endpoint_id,
                &req.model,
                &rules,
                "Anthropic",
                &mut warnings,
            )?
        {
            // `strict` keeps the arguments schema-valid once the model chooses the tool.
            if let Some(name) = tool_choice
                .as_ref()
                .and_then(|c| c.get("name"))
                .and_then(Value::as_str)
                && let Some(tool) = tools
                    .iter_mut()
                    .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
                && tool["input_schema"].get("additionalProperties") == Some(&Value::Bool(false))
            {
                tool["strict"] = Value::Bool(true);
            }
            tool_choice = Some(json!({ "type": "auto" }));
        }
        let forced_tool_choice = is_forced_choice(tool_choice.as_ref());

        let mut plan = plan_claude_thinking(
            ctx,
            &self.endpoint_id,
            &req.model,
            &rules,
            req.reasoning.as_ref(),
            forced_tool_choice,
            req.max_output_tokens,
            "Anthropic",
            &mut warnings,
        )?;
        apply_block_binding(
            &self.endpoint_id,
            &req.model,
            req.reasoning.as_ref(),
            &mut plan,
        )?;
        enforce_claude_sampling(
            ctx,
            &self.endpoint_id,
            &req.model,
            &rules,
            &mut body,
            &["temperature", "top_p"],
            "Anthropic",
            &mut warnings,
        )?;
        if plan.thinking_on() {
            strip_thinking_incompatible_sampling(
                &mut body,
                "temperature",
                "top_p",
                "Anthropic",
                &mut warnings,
            );
        }
        if let Some(thinking) = plan.thinking {
            body.insert("thinking".into(), thinking);
        }
        if let Some(eff) = plan.effort {
            output_config.insert("effort".into(), Value::String(eff.into()));
        }
        if let Some(max_tokens) = plan.max_tokens {
            body.insert("max_tokens".into(), json!(max_tokens));
        }

        for tool in &req.builtin_tools {
            if let Some(encoded) =
                self.encode_builtin_tool(ctx, req, &rules, tool, &mut warnings)?
            {
                tools.push(encoded);
            }
        }
        reject_duplicate_tool_names(&tools)?;

        let mut mcp_servers: Vec<Value> = Vec::with_capacity(req.mcp_servers.len());
        for server in &req.mcp_servers {
            let mut entry = json!({
                "type": "url",
                "url": server.server_url,
                "name": server.server_label,
            });
            let auth_token = server.authorization_token.clone().or_else(|| {
                server
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                    .map(|(_, v)| {
                        let trimmed = v.trim();
                        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                            trimmed[7..].trim().to_string()
                        } else {
                            trimmed.to_string()
                        }
                    })
            });
            if let Some(tok) = auth_token {
                entry["authorization_token"] = Value::String(tok);
            }
            mcp_servers.push(entry);
            // A server may be referenced by one toolset only. One the caller supplied (an
            // Anthropic `mcp_toolset` among the provider tools, with its own per-tool
            // configuration) wins over the one built from `allowed_tools`.
            if has_toolset(&tools, &server.server_label) {
                continue;
            }
            let mut toolset = json!({
                "type": "mcp_toolset",
                "mcp_server_name": server.server_label,
            });
            if !server.allowed_tools.is_empty() {
                toolset["default_config"] = json!({ "enabled": false });
                toolset["configs"] = Value::Object(
                    server
                        .allowed_tools
                        .iter()
                        .map(|name| (name.clone(), json!({ "enabled": true })))
                        .collect(),
                );
            }
            tools.push(toolset);
        }
        if let Some(Value::Array(extra_mcp)) = req.extra_params.get("mcp_servers") {
            for server in extra_mcp {
                // Every server needs exactly one `mcp_toolset`; add one unless already given.
                if let Some(name) = server.get("name").and_then(Value::as_str)
                    && !has_toolset(&tools, name)
                {
                    tools.push(json!({ "type": "mcp_toolset", "mcp_server_name": name }));
                }
                mcp_servers.push(server.clone());
            }
        }

        if req.parallel_tool_calls == Some(false) && !tools.is_empty() {
            let choice = tool_choice.get_or_insert_with(|| json!({ "type": "auto" }));
            if choice.get("type").and_then(Value::as_str) != Some("none") {
                choice["disable_parallel_tool_use"] = Value::Bool(true);
            }
        }
        if let Some(choice) = tool_choice {
            body.insert("tool_choice".into(), choice);
        }
        if !output_config.is_empty() {
            body.insert("output_config".into(), Value::Object(output_config));
        }
        if !system_blocks.is_empty() {
            body.insert("system".into(), Value::Array(system_blocks));
        }
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
        }
        if !mcp_servers.is_empty() {
            body.insert("mcp_servers".into(), Value::Array(mcp_servers));
        }

        self.encode_service_options(ctx, req, &rules, known_model, &mut body, &mut warnings)?;
        anthropic_context::encode_context_management(
            ctx,
            &self.endpoint_id,
            req,
            &rules,
            known_model,
            &mut body,
            &mut warnings,
        )?;
        anthropic_context::encode_refusal_fallbacks(
            ctx,
            &self.endpoint_id,
            req,
            &rules,
            known_model,
            forced_tool_choice,
            &mut body,
            &mut warnings,
        )?;

        for (k, v) in &req.extra_params {
            super::validate_extra(k)?;
            if k == "mcp_servers" && body.contains_key("mcp_servers") {
                continue;
            }
            body.insert(k.clone(), v.clone());
        }

        // A top-level `cache_control` (automatic caching) takes a slot too; it sits last.
        let top_level = usize::from(body.contains_key("cache_control"));
        let breakpoints = cache_breakpoints(&mut body);
        let excess = excess_cache_breakpoints(
            ctx,
            &self.endpoint_id,
            &req.model,
            breakpoints.len() + top_level,
            "Anthropic",
            &mut warnings,
        )?;
        for block in breakpoints.into_iter().take(excess) {
            block.remove("cache_control");
        }

        Ok((Value::Object(body), emulated_tool_name, warnings))
    }

    pub(crate) fn parse_response(
        &self,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        emulated_tool_name: Option<&str>,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid Anthropic Messages JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        self.parse_response_value(
            val,
            provider_request_id,
            total_latency_ms,
            emulated_tool_name,
            warnings,
        )
    }

    /// [`Self::parse_response`] for a body that is already parsed, such as one row of a batch
    /// result file.
    pub(crate) fn parse_response_value(
        &self,
        val: Value,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        emulated_tool_name: Option<&str>,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let response_id = val.get("id").and_then(Value::as_str).map(str::to_string);
        let model = val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        let mut blocks: Vec<ContentBlock> = Vec::new();
        let mut extracted_emulated_schema = false;

        if let Some(items) = val.get("content").and_then(Value::as_array) {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = item.get("text").and_then(Value::as_str) {
                            let mut extra =
                                ContentBlock::extra_from_wire(item, &["type", "text", "citations"]);
                            let citations = item
                                .get("citations")
                                .map(|c| Citation::list_from_wire("anthropic", c))
                                .unwrap_or_default();
                            // A `citations` that is null or empty is kept as it came.
                            if citations.is_empty()
                                && let Some(c) = item.get("citations")
                            {
                                extra.insert("citations".into(), c.clone());
                            }
                            blocks.push(ContentBlock::Text {
                                text: t.to_string(),
                                cache_control: None,
                                citations,
                                extra,
                                provider_item: Default::default(),
                            });
                        }
                    }
                    Some("thinking") => {
                        let text = item
                            .get("thinking")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let signature = item
                            .get("signature")
                            .and_then(Value::as_str)
                            .map(|s| OpaqueToken::new("anthropic", s));
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.text = text;
                            block.signature = signature;
                            block
                        }));
                    }
                    Some("redacted_thinking") => {
                        let signature = item
                            .get("data")
                            .and_then(Value::as_str)
                            .map(|s| OpaqueToken::new("anthropic", s));
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.signature = signature;
                            block.redacted = true;
                            block
                        }));
                    }
                    Some("tool_use") => {
                        let id = item
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let input = item.get("input").cloned().unwrap_or(Value::Null);
                        if emulated_tool_name.is_some_and(|em| em == name) {
                            extracted_emulated_schema = true;
                            let json_text =
                                serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                            blocks.push(ContentBlock::text(json_text));
                        } else {
                            blocks.push(ContentBlock::ToolUse {
                                id,
                                name,
                                input,
                                provider_item_id: None,
                                extra: ContentBlock::extra_from_wire(
                                    item,
                                    &["type", "id", "name", "input"],
                                ),
                            });
                        }
                    }
                    // Server tool calls and results, MCP calls and results, compaction
                    // and any newer block: kept verbatim for replay on the next turn, which
                    // a `pause_turn` continuation needs.
                    Some(_) => blocks.push(ContentBlock::opaque("anthropic", item.clone())),
                    None => {}
                }
            }
        }

        let finish_reason = if extracted_emulated_schema {
            FinishReason::Stop
        } else {
            map_stop_reason(val.get("stop_reason").and_then(Value::as_str))
        };
        let usage = val.get("usage").map(parse_usage).unwrap_or_default();
        let served_by_fallback = anthropic_context::fallback_model(&usage).is_some();
        let applied_context_edits = anthropic_context::applied_edits(&val);
        let input_transformations =
            InputTransformation::list_from_value(val.get("input_transformations"));

        Ok({
            let mut resp = ChatResponse::new(Message::new(Role::Assistant, blocks), finish_reason);
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "anthropic_messages".into();
                meta.resolved_model = model;
                meta.stop_details = val.get("stop_details").filter(|d| !d.is_null()).cloned();
                meta.stop_sequence = val
                    .get("stop_sequence")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                meta.served_by_fallback = served_by_fallback;
                meta.applied_context_edits = applied_context_edits;
                meta.input_transformations = input_transformations;
                meta.provider_request_id = provider_request_id;
                meta.provider_response_id = response_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta
            };
            resp.raw = Some(val);
            resp
        })
    }
}

impl AnthropicAdapter {
    /// A mid-conversation system message ([`Message::clear_at`]) as a `role: "system"` entry
    /// that stays where it is in `messages`, or `None` when the model doesn't accept one (a
    /// warning under the call's degradation policy, an error under `Strict`) or it holds no
    /// text. A turn-scoped one is text only and carries no `cache_control`.
    fn encode_in_place_system(
        &self,
        msg: &Message,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        let turn_scoped = msg.clear_at == Some(ClearAt::NextUserMessage);
        let mut blocks = Vec::new();
        for block in &msg.content {
            if crate::protocols::tool_changes::is_tool_change(block) {
                if turn_scoped {
                    return Err(LlmError::invalid_request(
                        "a tool change cannot be in a turn-scoped system message (`clear_at: next_user_message`); send it with `clear_at: never`",
                    ));
                }
                blocks.extend(encode_tool_change(block));
                continue;
            }
            let ContentBlock::Text {
                text,
                cache_control,
                ..
            } = block
            else {
                continue;
            };
            let mut obj = json!({ "type": "text", "text": text });
            if let Some(cc) = cache_control {
                if turn_scoped {
                    warnings.push(
                        "a turn-scoped system message takes no cache breakpoint; dropped it".into(),
                    );
                } else {
                    obj["cache_control"] = encode_cache_control(cc);
                }
            }
            blocks.push(obj);
        }
        if blocks.is_empty() {
            return Ok(None);
        }
        let mut entry = json!({ "role": "system", "content": blocks });
        if turn_scoped {
            entry["clear_at"] = json!(ClearAt::NextUserMessage.as_str());
        }
        Ok(Some(entry))
    }

    /// Encodes a provider-hosted tool as an Anthropic server tool, choosing the newest version
    /// the model accepts. Tools Anthropic doesn't host fail under `Strict` and are dropped with
    /// a warning otherwise.
    fn encode_builtin_tool(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        rules: &ClaudeRules,
        tool: &BuiltinTool,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        let current = rules.current_server_tools;
        let domains = |out: &mut Value, allowed: &[String], blocked: &[String]| {
            if !allowed.is_empty() {
                out["allowed_domains"] = json!(allowed);
            }
            if !blocked.is_empty() {
                out["blocked_domains"] = json!(blocked);
            }
        };
        let encoded = match tool {
            BuiltinTool::WebSearch {
                max_uses,
                allowed_domains,
                blocked_domains,
                user_location,
            } => {
                let version = if current {
                    "web_search_20260318"
                } else {
                    "web_search_20250305"
                };
                let mut out = json!({ "type": version, "name": "web_search" });
                if let Some(max) = max_uses {
                    out["max_uses"] = json!(max);
                }
                domains(&mut out, allowed_domains, blocked_domains);
                if let Some(location) = user_location {
                    out["user_location"] = location.clone();
                }
                out
            }
            BuiltinTool::WebFetch {
                max_uses,
                allowed_domains,
                blocked_domains,
            } => {
                let version = if current {
                    "web_fetch_20260318"
                } else {
                    "web_fetch_20250910"
                };
                let mut out = json!({ "type": version, "name": "web_fetch" });
                if let Some(max) = max_uses {
                    out["max_uses"] = json!(max);
                }
                domains(&mut out, allowed_domains, blocked_domains);
                out
            }
            BuiltinTool::CodeExecution {} => {
                let version = if current {
                    "code_execution_20260521"
                } else {
                    "code_execution_20250825"
                };
                json!({ "type": version, "name": "code_execution" })
            }
            BuiltinTool::Provider { provider, spec } if provider == "anthropic" => spec.clone(),
            other => {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    &req.model,
                    format!("builtin tool `{}`", other.name()),
                    format!(
                        "Anthropic Messages adapter does not support builtin tool `{}`; omitted",
                        other.name()
                    ),
                    warnings,
                )?;
                return Ok(None);
            }
        };
        Ok(Some(encoded))
    }

    /// Encodes the speed, inference geography, service tier and end-user id, and notes the
    /// OpenAI-only settings Anthropic has no equivalent for.
    fn encode_service_options(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        rules: &ClaudeRules,
        known_model: bool,
        body: &mut Map<String, Value>,
        warnings: &mut Vec<String>,
    ) -> Result<(), LlmError> {
        let model = req.model.as_str();
        if let Some(speed) = &req.speed {
            if speed == "fast" && known_model && rules.fast_mode == FastMode::Unsupported {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    model,
                    format!("fast mode on {model}"),
                    format!("Anthropic `{model}` has no fast mode; sent standard speed"),
                    warnings,
                )?;
            } else {
                body.insert("speed".into(), Value::String(speed.clone()));
            }
        }
        if let Some(geo) = &req.inference_geo {
            if known_model && !rules.inference_geo {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    model,
                    format!("inference_geo on {model}"),
                    format!("Anthropic `{model}` rejects inference_geo; dropped"),
                    warnings,
                )?;
            } else {
                body.insert("inference_geo".into(), Value::String(geo.clone()));
            }
        }
        if let Some(tier) = &req.service_tier {
            match tier.as_str() {
                // `auto` lets Priority Tier capacity serve the call when the workspace has it.
                "auto" | "priority" if rules.priority_tier => {
                    body.insert("service_tier".into(), json!("auto"));
                }
                // `auto` is the default, so it needs no field where Priority Tier is absent.
                "auto" => {}
                "priority" => degrade(
                    ctx,
                    &self.endpoint_id,
                    model,
                    format!("Priority Tier on {model}"),
                    format!("Anthropic Priority Tier does not serve `{model}`; sent standard"),
                    warnings,
                )?,
                "standard_only" | "standard" | "default" => {
                    body.insert("service_tier".into(), json!("standard_only"));
                }
                other => degrade(
                    ctx,
                    &self.endpoint_id,
                    model,
                    format!("service tier `{other}` on Anthropic"),
                    format!(
                        "Anthropic has no `{other}` service tier (only `auto` and `standard_only`); dropped"
                    ),
                    warnings,
                )?,
            }
        }
        if let Some(id) = &req.safety_identifier {
            body.insert("metadata".into(), json!({ "user_id": id }));
        }
        if matches!(
            ctx.degradation,
            connectllm_core::DegradationPolicy::WarnAndDrop
        ) {
            if req.verbosity.is_some() {
                warnings.push("Anthropic Messages has no verbosity setting; dropped".into());
            }
            if req.store.is_some() {
                warnings.push("Anthropic Messages has no store setting; dropped".into());
            }
        }
        Ok(())
    }

    /// Encodes an image or document block. Audio and video are not accepted by the Messages API.
    fn encode_media_block(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        kind: MediaKind,
        source: &MediaSource,
        extra: &Map<String, Value>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let block_type = match kind {
            MediaKind::Image => "image",
            MediaKind::Document => "document",
            MediaKind::Audio | MediaKind::Video => {
                let what = if kind == MediaKind::Audio {
                    "audio"
                } else {
                    "video"
                };
                if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                    return Err(LlmError::unsupported(
                        format!("{what} input on Anthropic Messages"),
                        self.endpoint_id.clone(),
                        req.model.clone(),
                    ));
                }
                warnings.push(format!(
                    "Anthropic Messages does not accept {what} input; omitted a {what} block"
                ));
                return Ok(None);
            }
            _ => return Err(unknown_input("media kind", &self.endpoint_id, &req.model)),
        };
        let source = match source {
            // A text document goes as text, which is how a client sent it.
            MediaSource::Bytes { mime_type, data }
                if kind == MediaKind::Document
                    && mime_type == "text/plain"
                    && std::str::from_utf8(data).is_ok() =>
            {
                json!({
                    "type": "text",
                    "media_type": mime_type,
                    "data": String::from_utf8_lossy(data),
                })
            }
            MediaSource::Bytes { mime_type, data } => json!({
                "type": "base64",
                "media_type": mime_type,
                "data": STANDARD.encode(data),
            }),
            MediaSource::Url { url, .. } => json!({ "type": "url", "url": url }),
            MediaSource::ProviderFileRef { file_id, .. } => {
                json!({ "type": "file", "file_id": file_id })
            }
            _ => return Err(unknown_input("media source", &self.endpoint_id, &req.model)),
        };
        // Fields the block came with (`title`, `context`, `citations`) go back with it.
        let mut obj = extra.clone();
        obj.insert("type".into(), json!(block_type));
        obj.insert("source".into(), source);
        Ok(Some(Value::Object(obj)))
    }
}

/// Whether `tools` already holds an `mcp_toolset` for the MCP server `name`.
fn has_toolset(tools: &[Value], name: &str) -> bool {
    tools.iter().any(|t| {
        t.get("type").and_then(Value::as_str) == Some("mcp_toolset")
            && t.get("mcp_server_name").and_then(Value::as_str) == Some(name)
    })
}

/// A client tool as the Messages API takes it, in `tools` or in a `tool_addition`.
fn encode_tool_definition(t: &ToolDefinition) -> Value {
    let mut tool = json!({
        "name": t.name,
        "input_schema": t.parameters,
    });
    if t.strict {
        tool["strict"] = Value::Bool(true);
    }
    if let Some(desc) = &t.description {
        tool["description"] = Value::String(desc.clone());
    }
    if let Some(cc) = &t.cache_control {
        tool["cache_control"] = encode_cache_control(cc);
    }
    if t.defer_loading {
        tool["defer_loading"] = Value::Bool(true);
    }
    tool
}

/// A tool change as a content block of an in-place system message.
fn encode_tool_change(block: &ContentBlock) -> Option<Value> {
    Some(match block {
        ContentBlock::ToolAddition { tool } => {
            let tool = match tool {
                ToolOffer::Reference { tool } => tool.to_wire(),
                ToolOffer::Definition { definition } => json!({
                    "type": "tool_definition",
                    "definition": encode_tool_definition(definition),
                }),
                ToolOffer::Raw { definition } => json!({
                    "type": "tool_definition",
                    "definition": definition,
                }),
                _ => return None,
            };
            json!({ "type": "tool_addition", "tool": tool })
        }
        ContentBlock::ToolRemoval { tool } => {
            json!({ "type": "tool_removal", "tool": tool.to_wire() })
        }
        _ => return None,
    })
}

fn encode_cache_control(cc: &CacheControl) -> Value {
    match cc.ttl {
        CacheTtl::Default => json!({ "type": "ephemeral" }),
        CacheTtl::Ephemeral5m => json!({ "type": "ephemeral", "ttl": "5m" }),
        CacheTtl::Ephemeral1h => json!({ "type": "ephemeral", "ttl": "1h" }),
        // A newer TTL falls back to the provider default.
        _ => json!({ "type": "ephemeral" }),
    }
}

/// Whether a tool choice forces a tool call (`any` or `tool`).
fn is_forced_choice(choice: Option<&Value>) -> bool {
    matches!(
        choice.and_then(|c| c.get("type")).and_then(Value::as_str),
        Some("any" | "tool")
    )
}

/// Whether an encoded message is an assistant prefill: a trailing assistant turn holding only
/// text or thinking. A turn that ends in server tool blocks is a `pause_turn` continuation,
/// which the API expects back as the last message.
fn is_prefill(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) == Some("assistant")
        && message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().all(|b| {
                    matches!(
                        b.get("type").and_then(Value::as_str),
                        Some("text" | "thinking" | "redacted_thinking")
                    )
                })
            })
}

/// The blocks carrying a `cache_control` breakpoint, in the order the API renders them:
/// tools, then system, then messages.
fn cache_breakpoints(body: &mut Map<String, Value>) -> Vec<&mut Map<String, Value>> {
    let (mut tools, mut system, mut messages) = (None, None, None);
    for (key, value) in body.iter_mut() {
        match key.as_str() {
            "tools" => tools = Some(value),
            "system" => system = Some(value),
            "messages" => messages = Some(value),
            _ => {}
        }
    }
    fn items(v: Option<&mut Value>) -> impl Iterator<Item = &mut Value> {
        v.and_then(Value::as_array_mut).into_iter().flatten()
    }
    let message_blocks = items(messages).flat_map(|m| {
        m.get_mut("content")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
    });
    items(tools)
        .chain(items(system))
        .chain(message_blocks)
        .filter_map(Value::as_object_mut)
        .filter(|block| block.contains_key("cache_control"))
        .collect()
}

pub(crate) fn map_stop_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("pause_turn") => FinishReason::PauseTurn,
        Some("refusal") => FinishReason::Refusal,
        Some("compaction") => FinishReason::Compaction,
        other => map_claude_stop_reason(other),
    }
}

/// Accumulate non-null fields of an Anthropic stream usage update and return normalized
/// counts. Start with `Value::Null` and keep the same accumulator until the message ends.
/// Merging before normalization preserves cache counts omitted from later updates.
pub fn merge_anthropic_usage(accumulated: &mut Value, update: &Value) -> Usage {
    if let Some(fields) = update.as_object() {
        if !accumulated.is_object() {
            *accumulated = Value::Object(Map::new());
        }
        for (key, value) in fields {
            // A later breakdown can report just one tool or one cache lifetime.
            if let (Some(previous), Some(parts)) = (
                accumulated.get_mut(key).and_then(Value::as_object_mut),
                value.as_object(),
            ) {
                for (name, count) in parts {
                    if !count.is_null() {
                        previous.insert(name.clone(), count.clone());
                    }
                }
            } else if !value.is_null() {
                accumulated[key] = value.clone();
            }
        }
    }
    parse_usage(accumulated)
}

/// Parses an Anthropic Messages `usage` object.
///
/// Cache writes are split by TTL from `cache_creation`, thinking tokens come from
/// `output_tokens_details.thinking_tokens` (a subset of `output_tokens`), server tool calls
/// from `server_tool_use`, the billing mode from `speed`, `service_tier` and
/// `inference_geo`, and each sampling step (compaction, fallback attempts, tool loop turns)
/// from `iterations`.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let uncached = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let cache_read = u.get("cache_read_input_tokens").and_then(Value::as_u64);
    let cache_creation = u.get("cache_creation_input_tokens").and_then(Value::as_u64);
    let total_input = uncached
        .saturating_add(cache_read.unwrap_or(0))
        .saturating_add(cache_creation.unwrap_or(0));
    let by_ttl = u.get("cache_creation");
    let ttl_tokens = |key: &str| by_ttl.and_then(|cc| cc.get(key)).and_then(Value::as_u64);
    let mut usage = Usage::default();
    usage.mark_counts(
        u.get("input_tokens").is_some_and(Value::is_u64),
        u.get("output_tokens").is_some_and(Value::is_u64),
    );
    usage.input_tokens = total_input;
    usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
    usage.reasoning_tokens = u
        .get("output_tokens_details")
        .and_then(|d| d.get("thinking_tokens"))
        .and_then(Value::as_u64);
    usage.cached_input_tokens = cache_read;
    usage.cache_write_tokens = cache_creation;
    usage.cache_write_5m_tokens = ttl_tokens("ephemeral_5m_input_tokens");
    usage.cache_write_1h_tokens = ttl_tokens("ephemeral_1h_input_tokens");
    // `server_tool_use: {"web_search_requests": 2, "web_fetch_requests": 1, …}`, keyed by the
    // tool's name as in `BuiltinTool::name`.
    if let Some(calls) = u.get("server_tool_use").and_then(Value::as_object) {
        for (key, count) in calls {
            if let (Some(tool), Some(count)) = (key.strip_suffix("_requests"), count.as_u64())
                && count > 0
            {
                usage.server_tool_calls.insert(tool.to_string(), count);
            }
        }
    }
    let text = |key: &str| u.get(key).and_then(Value::as_str).map(str::to_string);
    usage.speed = text("speed");
    usage.service_tier = text("service_tier");
    usage.inference_geo = text("inference_geo");
    usage.iterations = u
        .get("iterations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|it| it.is_object())
        .map(|it| {
            let mut iteration = UsageIteration::new(
                it.get("type").and_then(Value::as_str).unwrap_or("message"),
                parse_usage(it),
            );
            iteration.model = it.get("model").and_then(Value::as_str).map(str::to_string);
            iteration
        })
        .collect();
    usage
}

/// Fails a request whose tools share a name, before the provider does with a bare "Tool names
/// must be unique". The usual cause is a function tool named like a provider-run one (a
/// function `web_search` next to `BuiltinTool::WebSearch`), which says what to change.
fn reject_duplicate_tool_names(tools: &[Value]) -> Result<(), LlmError> {
    let mut seen: HashMap<&str, bool> = HashMap::new();
    for tool in tools {
        let Some(name) = tool.get("name").and_then(Value::as_str) else {
            continue;
        };
        let provider_run = tool
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind != "custom");
        match seen.insert(name, provider_run) {
            None => {}
            Some(earlier_provider_run) if earlier_provider_run || provider_run => {
                return Err(LlmError::invalid_request(format!(
                    "the request has a function tool and a provider-run tool both named \
                     `{name}`; Anthropic requires unique tool names. Rename the function, or \
                     leave the function out and let the provider-run tool answer"
                )));
            }
            Some(_) => {
                return Err(LlmError::invalid_request(format!(
                    "two function tools are both named `{name}`; Anthropic requires unique \
                     tool names"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) struct AnthropicStreamDecoder {
    pub(super) meta: StreamMeta,
    /// The `usage` object from `message_start`, overlaid with each `message_delta` usage
    /// (whose counts are cumulative), so one parser handles both.
    raw_usage: Value,
    usage: Usage,
    finish_reason: FinishReason,
    emulated_tool_name: Option<String>,
    emulated_tool_block: Option<usize>,
    block_types: HashMap<usize, String>,
    /// Server tool, MCP and other provider-native blocks being received, with their streamed
    /// input JSON, emitted whole as `OpaqueBlock` at `content_block_stop`.
    opaque_blocks: HashMap<usize, (Value, String)>,
    /// `stop_details` from `message_delta` (set on a refusal).
    stop_details: Option<Value>,
    /// `stop_sequence` from `message_delta`: the stop sequence that fired.
    stop_sequence: Option<String>,
    /// A `fallback` block or a `fallback_message` iteration showed a fallback model answered.
    served_by_fallback: bool,
    /// `context_management.applied_edits` from `message_delta`.
    applied_context_edits: Vec<connectllm_core::AppliedContextEdit>,
    /// `input_transformations` from `message_start`, replaced by the one on `message_delta`
    /// when that has one (after a mid-stream fallback, the final one counts).
    input_transformations: Vec<InputTransformation>,
    parser: SseParser,
}

impl AnthropicStreamDecoder {
    pub(crate) fn with_rate_limits(mut self, limits: Option<connectllm_core::RateLimits>) -> Self {
        self.meta.rate_limits = limits;
        self
    }

    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            meta: StreamMeta::new(
                "anthropic_messages",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            raw_usage: Value::Null,
            usage: Usage::default(),
            finish_reason: FinishReason::Unknown,
            emulated_tool_name: None,
            emulated_tool_block: None,
            block_types: HashMap::new(),
            opaque_blocks: HashMap::new(),
            stop_details: None,
            stop_sequence: None,
            served_by_fallback: false,
            applied_context_edits: Vec::new(),
            input_transformations: Vec::new(),
            parser: SseParser::new(),
        }
    }

    pub(crate) fn with_emulated_tool(mut self, name: Option<String>) -> Self {
        self.emulated_tool_name = name;
        self
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        self.decode_frames(frames, &mut out);
        if let Some(err) = parse_err {
            let err = self.meta.malformed("Anthropic SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage)
    }

    /// Ends the stream; without a `message_stop` event the stream was cut off and an error is
    /// returned instead of `MessageEnd`.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut out = Vec::new();
        self.decode_frames(tail.into_iter().collect(), &mut out);
        if !self.meta.is_finished() {
            let err = self.meta.truncated("`message_stop`", &self.usage);
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn decode_frames(
        &mut self,
        frames: Vec<SseFrame>,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        for frame in frames {
            if self.meta.is_finished() {
                return;
            }
            if frame.data.trim().is_empty() {
                continue;
            }
            let val: Value = match serde_json::from_str(&frame.data) {
                Ok(v) => v,
                Err(err) => {
                    let err = self.meta.malformed("Anthropic SSE JSON", err);
                    self.meta.fail(err, out);
                    return;
                }
            };
            let ev_type = frame
                .event
                .as_deref()
                .or_else(|| val.get("type").and_then(Value::as_str))
                .unwrap_or("");

            match ev_type {
                "message_start" => {
                    if let Some(msg) = val.get("message") {
                        self.meta.provider_response_id =
                            msg.get("id").and_then(Value::as_str).map(str::to_string);
                        if let Some(m) = msg.get("model").and_then(Value::as_str) {
                            self.meta.model = m.to_string();
                        }
                        if let Some(u) = msg.get("usage") {
                            self.usage = merge_anthropic_usage(&mut self.raw_usage, u);
                        }
                        self.input_transformations =
                            InputTransformation::list_from_value(msg.get("input_transformations"));
                    }
                    self.meta.ensure_started(out);
                }
                "content_block_start" => {
                    let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(cb) = val.get("content_block") {
                        let ctype = cb.get("type").and_then(Value::as_str).unwrap_or("");
                        match ctype {
                            "tool_use" => {
                                let id = cb
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let name = cb
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                if self.emulated_tool_name.as_deref() == Some(name.as_str()) {
                                    self.emulated_tool_block = Some(idx);
                                    self.block_types
                                        .insert(idx, "emulated_tool_use".to_string());
                                } else {
                                    self.block_types.insert(idx, ctype.to_string());
                                    let extra = ContentBlock::extra_from_wire(
                                        cb,
                                        &["type", "id", "name", "input"],
                                    );
                                    if !extra.is_empty() {
                                        out.push(Ok(StreamEvent::BlockExtra {
                                            block_index: idx,
                                            extra,
                                        }));
                                    }
                                    out.push(Ok(StreamEvent::ToolUseStart {
                                        block_index: idx,
                                        id,
                                        name,
                                        provider_item_id: None,
                                    }));
                                }
                            }
                            "redacted_thinking" => {
                                self.block_types.insert(idx, ctype.to_string());
                                if let Some(data) = cb.get("data").and_then(Value::as_str) {
                                    out.push(Ok(StreamEvent::ReasoningSignature {
                                        block_index: idx,
                                        signature: OpaqueToken::new("anthropic", data),
                                        redacted: true,
                                    }));
                                }
                            }
                            "text" | "thinking" => {
                                self.block_types.insert(idx, ctype.to_string());
                                if ctype == "text" {
                                    // `citations` starts as an empty list and arrives as
                                    // `citations_delta`s, so it is not an extra here.
                                    let extra = ContentBlock::extra_from_wire(
                                        cb,
                                        &["type", "text", "citations"],
                                    );
                                    if !extra.is_empty() {
                                        out.push(Ok(StreamEvent::BlockExtra {
                                            block_index: idx,
                                            extra,
                                        }));
                                    }
                                }
                            }
                            // Server tool calls and results, MCP blocks and anything newer:
                            // never client tool events, which would make a caller run them.
                            _ => {
                                self.block_types.insert(idx, ctype.to_string());
                                self.opaque_blocks.insert(idx, (cb.clone(), String::new()));
                            }
                        }
                    }
                }
                "content_block_delta" => {
                    let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let Some(delta) = val.get("delta") else {
                        continue;
                    };
                    if let Some((item, partial_json)) = self.opaque_blocks.get_mut(&idx) {
                        match delta.get("type").and_then(Value::as_str) {
                            Some("input_json_delta") => {
                                if let Some(pj) = delta.get("partial_json").and_then(Value::as_str)
                                {
                                    partial_json.push_str(pj);
                                }
                            }
                            Some("compaction_delta") => {
                                if let Some(more) = delta.get("content").and_then(Value::as_str) {
                                    let content = item["content"].as_str().unwrap_or_default();
                                    item["content"] = Value::String(format!("{content}{more}"));
                                }
                                if let Some(enc) =
                                    delta.get("encrypted_content").filter(|v| v.is_string())
                                {
                                    item["encrypted_content"] = enc.clone();
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                self.meta.mark_first_token();
                                out.push(Ok(StreamEvent::TextDelta {
                                    block_index: idx,
                                    text: t.to_string(),
                                    logprob: None,
                                }));
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                                self.meta.mark_first_token();
                                out.push(Ok(StreamEvent::ReasoningDelta {
                                    block_index: idx,
                                    text_delta: Some(t.to_string()),
                                    summary_delta: None,
                                    summary_index: 0,
                                }));
                            }
                        }
                        Some("signature_delta") => {
                            if let Some(sig) = delta.get("signature").and_then(Value::as_str) {
                                out.push(Ok(StreamEvent::ReasoningSignature {
                                    block_index: idx,
                                    signature: OpaqueToken::new("anthropic", sig),
                                    redacted: false,
                                }));
                            }
                        }
                        Some("citations_delta") => {
                            if let Some(citation) = delta.get("citation") {
                                out.push(Ok(citation_event(idx, citation)));
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(pj) = delta.get("partial_json").and_then(Value::as_str) {
                                if self.emulated_tool_block == Some(idx) {
                                    if !pj.is_empty() {
                                        self.meta.mark_first_token();
                                        out.push(Ok(StreamEvent::TextDelta {
                                            block_index: idx,
                                            text: pj.to_string(),
                                            logprob: None,
                                        }));
                                    }
                                } else {
                                    out.push(Ok(StreamEvent::ToolUseInputDelta {
                                        block_index: idx,
                                        partial_json: pj.to_string(),
                                    }));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                "content_block_stop" => {
                    let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some((mut item, partial_json)) = self.opaque_blocks.remove(&idx) {
                        if !partial_json.is_empty() {
                            item["input"] = serde_json::from_str(&partial_json)
                                .unwrap_or(Value::String(partial_json));
                        }
                        // A fallback model continues from here: `message_start` named the
                        // declining model.
                        if item.get("type").and_then(Value::as_str) == Some("fallback") {
                            self.served_by_fallback = true;
                            if let Some(to) = item.pointer("/to/model").and_then(Value::as_str) {
                                self.meta.model = to.to_string();
                            }
                        }
                        self.meta.mark_first_token();
                        out.push(Ok(StreamEvent::OpaqueBlock {
                            block_index: idx,
                            provider: "anthropic".into(),
                            item,
                        }));
                    } else if self.emulated_tool_block == Some(idx) {
                        self.emulated_tool_block = None;
                    } else if self.block_types.get(&idx).map(String::as_str) == Some("tool_use") {
                        out.push(Ok(StreamEvent::ToolUseEnd { block_index: idx }));
                    }
                }
                "message_delta" => {
                    if let Some(sr) = val
                        .get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(Value::as_str)
                    {
                        self.finish_reason =
                            if self.emulated_tool_name.is_some() && sr == "tool_use" {
                                FinishReason::Stop
                            } else {
                                map_stop_reason(Some(sr))
                            };
                    }
                    if let Some(details) = val
                        .get("delta")
                        .and_then(|d| d.get("stop_details"))
                        .filter(|d| !d.is_null())
                    {
                        self.stop_details = Some(details.clone());
                    }
                    if let Some(seq) = val
                        .get("delta")
                        .and_then(|d| d.get("stop_sequence"))
                        .and_then(Value::as_str)
                    {
                        self.stop_sequence = Some(seq.to_string());
                    }
                    let edits = anthropic_context::applied_edits(&val);
                    if !edits.is_empty() {
                        self.applied_context_edits = edits;
                    }
                    if let Some(list) = val
                        .get("input_transformations")
                        .or_else(|| val.pointer("/delta/input_transformations"))
                    {
                        self.input_transformations =
                            InputTransformation::list_from_value(Some(list));
                    }
                    if let Some(u) = val.get("usage") {
                        self.usage = merge_anthropic_usage(&mut self.raw_usage, u);
                        if let Some(served) = anthropic_context::fallback_model(&self.usage) {
                            self.served_by_fallback = true;
                            if let Some(model) = served {
                                self.meta.model = model.to_string();
                            }
                        }
                        out.push(Ok(StreamEvent::UsageUpdate {
                            usage: self.usage.clone(),
                        }));
                    }
                }
                "message_stop" => {
                    self.meta.ensure_started(out);
                    self.meta.end(self.finish_reason, self.usage.clone(), out);
                    if let Some(Ok(StreamEvent::MessageEnd { meta, .. })) = out.last_mut() {
                        meta.stop_details = self.stop_details.take();
                        meta.stop_sequence = self.stop_sequence.take();
                        meta.served_by_fallback = self.served_by_fallback;
                        meta.applied_context_edits =
                            std::mem::take(&mut self.applied_context_edits);
                        meta.input_transformations =
                            std::mem::take(&mut self.input_transformations);
                    }
                }
                "error" => {
                    let err = self.meta.stream_error(val.get("error").unwrap_or(&val));
                    self.meta.fail(err, out);
                }
                _ => {}
            }
        }
    }
}

/// A `citations_delta` citation as a [`StreamEvent::Citation`]: web results give a title and
/// URL, documents a title and, for plain text, a character span. The raw citation stays in
/// the stream's raw events.
fn citation_event(block_index: usize, citation: &Value) -> StreamEvent {
    let text = |key: &str| {
        citation
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let index = |key: &str| {
        citation
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    StreamEvent::Citation {
        block_index,
        title: text("title").or_else(|| text("document_title")),
        url: text("url"),
        span: index("start_char_index").zip(index("end_char_index")),
        citation: Citation::from_wire("anthropic", citation),
    }
}

fn supports_native_json_schema(model: &str) -> bool {
    parse_claude_model(model).is_some_and(|m| {
        matches!(m.family.as_str(), "fable" | "mythos")
            || (m.major >= 4 && matches!(m.family.as_str(), "opus" | "sonnet" | "haiku"))
    })
}

impl ChatModel for AnthropicAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.capabilities.get(model).cloned().or_else(|| {
            let native_schema = supports_native_json_schema(model);
            Some({
                let mut caps = ModelCapabilities::default();
                caps.streaming = CapabilityLevel::Native;
                caps.tools = CapabilityLevel::Native;
                caps.json_schema = if native_schema {
                    CapabilityLevel::Native
                } else {
                    CapabilityLevel::Emulated
                };
                caps.reasoning = CapabilityLevel::Native;
                caps.prompt_caching = CapabilityLevel::Native;
                caps.vision = CapabilityLevel::Native;
                caps.preserved_thinking =
                    ClaudeRules::for_model(model).is_some_and(|r| r.preserved_thinking);
                caps.mid_conversation_system =
                    ClaudeRules::for_model(model).is_some_and(|r| r.mid_conversation_system);
                caps
            })
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (body, emulated_tool_name, warnings) = self.build_request_body(ctx, &req, false)?;
            let body_bytes = json_body(&body, "Anthropic request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/v1/messages")?;
            let headers_in = self.request_headers(&req);
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &headers_in,
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let rate_limits = extract_rate_limits(&headers);
            self.parse_response(
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                emulated_tool_name.as_deref(),
                warnings,
            )
            .map(|mut resp| {
                resp.meta.rate_limits = rate_limits;
                resp
            })
            .map_err(|err| {
                super::chat_decode_failure(
                    err,
                    connectllm_core::WireProtocol::AnthropicMessages,
                    &resp_bytes,
                    &self.endpoint_id,
                    &req.model,
                )
            })
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (body, emulated, warnings) = self.build_request_body(ctx, &req, true)?;
            let body_bytes = json_body(&body, "Anthropic stream request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/v1/messages")?;
            let headers_in = self.request_headers(&req);
            let dispatch_started = std::time::Instant::now();
            let (_, headers, mut byte_stream) = self
                .transport
                .send_stream(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &headers_in,
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let mut decoder = AnthropicStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                req_id,
                warnings,
            )
            .with_emulated_tool(emulated)
            .with_rate_limits(extract_rate_limits(&headers));
            decoder.meta.started = dispatch_started;
            let stream = async_stream::stream! {
                while let Some(chunk_res) = byte_stream.next().await {
                    match chunk_res {
                        Ok(bytes) => {
                            for item in decoder.push_bytes(&bytes) {
                                yield item;
                            }
                        }
                        Err(err) => {
                            yield Err(decoder.interrupted(err));
                            return;
                        }
                    }
                }
                for item in decoder.finish() {
                    yield item;
                }
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<StreamEvent, LlmError>>)
        })
    }
}

impl AnthropicAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

impl TokenCountModel for AnthropicAdapter {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let chat_req = self.chat_req_for_count_tokens(&req)?;
            let (body, warnings) = self.build_count_tokens_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Anthropic count_tokens request")?;
            let url =
                HttpTransport::join_endpoint_url(&self.base_url, "/v1/messages/count_tokens")?;
            let headers_in = self.request_headers(&chat_req);
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&chat_req.model),
                    &url,
                    Method::POST,
                    &headers_in,
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            self.parse_count_tokens_response(
                &chat_req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
        })
    }
}

impl AnthropicAdapter {
    fn with_raw_headers(&self, mut req: RawHttpRequest) -> RawHttpRequest {
        if !req
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("anthropic-version"))
        {
            req.headers
                .push(("anthropic-version".into(), ANTHROPIC_VERSION.into()));
        }
        req
    }
}

forward_raw_transport!(AnthropicAdapter, |adapter, req| (
    adapter.raw_endpoint(),
    adapter.with_raw_headers(req)
));

pub(crate) fn parse_anthropic_models_response(
    endpoint_id: &str,
    body: &[u8],
) -> Result<(Vec<DiscoveredModel>, Option<String>), LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid Anthropic /v1/models JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let items = val
        .get("data")
        .and_then(|d| d.as_array())
        .ok_or_else(|| LlmError::Transient {
            message: "Anthropic /v1/models response missing `data` array".into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        })?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let display_name = item
            .get("display_name")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let created_at = item
            .get("created_at")
            .and_then(|v| v.as_str())
            .and_then(parse_rfc3339_epoch_secs)
            .map(|s| s as i64);

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id.to_string();
            model.display_name = display_name;
            model.owned_by = Some("anthropic".into());
            model.supports_chat = true;
            model.created_at = created_at;
            model
        });
    }

    let has_more = val
        .get("has_more")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let next_cursor = if has_more {
        val.get("last_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    } else {
        None
    };

    Ok((out, next_cursor))
}

impl ModelDiscovery for AnthropicAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            let base_models_url = HttpTransport::join_endpoint_url(&self.base_url, "/v1/models")?;
            let first_url = append_query_pair(&base_models_url, "limit", "100")?;
            let headers_in = self.base_headers();
            let mut all = Vec::new();
            let mut seen_cursors = HashSet::new();
            let mut after_id: Option<String> = None;

            for _ in 0..MAX_DISCOVERY_PAGES {
                check_discovery_cancelled(ctx)?;
                let url = match &after_id {
                    Some(cursor) => append_query_pair(&first_url, "after_id", cursor)?,
                    None => first_url.clone(),
                };
                let (_status, _headers, bytes) = self
                    .transport
                    .send_json(
                        ctx,
                        &*self.signer,
                        &self.endpoint_id,
                        None,
                        &url,
                        Method::GET,
                        &headers_in,
                        None,
                    )
                    .await?;
                let (models, next) = parse_anthropic_models_response(&self.endpoint_id, &bytes)?;
                all.extend(models);
                match next {
                    Some(cursor) if seen_cursors.insert(cursor.clone()) => after_id = Some(cursor),
                    _ => break,
                }
            }

            Ok(all)
        })
    }
}
