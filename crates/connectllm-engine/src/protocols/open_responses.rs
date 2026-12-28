use crate::protocols::openai_chat::{
    azure_v1_base_url, base_url_host, cache_breakpoint, default_document_filename, is_openai_host,
    list_openai_models, map_cache_retention, merge_extra_params, parse_cache_writes,
    predates_prompt_cache_options, refusal_details, response_service_tier, set_stop_details,
};
use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{StreamMeta, json_body, parse_logprob_entry, unknown_input};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::transport::{
    HttpTransport, RawHttpEndpoint, extract_rate_limits, extract_request_id, forward_raw_transport,
};
use connectllm_core::{
    AuthSigner, BackgroundEvent, BackgroundModel, BackgroundResponse, BackgroundState,
    BackgroundStream, BoxFuture, BoxStream, BuiltinTool, CacheControl, CallContext,
    CapabilityLevel, ChatModel, ChatRequest, ChatResponse, Citation, CompletionWindow,
    ContentBlock, DiscoveredModel, ErrorProvenance, FinishReason, LlmError, McpServerConfig,
    MediaKind, MediaSource, Message, ModelCapabilities, ModelDiscovery, OpaqueToken,
    ReasoningBlock, ReasoningEffort, ResponseMeta, Role, StreamEvent, TokenCountInput,
    TokenCountModel, TokenCountRequest, TokenCountResponse, TokenLogProb, ToolChoice,
    ToolResultContent, Usage, WireProtocol,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// The protocol name of this API's reasoning tokens and citations.
const PROTOCOL: &str = "open_responses";

/// Adapter for the OpenAI Responses API (`POST /responses`).
///
/// Implements chat (unary and SSE streaming), token counting (`/responses/input_tokens`),
/// model discovery (`/models`) and raw pass-through, all relative to the base URL. It also
/// serves Responses-compatible servers other than OpenAI.
#[derive(Clone)]
pub struct OpenResponsesAdapter {
    pub(crate) endpoint_id: String,
    pub(crate) base_url: String,
    pub(crate) transport: HttpTransport,
    pub(crate) signer: Arc<dyn AuthSigner>,
    capabilities: BTreeMap<String, ModelCapabilities>,
    /// Sent as every request's `model` instead of the logical model id (an Azure OpenAI v1
    /// deployment name).
    wire_model: Option<String>,
    /// Map IR cache breakpoints to OpenAI `prompt_cache_breakpoint` content-part fields.
    cache_breakpoints: bool,
    pub(crate) xai: bool,
}

impl OpenResponsesAdapter {
    /// Builds an adapter for a Responses API at `base_url`, which includes the API version
    /// (for example `https://api.openai.com/v1`), reported as `endpoint_id` in errors and
    /// telemetry.
    ///
    /// Requests are signed by `signer`, typically a bearer signer; the transport rejects any
    /// URL whose host the signer's host policy does not allow.
    pub fn new(
        endpoint_id: impl Into<String>,
        base_url: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let base_url = base_url.into();
        Self {
            endpoint_id: endpoint_id.into(),
            xai: base_url_host(&base_url).is_some_and(|h| h == "api.x.ai"),
            cache_breakpoints: base_url_host(&base_url).is_some_and(|h| is_openai_host(&h)),
            base_url,
            transport,
            signer,
            capabilities: BTreeMap::new(),
            wire_model: None,
        }
    }

    /// Builds an adapter for the Responses API of an Azure OpenAI resource through the v1 API:
    /// requests go to `{resource_base_url}/openai/v1/responses` with no `api-version`, and the
    /// deployment is named in each request's `model` (see
    /// [`with_deployment`](Self::with_deployment) to pin one).
    ///
    /// `resource_base_url` is the resource endpoint, such as
    /// `https://{resource}.openai.azure.com` or `https://{resource}.services.ai.azure.com`.
    /// `signer` sends an `api-key` header or an Entra ID bearer token for the scope
    /// `https://ai.azure.com/.default`; its host policy must allow the resource host.
    pub fn azure_v1(
        endpoint_id: impl Into<String>,
        resource_base_url: impl AsRef<str>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        Self::new(
            endpoint_id,
            azure_v1_base_url(resource_base_url.as_ref()),
            transport,
            signer,
        )
        .with_prompt_cache_breakpoints(true)
    }

    /// Overrides the capabilities reported for `model`. Models without an override report
    /// native streaming, tools, JSON schema, reasoning, prompt caching, logprobs and vision.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
    }

    /// Sends `deployment` as every request's `model`, whatever the logical model id, so an
    /// endpoint can stand for one Azure OpenAI v1 deployment. Model capabilities are still
    /// looked up by the logical id.
    pub fn with_deployment(mut self, deployment: impl Into<String>) -> Self {
        self.wire_model = Some(deployment.into());
        self
    }

    /// Maps [`CacheControl`] breakpoints to OpenAI's explicit `prompt_cache_breakpoint` on
    /// content parts. On by default only for OpenAI and Azure OpenAI hosts (`api.openai.com`,
    /// `*.openai.azure.com`, `*.services.ai.azure.com`, and any resource given to
    /// [`azure_v1`](Self::azure_v1)), since other Responses servers may reject the field.
    /// OpenAI supports breakpoints from GPT-5.6 on; they are never sent for older OpenAI model
    /// ids.
    pub fn with_prompt_cache_breakpoints(mut self, enabled: bool) -> Self {
        self.cache_breakpoints = enabled;
        self
    }

    /// The `model` sent upstream for `model`.
    fn wire_model<'a>(&'a self, model: &'a str) -> &'a str {
        self.wire_model.as_deref().unwrap_or(model)
    }

    pub(crate) fn build_request_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<(Value, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let folded = crate::protocols::tool_changes::fold_tool_changes(
            ctx,
            &self.endpoint_id,
            "OpenAI Responses",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        crate::protocols::tool_changes::note_uncleared_reminders(
            "OpenAI Responses",
            req,
            &mut warnings,
        );
        let caps = self.capabilities.get(&req.model);
        let schema_plan = preflight_response_format(
            WireProtocol::OpenResponses,
            &self.endpoint_id,
            &req.model,
            caps,
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;
        let builtin_tools = self.builtin_tools(ctx, req, &mut warnings)?;
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "OpenAI Responses",
            &mut warnings,
        )?;
        crate::protocols::drop_provider_betas(
            ctx,
            req,
            &self.endpoint_id,
            "OpenAI Responses",
            &mut warnings,
        )?;

        let breakpoints = self.cache_breakpoints && !predates_prompt_cache_options(&req.model);
        let breakpoint_of = |cache_control: &Option<CacheControl>| {
            cache_control
                .as_ref()
                .filter(|_| breakpoints)
                .map(cache_breakpoint)
        };
        // `instructions` is a plain string with no room for a cache breakpoint, so system turns
        // that carry one go in `input` as `system` messages instead.
        let system_in_input = breakpoints
            && req.messages.iter().any(|m| {
                m.role == Role::System
                    && m.content.iter().any(|b| {
                        matches!(
                            b,
                            ContentBlock::Text {
                                cache_control: Some(_),
                                ..
                            }
                        )
                    })
            });

        let mut instructions_parts: Vec<String> = Vec::new();
        let mut input_items: Vec<Value> = Vec::new();

        for msg in &req.messages {
            let role_str = match msg.role {
                // A system message sent in place stays in `input`, where the reasoning items
                // before it keep their prefix; `instructions` would change what precedes them.
                Role::System if system_in_input || msg.is_in_place_system() => "system",
                Role::System => {
                    let text: String = msg
                        .content
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    if !text.is_empty() {
                        instructions_parts.push(text);
                    }
                    continue;
                }
                Role::Developer => "developer",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => {
                    for block in &msg.content {
                        if let ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            cache_control,
                            ..
                        } = block
                        {
                            input_items.push(tool_result_item(
                                tool_use_id,
                                content,
                                breakpoint_of(cache_control),
                                &self.endpoint_id,
                                &req.model,
                                &mut warnings,
                            )?);
                        }
                    }
                    continue;
                }
                _ => {
                    return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                }
            };

            let mut msg_parts: Vec<Value> = Vec::new();
            // The output item fields of the message being built from consecutive text blocks.
            let mut msg_item = Map::new();
            for block in &msg.content {
                match block {
                    ContentBlock::Text {
                        text,
                        cache_control,
                        citations,
                        provider_item,
                        ..
                    } => {
                        // Text from another output item starts a new message.
                        if *provider_item != msg_item {
                            flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                            msg_item.clone_from(provider_item);
                        }
                        // Assistant `output_text` parts take no breakpoint; the implicit one
                        // still caches the prefix.
                        if msg.role == Role::Assistant {
                            let mut part = json!({ "type": "output_text", "text": text });
                            // The annotations go back as OpenAI returned them; other
                            // protocols' citations are dropped.
                            let cited = Citation::list_to_wire(PROTOCOL, citations);
                            if !cited.is_empty() {
                                part["annotations"] = Value::Array(cited);
                            }
                            msg_parts.push(part);
                        } else {
                            let mut part = json!({ "type": "input_text", "text": text });
                            if let Some(bp) = breakpoint_of(cache_control) {
                                part["prompt_cache_breakpoint"] = bp;
                            }
                            msg_parts.push(part);
                        }
                    }
                    ContentBlock::Media {
                        extra: _,
                        kind,
                        source,
                        detail,
                        cache_control,
                    } => {
                        if let Some(mut part) = self.encode_media(
                            ctx,
                            req,
                            *kind,
                            source,
                            detail.as_deref(),
                            &mut warnings,
                        )? {
                            if let Some(bp) = breakpoint_of(cache_control) {
                                part["prompt_cache_breakpoint"] = bp;
                            }
                            msg_parts.push(part);
                        }
                    }
                    ContentBlock::Reasoning(rb) => {
                        // Items keep their order relative to the message parts around them.
                        flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                        if let Some(item) = reasoning_input_item(rb, self.xai) {
                            input_items.push(item);
                        }
                    }
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        provider_item_id,
                        ..
                    } => {
                        flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                        let mut fc = json!({
                            "type": "function_call",
                            "call_id": id,
                            "name": name,
                            "arguments": super::tool_arguments_string(input),
                        });
                        if let Some(item_id) = provider_item_id
                            .as_deref()
                            .filter(|id| id.starts_with("fc_"))
                        {
                            fc["id"] = Value::String(item_id.to_string());
                        }
                        input_items.push(fc);
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        cache_control,
                        ..
                    } => {
                        flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                        input_items.push(tool_result_item(
                            tool_use_id,
                            content,
                            breakpoint_of(cache_control),
                            &self.endpoint_id,
                            &req.model,
                            &mut warnings,
                        )?);
                    }
                    ContentBlock::Compaction { token } => {
                        flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                        if token.protocol != replay_protocol(self.xai) || token.value.is_empty() {
                            return Err(LlmError::invalid_request(
                                "invalid Open Responses compaction token",
                            ));
                        }
                        let mut item = json!({"type":"compaction","encrypted_content":token.value});
                        if let Some(id) = &token.item_id {
                            item["id"] = json!(id);
                        }
                        input_items.push(item);
                    }
                    ContentBlock::Opaque { provider, item } => {
                        // Server tool calls, MCP listings, approval requests and the
                        // application's `mcp_approval_response` go back as input items.
                        if let Some(item) = crate::protocols::replay_opaque(
                            replay_protocol(self.xai),
                            provider,
                            item,
                            &mut warnings,
                        ) {
                            flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
                            input_items.push(item.clone());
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
            flush_message(&mut input_items, role_str, &mut msg_parts, &msg_item);
        }

        let mut body = Map::new();
        body.insert(
            "model".into(),
            Value::String(self.wire_model(&req.model).to_string()),
        );
        body.insert("input".into(), Value::Array(input_items));
        body.insert("stream".into(), Value::Bool(stream));

        if !instructions_parts.is_empty() {
            body.insert(
                "instructions".into(),
                Value::String(instructions_parts.join("\n\n")),
            );
        }
        if let Some(max_tok) = req.max_output_tokens {
            body.insert("max_output_tokens".into(), json!(max_tok));
        }
        if let Some(temp) = req.temperature {
            body.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = req.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(prev) = &req.previous_response_id {
            body.insert("previous_response_id".into(), Value::String(prev.clone()));
        }
        if let Some(cache_key) = &req.cache_affinity_key {
            body.insert("prompt_cache_key".into(), Value::String(cache_key.clone()));
        }
        if let Some(retention) = &req.prompt_cache_retention
            && let Some((key, value)) = map_cache_retention(
                ctx,
                &self.endpoint_id,
                &req.model,
                retention,
                true,
                &mut warnings,
            )?
        {
            body.insert(key.into(), value);
        }
        if let Some(threshold) = req.compact_threshold {
            body.insert(
                "context_management".into(),
                json!([{ "type": "compaction", "compact_threshold": threshold }]),
            );
        }
        if let Some(tier) = &req.service_tier {
            body.insert("service_tier".into(), Value::String(tier.clone()));
        }
        if let Some(store) = req.store {
            body.insert("store".into(), Value::Bool(store));
        }
        if let Some(options) = &req.background {
            let window = options.window();
            if window != CompletionWindow::Soonest {
                if stream {
                    return Err(LlmError::invalid_request(format!(
                        "a `{}` completion window cannot be streamed; submit the background \
                         response without streaming and retrieve it",
                        window.as_str()
                    )));
                }
                // Discounted windows run on Standard (`auto` only when it selects Standard).
                if let Some(tier) = req
                    .service_tier
                    .as_deref()
                    .filter(|t| !matches!(*t, "default" | "auto"))
                {
                    return Err(LlmError::invalid_request(format!(
                        "a `{}` completion window runs on the Standard tier, not `{tier}`",
                        window.as_str()
                    )));
                }
            }
            body.insert("background".into(), Value::Bool(true));
            let mut background = Map::new();
            if let Some(window) = options.completion_window {
                background.insert("completion_window".into(), window.as_str().into());
            }
            if let Some(id) = &options.continuation_id {
                background.insert("continuation_id".into(), Value::String(id.clone()));
            }
            if !background.is_empty() {
                body.insert("background_options".into(), Value::Object(background));
            }
        }
        if let Some(parallel) = req.parallel_tool_calls {
            body.insert("parallel_tool_calls".into(), Value::Bool(parallel));
        }
        if let Some(id) = &req.safety_identifier {
            body.insert("safety_identifier".into(), Value::String(id.clone()));
        }
        if !req.tools.is_empty() || !req.mcp_servers.is_empty() || !builtin_tools.is_empty() {
            let mut tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    let mut tool = json!({
                        "type": "function",
                        "name": t.name,
                        "parameters": t.parameters,
                        "strict": t.strict,
                    });
                    if let Some(desc) = &t.description {
                        tool["description"] = Value::String(desc.clone());
                    }
                    tool
                })
                .collect();
            tools.extend(builtin_tools);
            for server in &req.mcp_servers {
                tools.push(mcp_tool(server));
            }
            body.insert("tools".into(), Value::Array(tools));
        }
        if let Some(choice) = &req.tool_choice {
            let val = match choice {
                ToolChoice::Auto => Value::String("auto".into()),
                ToolChoice::None => Value::String("none".into()),
                ToolChoice::Required => Value::String("required".into()),
                ToolChoice::Named { name } => json!({ "type": "function", "name": name }),
                _ => {
                    return Err(unknown_input("tool choice", &self.endpoint_id, &req.model));
                }
            };
            body.insert("tool_choice".into(), val);
        }
        let mut include: Vec<&str> = Vec::new();
        if let Some(reasoning) = &req.reasoning {
            let mut r = Map::new();
            if let Some(eff) = reasoning.effort {
                let eff = if self.xai {
                    match eff {
                        ReasoningEffort::Minimal => "low",
                        ReasoningEffort::Max => "xhigh",
                        ReasoningEffort::None
                            if !matches!(req.model.as_str(), "grok-4.3" | "grok-4.3-latest") =>
                        {
                            return Err(LlmError::invalid_request(
                                "Only grok-4.3 supports disabling reasoning",
                            ));
                        }
                        other => other.as_str(),
                    }
                } else {
                    super::openai_reasoning_effort(
                        ctx,
                        &self.endpoint_id,
                        &req.model,
                        eff,
                        &mut warnings,
                    )?
                };
                r.insert("effort".into(), eff.into());
            }
            if reasoning.include_thoughts.unwrap_or(true) {
                r.insert("summary".into(), Value::String("auto".into()));
            }
            if !r.is_empty() {
                body.insert("reasoning".into(), Value::Object(r));
            }
            if !matches!(reasoning.effort, Some(ReasoningEffort::None)) {
                include.push("reasoning.encrypted_content");
            }
        }
        if let Some(lp) = &req.logprobs {
            body.insert("top_logprobs".into(), json!(lp.top_logprobs));
            include.push("message.output_text.logprobs");
        }
        if self.xai && req.reasoning.is_none() {
            include.push("reasoning.encrypted_content");
        }
        if !include.is_empty() {
            body.insert("include".into(), json!(include));
        }
        if !req.stop_sequences.is_empty() {
            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    "stop_sequences",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push("OpenAI Responses API does not support `stop_sequences`; ignored".into());
        }

        let mut text = Map::new();
        match schema_plan {
            SchemaPlan::NoSchema => {}
            SchemaPlan::JsonObject => {
                text.insert("format".into(), json!({ "type": "json_object" }));
            }
            SchemaPlan::NativeSchema(schema) => {
                if let Some(connectllm_core::ResponseFormat::JsonSchema {
                    name,
                    description,
                    strict,
                    ..
                }) = &req.response_format
                {
                    let mut fmt = json!({
                        "type": "json_schema",
                        "name": name,
                        "schema": schema,
                        "strict": strict,
                    });
                    if let Some(desc) = description {
                        fmt["description"] = Value::String(desc.clone());
                    }
                    text.insert("format".into(), fmt);
                }
            }
            SchemaPlan::PromptHint(schema) => {
                instructions_parts.push(crate::schema::prompt_hint(&schema));
                body.insert(
                    "instructions".into(),
                    Value::String(instructions_parts.join("\n\n")),
                );
            }
            SchemaPlan::EmulatedTool { .. } => {}
        }
        if let Some(verbosity) = req.verbosity {
            if self.xai {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    &req.model,
                    "verbosity",
                    "xAI does not support text.verbosity".into(),
                    &mut warnings,
                )?;
            } else {
                text.insert("verbosity".into(), verbosity.as_str().into());
            }
        }
        if !text.is_empty() {
            body.insert("text".into(), Value::Object(text));
        }

        merge_extra_params(&mut body, &req.extra_params, &["tools"])?;

        Ok((Value::Object(body), warnings))
    }

    /// Encodes one media block as a Responses input content part: `input_image` (URL, data URL
    /// or file id, with `detail`), `input_file` (data URL with a filename, URL or file id) or
    /// `input_audio` (data URL or file id). Audio by URL and video are not accepted; they fail
    /// under Strict and are dropped with a warning otherwise.
    fn encode_media(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        kind: MediaKind,
        source: &MediaSource,
        detail: Option<&str>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        let with_detail = |mut part: Value| {
            if let Some(d) = detail {
                part["detail"] = Value::String(d.to_string());
            }
            part
        };
        let data_url = crate::protocols::data_url;
        let part = match (kind, source) {
            (MediaKind::Image, MediaSource::Url { url, .. }) => {
                with_detail(json!({ "type": "input_image", "image_url": url }))
            }
            (MediaKind::Image, MediaSource::Bytes { mime_type, data }) => with_detail(
                json!({ "type": "input_image", "image_url": data_url(mime_type, data) }),
            ),
            (MediaKind::Image, MediaSource::ProviderFileRef { file_id, .. }) => {
                with_detail(json!({ "type": "input_image", "file_id": file_id }))
            }
            (MediaKind::Document, MediaSource::Bytes { mime_type, data }) => json!({
                "type": "input_file",
                "file_data": data_url(mime_type, data),
                "filename": default_document_filename(mime_type),
            }),
            (MediaKind::Document, MediaSource::Url { url, .. }) => {
                json!({ "type": "input_file", "file_url": url })
            }
            (MediaKind::Document, MediaSource::ProviderFileRef { file_id, .. }) => {
                json!({ "type": "input_file", "file_id": file_id })
            }
            (MediaKind::Audio, MediaSource::Bytes { mime_type, data }) => {
                json!({ "type": "input_audio", "audio_url": data_url(mime_type, data) })
            }
            (MediaKind::Audio, MediaSource::ProviderFileRef { file_id, .. }) => {
                json!({ "type": "input_audio", "file_id": file_id })
            }
            (MediaKind::Audio, MediaSource::Url { .. }) => {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    &req.model,
                    "audio by URL on OpenAI Responses",
                    "OpenAI Responses accepts audio only inline or as an uploaded file; omitted a remote audio block".into(),
                    warnings,
                )?;
                return Ok(None);
            }
            (MediaKind::Video, _) => {
                degrade(
                    ctx,
                    &self.endpoint_id,
                    &req.model,
                    "video input on OpenAI Responses",
                    "OpenAI Responses does not accept video input; omitted a video block".into(),
                    warnings,
                )?;
                return Ok(None);
            }
            _ => return Err(unknown_input("media", &self.endpoint_id, &req.model)),
        };
        Ok(Some(part))
    }

    /// The Responses tools for [`ChatRequest::builtin_tools`]: `web_search` (allowed domains as
    /// `filters`, `user_location` verbatim), `file_search`, `code_interpreter` in an automatic
    /// container, and `open_responses` provider tools verbatim. Settings and tools OpenAI does
    /// not offer fail under Strict and are dropped with a warning otherwise.
    fn builtin_tools(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<Value>, LlmError> {
        let mut tools = Vec::with_capacity(req.builtin_tools.len());
        let mut degrade = |capability: &str, warning: String| {
            degrade(
                ctx,
                &self.endpoint_id,
                &req.model,
                capability,
                warning,
                warnings,
            )
        };
        for tool in &req.builtin_tools {
            match tool {
                BuiltinTool::WebSearch {
                    max_uses,
                    allowed_domains,
                    blocked_domains,
                    user_location,
                } => {
                    let mut spec = json!({ "type": "web_search" });
                    if self.xai {
                        if (!allowed_domains.is_empty() && !blocked_domains.is_empty())
                            || allowed_domains.len().max(blocked_domains.len()) > 5
                        {
                            return Err(LlmError::invalid_request(
                                "xAI accepts up to five allowed or excluded web domains",
                            ));
                        }
                        if !allowed_domains.is_empty() {
                            spec["allowed_domains"] = json!(allowed_domains);
                        }
                        if !blocked_domains.is_empty() {
                            spec["excluded_domains"] = json!(blocked_domains);
                        }
                    } else if !allowed_domains.is_empty() {
                        spec["filters"] = json!({ "allowed_domains": allowed_domains });
                    }
                    if let Some(location) = user_location {
                        spec["user_location"] = location.clone();
                    }
                    if max_uses.is_some() {
                        degrade(
                            "web_search max_uses",
                            "Responses web_search has no per-call search limit; `max_uses` ignored"
                                .into(),
                        )?;
                    }
                    if !self.xai && !blocked_domains.is_empty() {
                        degrade(
                            "web_search blocked_domains",
                            "OpenAI web_search cannot block domains; `blocked_domains` ignored"
                                .into(),
                        )?;
                    }
                    tools.push(spec);
                }
                BuiltinTool::FileSearch {
                    vector_store_ids,
                    max_num_results,
                } => {
                    if self.xai && vector_store_ids.len() > 10 {
                        return Err(LlmError::invalid_request(
                            "xAI file_search accepts at most ten collections",
                        ));
                    }
                    if vector_store_ids.is_empty() {
                        return Err(LlmError::invalid_request(
                            "OpenAI file_search needs at least one vector store id",
                        ));
                    }
                    let mut spec =
                        json!({ "type": "file_search", "vector_store_ids": vector_store_ids });
                    if let Some(max) = max_num_results {
                        spec["max_num_results"] = json!(max);
                    }
                    tools.push(spec);
                }
                // xAI explicitly rejects OpenAI's container field.
                BuiltinTool::CodeExecution {} if self.xai => {
                    tools.push(json!({"type":"code_interpreter"}))
                }
                BuiltinTool::CodeExecution {} => {
                    tools.push(
                        json!({ "type": "code_interpreter", "container": { "type": "auto" } }),
                    );
                }
                BuiltinTool::Provider { provider, spec } if provider == "open_responses" => {
                    tools.push(spec.clone());
                }
                other => degrade(
                    &format!("builtin tool `{}`", other.name()),
                    format!(
                        "OpenAI Responses adapter does not support builtin tool `{}`; omitted",
                        other.name()
                    ),
                )?,
            }
        }
        Ok(tools)
    }

    pub(crate) fn parse_response(
        &self,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid OpenResponses JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        self.parse_response_value(val, provider_request_id, total_latency_ms, warnings)
    }

    /// [`Self::parse_response`] for a body that is already parsed, such as one row of a batch
    /// result file.
    pub(crate) fn parse_response_value(
        &self,
        val: Value,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        mut warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let response_id = val.get("id").and_then(Value::as_str).map(str::to_string);
        let model = val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        let mut blocks: Vec<ContentBlock> = Vec::new();
        let mut logprobs: Vec<TokenLogProb> = Vec::new();
        let mut outcome = OutputOutcome::default();

        if let Some(outputs) = val.get("output").and_then(Value::as_array) {
            for item in outputs {
                let Some(item_type) = item.get("type").and_then(Value::as_str) else {
                    continue;
                };
                outcome.note_item(item_type);
                match item_type {
                    "reasoning" => {
                        // One string per part, so replay sends back the same parts.
                        let summary = item
                            .get("summary")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten()
                            .map(|part| {
                                part.get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string()
                            })
                            .collect();
                        let signature = dialect_reasoning_token(item, self.xai);
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.summary = summary;
                            block.signature = signature;
                            block
                        }));
                    }
                    "message" => {
                        let first = blocks.len();
                        let parts = item.get("content").and_then(Value::as_array);
                        for part in parts.into_iter().flatten() {
                            if part.get("type").and_then(Value::as_str) == Some("refusal") {
                                if let Some(text) = part.get("refusal").and_then(Value::as_str) {
                                    outcome.note_refusal(text);
                                    blocks.push(ContentBlock::text(text));
                                }
                                continue;
                            }
                            if let Some(text) = part.get("text").and_then(Value::as_str) {
                                let mut block = ContentBlock::text(text);
                                if let (ContentBlock::Text { citations, .. }, Some(annotations)) =
                                    (&mut block, part.get("annotations"))
                                {
                                    *citations = Citation::list_from_wire(PROTOCOL, annotations);
                                }
                                blocks.push(block);
                            }
                            if let Some(lps) = part.get("logprobs").and_then(Value::as_array) {
                                logprobs.extend(lps.iter().filter_map(parse_logprob_entry));
                            }
                        }
                        // The item's `id`, `status` and `phase` go back with its text.
                        let fields = message_item_fields(item);
                        for block in &mut blocks[first..] {
                            if let ContentBlock::Text { provider_item, .. } = block {
                                provider_item.clone_from(&fields);
                            }
                        }
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let item_id = item.get("id").and_then(Value::as_str).map(str::to_string);
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let args_str = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let input = serde_json::from_str(args_str)
                            .unwrap_or_else(|_| Value::String(args_str.to_string()));
                        blocks.push(ContentBlock::ToolUse {
                            id: call_id,
                            name,
                            input,
                            provider_item_id: item_id,
                            extra: Default::default(),
                        });
                    }
                    "compaction" => {
                        if let Some(token) = dialect_compaction_token(item, self.xai) {
                            blocks.push(ContentBlock::Compaction { token });
                        }
                    }
                    // Hosted tool calls and results, MCP listings, calls and approval requests,
                    // and client calls of kinds the IR does not model: kept verbatim to replay.
                    _ => blocks.push(ContentBlock::opaque(
                        replay_protocol(self.xai),
                        item.clone(),
                    )),
                }
            }
        }

        let status = map_status(&val);
        if let Some(state @ ("queued" | "in_progress")) = val.get("status").and_then(Value::as_str)
        {
            warnings.push(format!(
                "OpenAI Responses returned a `{state}` background response; retrieve `/responses/{}` for the result",
                response_id.as_deref().unwrap_or("{id}")
            ));
        }
        let finish_reason = outcome.finish_reason(status);
        let mut usage = val.get("usage").map(parse_usage).unwrap_or_default();
        usage.service_tier = response_service_tier(&val);
        usage.server_tool_calls = std::mem::take(&mut outcome.server_tool_calls);
        if self.xai {
            xai_usage(&val["usage"], &mut usage);
        }

        Ok({
            let mut resp = ChatResponse::new(Message::new(Role::Assistant, blocks), finish_reason);
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "open_responses".into();
                meta.resolved_model = model;
                meta.provider_request_id = provider_request_id;
                meta.provider_response_id = response_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta.stop_details = outcome.stop_details();
                meta
            };
            resp.logprobs = logprobs;
            resp.raw = Some(val);
            resp
        })
    }
}

/// Appends a `message` input item holding `parts`, if there are any, and empties `parts`.
fn flush_message(
    items: &mut Vec<Value>,
    role: &str,
    parts: &mut Vec<Value>,
    item: &Map<String, Value>,
) {
    if !parts.is_empty() {
        let mut message = item.clone();
        message.insert("type".into(), json!("message"));
        message.insert("role".into(), json!(role));
        message.insert("content".into(), Value::Array(std::mem::take(parts)));
        items.push(Value::Object(message));
    }
}

/// The fields of a `message` output item other than its type, role and content: what goes
/// back with its text (`id`, `status`, `phase`).
fn message_item_fields(item: &Value) -> Map<String, Value> {
    item.as_object()
        .map(|fields| {
            fields
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "type" | "role" | "content"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// Fails under [`DegradationPolicy::Strict`](connectllm_core::DegradationPolicy::Strict);
/// otherwise records `warning` and lets the caller drop what it could not send.
fn degrade(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    capability: &str,
    warning: String,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(capability, endpoint, model));
    }
    warnings.push(warning);
    Ok(())
}

/// The Responses `mcp` tool for a remote MCP server. The token goes in an `Authorization`
/// header unless the headers already have one. Without `require_approval` OpenAI asks for
/// approval of every call: see [`OutputOutcome`].
fn mcp_tool(server: &McpServerConfig) -> Value {
    let mut mcp = json!({
        "type": "mcp",
        "server_label": server.server_label,
        "server_url": server.server_url,
    });
    if !server.allowed_tools.is_empty() {
        mcp["allowed_tools"] = json!(server.allowed_tools);
    }
    let mut hdrs = Map::new();
    for (hk, hv) in &server.headers {
        hdrs.insert(hk.clone(), Value::String(hv.clone()));
    }
    if let Some(tok) = &server.authorization_token {
        let has_auth = hdrs.keys().any(|k| k.eq_ignore_ascii_case("authorization"));
        if !has_auth {
            hdrs.insert(
                "Authorization".into(),
                Value::String(format!("Bearer {tok}")),
            );
        }
    }
    if !hdrs.is_empty() {
        mcp["headers"] = Value::Object(hdrs);
    }
    if let Some(approval) = &server.require_approval {
        mcp["require_approval"] = Value::String(approval.clone());
    }
    mcp
}

/// What a response's output items add up to, for its finish reason, `stop_details` and usage.
///
/// A response that completes with an item the application must answer finishes with
/// [`FinishReason::ToolCalls`]: a `function_call`, or an `mcp_approval_request`,
/// `custom_tool_call`, `computer_call`, `local_shell_call`, `apply_patch_call`, or a
/// `shell_call` the hosted shell did not answer in the same response. Items other than
/// function calls reach the application as [`ContentBlock::Opaque`] blocks; it answers an
/// approval request by sending back the response's blocks followed by an `open_responses`
/// opaque block holding
/// `{"type": "mcp_approval_response", "approval_request_id": …, "approve": true}`.
#[derive(Debug, Default)]
struct OutputOutcome {
    action_required: bool,
    shell_calls: usize,
    shell_outputs: usize,
    refusal: Option<String>,
    server_tool_calls: BTreeMap<String, u64>,
}

impl OutputOutcome {
    /// Records one output item by its `type`.
    fn note_item(&mut self, item_type: &str) {
        let billed = match item_type {
            "function_call"
            | "mcp_approval_request"
            | "custom_tool_call"
            | "computer_call"
            | "local_shell_call"
            | "apply_patch_call" => {
                self.action_required = true;
                return;
            }
            "shell_call" => {
                self.shell_calls += 1;
                return;
            }
            "shell_call_output" => {
                self.shell_outputs += 1;
                return;
            }
            "web_search_call" => "web_search",
            "file_search_call" => "file_search",
            _ => return,
        };
        *self
            .server_tool_calls
            .entry(billed.to_string())
            .or_default() += 1;
    }

    /// Records refusal text from a `refusal` content part or delta.
    fn note_refusal(&mut self, text: &str) {
        self.refusal.get_or_insert_with(String::new).push_str(text);
    }

    /// The finish reason for a response whose `status` maps to `status`.
    fn finish_reason(&self, status: FinishReason) -> FinishReason {
        if self.refusal.is_some() {
            return FinishReason::Refusal;
        }
        let action = self.action_required || self.shell_calls > self.shell_outputs;
        match status {
            // Servers that omit `status` still finish their turn.
            FinishReason::Stop | FinishReason::Unknown if action => FinishReason::ToolCalls,
            other => other,
        }
    }

    fn stop_details(&self) -> Option<Value> {
        self.refusal.as_deref().map(refusal_details)
    }
}

/// Builds a `function_call_output` item. Text-only results keep the plain string form; results
/// with media, or with a cache `breakpoint` (which goes on the last part), use the
/// content-array form (`input_text`, `input_image`, `input_file`).
fn tool_result_item(
    tool_use_id: &str,
    content: &[ToolResultContent],
    breakpoint: Option<Value>,
    endpoint: &str,
    model: &str,
    warnings: &mut Vec<String>,
) -> Result<Value, LlmError> {
    // Another protocol's opaque parts have no OpenResponses form.
    let content: Vec<&ToolResultContent> = content
        .iter()
        .filter(|c| match c {
            ToolResultContent::Opaque { provider, .. } => {
                warnings.push(format!(
                    "dropped a `{provider}` opaque tool result part that open_responses cannot replay"
                ));
                false
            }
            _ => true,
        })
        .collect();
    let text_of = |c: &ToolResultContent| match c {
        ToolResultContent::Text { text } => Ok(Some(text.clone())),
        ToolResultContent::Json { value } => {
            Ok(Some(serde_json::to_string(value).unwrap_or_default()))
        }
        ToolResultContent::Media { .. } => Ok(None),
        _ => Err(unknown_input("tool result content", endpoint, model)),
    };
    let has_media = content
        .iter()
        .any(|c| matches!(c, ToolResultContent::Media { .. }));
    let output = if has_media {
        let mut parts = content
            .iter()
            .map(|c| match *c {
                ToolResultContent::Media {
                    extra: _,
                    kind,
                    source,
                } => {
                    let is_image = *kind == MediaKind::Image;
                    Ok(match (source, is_image) {
                        (MediaSource::Bytes { mime_type, data }, true) => json!({
                            "type": "input_image",
                            "image_url": crate::protocols::data_url(mime_type, data),
                        }),
                        (MediaSource::Url { url, .. }, true) => {
                            json!({ "type": "input_image", "image_url": url })
                        }
                        (MediaSource::ProviderFileRef { file_id, .. }, true) => {
                            json!({ "type": "input_image", "file_id": file_id })
                        }
                        (MediaSource::Bytes { mime_type, data }, false) => json!({
                            "type": "input_file",
                            "file_data": crate::protocols::data_url(mime_type, data),
                            "filename": default_document_filename(mime_type),
                        }),
                        (MediaSource::Url { url, .. }, false) => {
                            json!({ "type": "input_file", "file_url": url })
                        }
                        (MediaSource::ProviderFileRef { file_id, .. }, false) => {
                            json!({ "type": "input_file", "file_id": file_id })
                        }
                        _ => return Err(unknown_input("media source", endpoint, model)),
                    })
                }
                other => Ok(json!({
                    "type": "input_text",
                    "text": text_of(other)?.unwrap_or_default(),
                })),
            })
            .collect::<Result<Vec<_>, LlmError>>()?;
        if let (Some(bp), Some(last)) = (breakpoint, parts.last_mut()) {
            last["prompt_cache_breakpoint"] = bp;
        }
        Value::Array(parts)
    } else {
        let mut texts = Vec::with_capacity(content.len());
        for c in &content {
            texts.extend(text_of(c)?);
        }
        let text = texts.join("\n");
        match breakpoint {
            Some(bp) => {
                json!([{ "type": "input_text", "text": text, "prompt_cache_breakpoint": bp }])
            }
            None => Value::String(text),
        }
    };
    Ok(json!({
        "type": "function_call_output",
        "call_id": tool_use_id,
        "output": output,
    }))
}

/// The opaque replay token of a `reasoning` output item: its `encrypted_content` (empty when the
/// response was stored server-side) together with its `rs_…` item id.
pub fn reasoning_token(item: &Value) -> Option<OpaqueToken> {
    dialect_reasoning_token(item, false)
}

// Ciphertext from another Responses service cannot be decrypted and must not
// cross provider boundaries when a conversation changes models.
fn replay_protocol(xai: bool) -> &'static str {
    if xai { "xai_responses" } else { PROTOCOL }
}

fn dialect_reasoning_token(item: &Value, xai: bool) -> Option<OpaqueToken> {
    let enc = item.get("encrypted_content").and_then(Value::as_str);
    let id = item.get("id").and_then(Value::as_str);
    if enc.is_none() && id.is_none() {
        return None;
    }
    let token = OpaqueToken::new(replay_protocol(xai), enc.unwrap_or_default());
    Some(match id {
        Some(id) => token.with_item_id(id),
        None => token,
    })
}

/// Opaque replay token and original item ID for a compaction item.
pub fn compaction_token(item: &Value) -> Option<OpaqueToken> {
    dialect_compaction_token(item, false)
}

fn dialect_compaction_token(item: &Value, xai: bool) -> Option<OpaqueToken> {
    let enc = item.get("encrypted_content").and_then(Value::as_str)?;
    let token = OpaqueToken::new(replay_protocol(xai), enc);
    Some(match item.get("id").and_then(Value::as_str) {
        Some(id) => token.with_item_id(id),
        None => token,
    })
}

/// Rebuilds a `reasoning` input item for replay: `id`, `summary` (always present, `[]` when
/// empty, one `summary_text` part per stored part) and `encrypted_content` when the original
/// response carried it.
fn reasoning_input_item(rb: &ReasoningBlock, xai: bool) -> Option<Value> {
    let sig = rb
        .signature
        .as_ref()
        .filter(|s| s.protocol == replay_protocol(xai))?;
    if sig.value.is_empty() && sig.item_id.is_none() {
        return None;
    }
    let summary: Vec<Value> = rb
        .summary
        .iter()
        .map(|text| json!({ "type": "summary_text", "text": text }))
        .collect();
    let mut item = json!({ "type": "reasoning", "summary": summary });
    if let Some(id) = &sig.item_id {
        item["id"] = Value::String(id.clone());
    }
    if !sig.value.is_empty() {
        item["encrypted_content"] = Value::String(sig.value.clone());
    }
    Some(item)
}

/// Finish reason from a response object's `status` and `incomplete_details`.
///
/// Incomplete responses map by reason: `max_output_tokens` and `reasoning_deadline_exceeded`
/// (a persistent-reasoning deadline) to [`FinishReason::Length`], `content_filter` to
/// [`FinishReason::ContentFilter`], and `max_messages` (the output-item cap of a server-side
/// tool loop) and `steered` (interrupted at a safe boundary by `response.steer`) to
/// [`FinishReason::PauseTurn`], since sending the response back continues the turn. A
/// background response still `queued` or `in_progress` has no finish reason yet
/// ([`FinishReason::Unknown`]).
fn map_status(resp: &Value) -> FinishReason {
    match resp.get("status").and_then(Value::as_str) {
        Some("completed") => FinishReason::Stop,
        Some("incomplete") => match resp
            .get("incomplete_details")
            .and_then(|d| d.get("reason"))
            .and_then(Value::as_str)
        {
            Some("max_output_tokens" | "reasoning_deadline_exceeded") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            Some("max_messages" | "steered") => FinishReason::PauseTurn,
            _ => FinishReason::Unknown,
        },
        Some("failed") => FinishReason::Error,
        Some("cancelled") => FinishReason::Cancelled,
        _ => FinishReason::Unknown,
    }
}

// The provider total includes tool charges. Round up once to a whole microdollar.
// Only trust these fields for the xAI dialect. Counts overlap streamed output items.
fn xai_usage(raw: &Value, usage: &mut Usage) {
    usage.cost_microdollars = raw["cost_in_nano_usd"]
        .as_u64()
        .map(|v| v.div_ceil(1_000))
        .or_else(|| {
            raw["cost_in_usd_ticks"]
                .as_u64()
                .map(|v| v.div_ceil(10_000))
        });
    if let Some(details) = raw["server_side_tool_usage_details"].as_object() {
        for (key, count) in details {
            if let Some(tool) = key.strip_suffix("_calls")
                && let Some(n) = count.as_u64().filter(|n| *n > 0)
            {
                let name = if tool == "code_interpreter" {
                    "code_execution"
                } else {
                    tool
                };
                usage.server_tool_calls.insert(name.into(), n);
            }
        }
    }
}

/// Parses an OpenAI Responses `usage` object, cache writes and their TTL split included.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let mut usage = Usage::default();
    usage.mark_counts(
        u.get("input_tokens").is_some_and(Value::is_u64),
        u.get("output_tokens").is_some_and(Value::is_u64),
    );
    usage.input_tokens = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
    usage.reasoning_tokens = u
        .get("output_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64);
    let details = u.get("input_tokens_details");
    usage.cached_input_tokens = details
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    parse_cache_writes(&mut usage, details);
    usage
}

pub(crate) struct OpenResponsesStreamDecoder {
    meta: StreamMeta,
    xai: bool,
    outcome: OutputOutcome,
    item_to_block: HashMap<String, usize>,
    /// Blocks that received `function_call_arguments.delta` events.
    args_streamed: HashSet<usize>,
    next_block: usize,
    parser: SseParser,
    /// The `sequence_number` of the frame decoded last, if it had one.
    sequence: Option<u64>,
}

impl OpenResponsesStreamDecoder {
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
            xai: false,
            meta: StreamMeta::new(
                "open_responses",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            outcome: OutputOutcome::default(),
            item_to_block: HashMap::new(),
            args_streamed: HashSet::new(),
            next_block: 0,
            parser: SseParser::new(),
            sequence: None,
        }
    }

    /// [`push_bytes`](Self::push_bytes), with each event paired with the `sequence_number` of
    /// the provider event it came from. Frames that produce no event (keepalives among them,
    /// whose numbers are not resume positions) leave no number behind.
    pub(crate) fn push_bytes_sequenced(
        &mut self,
        bytes: &[u8],
    ) -> Vec<Result<BackgroundEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        for frame in frames {
            let mut events = Vec::new();
            self.decode_frames(vec![frame], &mut events);
            let sequence = self.sequence;
            out.extend(
                events
                    .into_iter()
                    .map(|ev| ev.map(|ev| BackgroundEvent::new(sequence, ev))),
            );
        }
        if let Some(err) = parse_err {
            let err = self.meta.malformed("OpenResponses SSE stream", err);
            let mut events = Vec::new();
            self.meta.fail(err, &mut events);
            out.extend(
                events
                    .into_iter()
                    .map(|ev| ev.map(|ev| BackgroundEvent::new(None, ev))),
            );
        }
        out
    }

    /// [`finish`](Self::finish) for a sequenced stream.
    pub(crate) fn finish_sequenced(&mut self) -> Vec<Result<BackgroundEvent, LlmError>> {
        self.finish()
            .into_iter()
            .map(|ev| ev.map(|ev| BackgroundEvent::new(None, ev)))
            .collect()
    }

    /// The response id, once `response.created` (or a later response event) has named it.
    pub(crate) fn response_id(&self) -> Option<&str> {
        self.meta.provider_response_id.as_deref()
    }

    /// Emits `MessageStart` now, for a stream resumed after the event that would have.
    pub(crate) fn start(&mut self) -> Vec<Result<BackgroundEvent, LlmError>> {
        let mut out = Vec::new();
        self.meta.ensure_started(&mut out);
        out.into_iter()
            .map(|ev| ev.map(|ev| BackgroundEvent::new(None, ev)))
            .collect()
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        self.decode_frames(frames, &mut out);
        if let Some(err) = parse_err {
            let err = self.meta.malformed("OpenResponses SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// Ends the stream; without `response.completed` or `response.incomplete` the stream was
    /// cut off and an error is returned instead of `MessageEnd`.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut out = Vec::new();
        self.decode_frames(tail.into_iter().collect(), &mut out);
        if !self.meta.is_finished() {
            let err = self
                .meta
                .truncated("`response.completed`", &Usage::default());
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn block_for(&mut self, key: Option<String>) -> usize {
        if let Some(key) = key {
            if let Some(&idx) = self.item_to_block.get(&key) {
                return idx;
            }
            let idx = self.next_block;
            self.next_block += 1;
            self.item_to_block.insert(key, idx);
            idx
        } else {
            0
        }
    }

    /// The block of the item a delta event names by `item_id`, or by `output_index`.
    fn delta_block(&mut self, val: &Value) -> usize {
        let key = val
            .get("item_id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| output_index_key(val));
        self.block_for(key)
    }

    /// The block of the item in an `output_item.added` or `.done` event: by its `id`, or by the
    /// event's `output_index` for items without one.
    fn item_block(&mut self, val: &Value, item: &Value) -> usize {
        let key = item
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| output_index_key(val));
        self.block_for(key)
    }
}

/// The `summary_index` of a reasoning summary event, 0 when absent.
fn summary_index(val: &Value) -> usize {
    val.get("summary_index")
        .and_then(Value::as_u64)
        .and_then(|i| usize::try_from(i).ok())
        .unwrap_or(0)
}

fn output_index_key(val: &Value) -> Option<String> {
    val.get("output_index")
        .and_then(Value::as_u64)
        .map(|oi| format!("idx:{oi}"))
}

/// The [`StreamEvent::Citation`] for an `output_text` annotation, carrying the whole
/// annotation for the text block's citations. A `url_citation` also names its URL, title and
/// character span, and a file citation is titled with its filename.
fn citation_event(block_index: usize, annotation: &Value) -> Option<StreamEvent> {
    let citation = Citation::from_wire(PROTOCOL, annotation)?;
    let str_field = |key: &str| {
        annotation
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let index = |key: &str| {
        annotation
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
    };
    let (title, url, span) = match annotation
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "url_citation" => (
            str_field("title"),
            str_field("url"),
            index("start_index").zip(index("end_index")),
        ),
        "file_citation" | "container_file_citation" => (
            str_field("filename").or_else(|| str_field("file_id")),
            None,
            index("start_index").zip(index("end_index")),
        ),
        _ => (None, None, None),
    };
    Some(StreamEvent::Citation {
        block_index,
        title,
        url,
        span,
        citation: Some(citation),
    })
}

impl OpenResponsesStreamDecoder {
    fn decode_frames(
        &mut self,
        frames: Vec<SseFrame>,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        for frame in frames {
            if self.meta.is_finished() {
                return;
            }
            if frame.data == "[DONE]" || frame.data.trim().is_empty() {
                continue;
            }
            let val: Value = match serde_json::from_str(&frame.data) {
                Ok(v) => v,
                Err(err) => {
                    let err = self.meta.malformed("OpenResponses SSE JSON", err);
                    self.meta.fail(err, out);
                    return;
                }
            };
            self.sequence = val.get("sequence_number").and_then(Value::as_u64);

            let ev_type = frame
                .event
                .as_deref()
                .or_else(|| val.get("type").and_then(Value::as_str))
                .unwrap_or("");

            match ev_type {
                "response.created" | "response.queued" | "response.in_progress" => {
                    if let Some(resp) = val.get("response") {
                        if let Some(id) = resp.get("id").and_then(Value::as_str) {
                            self.meta.provider_response_id = Some(id.to_string());
                        }
                        if let Some(m) = resp.get("model").and_then(Value::as_str) {
                            self.meta.model = m.to_string();
                        }
                    }
                    self.meta.ensure_started(out);
                }
                "response.output_item.added" => {
                    if let Some(item) = val.get("item") {
                        let idx = self.item_block(&val, item);
                        if item.get("type").and_then(Value::as_str) == Some("message") {
                            out.push(Ok(StreamEvent::TextItem {
                                block_index: idx,
                                item: message_item_fields(item),
                            }));
                        } else if item.get("type").and_then(Value::as_str) == Some("reasoning") {
                            // The `rs_` id is final from here, before any summary delta.
                            out.push(Ok(StreamEvent::ReasoningStart {
                                block_index: idx,
                                item_id: item.get("id").and_then(Value::as_str).map(str::to_string),
                            }));
                        } else if item.get("type").and_then(Value::as_str) == Some("function_call")
                        {
                            let call_id = item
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
                            out.push(Ok(StreamEvent::ToolUseStart {
                                block_index: idx,
                                id: call_id,
                                name,
                                provider_item_id: item
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string),
                            }));
                        }
                    }
                }
                "response.reasoning_summary_part.added" => {
                    // Opens the part, so an empty part still comes back on replay.
                    let idx = self.delta_block(&val);
                    out.push(Ok(StreamEvent::ReasoningDelta {
                        block_index: idx,
                        text_delta: None,
                        summary_delta: Some(String::new()),
                        summary_index: summary_index(&val),
                    }));
                }
                "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                        self.meta.mark_first_token();
                        let idx = self.delta_block(&val);
                        let summary = ev_type == "response.reasoning_summary_text.delta";
                        out.push(Ok(StreamEvent::ReasoningDelta {
                            block_index: idx,
                            text_delta: (!summary).then(|| delta.to_string()),
                            summary_delta: summary.then(|| delta.to_string()),
                            summary_index: if summary { summary_index(&val) } else { 0 },
                        }));
                    }
                }
                "response.output_text.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                        self.meta.mark_first_token();
                        let idx = self.delta_block(&val);
                        let mut logprobs = val
                            .get("logprobs")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(parse_logprob_entry).collect::<Vec<_>>())
                            .unwrap_or_default()
                            .into_iter();
                        out.push(Ok(StreamEvent::TextDelta {
                            block_index: idx,
                            text: delta.to_string(),
                            logprob: logprobs.next(),
                        }));
                        for lp in logprobs {
                            out.push(Ok(StreamEvent::TextDelta {
                                block_index: idx,
                                text: String::new(),
                                logprob: Some(lp),
                            }));
                        }
                    }
                }
                "response.output_text.annotation.added" => {
                    if let Some(annotation) = val.get("annotation") {
                        let idx = self.delta_block(&val);
                        if let Some(event) = citation_event(idx, annotation) {
                            out.push(Ok(event));
                        }
                    }
                }
                "response.refusal.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                        self.outcome.note_refusal(delta);
                        self.meta.mark_first_token();
                        let idx = self.delta_block(&val);
                        out.push(Ok(StreamEvent::TextDelta {
                            block_index: idx,
                            text: delta.to_string(),
                            logprob: None,
                        }));
                    }
                }
                "response.function_call_arguments.delta" => {
                    if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                        let idx = self.delta_block(&val);
                        self.args_streamed.insert(idx);
                        out.push(Ok(StreamEvent::ToolUseInputDelta {
                            block_index: idx,
                            partial_json: delta.to_string(),
                        }));
                    }
                }
                "response.output_item.done" => {
                    if let Some(item) = val.get("item") {
                        let idx = self.item_block(&val, item);
                        let item_type = item.get("type").and_then(Value::as_str);
                        if let Some(item_type) = item_type {
                            self.outcome.note_item(item_type);
                        }
                        match item_type {
                            Some("reasoning") => {
                                if let Some(signature) = dialect_reasoning_token(item, self.xai) {
                                    out.push(Ok(StreamEvent::ReasoningSignature {
                                        block_index: idx,
                                        signature,
                                        redacted: false,
                                    }));
                                }
                            }
                            Some("function_call") => {
                                // A server that sends no argument deltas gives the whole
                                // string here.
                                if !self.args_streamed.contains(&idx)
                                    && let Some(arguments) = item
                                        .get("arguments")
                                        .and_then(Value::as_str)
                                        .filter(|a| !a.is_empty())
                                {
                                    out.push(Ok(StreamEvent::ToolUseInputDelta {
                                        block_index: idx,
                                        partial_json: arguments.to_string(),
                                    }));
                                }
                                out.push(Ok(StreamEvent::ToolUseEnd { block_index: idx }));
                            }
                            Some("compaction") => {
                                if let Some(token) = dialect_compaction_token(item, self.xai) {
                                    out.push(Ok(StreamEvent::Compaction {
                                        block_index: idx,
                                        token,
                                    }));
                                }
                            }
                            Some("message") => out.push(Ok(StreamEvent::TextItem {
                                block_index: idx,
                                item: message_item_fields(item),
                            })),
                            None => {}
                            // Hosted tool calls, MCP items and other provider-native items
                            // arrive whole once they are done.
                            Some(_) => out.push(Ok(StreamEvent::OpaqueBlock {
                                block_index: idx,
                                provider: replay_protocol(self.xai).into(),
                                item: item.clone(),
                            })),
                        }
                    }
                }
                "response.completed" | "response.incomplete" => {
                    let resp = val.get("response").unwrap_or(&val);
                    let mut usage = resp.get("usage").map(parse_usage).unwrap_or_default();
                    usage.service_tier = response_service_tier(resp);
                    usage.server_tool_calls = std::mem::take(&mut self.outcome.server_tool_calls);
                    if self.xai {
                        xai_usage(&resp["usage"], &mut usage);
                    }
                    let status_reason = match map_status(resp) {
                        // The event name is authoritative when the payload omits `status`.
                        FinishReason::Unknown if ev_type == "response.completed" => {
                            FinishReason::Stop
                        }
                        other => other,
                    };
                    let finish_reason = self.outcome.finish_reason(status_reason);
                    self.meta.ensure_started(out);
                    self.meta.end(finish_reason, usage, out);
                    if let Some(details) = self.outcome.stop_details() {
                        set_stop_details(out, details);
                    }
                }
                "response.failed" => {
                    let err_obj = val
                        .get("response")
                        .and_then(|r| r.get("error"))
                        .filter(|e| e.is_object())
                        .unwrap_or(&val);
                    let err = self.meta.stream_error(err_obj);
                    self.meta.fail(err, out);
                }
                "error" => {
                    let err_obj = val.get("error").filter(|e| e.is_object()).unwrap_or(&val);
                    let err = self.meta.stream_error(err_obj);
                    self.meta.fail(err, out);
                }
                _ => {}
            }
        }
    }
}

impl ChatModel for OpenResponsesAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.capabilities.get(model).cloned().or_else(|| {
            Some({
                let mut caps = ModelCapabilities::default();
                caps.streaming = CapabilityLevel::Native;
                caps.tools = CapabilityLevel::Native;
                caps.json_schema = CapabilityLevel::Native;
                caps.reasoning = CapabilityLevel::Native;
                caps.prompt_caching = CapabilityLevel::Native;
                caps.logprobs = if self.xai {
                    CapabilityLevel::Unsupported
                } else {
                    CapabilityLevel::Native
                };
                caps.vision = CapabilityLevel::Native;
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
            reject_background(&req)?;
            let started = Instant::now();
            let (body, warnings) = self.build_request_body(ctx, &req, false)?;
            let body_bytes = json_body(&body, "OpenResponses request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/responses")?;
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let rate_limits = extract_rate_limits(&headers);
            self.parse_response(
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
            .map(|mut resp| {
                resp.meta.rate_limits = rate_limits;
                resp
            })
            .map_err(|err| {
                super::chat_decode_failure(
                    err,
                    connectllm_core::WireProtocol::OpenResponses,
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
            reject_background(&req)?;
            let (body, warnings) = self.build_request_body(ctx, &req, true)?;
            let body_bytes = json_body(&body, "OpenResponses stream request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/responses")?;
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
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let mut decoder = OpenResponsesStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                req_id,
                warnings,
            )
            .with_rate_limits(extract_rate_limits(&headers));
            decoder.xai = self.xai;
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
                            yield Err(err);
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

/// Chat waits for its answer, so a request marked to run in the background is refused there.
fn reject_background(req: &ChatRequest) -> Result<(), LlmError> {
    if req.background.is_some() {
        return Err(LlmError::invalid_request(
            "a background request is submitted with `Client::submit_background` (or \
             `BackgroundModel::submit_background`), not sent as a chat call",
        ));
    }
    Ok(())
}

impl OpenResponsesAdapter {
    /// The URL of response `id`, with `suffix` (such as `/cancel`) and `query` appended.
    fn response_url(&self, id: &str, suffix: &str, query: &str) -> Result<String, LlmError> {
        if id.is_empty()
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(LlmError::invalid_request(format!(
                "`{id}` is not a Responses response id"
            )));
        }
        let url =
            HttpTransport::join_endpoint_url(&self.base_url, &format!("/responses/{id}{suffix}"))?;
        Ok(if query.is_empty() {
            url
        } else {
            format!("{url}?{query}")
        })
    }

    /// A background response from a response object: its state, and once it has stopped,
    /// the answer as [`parse_response`](Self::parse_response) reads it.
    fn background_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        started: Instant,
    ) -> Result<BackgroundResponse, LlmError> {
        let malformed = |what: &str| LlmError::InvalidRequest {
            message: format!("OpenAI Responses background response {what}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        };
        let val: Value = serde_json::from_slice(body)
            .map_err(|err| malformed(&format!("is not JSON: {err}")))?;
        let id = val
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("has no `id`"))?;
        let status = val.get("status").and_then(Value::as_str).unwrap_or("");
        let state = BackgroundState::from_status(status)
            .ok_or_else(|| malformed(&format!("has an unknown status `{status}`")))?;
        let mut out = BackgroundResponse::new(
            id,
            self.endpoint_id.clone(),
            val.get("model").and_then(Value::as_str).unwrap_or(model),
            state,
        );
        out.completion_window = val
            .pointer("/background_options/completion_window")
            .and_then(|w| serde_json::from_value(w.clone()).ok());
        out.error = val
            .pointer("/error/message")
            .and_then(Value::as_str)
            .map(str::to_string);
        if state.is_terminal() {
            out.response = Some(self.parse_response(
                body,
                provider_request_id,
                started.elapsed().as_millis() as u64,
                Vec::new(),
            )?);
        }
        Ok(out)
    }

    /// Sends a request about response `id` and reads the response object it returns.
    async fn background_call(
        &self,
        ctx: &CallContext,
        id: &str,
        method: Method,
        suffix: &str,
    ) -> Result<BackgroundResponse, LlmError> {
        let started = Instant::now();
        let url = self.response_url(id, suffix, "")?;
        let (_, headers, body) = self
            .transport
            .send_json(
                ctx,
                self.signer.as_ref(),
                &self.endpoint_id,
                None,
                &url,
                method,
                &[],
                None,
            )
            .await?;
        self.background_response("", &body, extract_request_id(&headers), started)
    }

    /// The events of a background response's SSE body, each with its sequence number.
    fn sequenced_events(
        mut byte_stream: BoxStream<'static, Result<bytes::Bytes, LlmError>>,
        mut decoder: OpenResponsesStreamDecoder,
        first: Vec<Result<BackgroundEvent, LlmError>>,
    ) -> BoxStream<'static, Result<BackgroundEvent, LlmError>> {
        Box::pin(async_stream::stream! {
            for item in first {
                yield item;
            }
            while let Some(chunk) = byte_stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        for item in decoder.push_bytes_sequenced(&bytes) {
                            yield item;
                        }
                    }
                    Err(err) => {
                        yield Err(err);
                        return;
                    }
                }
            }
            for item in decoder.finish_sequenced() {
                yield item;
            }
        })
    }
}

impl BackgroundModel for OpenResponsesAdapter {
    fn submit_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let options = req.background.get_or_insert_with(Default::default).clone();
            let (body, _) = self.build_request_body(ctx, &req, false)?;
            let body_bytes = json_body(&body, "OpenResponses background request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/responses")?;
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&req.model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let mut out = self.background_response(
                &req.model,
                &resp_bytes,
                extract_request_id(&headers),
                started,
            )?;
            out.completion_window = out.completion_window.or(Some(options.window()));
            Ok(out)
        })
    }

    fn submit_background_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundStream, LlmError>> {
        Box::pin(async move {
            let options = req.background.get_or_insert_with(Default::default).clone();
            let (body, warnings) = self.build_request_body(ctx, &req, true)?;
            let body_bytes = json_body(&body, "OpenResponses background stream request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/responses")?;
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
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let mut decoder = OpenResponsesStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                extract_request_id(&headers),
                warnings,
            );
            decoder.xai = self.xai;
            decoder.meta.started = dispatch_started;
            // Read until `response.created` names the response, so the caller can poll,
            // cancel or resume it whatever happens to this connection.
            let mut first = Vec::new();
            while decoder.response_id().is_none() {
                match byte_stream.next().await {
                    Some(Ok(bytes)) => first.extend(decoder.push_bytes_sequenced(&bytes)),
                    Some(Err(err)) => return Err(err),
                    None => first.extend(decoder.finish_sequenced()),
                }
                if let Some(pos) = first.iter().position(Result::is_err) {
                    return Err(first.swap_remove(pos).unwrap_err());
                }
                if decoder.response_id().is_none() && decoder.meta.is_finished() {
                    return Err(LlmError::invalid_request(
                        "the OpenAI Responses background stream ended without naming its response",
                    ));
                }
            }
            let id = decoder.response_id().unwrap_or_default().to_string();
            let mut response = BackgroundResponse::new(
                id,
                self.endpoint_id.clone(),
                decoder.meta.model.clone(),
                BackgroundState::Queued,
            );
            response.completion_window = Some(options.window());
            Ok(BackgroundStream {
                response,
                events: Self::sequenced_events(byte_stream, decoder, first),
            })
        })
    }

    fn retrieve_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>> {
        Box::pin(self.background_call(ctx, id, Method::GET, ""))
    }

    fn cancel_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>> {
        Box::pin(self.background_call(ctx, id, Method::POST, "/cancel"))
    }

    fn resume_background_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
        starting_after: Option<u64>,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BackgroundEvent, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let query = match starting_after {
                Some(n) => format!("stream=true&starting_after={n}"),
                None => "stream=true".into(),
            };
            let url = self.response_url(id, "", &query)?;
            let dispatch_started = std::time::Instant::now();
            let (_, headers, byte_stream) = self
                .transport
                .send_stream(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            let mut decoder = OpenResponsesStreamDecoder::new(
                self.endpoint_id.clone(),
                String::new(),
                extract_request_id(&headers),
                Vec::new(),
            );
            decoder.xai = self.xai;
            decoder.meta.started = dispatch_started;
            decoder.meta.provider_response_id = Some(id.to_string());
            let first = if starting_after.is_some() {
                decoder.start()
            } else {
                Vec::new()
            };
            Ok(Self::sequenced_events(byte_stream, decoder, first))
        })
    }
}

impl OpenResponsesAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    pub(crate) fn build_input_tokens_body(
        &self,
        ctx: &CallContext,
        req: &TokenCountRequest,
    ) -> Result<(Value, Vec<String>), LlmError> {
        match &req.input {
            TokenCountInput::Text { text } => Ok((
                json!({
                    "model": req.model,
                    "input": text,
                }),
                Vec::new(),
            )),
            TokenCountInput::Chat(chat_req) => {
                let mut cloned = (**chat_req).clone();
                if !req.model.is_empty() {
                    cloned.model = req.model.clone();
                }
                let (mut body, warnings) = self.build_request_body(ctx, &cloned, false)?;
                if let Some(obj) = body.as_object_mut() {
                    for key in [
                        "stream",
                        "max_output_tokens",
                        "temperature",
                        "top_p",
                        "store",
                        "include",
                        "top_logprobs",
                        "text",
                        "prompt_cache_key",
                        "prompt_cache_retention",
                        "prompt_cache_options",
                        "compact_threshold",
                        "service_tier",
                        "safety_identifier",
                        "background",
                        "background_options",
                    ] {
                        obj.remove(key);
                    }
                }
                Ok((body, warnings))
            }
            _ => Err(unknown_input(
                "token count input",
                &self.endpoint_id,
                &req.model,
            )),
        }
    }

    pub(crate) fn parse_input_tokens_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<TokenCountResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid OpenAI Responses input_tokens JSON: {err}"),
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
                message: "OpenAI Responses input_tokens response missing `input_tokens`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            })?;
        Ok({
            let mut resp = TokenCountResponse::default();
            resp.input_tokens = input_tokens;
            resp.max_context_window = self.capabilities.get(model).map(|c| c.context_window);
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "open_responses".into();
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
}

impl TokenCountModel for OpenResponsesAdapter {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let model = req.model.clone();
            let (body, warnings) = self.build_input_tokens_body(ctx, &req)?;
            let body_bytes = json_body(&body, "OpenAI Responses input_tokens request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/responses/input_tokens")?;
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(&model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            self.parse_input_tokens_response(
                &model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
        })
    }
}

forward_raw_transport!(OpenResponsesAdapter);

impl ModelDiscovery for OpenResponsesAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            list_openai_models(
                &self.transport,
                &*self.signer,
                &self.endpoint_id,
                &self.base_url,
                ctx,
            )
            .await
        })
    }
}
