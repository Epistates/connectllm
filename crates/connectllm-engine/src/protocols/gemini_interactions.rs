use crate::protocols::gemini::{
    DEFAULT_GEMINI_MAX_CONTINUATIONS, ThinkingLevel, gemini_service_tier, gemini_thinking_levels,
    is_gemini_36_rules, mime_from_extension, nearest_thinking_level, normalize_gemini_model,
    requested_thinking_level,
};
use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{StreamMeta, json_body, unknown_input};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use connectllm_core::{
    AuthSigner, BackgroundEvent, BackgroundModel, BackgroundResponse, BackgroundState,
    BackgroundStream, BoxFuture, BoxStream, BuiltinTool, CallContext, CapabilityLevel, ChatModel,
    ChatRequest, ChatResponse, CompletionWindow, ContentBlock, DegradationPolicy, ErrorProvenance,
    FinishReason, LlmError, MediaKind, MediaSource, Message, ModelCapabilities, OpaqueToken,
    ReasoningBlock, ReasoningEffort, ResponseMeta, Role, StreamEvent, ToolChoice,
    ToolResultContent, Usage, WireProtocol,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

/// The protocol name on thought signatures, opaque steps and [`ResponseMeta::resolved_protocol`].
const PROTOCOL: &str = "gemini_interactions";

/// Adapter for the Google Gemini Interactions API (`POST /interactions`), the successor to
/// `generateContent` (<https://aistudio.google.com/api-reference/interactions-api>).
///
/// Chat goes to `/interactions` under the base URL, which includes the API version (the API is
/// generally available at `https://generativelanguage.googleapis.com/v1`); streaming sets
/// `stream: true` on the same request. The Gemini model rules apply as with
/// [`GeminiAdapter`](crate::protocols::GeminiAdapter): accepted thinking levels, sampling and
/// prefill on Gemini 3.6 and later, service tiers.
///
/// - **Storage.** An interaction is stored unless the request says otherwise. This adapter
///   sends `store: false` unless [`ChatRequest::store`] asks for storage or the request
///   continues a stored one with [`ChatRequest::previous_response_id`] (sent as
///   `previous_interaction_id`, which needs `store: true`). The history goes in `input` as
///   steps, thought signatures included, so a stateless conversation keeps its reasoning.
///   `store: false` together with `previous_response_id` is refused before sending.
/// - **Background interactions.** [`BackgroundModel`] submits a request with
///   [`ChatRequest::background`] as a stored `background: true` interaction, retrieves it with
///   `GET /interactions/{id}`, cancels it with `POST /interactions/{id}/cancel`, and streams
///   or re-reads its events. Google offers no completion window, so only the `soonest`
///   (default) window is accepted. Stream events carry Google's `event_id` as the
///   [`BackgroundEvent::sequence_number`] only when it is a decimal number; Google documents
///   it as an opaque token, so otherwise a stream can be re-read only from the start.
/// - **Long responses.** An interaction that stops with status `requires_continuation` is
///   continued with its `continuation_token` (from the stored interaction, or by resending
///   the input when it was not stored), up to [`with_max_continuations`](Self::with_max_continuations)
///   times, and the hops come back as one response with their usage added up.
/// - **Hosted tool steps** (Google Search, code execution, URL context) and output content
///   other than text are kept as [`ContentBlock::Opaque`] and replayed verbatim.
#[derive(Clone)]
pub struct GeminiInteractionsAdapter {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
    capabilities: BTreeMap<String, ModelCapabilities>,
    max_continuations: u32,
}

/// Interaction error codes for output a policy blocked
/// (<https://aistudio.google.com/docs/api-errors>).
const BLOCKED_CODES: &[&str] = &[
    "safety",
    "recitation",
    "language",
    "prohibited_content",
    "spii",
    "blocklist",
    "image_safety",
    "image_prohibited_content",
    "image_recitation",
    "image_other",
    "content_blocked",
];

/// Interaction error codes for unusable generated output
/// (<https://aistudio.google.com/docs/api-errors>).
const GENERATION_ERROR_CODES: &[&str] = &[
    "malformed_function_call",
    "malformed_tool_call",
    "unexpected_tool_call",
    "no_image",
    "too_many_tool_calls",
    "missing_thought_signature",
];

impl GeminiInteractionsAdapter {
    /// Builds an adapter for the Interactions API at `base_url`, which includes the API
    /// version (for example `https://generativelanguage.googleapis.com/v1`).
    ///
    /// Requests are signed by `signer`, typically a header signer that sends `x-goog-api-key`;
    /// the transport rejects any URL whose host the signer's host policy does not allow.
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
            max_continuations: DEFAULT_GEMINI_MAX_CONTINUATIONS,
        }
    }

    /// Sets how many follow-up interactions one call may make to continue a long response
    /// (default 16).
    ///
    /// Gemini 4 stops an interaction that reaches the per-request output limit with status
    /// `requires_continuation` and a `continuation_token`
    /// (<https://aistudio.google.com/docs/long-decode>). The adapter then sends a follow-up
    /// with that token: chained with `previous_interaction_id` when the interaction was
    /// stored, or with the same input when it was not. `max_output_tokens` stays the total for
    /// all hops. `0` turns this off, and such a response ends with [`FinishReason::Length`].
    pub fn with_max_continuations(mut self, max: u32) -> Self {
        self.max_continuations = max;
        self
    }

    /// Overrides the capabilities reported for `model`.
    ///
    /// Lookups try the model ID as given, then without a `models/` prefix. Models without an
    /// override report native streaming, tools, JSON schema, reasoning, prompt caching,
    /// vision and audio input.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
    }

    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    /// Refuses `what` under `Strict`, and otherwise leaves it out with a warning.
    fn degrade(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        what: &str,
        warnings: &mut Vec<String>,
    ) -> Result<(), LlmError> {
        if matches!(ctx.degradation, DegradationPolicy::Strict) {
            return Err(LlmError::unsupported(
                what.to_string(),
                self.endpoint_id.clone(),
                req.model.clone(),
            ));
        }
        warnings.push(format!(
            "the Gemini Interactions API does not support {what}; omitted"
        ));
        Ok(())
    }

    /// The request body for `req` (without `stream`) and the warnings building it raised.
    pub(crate) fn build_request_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<(Value, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let folded = crate::protocols::tool_changes::fold_tool_changes(
            ctx,
            &self.endpoint_id,
            "Gemini Interactions",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        let in_place = crate::protocols::tool_changes::in_place_system_as_user(
            ctx,
            &self.endpoint_id,
            "Gemini Interactions",
            req,
            &mut warnings,
        )?;
        let req = in_place.as_ref().unwrap_or(req);
        let model = normalize_gemini_model(&req.model);
        let caps = self
            .capabilities
            .get(&req.model)
            .or_else(|| self.capabilities.get(model));
        let schema_plan = preflight_response_format(
            WireProtocol::GeminiInteractions,
            &self.endpoint_id,
            &req.model,
            caps,
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;
        if !req.mcp_servers.is_empty() {
            self.degrade(ctx, req, "remote mcp_servers", &mut warnings)?;
        }
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "Gemini Interactions",
            &mut warnings,
        )?;
        crate::protocols::drop_provider_betas(
            ctx,
            req,
            &self.endpoint_id,
            "Gemini Interactions",
            &mut warnings,
        )?;

        let mut system: Vec<String> = Vec::new();
        let mut steps: Vec<Value> = Vec::new();
        // Filled while walking the history, so a tool result names the nearest earlier call
        // with its id.
        let mut tool_names: HashMap<&str, &str> = HashMap::new();
        for msg in &req.messages {
            let step_type = match msg.role {
                Role::System | Role::Developer => {
                    for block in &msg.content {
                        if let ContentBlock::Text { text, .. } = block {
                            system.push(text.clone());
                        }
                    }
                    continue;
                }
                Role::Assistant => "model_output",
                Role::User | Role::Tool => "user_input",
                _ => return Err(unknown_input("message role", &self.endpoint_id, &req.model)),
            };
            let mut content: Vec<Value> = Vec::new();
            let flush = |steps: &mut Vec<Value>, content: &mut Vec<Value>| {
                if !content.is_empty() {
                    steps.push(json!({ "type": step_type, "content": std::mem::take(content) }));
                }
            };
            for block in &msg.content {
                match block {
                    ContentBlock::Text { text, .. } => {
                        content.push(json!({ "type": "text", "text": text }));
                    }
                    ContentBlock::Media {
                        kind,
                        source,
                        detail,
                        ..
                    } => content.push(self.media_content(
                        req,
                        *kind,
                        source,
                        detail.as_deref(),
                        &mut warnings,
                    )?),
                    ContentBlock::Reasoning(rb) => {
                        // Only this API's own signed thoughts go back; reasoning from other
                        // providers (or unsigned summaries) is dropped.
                        let Some(sig) = rb
                            .signature
                            .as_ref()
                            .filter(|sig| sig.protocol == PROTOCOL && !rb.redacted)
                        else {
                            continue;
                        };
                        flush(&mut steps, &mut content);
                        let mut thought = json!({ "type": "thought", "signature": sig.value });
                        let parts: Vec<Value> = if rb.summary.is_empty() {
                            rb.text.iter().cloned().collect()
                        } else {
                            rb.summary.clone()
                        }
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .map(|text| json!({ "type": "text", "text": text }))
                        .collect();
                        if !parts.is_empty() {
                            thought["summary"] = Value::Array(parts);
                        }
                        steps.push(thought);
                    }
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        flush(&mut steps, &mut content);
                        tool_names.insert(id.as_str(), name.as_str());
                        steps.push(json!({
                            "type": "function_call",
                            "id": id,
                            "name": name,
                            "arguments": input,
                        }));
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        is_error,
                        content: result,
                        ..
                    } => {
                        flush(&mut steps, &mut content);
                        let name = tool_names
                            .get(tool_use_id.as_str())
                            .copied()
                            .or(msg.name.as_deref());
                        steps.push(self.function_result(
                            req,
                            tool_use_id,
                            name,
                            *is_error,
                            result,
                            &mut warnings,
                        )?);
                    }
                    ContentBlock::Compaction { .. } => {}
                    ContentBlock::Opaque { provider, item } => {
                        if let Some(item) =
                            crate::protocols::replay_opaque(PROTOCOL, provider, item, &mut warnings)
                        {
                            flush(&mut steps, &mut content);
                            steps.push(item.clone());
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
            flush(&mut steps, &mut content);
        }

        if is_gemini_36_rules(model) && steps.last().is_some_and(|s| s["type"] == "model_output") {
            if matches!(ctx.degradation, DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    "a trailing assistant message (prefill)",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            steps.pop();
            warnings.push(format!(
                "`{model}` rejects a trailing model turn (prefill); dropped the last assistant message"
            ));
        }

        let mut gen_cfg = Map::new();
        if let Some(max) = req.max_output_tokens {
            gen_cfg.insert("max_output_tokens".into(), json!(max));
        }
        let sampling: Vec<&str> = [
            req.temperature.map(|_| "temperature"),
            req.top_p.map(|_| "top_p"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !sampling.is_empty() {
            self.degrade(ctx, req, &sampling.join(" and "), &mut warnings)?;
        }
        if !req.stop_sequences.is_empty() {
            gen_cfg.insert("stop_sequences".into(), json!(req.stop_sequences));
        }
        if req.logprobs.is_some() {
            self.degrade(ctx, req, "logprobs", &mut warnings)?;
        }
        if let Some(reasoning) = &req.reasoning {
            let levels = gemini_thinking_levels(model);
            if let Some(eff) = reasoning.effort {
                if let Some((level, changed)) = requested_thinking_level(eff, levels) {
                    if changed {
                        // The API refuses a level the model does not accept.
                        if matches!(ctx.degradation, DegradationPolicy::Strict) {
                            return Err(LlmError::unsupported(
                                format!("reasoning effort `{}`", eff.as_str()),
                                self.endpoint_id.clone(),
                                req.model.clone(),
                            ));
                        }
                        warnings.push(format!(
                            "`{}` does not accept reasoning effort `{}`{}; sent thinking_level {} instead",
                            req.model,
                            eff.as_str(),
                            if eff == ReasoningEffort::None {
                                " (its thinking cannot be turned off)"
                            } else {
                                ""
                            },
                            thinking_level(level),
                        ));
                    }
                    gen_cfg.insert("thinking_level".into(), json!(thinking_level(level)));
                }
                if reasoning.budget_tokens.is_some() {
                    warnings.push(
                        "the Gemini Interactions API takes thinking_level, not a token budget; ignored budget_tokens"
                            .into(),
                    );
                }
            } else if let Some(budget) = reasoning.budget_tokens {
                let wanted = match budget {
                    0..=2_048 => ThinkingLevel::Low,
                    2_049..=8_192 => ThinkingLevel::Medium,
                    8_193..=24_576 => ThinkingLevel::High,
                    _ => ThinkingLevel::XHigh,
                };
                let (level, _) = nearest_thinking_level(wanted, levels);
                gen_cfg.insert("thinking_level".into(), json!(thinking_level(level)));
                warnings.push(format!(
                    "the Gemini Interactions API takes thinking_level, not a token budget; mapped {budget} to {}",
                    thinking_level(level)
                ));
            }
            if let Some(include) = reasoning.include_thoughts {
                gen_cfg.insert(
                    "thinking_summaries".into(),
                    json!(if include { "auto" } else { "none" }),
                );
            }
        }
        if let Some(choice) = &req.tool_choice {
            let choice = match choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required => json!("any"),
                ToolChoice::Named { name } => {
                    json!({ "allowed_tools": { "mode": "any", "tools": [name] } })
                }
                _ => return Err(unknown_input("tool choice", &self.endpoint_id, &req.model)),
            };
            gen_cfg.insert("tool_choice".into(), choice);
        }

        let mut body = Map::new();
        body.insert("model".into(), json!(model));
        match schema_plan {
            SchemaPlan::NoSchema | SchemaPlan::EmulatedTool { .. } => {}
            SchemaPlan::JsonObject => {
                body.insert(
                    "response_format".into(),
                    json!({ "type": "text", "mime_type": "application/json" }),
                );
            }
            SchemaPlan::NativeSchema(schema) => {
                body.insert(
                    "response_format".into(),
                    json!({ "type": "text", "mime_type": "application/json", "schema": schema }),
                );
            }
            SchemaPlan::PromptHint(schema) => system.push(crate::schema::prompt_hint(&schema)),
        }
        body.insert("input".into(), Value::Array(steps));
        if !system.is_empty() {
            body.insert("system_instruction".into(), json!(system.join("\n\n")));
        }

        let mut tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut tool = json!({
                    "type": "function",
                    "name": t.name,
                    "parameters": t.parameters,
                });
                if let Some(desc) = &t.description {
                    tool["description"] = json!(desc);
                }
                tool
            })
            .collect();
        for tool in &req.builtin_tools {
            match tool {
                BuiltinTool::WebSearch {
                    max_uses,
                    allowed_domains,
                    blocked_domains,
                    user_location,
                } => {
                    if max_uses.is_some()
                        || !allowed_domains.is_empty()
                        || !blocked_domains.is_empty()
                        || user_location.is_some()
                    {
                        self.degrade(
                            ctx,
                            req,
                            "web_search limits, domain filters or user location",
                            &mut warnings,
                        )?;
                    }
                    tools.push(json!({ "type": "google_search" }));
                }
                BuiltinTool::UrlContext {} => tools.push(json!({ "type": "url_context" })),
                BuiltinTool::CodeExecution {} => tools.push(json!({ "type": "code_execution" })),
                BuiltinTool::Provider { provider, spec } if provider == PROTOCOL => {
                    tools.push(spec.clone());
                }
                other => self.degrade(
                    ctx,
                    req,
                    &format!("builtin tool `{}`", other.name()),
                    &mut warnings,
                )?,
            }
        }
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
        }
        if !gen_cfg.is_empty() {
            body.insert("generation_config".into(), Value::Object(gen_cfg));
        }
        if let Some(prev) = &req.previous_response_id {
            body.insert("previous_interaction_id".into(), json!(prev));
        }
        // Stored interactions are kept for 55 days on the paid tier, so nothing is stored
        // unless the caller asks for it, chains from a stored interaction or runs one in the
        // background, which need it.
        let store = req
            .store
            .unwrap_or(req.previous_response_id.is_some() || req.background.is_some());
        body.insert("store".into(), Value::Bool(store));
        if let Some(options) = &req.background {
            let window = options.window();
            if window != CompletionWindow::Soonest {
                return Err(LlmError::unsupported(
                    format!(
                        "a `{}` completion window (Gemini background interactions run as soon as possible)",
                        window.as_str()
                    ),
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            if options.continuation_id.is_some() {
                self.degrade(ctx, req, "a background continuation_id", &mut warnings)?;
            }
            body.insert("background".into(), Value::Bool(true));
        }
        if let Some(tier) = gemini_service_tier(ctx, req, &self.endpoint_id, &mut warnings)? {
            body.insert("service_tier".into(), json!(tier));
        }

        for (k, v) in &req.extra_params {
            super::validate_extra(k)?;
            if k == "background" {
                return Err(LlmError::invalid_request(
                    "a background interaction is submitted with `ChatRequest::background` and \
                     `Client::submit_background`, not through extra_params",
                ));
            }
            if k == "generation_config" {
                return Err(LlmError::invalid_request(format!(
                    "reserved request parameter {k}"
                )));
            }
            body.insert(k.clone(), v.clone());
        }

        if body.get("store") == Some(&Value::Bool(false))
            && (body.contains_key("previous_interaction_id") || req.background.is_some())
        {
            return Err(LlmError::InvalidRequest {
                message: "`store: false` cannot be combined with previous_response_id or a \
                          background interaction: the Interactions API chains from and runs in \
                          the background only stored interactions"
                    .into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(req.model.clone()),
                ),
            });
        }

        Ok((Value::Object(body), warnings))
    }

    /// An Interactions content item for media: `image`, `audio`, `video` or `document`, with
    /// base64 `data` or a `uri` (a URL or a Files API URI), its MIME type when known, and
    /// `resolution` from the block's `detail` (images, documents and video).
    fn media_content(
        &self,
        req: &ChatRequest,
        kind: MediaKind,
        source: &MediaSource,
        detail: Option<&str>,
        warnings: &mut Vec<String>,
    ) -> Result<Value, LlmError> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let kind = match kind {
            MediaKind::Image => "image",
            MediaKind::Audio => "audio",
            MediaKind::Video => "video",
            MediaKind::Document => "document",
            _ => return Err(unknown_input("media kind", &self.endpoint_id, &req.model)),
        };
        let mut item = Map::new();
        item.insert("type".into(), json!(kind));
        let mime = match source {
            MediaSource::Bytes { mime_type, data } => {
                item.insert("data".into(), json!(STANDARD.encode(data)));
                Some(mime_type.as_str())
            }
            MediaSource::Url { url, mime_type } => {
                item.insert("uri".into(), json!(url));
                mime_type.as_deref().or_else(|| mime_from_extension(url))
            }
            MediaSource::ProviderFileRef {
                file_id, mime_type, ..
            } => {
                item.insert("uri".into(), json!(file_id));
                mime_type
                    .as_deref()
                    .or_else(|| mime_from_extension(file_id))
            }
            _ => return Err(unknown_input("media source", &self.endpoint_id, &req.model)),
        };
        if let Some(mime) = mime {
            item.insert("mime_type".into(), json!(mime));
        }
        if let Some(detail) = detail {
            let level = match detail.to_ascii_lowercase().as_str() {
                "low" => Some("low"),
                "medium" => Some("medium"),
                "high" => Some("high"),
                "ultra_high" | "ultra" => Some("ultra_high"),
                _ => None,
            };
            match level {
                Some(level) if kind != "audio" => {
                    item.insert("resolution".into(), json!(level));
                }
                Some(_) => warnings.push("audio has no resolution; omitted detail".into()),
                None => {}
            }
        }
        Ok(Value::Object(item))
    }

    /// A `function_result` step: a string for text, the object for a JSON object result, or a
    /// content array when the result includes media.
    fn function_result(
        &self,
        req: &ChatRequest,
        call_id: &str,
        name: Option<&str>,
        is_error: bool,
        content: &[ToolResultContent],
        warnings: &mut Vec<String>,
    ) -> Result<Value, LlmError> {
        let mut texts: Vec<&str> = Vec::new();
        let mut structured: Option<&Value> = None;
        let mut media: Vec<Value> = Vec::new();
        for c in content {
            match c {
                ToolResultContent::Text { text } => texts.push(text),
                ToolResultContent::Json { value } => structured = Some(value),
                ToolResultContent::Media {
                    extra: _,
                    kind,
                    source,
                } => {
                    media.push(self.media_content(req, *kind, source, None, warnings)?);
                }
                ToolResultContent::Opaque { provider, .. } => warnings.push(format!(
                    "dropped a `{provider}` opaque tool result part that gemini_interactions cannot replay"
                )),
                _ => {
                    return Err(unknown_input(
                        "tool result content",
                        &self.endpoint_id,
                        &req.model,
                    ));
                }
            }
        }
        let result = if !media.is_empty() {
            let mut items: Vec<Value> = Vec::new();
            if let Some(value) = structured {
                items.push(json!({ "type": "text", "text": value.to_string() }));
            }
            if !texts.is_empty() {
                items.push(json!({ "type": "text", "text": texts.join("\n") }));
            }
            items.extend(media);
            Value::Array(items)
        } else {
            match structured {
                Some(Value::Object(obj)) => Value::Object(obj.clone()),
                Some(Value::String(s)) => Value::String(s.clone()),
                Some(other) => Value::String(other.to_string()),
                None => Value::String(texts.join("\n")),
            }
        };
        let mut step = json!({ "type": "function_result", "call_id": call_id, "result": result });
        if let Some(name) = name {
            step["name"] = json!(name);
        }
        if is_error {
            step["is_error"] = Value::Bool(true);
        }
        Ok(step)
    }

    fn decode_error(&self, model: &str, req_id: Option<String>, detail: String) -> LlmError {
        LlmError::InvalidRequest {
            message: detail,
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(req_id),
            ),
        }
    }
}

/// A thinking level as the Interactions API spells it: lowercase.
fn thinking_level(level: ThinkingLevel) -> String {
    level.wire().to_ascii_lowercase()
}

/// Parses an Interactions `usage` object. Output tokens include thought tokens, which the API
/// counts apart from `total_output_tokens`; tool-use prompt tokens count as input, as on
/// `generateContent`.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let count = |key: &str| u.get(key).and_then(Value::as_u64);
    let mut usage = Usage::default();
    usage.mark_counts(
        count("total_input_tokens").is_some(),
        count("total_output_tokens").is_some(),
    );
    usage.input_tokens = count("total_input_tokens")
        .unwrap_or(0)
        .saturating_add(count("total_tool_use_tokens").unwrap_or(0));
    let thoughts = count("total_thought_tokens");
    usage.output_tokens = count("total_output_tokens")
        .unwrap_or(0)
        .saturating_add(thoughts.unwrap_or(0));
    usage.reasoning_tokens = thoughts;
    usage.cached_input_tokens = count("total_cached_tokens");
    let searches: u64 = u
        .get("grounding_tool_count")
        .and_then(Value::as_array)
        .map(|counts| {
            counts
                .iter()
                .filter(|c| c["type"] == "google_search")
                .filter_map(|c| c["count"].as_u64())
                .sum()
        })
        .unwrap_or(0);
    if searches > 0 {
        usage
            .server_tool_calls
            .insert("web_search".into(), searches);
    }
    usage
}

/// Adds one hop's `usage` to a running total: token counts add up, and grounding tool counts
/// add up by type. Each foreground hop is its own interaction, billed separately.
fn add_usage(total: &mut Map<String, Value>, usage: &Value) {
    let Some(usage) = usage.as_object() else {
        return;
    };
    for (key, value) in usage {
        if let Some(n) = value.as_u64() {
            let sum = total.get(key).and_then(Value::as_u64).unwrap_or(0);
            total.insert(key.clone(), json!(sum.saturating_add(n)));
        } else if key == "grounding_tool_count"
            && let Some(counts) = value.as_array()
        {
            let entry = total
                .entry(key.clone())
                .or_insert_with(|| Value::Array(Vec::new()));
            let Some(merged) = entry.as_array_mut() else {
                continue;
            };
            for count in counts {
                match merged.iter_mut().find(|m| m["type"] == count["type"]) {
                    Some(m) => {
                        let sum = m["count"].as_u64().unwrap_or(0);
                        m["count"] =
                            json!(sum.saturating_add(count["count"].as_u64().unwrap_or(0)));
                    }
                    None => merged.push(count.clone()),
                }
            }
        }
    }
}

/// The served tier from an interaction's `service_tier`.
fn served_tier(interaction: &Value) -> Option<String> {
    interaction
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .map(str::to_ascii_lowercase)
}

/// The finish reason for an interaction's final `status`, or the error a failed interaction
/// reports. Blocked output is [`FinishReason::ContentFilter`] and unusable output
/// [`FinishReason::Error`], whatever the status.
fn finish_reason(
    status: &str,
    errors: &[Value],
    saw_tool_call: bool,
    classify: impl Fn(&Value) -> LlmError,
) -> Result<FinishReason, LlmError> {
    let code = |codes: &[&str]| {
        errors
            .iter()
            .any(|e| e["code"].as_str().is_some_and(|c| codes.contains(&c)))
    };
    if code(BLOCKED_CODES) {
        return Ok(FinishReason::ContentFilter);
    }
    if code(GENERATION_ERROR_CODES) {
        return Ok(FinishReason::Error);
    }
    Ok(match status {
        "completed" if saw_tool_call => FinishReason::ToolCalls,
        "completed" => FinishReason::Stop,
        "requires_action" => FinishReason::ToolCalls,
        "incomplete" | "requires_continuation" => FinishReason::Length,
        "failed" => {
            let err = errors
                .first()
                .cloned()
                .unwrap_or_else(|| json!({ "code": "api_error", "message": "interaction failed" }));
            return Err(classify(&err));
        }
        _ => FinishReason::Unknown,
    })
}

/// [`ResponseMeta::stop_details`] for an interaction that did not simply complete: its status
/// and errors.
fn stop_details(status: &str, errors: &[Value]) -> Option<Value> {
    if matches!(status, "completed" | "requires_action") && errors.is_empty() {
        return None;
    }
    let mut details = Map::new();
    details.insert("status".into(), json!(status));
    if !errors.is_empty() {
        details.insert("errors".into(), json!(errors));
    }
    Some(Value::Object(details))
}

/// The IR blocks for one output step. User input and function results are the caller's own
/// and do not come back; hosted tool steps and any other step are kept whole.
fn push_step_blocks(step: &Value, blocks: &mut Vec<ContentBlock>, saw_tool_call: &mut bool) {
    match step["type"].as_str().unwrap_or("") {
        "model_output" => {
            for item in step["content"].as_array().into_iter().flatten() {
                match (item["type"].as_str(), item["text"].as_str()) {
                    (Some("text"), Some(text)) => blocks.push(ContentBlock::text(text)),
                    _ => blocks.push(ContentBlock::opaque(
                        PROTOCOL,
                        json!({ "type": "model_output", "content": [item] }),
                    )),
                }
            }
        }
        "thought" => {
            let summary: String = step["summary"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|c| c["text"].as_str())
                .collect();
            let mut block = ReasoningBlock::default();
            // One part, as streaming builds it: this API's deltas carry no part index.
            if !summary.is_empty() {
                block.summary = vec![summary];
            }
            block.signature = step["signature"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|s| OpaqueToken::new(PROTOCOL, s));
            if !block.summary.is_empty() || block.signature.is_some() {
                blocks.push(ContentBlock::Reasoning(block));
            }
        }
        "function_call" => {
            *saw_tool_call = true;
            blocks.push(ContentBlock::ToolUse {
                id: step["id"].as_str().unwrap_or("").to_string(),
                name: step["name"].as_str().unwrap_or("").to_string(),
                input: step.get("arguments").cloned().unwrap_or_else(|| json!({})),
                provider_item_id: None,
                extra: Default::default(),
            });
        }
        "user_input" | "function_result" => {}
        _ => blocks.push(ContentBlock::opaque(PROTOCOL, step.clone())),
    }
}

/// Appends a hop's blocks, joining text split across the hop boundary into one block.
fn extend_blocks(blocks: &mut Vec<ContentBlock>, hop: Vec<ContentBlock>) {
    let mut hop = hop.into_iter();
    if let Some(first) = hop.next() {
        match (blocks.last_mut(), first) {
            (
                Some(ContentBlock::Text { text, .. }),
                ContentBlock::Text {
                    text: next,
                    cache_control: None,
                    ..
                },
            ) => text.push_str(&next),
            (_, first) => blocks.push(first),
        }
    }
    blocks.extend(hop);
}

/// What a follow-up needs to continue an interaction that stopped with
/// `requires_continuation`.
#[derive(Debug)]
pub(crate) struct Continuation {
    token: String,
    interaction_id: Option<String>,
}

/// Points `body` at the next hop: the continuation token, and the previous hop as
/// `previous_interaction_id` (dropping the input it already holds) when it was stored.
fn continue_body(body: &mut Value, next: Continuation) {
    body["continuation_token"] = Value::String(next.token);
    let stored = body.get("store") != Some(&Value::Bool(false));
    if stored && let Some(id) = next.interaction_id {
        body["previous_interaction_id"] = Value::String(id);
        if let Some(obj) = body.as_object_mut() {
            obj.remove("input");
        }
    }
}

/// The steps the model generated. A created interaction returns only those; a retrieved one
/// may also hold the request's input, which ends with the last `user_input` or
/// `function_result` step, so only the steps after it count.
fn generated_steps(interaction: &Value) -> &[Value] {
    let steps = interaction["steps"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let start = steps
        .iter()
        .rposition(|s| matches!(s["type"].as_str(), Some("user_input" | "function_result")))
        .map_or(0, |i| i + 1);
    &steps[start..]
}

/// The hops of a unary interaction, merged.
#[derive(Default)]
struct Hops {
    blocks: Vec<ContentBlock>,
    usage: Map<String, Value>,
    saw_tool_call: bool,
    last: Value,
}

impl Hops {
    fn add(&mut self, interaction: &Value) {
        let mut blocks = Vec::new();
        for step in generated_steps(interaction) {
            push_step_blocks(step, &mut blocks, &mut self.saw_tool_call);
        }
        extend_blocks(&mut self.blocks, blocks);
        if let Some(u) = interaction.get("usage") {
            add_usage(&mut self.usage, u);
        }
        self.last = interaction.clone();
    }

    fn continuation(&self) -> Option<Continuation> {
        if self.last["status"] != "requires_continuation" {
            return None;
        }
        Some(Continuation {
            token: self.last["continuation_token"].as_str()?.to_string(),
            interaction_id: self.last["id"].as_str().map(str::to_string),
        })
    }

    fn into_response(
        self,
        adapter: &GeminiInteractionsAdapter,
        model: &str,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
        keep_failed: bool,
    ) -> Result<ChatResponse, LlmError> {
        let last = self.last;
        let Some(status) = last["status"].as_str() else {
            return Err(adapter.decode_error(
                model,
                provider_request_id,
                "Gemini interaction has no `status`".into(),
            ));
        };
        let errors: Vec<Value> = last["errors"].as_array().cloned().unwrap_or_default();
        let finish = match finish_reason(status, &errors, self.saw_tool_call, |err| {
            crate::protocols::classify_stream_error(
                err,
                &adapter.endpoint_id,
                model,
                provider_request_id.as_deref(),
            )
        }) {
            Ok(finish) => finish,
            // A failed background interaction is reported through its state, with whatever
            // it produced.
            Err(_) if keep_failed => FinishReason::Error,
            Err(err) => return Err(err),
        };
        let mut usage = parse_usage(&Value::Object(self.usage));
        usage.service_tier = served_tier(&last);
        let mut resp = ChatResponse::new(Message::new(Role::Assistant, self.blocks), finish);
        resp.usage = usage;
        resp.meta = {
            let mut meta = ResponseMeta::default();
            meta.resolved_endpoint = adapter.endpoint_id.clone();
            meta.resolved_protocol = PROTOCOL.into();
            meta.resolved_model = last["model"].as_str().unwrap_or(model).to_string();
            meta.provider_request_id = provider_request_id;
            meta.provider_response_id = last["id"].as_str().map(str::to_string);
            meta.total_latency_ms = total_latency_ms;
            meta.attempt_count = 1;
            meta.warnings = warnings;
            meta.stop_details = stop_details(status, &errors);
            meta
        };
        resp.raw = Some(last);
        Ok(resp)
    }
}

fn unsequenced(
    events: Vec<Result<StreamEvent, LlmError>>,
) -> Vec<Result<BackgroundEvent, LlmError>> {
    events
        .into_iter()
        .map(|ev| ev.map(|ev| BackgroundEvent::new(None, ev)))
        .collect()
}

/// One step of the current hop the stream is decoding, by its `index`.
enum OpenStep {
    /// `model_output`: text goes to `block`; other content is collected and kept whole.
    Output { block: usize, other: Vec<Value> },
    /// `thought`: summary deltas go to `block`, and the signature closes it.
    Thought {
        block: usize,
        signature: Option<String>,
    },
    /// `function_call`: argument deltas go to `block`. `start_arguments` are the arguments the
    /// start event carried, used when no deltas follow.
    Call {
        block: usize,
        start_arguments: Value,
        streamed_arguments: bool,
    },
    /// Any other step (hosted tool calls and results): its deltas merge into the start event's
    /// step, which is emitted whole when it stops.
    Other { block: usize, step: Value },
}

/// Decodes an Interactions SSE stream (`interaction.created`, `step.start` / `step.delta` /
/// `step.stop`, `interaction.status_update`, `interaction.completed`, `error`) into stream
/// events, across continuation hops.
pub(crate) struct InteractionsStreamDecoder {
    meta: StreamMeta,
    parser: SseParser,
    next_block: usize,
    steps: HashMap<u64, OpenStep>,
    saw_tool_call: bool,
    /// The usage of the hops before the current one, added up.
    usage_before: Map<String, Value>,
    /// The current hop's latest `usage` (cumulative within a hop).
    hop_usage: Option<Value>,
    service_tier: Option<String>,
    /// The latest `continuation_token` the current hop reported.
    hop_token: Option<String>,
    /// A hop that ended with `requires_continuation`, waiting for its follow-up.
    continuation: Option<Continuation>,
    late_warnings: Vec<String>,
    /// The `event_id` of the frame being decoded, when it is a decimal number.
    frame_event: Option<u64>,
}

impl InteractionsStreamDecoder {
    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            meta: StreamMeta::new(PROTOCOL, endpoint_id, model, provider_request_id, warnings),
            parser: SseParser::new(),
            next_block: 0,
            steps: HashMap::new(),
            saw_tool_call: false,
            usage_before: Map::new(),
            hop_usage: None,
            service_tier: None,
            hop_token: None,
            continuation: None,
            late_warnings: Vec::new(),
            frame_event: None,
        }
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        for frame in frames {
            if self.meta.is_finished() {
                break;
            }
            self.decode_frame(frame, &mut out);
        }
        if let Some(err) = parse_err {
            let err = self.meta.malformed("Gemini Interactions SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// [`push_bytes`](Self::push_bytes), with each event paired with the `event_id` of the
    /// frame it came from when that id is a decimal number.
    pub(crate) fn push_bytes_sequenced(
        &mut self,
        bytes: &[u8],
    ) -> Vec<Result<BackgroundEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        for frame in frames {
            if self.meta.is_finished() {
                break;
            }
            let mut events = Vec::new();
            self.frame_event = None;
            self.decode_frame(frame, &mut events);
            let sequence = self.frame_event;
            out.extend(
                events
                    .into_iter()
                    .map(|ev| ev.map(|ev| BackgroundEvent::new(sequence, ev))),
            );
        }
        if let Some(err) = parse_err {
            let err = self.meta.malformed("Gemini Interactions SSE stream", err);
            let mut events = Vec::new();
            self.meta.fail(err, &mut events);
            out.extend(unsequenced(events));
        }
        out
    }

    /// [`finish`](Self::finish) for a sequenced stream.
    pub(crate) fn finish_sequenced(&mut self) -> Vec<Result<BackgroundEvent, LlmError>> {
        let events = self.finish();
        unsequenced(events)
    }

    /// Emits `MessageStart` now, for a stream re-read after the event that would have.
    pub(crate) fn start(&mut self) -> Vec<Result<BackgroundEvent, LlmError>> {
        let mut out = Vec::new();
        self.meta.ensure_started(&mut out);
        unsequenced(out)
    }

    /// The interaction id, once `interaction.created` has named it.
    pub(crate) fn interaction_id(&self) -> Option<&str> {
        self.meta.provider_response_id.as_deref()
    }

    /// The continuation of a hop that ended with `requires_continuation`, once.
    pub(crate) fn pending_continuation(&mut self) -> Option<Continuation> {
        if self.meta.is_finished() {
            return None;
        }
        self.continuation.take()
    }

    /// Starts decoding the next hop: its steps extend the same message, and its usage adds to
    /// the earlier hops'.
    pub(crate) fn begin_continuation(&mut self) {
        if let Some(u) = self.hop_usage.take() {
            add_usage(&mut self.usage_before, &u);
        }
        self.steps.clear();
        self.hop_token = None;
        self.parser = SseParser::new();
    }

    pub(crate) fn warn(&mut self, warning: String) {
        self.late_warnings.push(warning);
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage())
    }

    /// Ends the stream. A hop left waiting for a continuation the adapter did not make ends
    /// with [`FinishReason::Length`]; a stream without `interaction.completed` was cut off.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut out = Vec::new();
        if let Some(frame) = tail
            && !self.meta.is_finished()
        {
            self.decode_frame(frame, &mut out);
        }
        if self.meta.is_finished() {
            return out;
        }
        if self.continuation.take().is_some() {
            let usage = self.usage();
            self.end(FinishReason::Length, usage, None, &mut out);
        } else {
            let err = self
                .meta
                .truncated("`interaction.completed`", &self.usage());
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn usage(&self) -> Usage {
        let mut total = self.usage_before.clone();
        if let Some(u) = &self.hop_usage {
            add_usage(&mut total, u);
        }
        let mut usage = parse_usage(&Value::Object(total));
        usage.service_tier = self.service_tier.clone();
        usage
    }

    fn observe_usage(
        &mut self,
        usage: Option<&Value>,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        if let Some(u) = usage.filter(|u| u.is_object()) {
            self.hop_usage = Some(u.clone());
            out.push(Ok(StreamEvent::UsageUpdate {
                usage: self.usage(),
            }));
        }
    }

    fn end(
        &mut self,
        finish: FinishReason,
        usage: Usage,
        details: Option<Value>,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        self.meta.ensure_started(out);
        self.meta.end(finish, usage, out);
        if let Some(Ok(StreamEvent::MessageEnd { meta, .. })) = out.last_mut() {
            meta.stop_details = details;
            meta.warnings.append(&mut self.late_warnings);
        }
    }

    fn alloc_block(&mut self) -> usize {
        let block = self.next_block;
        self.next_block += 1;
        block
    }

    fn note_interaction(&mut self, interaction: &Value) {
        if let Some(id) = interaction["id"].as_str() {
            self.meta.provider_response_id = Some(id.to_string());
        }
        if let Some(model) = interaction["model"].as_str() {
            self.meta.model = model.to_string();
        }
        if let Some(tier) = served_tier(interaction) {
            self.service_tier = Some(tier);
        }
        if let Some(token) = interaction["continuation_token"].as_str() {
            self.hop_token = Some(token.to_string());
        }
    }

    fn start_step(
        &mut self,
        index: u64,
        step: &Value,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        let block = self.alloc_block();
        let open = match step["type"].as_str().unwrap_or("") {
            "model_output" => {
                let mut other = Vec::new();
                for item in step["content"].as_array().into_iter().flatten() {
                    match (item["type"].as_str(), item["text"].as_str()) {
                        (Some("text"), Some(text)) => {
                            self.meta.mark_first_token();
                            out.push(Ok(StreamEvent::TextDelta {
                                block_index: block,
                                text: text.to_string(),
                                logprob: None,
                            }));
                        }
                        _ => other.push(item.clone()),
                    }
                }
                OpenStep::Output { block, other }
            }
            "thought" => {
                let summary: String = step["summary"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|c| c["text"].as_str())
                    .collect();
                if !summary.is_empty() {
                    out.push(Ok(StreamEvent::ReasoningDelta {
                        block_index: block,
                        text_delta: None,
                        summary_delta: Some(summary),
                        summary_index: 0,
                    }));
                }
                OpenStep::Thought {
                    block,
                    signature: step["signature"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                }
            }
            "function_call" => {
                self.saw_tool_call = true;
                out.push(Ok(StreamEvent::ToolUseStart {
                    block_index: block,
                    id: step["id"].as_str().unwrap_or("").to_string(),
                    name: step["name"].as_str().unwrap_or("").to_string(),
                    provider_item_id: None,
                }));
                OpenStep::Call {
                    block,
                    start_arguments: step.get("arguments").cloned().unwrap_or(Value::Null),
                    streamed_arguments: false,
                }
            }
            _ => OpenStep::Other {
                block,
                step: step.clone(),
            },
        };
        if let Some(previous) = self.steps.insert(index, open) {
            self.close_step(previous, out);
        }
    }

    fn step_delta(
        &mut self,
        index: u64,
        delta: &Value,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        let delta_type = delta["type"].as_str().unwrap_or("");
        if !self.steps.contains_key(&index) {
            // A delta without its start event: open the step it implies.
            let step_type = match delta_type {
                "text" => "model_output",
                "thought_summary" | "thought_signature" => "thought",
                other => other,
            };
            self.start_step(index, &json!({ "type": step_type }), out);
        }
        let Some(open) = self.steps.get_mut(&index) else {
            return;
        };
        match (open, delta_type) {
            (OpenStep::Output { block, .. }, "text") => {
                if let Some(text) = delta["text"].as_str() {
                    let block = *block;
                    self.meta.mark_first_token();
                    out.push(Ok(StreamEvent::TextDelta {
                        block_index: block,
                        text: text.to_string(),
                        logprob: None,
                    }));
                }
            }
            (OpenStep::Output { other, .. }, _) => other.push(delta.clone()),
            (OpenStep::Thought { block, .. }, "thought_summary") => {
                if let Some(text) = delta["content"]["text"].as_str() {
                    let block = *block;
                    self.meta.mark_first_token();
                    out.push(Ok(StreamEvent::ReasoningDelta {
                        block_index: block,
                        text_delta: None,
                        summary_delta: Some(text.to_string()),
                        summary_index: 0,
                    }));
                }
            }
            (OpenStep::Thought { signature, .. }, "thought_signature") => {
                if let Some(sig) = delta["signature"].as_str().filter(|s| !s.is_empty()) {
                    signature.get_or_insert_with(String::new).push_str(sig);
                }
            }
            (
                OpenStep::Call {
                    block,
                    streamed_arguments,
                    ..
                },
                "arguments_delta",
            ) => {
                if let Some(args) = delta["arguments"].as_str() {
                    *streamed_arguments = true;
                    out.push(Ok(StreamEvent::ToolUseInputDelta {
                        block_index: *block,
                        partial_json: args.to_string(),
                    }));
                }
            }
            (OpenStep::Other { step, .. }, _) => {
                // Hosted tool steps stream their fields (arguments, result, signature) as
                // deltas of their own type.
                if let (Some(step), Some(fields)) = (step.as_object_mut(), delta.as_object()) {
                    for (key, value) in fields {
                        if key != "type" {
                            step.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn close_step(&mut self, step: OpenStep, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        match step {
            OpenStep::Output { other, .. } => {
                if !other.is_empty() {
                    let block = self.alloc_block();
                    out.push(Ok(StreamEvent::OpaqueBlock {
                        block_index: block,
                        provider: PROTOCOL.into(),
                        item: json!({ "type": "model_output", "content": other }),
                    }));
                }
            }
            OpenStep::Thought { block, signature } => {
                if let Some(sig) = signature {
                    out.push(Ok(StreamEvent::ReasoningSignature {
                        block_index: block,
                        signature: OpaqueToken::new(PROTOCOL, sig),
                        redacted: false,
                    }));
                }
            }
            OpenStep::Call {
                block,
                start_arguments,
                streamed_arguments,
            } => {
                if !streamed_arguments && start_arguments.as_object().is_some_and(|a| !a.is_empty())
                {
                    out.push(Ok(StreamEvent::ToolUseInputDelta {
                        block_index: block,
                        partial_json: start_arguments.to_string(),
                    }));
                }
                out.push(Ok(StreamEvent::ToolUseEnd { block_index: block }));
            }
            OpenStep::Other { block, step } => out.push(Ok(StreamEvent::OpaqueBlock {
                block_index: block,
                provider: PROTOCOL.into(),
                item: step,
            })),
        }
    }

    fn close_all_steps(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        let mut open: Vec<(u64, OpenStep)> = self.steps.drain().collect();
        open.sort_by_key(|(index, _)| *index);
        for (_, step) in open {
            self.close_step(step, out);
        }
    }

    fn decode_frame(&mut self, frame: SseFrame, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        if frame.data == "[DONE]" || frame.data.trim().is_empty() {
            return;
        }
        let val: Value = match serde_json::from_str(&frame.data) {
            Ok(v) => v,
            Err(err) => {
                let err = self.meta.malformed("Gemini Interactions SSE JSON", err);
                self.meta.fail(err, out);
                return;
            }
        };
        let event = frame
            .event
            .as_deref()
            .or_else(|| val["event_type"].as_str())
            .unwrap_or("")
            .to_string();
        self.frame_event = val["event_id"]
            .as_str()
            .and_then(|id| id.parse().ok())
            .or_else(|| val["event_id"].as_u64());
        let index = val["index"].as_u64().unwrap_or(0);
        match event.as_str() {
            "interaction.created" => {
                self.note_interaction(&val["interaction"]);
                self.meta.ensure_started(out);
            }
            "interaction.status_update" => {
                if let Some(token) = val["continuation_token"].as_str() {
                    self.hop_token = Some(token.to_string());
                }
                self.observe_usage(val.get("usage"), out);
            }
            "step.start" => {
                self.meta.ensure_started(out);
                self.start_step(index, &val["step"], out);
            }
            "step.delta" => {
                self.meta.ensure_started(out);
                self.step_delta(index, &val["delta"], out);
            }
            "step.stop" => {
                if let Some(step) = self.steps.remove(&index) {
                    self.close_step(step, out);
                }
                self.observe_usage(val.get("usage"), out);
            }
            "interaction.completed" => {
                let interaction = &val["interaction"];
                self.note_interaction(interaction);
                self.meta.ensure_started(out);
                self.close_all_steps(out);
                self.observe_usage(interaction.get("usage"), out);
                let status = interaction["status"].as_str().unwrap_or("completed");
                if status == "requires_continuation"
                    && let Some(token) = self.hop_token.take()
                {
                    self.continuation = Some(Continuation {
                        token,
                        interaction_id: self.meta.provider_response_id.clone(),
                    });
                    return;
                }
                let errors: Vec<Value> = interaction["errors"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                let saw_tool_call = self.saw_tool_call;
                match finish_reason(status, &errors, saw_tool_call, |err| {
                    self.meta.stream_error(err)
                }) {
                    Ok(finish) => {
                        let usage = self.usage();
                        self.end(finish, usage, stop_details(status, &errors), out);
                    }
                    Err(err) => self.meta.fail(err, out),
                }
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

impl ChatModel for GeminiInteractionsAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        let norm = normalize_gemini_model(model);
        self.capabilities
            .get(model)
            .or_else(|| self.capabilities.get(norm))
            .cloned()
            .or_else(|| {
                Some({
                    let mut caps = ModelCapabilities::default();
                    caps.streaming = CapabilityLevel::Native;
                    caps.tools = CapabilityLevel::Native;
                    caps.json_schema = CapabilityLevel::Native;
                    caps.reasoning = CapabilityLevel::Native;
                    caps.prompt_caching = CapabilityLevel::Native;
                    caps.vision = CapabilityLevel::Native;
                    caps.audio_in = CapabilityLevel::Native;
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
            let (mut body, mut warnings) = self.build_request_body(ctx, &req)?;
            let model = normalize_gemini_model(&req.model);
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/interactions")?;
            // Each hop is part of this call: the transport reports every request and status to
            // the call's attempt, and the hops' usage is added up.
            let mut hops = Hops::default();
            let mut continuations = 0u32;
            loop {
                let body_bytes = json_body(&body, "Gemini Interactions request")?;
                let (_, headers, resp_bytes) = self
                    .transport
                    .send_json(
                        ctx,
                        self.signer.as_ref(),
                        &self.endpoint_id,
                        Some(model),
                        &url,
                        Method::POST,
                        &[],
                        Some(body_bytes),
                    )
                    .await?;
                let req_id = extract_request_id(&headers);
                let decode_failure = |err| {
                    super::chat_decode_failure(
                        err,
                        WireProtocol::GeminiInteractions,
                        &resp_bytes,
                        &self.endpoint_id,
                        &req.model,
                    )
                };
                let val: Value = serde_json::from_slice(&resp_bytes).map_err(|err| {
                    decode_failure(self.decode_error(
                        model,
                        req_id.clone(),
                        format!("invalid Gemini Interactions JSON: {err}"),
                    ))
                })?;
                hops.add(&val);
                match hops.continuation() {
                    Some(next) if continuations < self.max_continuations => {
                        if ctx.cancel.is_cancelled() {
                            return Err(LlmError::Cancelled);
                        }
                        continuations += 1;
                        continue_body(&mut body, next);
                    }
                    next => {
                        if next.is_some() && self.max_continuations > 0 {
                            warnings.push(format!(
                                "Gemini interaction still incomplete after {} continuations; stopped",
                                self.max_continuations
                            ));
                        }
                        return hops
                            .into_response(
                                self,
                                model,
                                req_id,
                                started.elapsed().as_millis() as u64,
                                warnings,
                                false,
                            )
                            .map_err(decode_failure);
                    }
                }
            }
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            reject_background(&req)?;
            let (mut body, warnings) = self.build_request_body(ctx, &req)?;
            body["stream"] = Value::Bool(true);
            let body_bytes = json_body(&body, "Gemini Interactions stream request")?;
            let model = normalize_gemini_model(&req.model).to_string();
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/interactions")?;
            let dispatch_started = std::time::Instant::now();
            let (_, headers, mut byte_stream) = self
                .transport
                .send_stream(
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
            let mut decoder = InteractionsStreamDecoder::new(
                self.endpoint_id.clone(),
                model.clone(),
                req_id,
                warnings,
            );
            decoder.meta.started = dispatch_started;
            let adapter = self.clone();
            let ctx = ctx.clone();
            let stream = async_stream::stream! {
                let mut continuations = 0u32;
                loop {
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
                    // A hop that stopped with `requires_continuation` goes on in a follow-up
                    // stream whose events continue this one.
                    let Some(next) = decoder.pending_continuation() else {
                        break;
                    };
                    if continuations >= adapter.max_continuations || ctx.cancel.is_cancelled() {
                        if adapter.max_continuations > 0 {
                            decoder.warn(format!(
                                "Gemini interaction still incomplete after {continuations} continuations; stopped"
                            ));
                        }
                        // Put it back so `finish` ends the stream with `Length`.
                        decoder.continuation = Some(next);
                        break;
                    }
                    continuations += 1;
                    continue_body(&mut body, next);
                    let sent = match json_body(&body, "Gemini Interactions stream request") {
                        Ok(bytes) => {
                            adapter
                                .transport
                                .send_stream(
                                    &ctx,
                                    adapter.signer.as_ref(),
                                    &adapter.endpoint_id,
                                    Some(&model),
                                    &url,
                                    Method::POST,
                                    &[],
                                    Some(bytes),
                                )
                                .await
                        }
                        Err(err) => Err(err),
                    };
                    match sent {
                        Ok((_, _, next)) => {
                            byte_stream = next;
                            decoder.begin_continuation();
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

/// The background state for an interaction `status`. `requires_action` (waiting for function
/// results, which go in a new interaction) has stopped with an answer, and
/// `requires_continuation` has stopped early.
fn background_state(status: &str) -> Option<BackgroundState> {
    Some(match status {
        "completed" | "requires_action" => BackgroundState::Completed,
        "incomplete" | "requires_continuation" => BackgroundState::Incomplete,
        other => BackgroundState::from_status(other)?,
    })
}

impl GeminiInteractionsAdapter {
    /// The URL of interaction `id`, with `suffix` (such as `/cancel`) and `query` appended.
    fn interaction_url(&self, id: &str, suffix: &str, query: &str) -> Result<String, LlmError> {
        let segment = crate::protocols::encode_model_path_segment(&self.endpoint_id, id)
            .map_err(|_| LlmError::invalid_request(format!("`{id}` is not an interaction id")))?;
        let url = HttpTransport::join_endpoint_url(
            &self.base_url,
            &format!("/interactions/{segment}{suffix}"),
        )?;
        Ok(if query.is_empty() {
            url
        } else {
            format!("{url}?{query}")
        })
    }

    /// A background response from an interaction: its state, and once it has stopped, the
    /// answer.
    fn background_response(
        &self,
        model: &str,
        val: Value,
        provider_request_id: Option<String>,
        started: Instant,
    ) -> Result<BackgroundResponse, LlmError> {
        let malformed = |what: String| {
            self.decode_error(
                model,
                provider_request_id.clone(),
                format!("Gemini background interaction {what}"),
            )
        };
        let id = val["id"]
            .as_str()
            .ok_or_else(|| malformed("has no `id`".into()))?
            .to_string();
        let status = val["status"].as_str().unwrap_or("");
        let state = background_state(status)
            .ok_or_else(|| malformed(format!("has an unknown status `{status}`")))?;
        let model = val["model"].as_str().unwrap_or(model).to_string();
        let mut out = BackgroundResponse::new(id, self.endpoint_id.clone(), &model, state);
        out.error = val["errors"][0]["message"].as_str().map(str::to_string);
        if state.is_terminal() {
            let mut hops = Hops::default();
            hops.add(&val);
            out.response = Some(hops.into_response(
                self,
                &model,
                provider_request_id,
                started.elapsed().as_millis() as u64,
                Vec::new(),
                true,
            )?);
        }
        Ok(out)
    }

    /// Sends a request about interaction `id` and reads the interaction it returns.
    async fn background_call(
        &self,
        ctx: &CallContext,
        id: &str,
        method: Method,
        suffix: &str,
    ) -> Result<(Option<String>, Value), LlmError> {
        let url = self.interaction_url(id, suffix, "")?;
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
        let req_id = extract_request_id(&headers);
        let val = serde_json::from_slice(&body).map_err(|err| {
            self.decode_error(
                "",
                req_id.clone(),
                format!("Gemini background interaction is not JSON: {err}"),
            )
        })?;
        Ok((req_id, val))
    }

    /// The events of a background interaction's SSE body.
    fn sequenced_events(
        mut byte_stream: BoxStream<'static, Result<bytes::Bytes, LlmError>>,
        mut decoder: InteractionsStreamDecoder,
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

impl BackgroundModel for GeminiInteractionsAdapter {
    fn submit_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            req.background.get_or_insert_with(Default::default);
            let (body, _) = self.build_request_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Gemini background interaction")?;
            let model = normalize_gemini_model(&req.model);
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/interactions")?;
            let (_, headers, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(model),
                    &url,
                    Method::POST,
                    &[],
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let val = serde_json::from_slice(&resp_bytes).map_err(|err| {
                self.decode_error(
                    model,
                    req_id.clone(),
                    format!("Gemini background interaction is not JSON: {err}"),
                )
            })?;
            self.background_response(model, val, req_id, started)
        })
    }

    fn submit_background_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        mut req: ChatRequest,
    ) -> BoxFuture<'a, Result<BackgroundStream, LlmError>> {
        Box::pin(async move {
            req.background.get_or_insert_with(Default::default);
            let (mut body, warnings) = self.build_request_body(ctx, &req)?;
            body["stream"] = Value::Bool(true);
            let body_bytes = json_body(&body, "Gemini background interaction stream")?;
            let model = normalize_gemini_model(&req.model).to_string();
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/interactions")?;
            let dispatch_started = std::time::Instant::now();
            let (_, headers, mut byte_stream) = self
                .transport
                .send_stream(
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
            let mut decoder = InteractionsStreamDecoder::new(
                self.endpoint_id.clone(),
                model,
                extract_request_id(&headers),
                warnings,
            );
            decoder.meta.started = dispatch_started;
            // Read until `interaction.created` names the interaction, so the caller can poll,
            // cancel or re-read it whatever happens to this connection.
            let mut first = Vec::new();
            while decoder.interaction_id().is_none() {
                match byte_stream.next().await {
                    Some(Ok(bytes)) => first.extend(decoder.push_bytes_sequenced(&bytes)),
                    Some(Err(err)) => return Err(err),
                    None => first.extend(decoder.finish_sequenced()),
                }
                if let Some(pos) = first.iter().position(Result::is_err) {
                    return Err(first.swap_remove(pos).unwrap_err());
                }
                if decoder.interaction_id().is_none() && decoder.meta.is_finished() {
                    return Err(LlmError::invalid_request(
                        "the Gemini background stream ended without naming its interaction",
                    ));
                }
            }
            let response = BackgroundResponse::new(
                decoder.interaction_id().unwrap_or_default(),
                self.endpoint_id.clone(),
                decoder.meta.model.clone(),
                BackgroundState::InProgress,
            );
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
        Box::pin(async move {
            let started = Instant::now();
            let (req_id, val) = self.background_call(ctx, id, Method::GET, "").await?;
            self.background_response("", val, req_id, started)
        })
    }

    fn cancel_background<'a>(
        &'a self,
        ctx: &'a CallContext,
        id: &'a str,
    ) -> BoxFuture<'a, Result<BackgroundResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (req_id, val) = self
                .background_call(ctx, id, Method::POST, "/cancel")
                .await?;
            // Google does not document what cancel returns: read the interaction again
            // unless it came back.
            if val["id"].is_string() && val["status"].is_string() {
                return self.background_response("", val, req_id, started);
            }
            let (req_id, val) = self.background_call(ctx, id, Method::GET, "").await?;
            self.background_response("", val, req_id, started)
        })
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
                Some(n) => format!("stream=true&last_event_id={n}"),
                None => "stream=true".into(),
            };
            let url = self.interaction_url(id, "", &query)?;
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
            let mut decoder = InteractionsStreamDecoder::new(
                self.endpoint_id.clone(),
                String::new(),
                extract_request_id(&headers),
                Vec::new(),
            );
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

forward_raw_transport!(GeminiInteractionsAdapter);
