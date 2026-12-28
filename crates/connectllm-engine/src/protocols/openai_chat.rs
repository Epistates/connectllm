use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{
    MAX_DISCOVERY_PAGES, StreamMeta, append_query_pair, check_discovery_cancelled, json_body,
    parse_logprob_entry, unknown_input,
};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::transport::{
    HttpTransport, RawHttpEndpoint, extract_rate_limits, extract_request_id, forward_raw_transport,
};
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, CallContext, CapabilityLevel, ChatModel, ChatRequest,
    ChatResponse, Citation, ContentBlock, DiscoveredModel, EmbeddingModel, EmbeddingRequest,
    EmbeddingResponse, ErrorProvenance, FinishReason, LlmError, MediaKind, MediaSource, Message,
    ModelCapabilities, ModelDiscovery, RawHttpRequest, ReasoningBlock, ResponseMeta, Role,
    StreamEvent, ToolChoice, ToolResultContent, Usage, WireProtocol,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// The protocol name of Chat Completions citations (`message.annotations`).
const CITATION_PROTOCOL: &str = "openai_chat";

/// The [`StreamEvent::Citation`] for a streamed `delta.annotations` entry, with the URL and
/// title of a `url_citation` and the whole annotation for the text block's citations.
fn citation_event(block_index: usize, annotation: &Value) -> Option<StreamEvent> {
    let citation = Citation::from_wire(CITATION_PROTOCOL, annotation)?;
    let detail = annotation.get("url_citation");
    let field = |key: &str| {
        detail
            .and_then(|d| d.get(key))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let index = |key: &str| {
        detail
            .and_then(|d| d.get(key))
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
    };
    Some(StreamEvent::Citation {
        block_index,
        title: field("title"),
        url: field("url"),
        span: index("start_index").zip(index("end_index")),
        citation: Some(citation),
    })
}

/// Adapter for the OpenAI Chat Completions API (`POST /chat/completions`) and the many servers
/// that speak it.
///
/// Implements chat (unary and SSE streaming), embeddings (`/embeddings`), model discovery
/// (`/models`) and raw pass-through, all relative to the base URL. Besides OpenAI it serves
/// Azure OpenAI deployments (see [`azure`](Self::azure)), the OpenAI-compatible hosted
/// providers, and the chat path of local runtimes such as Ollama, LM Studio, llama.cpp and vLLM.
#[derive(Clone)]
pub struct OpenAiChatAdapter {
    pub(crate) endpoint_id: String,
    pub(crate) base_url: String,
    pub(crate) transport: HttpTransport,
    pub(crate) signer: Arc<dyn AuthSigner>,
    capabilities: BTreeMap<String, ModelCapabilities>,
    azure_api_version: Option<String>,
    azure_resource_base_url: Option<String>,
    azure_deployment: Option<String>,
    max_tokens_field: MaxTokensField,
    /// Sent as every request's `model` instead of the logical model id (an Azure OpenAI v1
    /// deployment name).
    wire_model: Option<String>,
    /// Replay reasoning text as `reasoning_content` on assistant messages (DeepSeek).
    reasoning_content_replay: bool,
    /// Map IR cache breakpoints to OpenAI `prompt_cache_breakpoint` content-part fields.
    cache_breakpoints: bool,
}

/// Which request field carries `ChatRequest::max_output_tokens`.
///
/// OpenAI deprecated `max_tokens` in favour of `max_completion_tokens` (its reasoning models
/// reject `max_tokens`), while many OpenAI-compatible servers (Ollama, llama.cpp, LM Studio,
/// DeepSeek, Mistral, Together) document only `max_tokens`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaxTokensField {
    /// `max_completion_tokens` (OpenAI, Azure OpenAI, Groq, Fireworks, Cerebras, OpenRouter).
    #[default]
    MaxCompletionTokens,
    /// The legacy `max_tokens` field.
    MaxTokens,
}

impl MaxTokensField {
    fn as_str(self) -> &'static str {
        match self {
            Self::MaxCompletionTokens => "max_completion_tokens",
            Self::MaxTokens => "max_tokens",
        }
    }
}

impl OpenAiChatAdapter {
    /// Builds an adapter for a Chat Completions API at `base_url`, which includes any version
    /// prefix (for example `https://api.openai.com/v1`), reported as `endpoint_id` in errors and
    /// telemetry.
    ///
    /// Requests are signed by `signer`; the transport rejects any URL whose host the signer's
    /// host policy does not allow.
    pub fn new(
        endpoint_id: impl Into<String>,
        base_url: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let base_url = base_url.into();
        let host = base_url_host(&base_url);
        Self {
            endpoint_id: endpoint_id.into(),
            reasoning_content_replay: host.as_deref() == Some("api.deepseek.com"),
            cache_breakpoints: host.as_deref().is_some_and(is_openai_host),
            base_url,
            transport,
            signer,
            capabilities: BTreeMap::new(),
            azure_api_version: None,
            azure_resource_base_url: None,
            azure_deployment: None,
            max_tokens_field: MaxTokensField::default(),
            wire_model: None,
        }
    }

    /// Builds an adapter for the Azure OpenAI v1 API of a resource: requests go to
    /// `{resource_base_url}/openai/v1/...` with no `api-version`, and the deployment is named in
    /// each request's `model` (see [`with_deployment`](Self::with_deployment) to pin one).
    ///
    /// `resource_base_url` is the resource endpoint, such as
    /// `https://{resource}.openai.azure.com` or `https://{resource}.services.ai.azure.com`.
    /// Prompt cache breakpoints are on. `signer` sends an `api-key` header or an Entra ID bearer
    /// token for the scope `https://ai.azure.com/.default`; its host policy must allow the
    /// resource host.
    pub fn azure_v1(
        endpoint_id: impl Into<String>,
        resource_base_url: impl AsRef<str>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let resource = resource_base_url.as_ref();
        let mut adapter = Self::new(endpoint_id, azure_v1_base_url(resource), transport, signer)
            .with_prompt_cache_breakpoints(true);
        // Marks the adapter as Azure (batch rows name `/chat/completions`) while every URL
        // stays under the v1 base, since there is no `api-version`.
        adapter.azure_resource_base_url = Some(resource.trim_end_matches('/').to_string());
        adapter
    }

    /// Sends `deployment` as every request's `model`, whatever the logical model id, so an
    /// endpoint can stand for one Azure OpenAI v1 deployment. Model capabilities are still
    /// looked up by the logical id.
    pub fn with_deployment(mut self, deployment: impl Into<String>) -> Self {
        self.wire_model = Some(deployment.into());
        self
    }

    /// Replays the reasoning text of assistant turns as `reasoning_content` (default on only
    /// for `api.deepseek.com`).
    ///
    /// DeepSeek requires it in thinking mode whenever the request has tools, and answers 400
    /// without it; an assistant turn with no reasoning text then gets an empty one. Servers
    /// that do not expect the field may reject it, so only turn it on for servers that do.
    pub fn with_reasoning_content_replay(mut self, enabled: bool) -> Self {
        self.reasoning_content_replay = enabled;
        self
    }

    /// Maps [`CacheControl`](connectllm_core::CacheControl) breakpoints to OpenAI's explicit
    /// `prompt_cache_breakpoint` on content parts. On by default only for OpenAI and Azure
    /// OpenAI hosts (`api.openai.com`, `*.openai.azure.com`, `*.services.ai.azure.com`), since
    /// other servers may reject the field. OpenAI supports breakpoints from GPT-5.6 on; they
    /// are never sent for the older OpenAI model ids, whose prompt caching is automatic only.
    pub fn with_prompt_cache_breakpoints(mut self, enabled: bool) -> Self {
        self.cache_breakpoints = enabled;
        self
    }

    /// The `model` sent upstream for `model`.
    fn wire_model<'a>(&'a self, model: &'a str) -> &'a str {
        self.wire_model.as_deref().unwrap_or(model)
    }

    /// Builds an adapter for one Azure OpenAI deployment through the legacy dated API. Prefer
    /// [`azure_v1`](Self::azure_v1) for new code.
    ///
    /// Chat and embeddings go to
    /// `{resource_base_url}/openai/deployments/{deployment}/...?api-version={api_version}`
    /// (the deployment name is percent-encoded). Discovery lists `{resource_base_url}/openai/models`
    /// and always includes the deployment as a chat model. Raw requests whose path starts with
    /// `/openai/` are sent relative to the resource URL instead of the deployment, and every raw
    /// request gets `api-version` unless it already has one.
    ///
    /// `signer` is typically a header signer that sends `api-key`, or an Entra ID bearer signer;
    /// its host policy must allow the resource host.
    pub fn azure(
        endpoint_id: impl Into<String>,
        resource_base_url: impl Into<String>,
        deployment: impl Into<String>,
        api_version: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let resource_base = resource_base_url.into();
        let dep = deployment.into();
        let encoded_dep = crate::transport::percent_encode_path_segment(&dep);
        let base_url = format!(
            "{}/openai/deployments/{encoded_dep}",
            resource_base.trim_end_matches('/')
        );
        Self {
            endpoint_id: endpoint_id.into(),
            base_url,
            transport,
            signer,
            capabilities: BTreeMap::new(),
            azure_api_version: Some(api_version.into()),
            azure_resource_base_url: Some(resource_base),
            azure_deployment: Some(dep),
            max_tokens_field: MaxTokensField::default(),
            wire_model: None,
            reasoning_content_replay: false,
            cache_breakpoints: false,
        }
    }

    fn endpoint_url(&self, relative_path: &str) -> Result<String, LlmError> {
        let joined = HttpTransport::join_endpoint_url(&self.base_url, relative_path)?;
        if let Some(version) = &self.azure_api_version {
            let mut parsed = url::Url::parse(&joined).map_err(|err| {
                LlmError::invalid_request(format!("invalid URL `{joined}`: {err}"))
            })?;
            parsed.query_pairs_mut().append_pair("api-version", version);
            Ok(parsed.into())
        } else {
            Ok(joined)
        }
    }

    /// Sets the request field used for the output token limit (default `max_completion_tokens`).
    pub fn with_max_tokens_field(mut self, field: MaxTokensField) -> Self {
        self.max_tokens_field = field;
        self
    }

    /// Overrides the capabilities reported for `model`. Models without an override report
    /// native streaming, tools, JSON schema, prompt caching, logprobs, vision and embeddings,
    /// and best-effort reasoning.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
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
            "OpenAI Chat",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        crate::protocols::tool_changes::note_uncleared_reminders("OpenAI Chat", req, &mut warnings);
        let caps = self.capabilities.get(&req.model);
        let schema_plan = preflight_response_format(
            WireProtocol::OpenAiChat,
            &self.endpoint_id,
            &req.model,
            caps,
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;
        crate::protocols::drop_builtin_tools(
            ctx,
            req,
            &self.endpoint_id,
            "OpenAI Chat Completions",
            &mut warnings,
        )?;
        if !req.mcp_servers.is_empty() {
            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    "mcp_servers",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(
                "OpenAI Chat Completions does not support remote mcp_servers (use OpenAI Responses); omitting mcp_servers"
                    .into(),
            );
        }
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "OpenAI Chat Completions",
            &mut warnings,
        )?;
        crate::protocols::drop_provider_betas(
            ctx,
            req,
            &self.endpoint_id,
            "OpenAI Chat Completions",
            &mut warnings,
        )?;

        let breakpoints = self.cache_breakpoints && !predates_prompt_cache_options(&req.model);
        let breakpoint_of = |cache_control: &Option<connectllm_core::CacheControl>| {
            cache_control
                .as_ref()
                .filter(|_| breakpoints)
                .map(cache_breakpoint)
        };
        // DeepSeek wants every assistant turn's reasoning back once tools are in play.
        let replay_reasoning = self.reasoning_content_replay;
        let has_tools = !req.tools.is_empty();
        let mut messages: Vec<Value> = Vec::with_capacity(req.messages.len());
        for msg in &req.messages {
            let role_str = match msg.role {
                Role::System => "system",
                Role::Developer => "developer",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
                _ => {
                    return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                }
            };
            let mut parts: Vec<Value> = Vec::new();
            let mut tool_calls: Vec<Value> = Vec::new();
            let mut tool_results: Vec<(&str, &[ToolResultContent], Option<Value>)> = Vec::new();
            let mut reasoning_text: Option<String> = None;

            for block in &msg.content {
                match block {
                    ContentBlock::Text {
                        text,
                        cache_control,
                        ..
                    } => {
                        let mut part = json!({ "type": "text", "text": text });
                        if let Some(bp) = breakpoint_of(cache_control) {
                            part["prompt_cache_breakpoint"] = bp;
                        }
                        parts.push(part);
                    }
                    ContentBlock::Media {
                        extra: _,
                        kind,
                        source,
                        detail,
                        cache_control,
                    } => {
                        if let Some(mut part) = self.encode_media_part(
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
                            parts.push(part);
                        }
                    }
                    ContentBlock::ToolUse {
                        id, name, input, ..
                    } => {
                        tool_calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": super::tool_arguments_string(input),
                            }
                        }));
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        cache_control,
                        ..
                    } => tool_results.push((
                        tool_use_id.as_str(),
                        content.as_slice(),
                        breakpoint_of(cache_control),
                    )),
                    ContentBlock::Reasoning(rb) => {
                        if replay_reasoning
                            && msg.role == Role::Assistant
                            && let Some(text) = rb.text.as_deref()
                        {
                            let joined = reasoning_text.get_or_insert_with(String::new);
                            if !joined.is_empty() {
                                joined.push('\n');
                            }
                            joined.push_str(text);
                        }
                    }
                    ContentBlock::Compaction { .. } => {}
                    ContentBlock::Opaque { provider, item } => {
                        // Chat Completions has no provider-native items to replay.
                        crate::protocols::replay_opaque(
                            "openai_chat",
                            provider,
                            item,
                            &mut warnings,
                        );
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

            // Tool results answer the preceding assistant `tool_calls`, so the API requires the
            // `tool` messages to come right after it, before any text in the same IR turn.
            let had_tool_results = !tool_results.is_empty();
            for (tool_use_id, content, breakpoint) in tool_results {
                messages.push(self.tool_result_message(
                    ctx,
                    req,
                    tool_use_id,
                    content,
                    breakpoint,
                    &mut warnings,
                )?);
            }
            if msg.role == Role::Tool {
                continue;
            }
            if !parts.is_empty() || !tool_calls.is_empty() || !had_tool_results {
                let mut obj = Map::new();
                obj.insert("role".into(), Value::String(role_str.into()));
                if parts.len() == 1
                    && parts[0].get("type").and_then(Value::as_str) == Some("text")
                    && parts[0].get("prompt_cache_breakpoint").is_none()
                {
                    obj.insert("content".into(), parts[0]["text"].clone());
                } else if !parts.is_empty() {
                    obj.insert("content".into(), Value::Array(parts));
                } else if !tool_calls.is_empty() {
                    obj.insert("content".into(), Value::Null);
                } else {
                    obj.insert("content".into(), Value::String(String::new()));
                }
                if !tool_calls.is_empty() {
                    obj.insert("tool_calls".into(), Value::Array(tool_calls));
                }
                if msg.role == Role::Assistant
                    && replay_reasoning
                    && (reasoning_text.is_some() || has_tools)
                {
                    obj.insert(
                        "reasoning_content".into(),
                        Value::String(reasoning_text.unwrap_or_default()),
                    );
                }
                if let Some(name) = &msg.name {
                    obj.insert("name".into(), Value::String(name.clone()));
                }
                messages.push(Value::Object(obj));
            }
        }

        let mut body = Map::new();
        body.insert(
            "model".into(),
            Value::String(self.wire_model(&req.model).to_string()),
        );
        body.insert("messages".into(), Value::Array(messages));
        if stream {
            body.insert("stream".into(), Value::Bool(true));
            body.insert("stream_options".into(), json!({ "include_usage": true }));
        }
        if let Some(max_tok) = req.max_output_tokens {
            body.insert(self.max_tokens_field.as_str().into(), json!(max_tok));
        }
        if let Some(temp) = req.temperature {
            body.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = req.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if !req.stop_sequences.is_empty() {
            body.insert("stop".into(), json!(req.stop_sequences));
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
                false,
                &mut warnings,
            )?
        {
            body.insert(key.into(), value);
        }
        if let Some(tier) = &req.service_tier {
            body.insert("service_tier".into(), Value::String(tier.clone()));
        }
        if let Some(verbosity) = req.verbosity {
            body.insert("verbosity".into(), verbosity.as_str().into());
        }
        if let Some(store) = req.store {
            body.insert("store".into(), Value::Bool(store));
        }
        if let Some(parallel) = req.parallel_tool_calls {
            body.insert("parallel_tool_calls".into(), Value::Bool(parallel));
        }
        if let Some(id) = &req.safety_identifier {
            body.insert("safety_identifier".into(), Value::String(id.clone()));
        }
        if let Some(lp) = &req.logprobs {
            body.insert("logprobs".into(), Value::Bool(true));
            body.insert("top_logprobs".into(), json!(lp.top_logprobs));
        }
        if let Some(reasoning) = &req.reasoning
            && let Some(eff) = reasoning.effort
        {
            let eff = super::openai_reasoning_effort(
                ctx,
                &self.endpoint_id,
                &req.model,
                eff,
                &mut warnings,
            )?;
            body.insert("reasoning_effort".into(), eff.into());
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    let mut func = json!({
                        "name": t.name,
                        "parameters": t.parameters,
                        "strict": t.strict,
                    });
                    if let Some(desc) = &t.description {
                        func["description"] = Value::String(desc.clone());
                    }
                    json!({ "type": "function", "function": func })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
        }
        if let Some(choice) = &req.tool_choice {
            let val = match choice {
                ToolChoice::Auto => Value::String("auto".into()),
                ToolChoice::None => Value::String("none".into()),
                ToolChoice::Required => Value::String("required".into()),
                ToolChoice::Named { name } => {
                    json!({ "type": "function", "function": { "name": name } })
                }
                _ => {
                    return Err(unknown_input("tool choice", &self.endpoint_id, &req.model));
                }
            };
            body.insert("tool_choice".into(), val);
        }

        match schema_plan {
            SchemaPlan::NoSchema => {}
            SchemaPlan::JsonObject => {
                body.insert("response_format".into(), json!({ "type": "json_object" }));
            }
            SchemaPlan::NativeSchema(schema) => {
                if let Some(connectllm_core::ResponseFormat::JsonSchema {
                    name,
                    description,
                    strict,
                    ..
                }) = &req.response_format
                {
                    let mut js = json!({
                        "name": name,
                        "schema": schema,
                        "strict": strict,
                    });
                    if let Some(desc) = description {
                        js["description"] = Value::String(desc.clone());
                    }
                    body.insert(
                        "response_format".into(),
                        json!({ "type": "json_schema", "json_schema": js }),
                    );
                }
            }
            SchemaPlan::PromptHint(schema) => {
                if let Some(Value::Array(arr)) = body.get_mut("messages") {
                    arr.insert(
                        0,
                        json!({
                            "role": "system",
                            "content": crate::schema::prompt_hint(&schema),
                        }),
                    );
                }
            }
            SchemaPlan::EmulatedTool { .. } => {}
        }

        merge_extra_params(&mut body, &req.extra_params, &[])?;

        Ok((Value::Object(body), warnings))
    }

    pub(crate) fn parse_response(
        &self,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid OpenAI Chat JSON: {err}"),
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
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let response_id = val.get("id").and_then(Value::as_str).map(str::to_string);
        let model = val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let fingerprint = val
            .get("system_fingerprint")
            .and_then(Value::as_str)
            .map(str::to_string);

        let choice = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .ok_or_else(|| LlmError::InvalidRequest {
                message: "OpenAI Chat response missing `choices[0]`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.clone())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            })?;

        let msg = choice.get("message").unwrap_or(&Value::Null);
        let mut blocks: Vec<ContentBlock> = Vec::new();

        if let Some(reasoning) = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            && !reasoning.is_empty()
        {
            blocks.push(ContentBlock::Reasoning(ReasoningBlock::text(reasoning)));
        }
        if let Some(text) = msg.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            let mut block = ContentBlock::text(text);
            // Web search annotations, as the API sent them. Chat takes none back on input.
            if let (ContentBlock::Text { citations, .. }, Some(annotations)) =
                (&mut block, msg.get("annotations"))
            {
                *citations = Citation::list_from_wire(CITATION_PROTOCOL, annotations);
            }
            blocks.push(block);
        }
        let refusal = msg
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty());
        if let Some(refusal) = refusal {
            blocks.push(ContentBlock::text(refusal));
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let func = tc.get("function").unwrap_or(&Value::Null);
                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args_str = func
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let input = serde_json::from_str(args_str)
                    .unwrap_or_else(|_| Value::String(args_str.to_string()));
                blocks.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    provider_item_id: None,
                    extra: Default::default(),
                });
            }
        }

        let logprobs = choice
            .get("logprobs")
            .and_then(|lp| lp.get("content"))
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(parse_logprob_entry).collect())
            .unwrap_or_default();

        let finish_reason = if refusal.is_some() {
            FinishReason::Refusal
        } else {
            map_finish_reason(choice.get("finish_reason").and_then(Value::as_str))
        };
        let stop_details = refusal.map(refusal_details);
        let mut usage = val.get("usage").map(parse_usage).unwrap_or_default();
        usage.service_tier = response_service_tier(&val);

        Ok({
            let mut resp = ChatResponse::new(Message::new(Role::Assistant, blocks), finish_reason);
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "openai_chat".into();
                meta.resolved_model = model;
                meta.model_fingerprint = fingerprint;
                meta.provider_request_id = provider_request_id;
                meta.provider_response_id = response_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta.stop_details = stop_details;
                meta
            };
            resp.logprobs = logprobs;
            resp.raw = Some(val);
            resp
        })
    }

    pub(crate) fn parse_embeddings_response(
        &self,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
    ) -> Result<EmbeddingResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|_| {
            super::embedding_failure(
                &self.endpoint_id,
                "unknown",
                provider_request_id.clone(),
                Usage::default(),
            )
        })?;
        let model = val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let usage = val.get("usage").map(parse_usage).unwrap_or_default();
        let embeddings = (|| {
            let data = val.get("data").and_then(Value::as_array).ok_or_else(|| {
                LlmError::invalid_request("OpenAI Embeddings response missing `data`")
            })?;

            let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
            for item in data {
                let idx = item["index"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| LlmError::transient("missing embedding index"))?;
                let vec = super::embedding_vector(&item["embedding"])?;
                indexed.push((idx, vec));
            }
            indexed.sort_by_key(|(idx, _)| *idx);
            if indexed.iter().enumerate().any(|(i, (idx, _))| i != *idx) {
                return Err(LlmError::transient("duplicate or missing embedding index"));
            }
            let embeddings: Vec<Vec<f32>> = indexed.into_iter().map(|(_, v)| v).collect();
            super::validate_embeddings(&embeddings, None, None)?;
            Ok(embeddings)
        })()
        .map_err(|_: LlmError| {
            super::embedding_failure(
                &self.endpoint_id,
                &model,
                provider_request_id.clone(),
                usage.clone(),
            )
        })?;
        let dimensions = embeddings[0].len() as u32;

        Ok({
            let mut resp = EmbeddingResponse::default();
            resp.embeddings = embeddings;
            resp.dimensions = dimensions;
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "openai_chat".into();
                meta.resolved_model = model;
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta
            };
            resp
        })
    }
}

impl OpenAiChatAdapter {
    /// Fails under `DegradationPolicy::Strict`; otherwise records `warning` and lets the caller drop
    /// the unsupported input.
    fn unsupported_input(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        capability: &str,
        warning: String,
        warnings: &mut Vec<String>,
    ) -> Result<(), LlmError> {
        if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
            return Err(LlmError::unsupported(
                capability,
                self.endpoint_id.clone(),
                req.model.clone(),
            ));
        }
        warnings.push(warning);
        Ok(())
    }

    fn encode_media_part(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        kind: MediaKind,
        source: &MediaSource,
        detail: Option<&str>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let part = match (kind, source) {
            (MediaKind::Image, MediaSource::Url { url, .. }) => {
                Some(image_url_part(url.clone(), detail))
            }
            (MediaKind::Image, MediaSource::Bytes { mime_type, data }) => Some(image_url_part(
                crate::protocols::data_url(mime_type, data),
                detail,
            )),
            (
                MediaKind::Image | MediaKind::Document,
                MediaSource::ProviderFileRef { file_id, .. },
            ) => Some(json!({ "type": "file", "file": { "file_id": file_id } })),
            (MediaKind::Document, MediaSource::Bytes { mime_type, data }) => Some(json!({
                "type": "file",
                "file": {
                    "file_data": crate::protocols::data_url(mime_type, data),
                    "filename": default_document_filename(mime_type),
                }
            })),
            (MediaKind::Audio, MediaSource::Bytes { mime_type, data }) => {
                match openai_audio_format(mime_type) {
                    Some(format) => Some(json!({
                        "type": "input_audio",
                        "input_audio": { "data": STANDARD.encode(data), "format": format }
                    })),
                    None => {
                        self.unsupported_input(
                            ctx,
                            req,
                            &format!("audio input `{mime_type}` (OpenAI Chat accepts wav and mp3)"),
                            format!("OpenAI Chat accepts only wav and mp3 audio; omitted `{mime_type}` audio"),
                            warnings,
                        )?;
                        None
                    }
                }
            }
            (MediaKind::Document | MediaKind::Audio, _) => {
                self.unsupported_input(
                    ctx,
                    req,
                    &format!("{kind:?} media by URL on OpenAI Chat").to_ascii_lowercase(),
                    format!("OpenAI Chat accepts {kind:?} media only inline; omitted a remote {kind:?} block"),
                    warnings,
                )?;
                None
            }
            (MediaKind::Video, _) => {
                self.unsupported_input(
                    ctx,
                    req,
                    "video input on OpenAI Chat",
                    "OpenAI Chat does not accept video input; omitted a video block".into(),
                    warnings,
                )?;
                None
            }
            _ => {
                return Err(unknown_input("media", &self.endpoint_id, &req.model));
            }
        };
        Ok(part)
    }

    /// Builds a `tool` message. Chat tool messages carry text only: text and JSON parts are
    /// joined with newlines, and media parts are rejected (Strict) or dropped with a warning.
    /// With a cache `breakpoint` the text goes in a one-part content array that carries it.
    fn tool_result_message(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        tool_use_id: &str,
        content: &[ToolResultContent],
        breakpoint: Option<Value>,
        warnings: &mut Vec<String>,
    ) -> Result<Value, LlmError> {
        let mut texts = Vec::with_capacity(content.len());
        for c in content {
            match c {
                ToolResultContent::Text { text } => texts.push(text.clone()),
                ToolResultContent::Json { value } => {
                    texts.push(serde_json::to_string(value).unwrap_or_default())
                }
                ToolResultContent::Media { .. } => self.unsupported_input(
                    ctx,
                    req,
                    "media in tool results on OpenAI Chat",
                    format!(
                        "OpenAI Chat tool messages carry text only; omitted media from the result of tool call `{tool_use_id}`"
                    ),
                    warnings,
                )?,
                ToolResultContent::Opaque { provider, .. } => warnings.push(format!(
                    "dropped a `{provider}` opaque tool result part that openai_chat cannot replay"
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
        let text = texts.join("\n");
        let content = match breakpoint {
            Some(bp) => json!([{ "type": "text", "text": text, "prompt_cache_breakpoint": bp }]),
            None => Value::String(text),
        };
        Ok(json!({
            "role": "tool",
            "tool_call_id": tool_use_id,
            "content": content,
        }))
    }
}

/// The lowercased host of `base_url`, if it parses.
pub(crate) fn base_url_host(base_url: &str) -> Option<String> {
    url::Url::parse(base_url)
        .ok()?
        .host_str()
        .map(str::to_ascii_lowercase)
}

/// True for OpenAI's and Azure OpenAI's own API hosts, which accept OpenAI request extensions
/// such as `prompt_cache_breakpoint`.
pub(crate) fn is_openai_host(host: &str) -> bool {
    host == "api.openai.com"
        || host.ends_with(".openai.azure.com")
        || host.ends_with(".services.ai.azure.com")
}

/// The Azure OpenAI v1 base URL (`{resource}/openai/v1`) for a resource endpoint, accepting a
/// URL that already ends in `/openai/v1`.
pub(crate) fn azure_v1_base_url(resource_base_url: &str) -> String {
    let trimmed = resource_base_url.trim_end_matches('/');
    if trimmed.ends_with("/openai/v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/openai/v1")
    }
}

/// Merges [`ChatRequest::extra_params`] into the request body the adapter built, after
/// [`validate_extra`](super::validate_extra) accepts each key.
///
/// An object merges key by key into an object already in the body, recursively, so
/// `{"text": {"verbosity": "low"}}` keeps an existing `text.format`; an array under a key in
/// `append_arrays` (such as Responses `tools`) extends the body's array; any other value
/// replaces what is there.
pub(crate) fn merge_extra_params(
    body: &mut Map<String, Value>,
    extra: &BTreeMap<String, Value>,
    append_arrays: &[&str],
) -> Result<(), LlmError> {
    for (key, value) in extra {
        super::validate_extra(key)?;
        match (body.get_mut(key), value) {
            (Some(Value::Array(existing)), Value::Array(more))
                if append_arrays.contains(&key.as_str()) =>
            {
                existing.extend(more.iter().cloned());
            }
            (Some(existing), _) => merge_json(existing, value),
            (None, _) => {
                body.insert(key.clone(), value.clone());
            }
        }
    }
    Ok(())
}

/// Merges `src` into `dst`: objects key by key (recursively), anything else by replacement.
fn merge_json(dst: &mut Value, src: &Value) {
    match (dst, src) {
        (Value::Object(dst), Value::Object(src)) => {
            for (key, value) in src {
                match dst.get_mut(key) {
                    Some(existing) => merge_json(existing, value),
                    None => {
                        dst.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (dst, src) => *dst = src.clone(),
    }
}

/// True for OpenAI model ids older than GPT-5.6 (GPT-3.5 to GPT-5.5, the o-series, and their
/// dated or sized variants), which predate `prompt_cache_options` and explicit cache
/// breakpoints and take the legacy `prompt_cache_retention` instead.
///
/// Matching known old ids, rather than new ones, keeps deployment names and aliases the
/// adapter cannot recognise on the current API.
pub(crate) fn predates_prompt_cache_options(model: &str) -> bool {
    let id = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    if ["gpt-3", "gpt-4", "chatgpt-", "o1", "o3", "o4", "codex-mini"]
        .iter()
        .any(|prefix| id.starts_with(prefix))
    {
        return true;
    }
    let Some(rest) = id.strip_prefix("gpt-5") else {
        return false;
    };
    match rest.strip_prefix('.') {
        None => rest.is_empty() || rest.starts_with('-'),
        Some(minor) => {
            let digits: String = minor.chars().take_while(char::is_ascii_digit).collect();
            digits.parse::<u32>().is_ok_and(|minor| minor < 6)
        }
    }
}

/// The OpenAI `prompt_cache_breakpoint` for an IR cache breakpoint. OpenAI TTLs are minimum
/// lifetimes of 30 minutes or 12 hours, so a 5-minute breakpoint becomes `30m` and a 1-hour
/// one `12h`; the default TTL inherits the request's.
pub(crate) fn cache_breakpoint(cache_control: &connectllm_core::CacheControl) -> Value {
    let mut bp = Map::new();
    bp.insert("mode".into(), "explicit".into());
    match cache_control.ttl {
        connectllm_core::CacheTtl::Ephemeral5m => {
            bp.insert("ttl".into(), "30m".into());
        }
        connectllm_core::CacheTtl::Ephemeral1h => {
            bp.insert("ttl".into(), "12h".into());
        }
        _ => {}
    }
    Value::Object(bp)
}

/// Maps [`ChatRequest::prompt_cache_retention`] to the request field OpenAI takes for `model`,
/// or `None` to keep the default.
///
/// The value is `in_memory` or a duration such as `5m`, `30m`, `1h`, `12h` or `24h`. Models
/// before GPT-5.6 (see [`predates_prompt_cache_options`]) take `prompt_cache_retention`:
/// `in_memory`, or `24h` for anything longer than an hour. Later models take
/// `prompt_cache_options.ttl`: `30m` up to 30 minutes and `12h` beyond (`12h` only when
/// `allow_12h`; Chat Completions accepts just `30m`), while `in_memory` keeps the default.
/// A changed value is noted in `warnings`. A value that is not a duration fails under
/// [`DegradationPolicy::Strict`](connectllm_core::DegradationPolicy::Strict) and is otherwise
/// dropped with a warning.
pub(crate) fn map_cache_retention(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    retention: &str,
    allow_12h: bool,
    warnings: &mut Vec<String>,
) -> Result<Option<(&'static str, Value)>, LlmError> {
    let minutes = if retention.eq_ignore_ascii_case("in_memory") {
        None
    } else {
        match parse_duration_minutes(retention) {
            Some(minutes) => Some(minutes),
            None => {
                if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                    return Err(LlmError::unsupported(
                        format!("prompt_cache_retention `{retention}`"),
                        endpoint,
                        model,
                    ));
                }
                warnings.push(format!(
                    "prompt_cache_retention `{retention}` is not `in_memory` or a duration; omitted"
                ));
                return Ok(None);
            }
        }
    };
    let mut changed = |sent: &str| {
        if !retention.eq_ignore_ascii_case(sent) {
            warnings.push(format!(
                "OpenAI has no `{retention}` prompt cache retention for `{model}`; sent `{sent}`"
            ));
        }
    };
    if predates_prompt_cache_options(model) {
        let sent = match minutes {
            Some(minutes) if minutes > 60 => "24h",
            _ => "in_memory",
        };
        changed(sent);
        return Ok(Some(("prompt_cache_retention", Value::String(sent.into()))));
    }
    let Some(minutes) = minutes else {
        return Ok(None);
    };
    let ttl = if minutes <= 30 || !allow_12h {
        "30m"
    } else {
        "12h"
    };
    changed(ttl);
    Ok(Some(("prompt_cache_options", json!({ "ttl": ttl }))))
}

/// Minutes in a duration such as `30m`, `12h` or `1d`.
fn parse_duration_minutes(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    let unit = raw.chars().last()?;
    let count: u64 = raw[..raw.len() - unit.len_utf8()].parse().ok()?;
    let per_unit = match unit.to_ascii_lowercase() {
        'm' => 1,
        'h' => 60,
        'd' => 24 * 60,
        _ => return None,
    };
    count.checked_mul(per_unit).filter(|minutes| *minutes > 0)
}

/// `ResponseMeta::stop_details` for a refusal: the refusal part as OpenAI sends it in
/// Responses (`{"type": "refusal", "refusal": …}`).
pub(crate) fn refusal_details(refusal: &str) -> Value {
    json!({ "type": "refusal", "refusal": refusal })
}

/// Sets `stop_details` on the `MessageEnd` a stream decoder has just pushed onto `out`.
pub(crate) fn set_stop_details(out: &mut [Result<StreamEvent, LlmError>], details: Value) {
    if let Some(Ok(StreamEvent::MessageEnd { meta, .. })) = out.last_mut() {
        meta.stop_details = Some(details);
    }
}

/// The `service_tier` a response reports, exactly as sent, for `tier:` pricing multipliers.
pub(crate) fn response_service_tier(response: &Value) -> Option<String> {
    response
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|tier| !tier.is_empty())
        .map(str::to_string)
}

fn image_url_part(url: String, detail: Option<&str>) -> Value {
    let mut img = json!({ "url": url });
    if let Some(d) = detail {
        img["detail"] = Value::String(d.to_string());
    }
    json!({ "type": "image_url", "image_url": img })
}

/// Maps an audio MIME type to the `input_audio.format` OpenAI accepts (`wav` or `mp3`).
pub(crate) fn openai_audio_format(mime_type: &str) -> Option<&'static str> {
    let essence = mime_type.split(';').next().unwrap_or("").trim();
    match essence.to_ascii_lowercase().as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" | "audio/mpeg3" | "audio/x-mpeg-3" => Some("mp3"),
        _ => None,
    }
}

/// A filename for an inline document, which OpenAI uses to detect the file type.
pub(crate) fn default_document_filename(mime_type: &str) -> String {
    let essence = mime_type.split(';').next().unwrap_or("").trim();
    let ext = match essence.to_ascii_lowercase().as_str() {
        "application/pdf" => "pdf",
        "text/plain" => "txt",
        "text/csv" => "csv",
        "text/markdown" => "md",
        "text/html" => "html",
        "application/json" => "json",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "application/vnd.ms-excel" => "xls",
        _ => return "document".into(),
    };
    format!("document.{ext}")
}

fn map_finish_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("stop") => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("tool_calls") => FinishReason::ToolCalls,
        Some("content_filter") => FinishReason::ContentFilter,
        Some("function_call") => FinishReason::ToolCalls,
        _ => FinishReason::Unknown,
    }
}

/// Parses an OpenAI Chat Completions `usage` object.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let mut usage = Usage::default();
    usage.mark_counts(
        u.get("prompt_tokens").is_some_and(Value::is_u64),
        u.get("completion_tokens").is_some_and(Value::is_u64),
    );
    usage.input_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
    usage.output_tokens = u
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    usage.reasoning_tokens = u
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64);
    let details = u.get("prompt_tokens_details");
    usage.cached_input_tokens = details
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        // DeepSeek reports cache hits at the top level.
        .or_else(|| u.get("prompt_cache_hit_tokens").and_then(Value::as_u64));
    parse_cache_writes(&mut usage, details);
    usage
}

/// Reads OpenAI cache writes from a `prompt_tokens_details` (Chat) or `input_tokens_details`
/// (Responses) object: `cache_write_tokens` and its `cache_write_tokens_details` TTL split
/// (`ttl_30m_tokens`, `ttl_12h_tokens`). Without the split (Chat Completions), every write is
/// counted at OpenAI's default 30-minute TTL.
pub(crate) fn parse_cache_writes(usage: &mut Usage, details: Option<&Value>) {
    let Some(details) = details else {
        return;
    };
    usage.cache_write_tokens = details.get("cache_write_tokens").and_then(Value::as_u64);
    match details.get("cache_write_tokens_details") {
        Some(ttl) if ttl.is_object() => {
            let part = |key: &str| ttl.get(key).and_then(Value::as_u64);
            usage.cache_write_30m_tokens = part("ttl_30m_tokens");
            usage.cache_write_12h_tokens = part("ttl_12h_tokens");
        }
        _ => usage.cache_write_30m_tokens = usage.cache_write_tokens,
    }
}

pub(crate) struct OpenAiChatStreamDecoder {
    meta: StreamMeta,
    finish_reason: Option<FinishReason>,
    saw_refusal: bool,
    refusal: String,
    service_tier: Option<String>,
    usage: Usage,
    tool_blocks: HashMap<usize, usize>,
    /// The id of the tool call currently open at each `index`.
    open_tool_ids: HashMap<usize, String>,
    next_block: usize,
    reasoning_block: Option<usize>,
    text_block: Option<usize>,
    parser: SseParser,
}

impl OpenAiChatStreamDecoder {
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
                "openai_chat",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            finish_reason: None,
            saw_refusal: false,
            refusal: String::new(),
            service_tier: None,
            usage: Usage::default(),
            tool_blocks: HashMap::new(),
            open_tool_ids: HashMap::new(),
            next_block: 0,
            reasoning_block: None,
            text_block: None,
            parser: SseParser::new(),
        }
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        self.decode_frames(frames, &mut out);
        if let Some(err) = parse_err {
            let err = self.meta.malformed("OpenAI Chat SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage)
    }

    /// Ends the stream. `MessageEnd` is emitted only if `[DONE]` or a `finish_reason` was seen;
    /// otherwise the stream was cut off and an error is returned instead.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut out = Vec::new();
        self.decode_frames(tail.into_iter().collect(), &mut out);
        if self.meta.is_finished() {
            return out;
        }
        if self.finish_reason.is_some() {
            self.emit_end(&mut out);
        } else {
            let err = self
                .meta
                .truncated("`[DONE]` or a `finish_reason`", &self.usage);
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn emit_end(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        self.meta.ensure_started(out);
        let mut open_blocks: Vec<usize> = self.tool_blocks.drain().map(|(_, b)| b).collect();
        open_blocks.sort_unstable();
        for block_index in open_blocks {
            out.push(Ok(StreamEvent::ToolUseEnd { block_index }));
        }
        let finish_reason = if self.saw_refusal {
            FinishReason::Refusal
        } else {
            self.finish_reason.unwrap_or(FinishReason::Unknown)
        };
        let mut usage = self.usage.clone();
        if usage.service_tier.is_none() {
            usage.service_tier = self.service_tier.clone();
        }
        self.meta.end(finish_reason, usage, out);
        if self.saw_refusal {
            set_stop_details(out, refusal_details(&self.refusal));
        }
    }

    fn text_block_index(&mut self) -> usize {
        *self.text_block.get_or_insert_with(|| {
            let i = self.next_block;
            self.next_block += 1;
            i
        })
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
            let trimmed = frame.data.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "[DONE]" {
                self.emit_end(out);
                continue;
            }

            let val: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(err) => {
                    let err = self.meta.malformed("OpenAI Chat SSE JSON", err);
                    self.meta.fail(err, out);
                    return;
                }
            };

            if let Some(err_obj) = val.get("error").filter(|e| !e.is_null()) {
                let err = self.meta.stream_error(err_obj);
                self.meta.fail(err, out);
                return;
            }

            if self.meta.provider_response_id.is_none() {
                self.meta.provider_response_id =
                    val.get("id").and_then(Value::as_str).map(str::to_string);
            }
            if self.meta.model_fingerprint.is_none() {
                self.meta.model_fingerprint = val
                    .get("system_fingerprint")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
            if let Some(m) = val.get("model").and_then(Value::as_str) {
                self.meta.model = m.to_string();
            }
            self.meta.ensure_started(out);

            if let Some(tier) = response_service_tier(&val) {
                self.service_tier = Some(tier);
            }
            if let Some(u) = val.get("usage").filter(|u| u.is_object()) {
                self.usage = parse_usage(u);
                self.usage.service_tier = self.service_tier.clone();
                out.push(Ok(StreamEvent::UsageUpdate {
                    usage: self.usage.clone(),
                }));
            }

            let Some(choice) = val
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
            else {
                continue;
            };

            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(map_finish_reason(Some(fr)));
            }

            let delta = choice.get("delta").unwrap_or(&Value::Null);

            if let Some(reasoning) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
            {
                self.meta.mark_first_token();
                let idx = *self.reasoning_block.get_or_insert_with(|| {
                    let i = self.next_block;
                    self.next_block += 1;
                    i
                });
                out.push(Ok(StreamEvent::ReasoningDelta {
                    block_index: idx,
                    text_delta: Some(reasoning.to_string()),
                    summary_delta: None,
                    summary_index: 0,
                }));
            }

            let logprobs: Vec<_> = choice
                .get("logprobs")
                .and_then(|lp| lp.get("content"))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(parse_logprob_entry).collect())
                .unwrap_or_default();
            let text = delta.get("content").and_then(Value::as_str).unwrap_or("");
            if !text.is_empty() || !logprobs.is_empty() {
                self.meta.mark_first_token();
                let idx = self.text_block_index();
                // One chunk may carry several tokens' logprobs; the first rides on the text
                // delta and the rest follow as empty deltas so none are lost.
                let mut logprobs = logprobs.into_iter();
                out.push(Ok(StreamEvent::TextDelta {
                    block_index: idx,
                    text: text.to_string(),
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

            if let Some(annotations) = delta.get("annotations").and_then(Value::as_array) {
                let idx = self.text_block_index();
                for annotation in annotations {
                    if let Some(event) = citation_event(idx, annotation) {
                        out.push(Ok(event));
                    }
                }
            }

            if let Some(refusal) = delta
                .get("refusal")
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
            {
                self.saw_refusal = true;
                self.refusal.push_str(refusal);
                self.meta.mark_first_token();
                let idx = self.text_block_index();
                out.push(Ok(StreamEvent::TextDelta {
                    block_index: idx,
                    text: refusal.to_string(),
                    logprob: None,
                }));
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let tc_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let func = tc.get("function").unwrap_or(&Value::Null);
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    let name = func
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());
                    // Some compatible servers send parallel calls all at `index: 0` and tell
                    // them apart by `id`, so a new id at an open index starts a new call.
                    if let (Some(id), Some(open)) = (id, self.open_tool_ids.get(&tc_idx))
                        && id != open
                    {
                        self.open_tool_ids.remove(&tc_idx);
                        if let Some(done) = self.tool_blocks.remove(&tc_idx) {
                            out.push(Ok(StreamEvent::ToolUseEnd { block_index: done }));
                        }
                    }
                    let block_idx = *self.tool_blocks.entry(tc_idx).or_insert_with(|| {
                        let i = self.next_block;
                        self.next_block += 1;
                        i
                    });
                    // Other servers never send an id; a name then marks the start of a call
                    // and gets a synthesized id that is stable for the whole call.
                    let start_id = match id {
                        Some(id) => Some(id.to_string()),
                        None if name.is_some() => Some(format!("call_{block_idx}")),
                        None => None,
                    };
                    if let Some(id) = start_id
                        && !self.open_tool_ids.contains_key(&tc_idx)
                    {
                        self.open_tool_ids.insert(tc_idx, id.clone());
                        out.push(Ok(StreamEvent::ToolUseStart {
                            block_index: block_idx,
                            id,
                            name: name.unwrap_or("").to_string(),
                            provider_item_id: None,
                        }));
                    }
                    if let Some(args_delta) = func.get("arguments").and_then(Value::as_str)
                        && !args_delta.is_empty()
                    {
                        out.push(Ok(StreamEvent::ToolUseInputDelta {
                            block_index: block_idx,
                            partial_json: args_delta.to_string(),
                        }));
                    }
                }
            }
        }
    }
}

impl ChatModel for OpenAiChatAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.capabilities.get(model).cloned().or_else(|| {
            Some({
                let mut caps = ModelCapabilities::default();
                caps.streaming = CapabilityLevel::BestEffort;
                caps.tools = CapabilityLevel::BestEffort;
                caps.json_schema = CapabilityLevel::BestEffort;
                caps.reasoning = CapabilityLevel::BestEffort;
                caps.prompt_caching = CapabilityLevel::BestEffort;
                caps.logprobs = CapabilityLevel::BestEffort;
                caps.vision = CapabilityLevel::BestEffort;
                caps.embeddings = CapabilityLevel::BestEffort;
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
            let (body, warnings) = self.build_request_body(ctx, &req, false)?;
            let body_bytes = json_body(&body, "OpenAI Chat request")?;
            let url = self.endpoint_url("/chat/completions")?;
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
                    connectllm_core::WireProtocol::OpenAiChat,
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
            let (body, warnings) = self.build_request_body(ctx, &req, true)?;
            let body_bytes = json_body(&body, "OpenAI Chat stream request")?;
            let url = self.endpoint_url("/chat/completions")?;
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
            let mut decoder = OpenAiChatStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                req_id,
                warnings,
            )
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

impl EmbeddingModel for OpenAiChatAdapter {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let mut body = json!({
                "model": self.wire_model(&req.model),
                "input": req.inputs,
            });
            if let Some(dim) = req.dimensions {
                body["dimensions"] = json!(dim);
            }
            let body_bytes = json_body(&body, "OpenAI Embeddings request")?;
            let url = self.endpoint_url("/embeddings")?;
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
            let result = self.parse_embeddings_response(
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
            )?;
            super::check_embedding_response(&result, req.inputs.len(), req.dimensions)?;
            Ok(result)
        })
    }
}

#[cfg(all(feature = "batch", feature = "openai"))]
impl OpenAiChatAdapter {
    pub(crate) fn is_azure(&self) -> bool {
        self.azure_resource_base_url.is_some()
    }

    pub(crate) fn resource_endpoint_url(&self, relative_path: &str) -> Result<String, LlmError> {
        if let (Some(res_base), Some(version)) =
            (&self.azure_resource_base_url, &self.azure_api_version)
        {
            let openai_root = format!("{}/openai", res_base.trim_end_matches('/'));
            let joined = HttpTransport::join_endpoint_url(&openai_root, relative_path)?;
            append_query_pair(&joined, "api-version", version)
        } else {
            HttpTransport::join_endpoint_url(&self.base_url, relative_path)
        }
    }
}

impl OpenAiChatAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    fn prepare_raw_request(&self, mut req: RawHttpRequest) -> (RawHttpEndpoint, RawHttpRequest) {
        if let (Some(res_base), Some(version)) =
            (&self.azure_resource_base_url, &self.azure_api_version)
        {
            if !req.relative_path.contains("api-version=") {
                let encoded = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("api-version", version)
                    .finish();
                let sep = if req.relative_path.contains('?') {
                    '&'
                } else {
                    '?'
                };
                req.relative_path = format!("{}{sep}{encoded}", req.relative_path);
            }
            let base_url = if req.relative_path.starts_with("/openai/") {
                res_base.trim_end_matches('/').to_string()
            } else {
                self.base_url.clone()
            };
            let ep = RawHttpEndpoint {
                endpoint_id: self.endpoint_id.clone(),
                base_url,
                transport: self.transport.clone(),
                signer: self.signer.clone(),
            };
            (ep, req)
        } else {
            (self.raw_endpoint(), req)
        }
    }
}

forward_raw_transport!(OpenAiChatAdapter, |adapter, req| adapter
    .prepare_raw_request(req));

fn classify_openai_model_capabilities(id: &str, item: &Value) -> (bool, bool) {
    if let Some(ty) = item.get("type").and_then(|v| v.as_str()) {
        return match ty {
            "embedding" | "embeddings" => (false, true),
            "image" | "audio" | "moderation" | "rerank" => (false, false),
            "chat" | "language" => (true, false),
            _ => (true, false),
        };
    }

    let explicit_chat = item
        .get("supports_chat")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            item.get("capabilities")
                .and_then(|c| c.get("chat_completion"))
                .and_then(|v| v.as_bool())
        });
    let explicit_embed = item
        .get("capabilities")
        .and_then(|c| c.get("embeddings"))
        .and_then(|v| v.as_bool());

    if explicit_chat.is_some() || explicit_embed.is_some() {
        return (
            explicit_chat.unwrap_or(false),
            explicit_embed.unwrap_or(false),
        );
    }

    let lower = id.to_ascii_lowercase();
    let is_embedding = lower.contains("text-embedding")
        || lower.starts_with("embedding-")
        || lower.starts_with("embed-")
        || lower.ends_with("-embed")
        || lower.contains("-embed-")
        || lower.contains("embedding");
    let is_non_chat = is_embedding
        || lower.starts_with("whisper")
        || lower.starts_with("tts-")
        || lower.starts_with("dall-e")
        || lower.starts_with("gpt-image")
        || lower.starts_with("grok-imagine")
        || lower.starts_with("grok-2-image")
        || lower.starts_with("grok-voice")
        || lower.starts_with("text-moderation")
        || lower.starts_with("omni-moderation")
        || lower.starts_with("sora-")
        || lower.contains("realtime")
        || lower.contains("transcribe")
        || lower.starts_with("babbage-")
        || lower.starts_with("davinci-");
    (!is_non_chat, is_embedding)
}

pub(crate) fn parse_openai_models_response(
    endpoint_id: &str,
    body: &[u8],
) -> Result<(Vec<DiscoveredModel>, Option<String>), LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid OpenAI-compatible /models JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let (items, next_page_token) = if let Some(arr) = val.as_array() {
        (arr, None)
    } else if let Some(arr) = val.get("data").and_then(|d| d.as_array()) {
        let next = val
            .get("next_page_token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        (arr, next)
    } else {
        return Err(LlmError::Transient {
            message: "OpenAI-compatible /models response missing `data` array or top-level array"
                .into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        });
    };

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if item.get("active").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let Some(id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let (supports_chat, supports_embeddings) = classify_openai_model_capabilities(id, item);
        let display_name = item
            .get("display_name")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let owned_by = item
            .get("owned_by")
            .or_else(|| item.get("organization"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let context_window = item
            .get("context_window")
            .or_else(|| item.get("context_length"))
            .or_else(|| item.get("max_model_len"))
            .and_then(|v| v.as_u64());
        let max_output_tokens = item
            .get("max_completion_tokens")
            .or_else(|| item.get("max_output_tokens"))
            .and_then(|v| v.as_u64());
        let supports_tools = item.get("supports_tools").and_then(|v| v.as_bool());
        let created_at = item.get("created").and_then(|v| v.as_i64());

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id.to_string();
            model.display_name = display_name;
            model.owned_by = owned_by;
            model.context_window = context_window;
            model.max_output_tokens = max_output_tokens;
            model.supports_chat = supports_chat;
            model.supports_embeddings = supports_embeddings;
            model.supports_tools = supports_tools;
            model.created_at = created_at;
            model
        });
    }

    Ok((out, next_page_token))
}

pub(crate) async fn list_openai_models(
    transport: &HttpTransport,
    signer: &dyn AuthSigner,
    endpoint_id: &str,
    base_url: &str,
    ctx: &CallContext,
) -> Result<Vec<DiscoveredModel>, LlmError> {
    let base_models_url = HttpTransport::join_endpoint_url(base_url, "/models")?;
    let mut all = Vec::new();
    let mut seen_cursors = HashSet::new();
    let mut page_token: Option<String> = None;

    for _ in 0..MAX_DISCOVERY_PAGES {
        check_discovery_cancelled(ctx)?;
        let url = match &page_token {
            Some(tok) => append_query_pair(&base_models_url, "page_token", tok)?,
            None => base_models_url.clone(),
        };
        let (_status, _headers, bytes) = transport
            .send_json(ctx, signer, endpoint_id, None, &url, Method::GET, &[], None)
            .await?;
        let (models, next) = parse_openai_models_response(endpoint_id, &bytes)?;
        all.extend(models);
        match next {
            Some(tok) if seen_cursors.insert(tok.clone()) => page_token = Some(tok),
            _ => break,
        }
    }
    Ok(all)
}

impl ModelDiscovery for OpenAiChatAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            if let (Some(res_base), Some(version)) =
                (&self.azure_resource_base_url, &self.azure_api_version)
            {
                check_discovery_cancelled(ctx)?;
                let base_url = format!("{}/openai/models", res_base.trim_end_matches('/'));
                let url = append_query_pair(&base_url, "api-version", version)?;
                let (_status, _headers, bytes) = self
                    .transport
                    .send_json(
                        ctx,
                        &*self.signer,
                        &self.endpoint_id,
                        None,
                        &url,
                        Method::GET,
                        &[],
                        None,
                    )
                    .await?;
                let (mut models, _) = parse_openai_models_response(&self.endpoint_id, &bytes)?;
                if let Some(dep) = &self.azure_deployment {
                    if let Some(existing) = models.iter_mut().find(|m| m.id == *dep) {
                        existing.supports_chat = true;
                    } else {
                        models.insert(0, {
                            let mut model = DiscoveredModel::default();
                            model.id = dep.clone();
                            model.display_name = Some(format!("Azure deployment ({dep})"));
                            model.owned_by = Some("azure".into());
                            model.supports_chat = true;
                            model
                        });
                    }
                }
                return Ok(models);
            }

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
