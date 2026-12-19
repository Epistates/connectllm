use crate::protocols::StreamMeta;
use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{append_query_pair, json_body, unknown_input};
use crate::transport::percent_encode_path_segment;
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, CallContext, CapabilityLevel, ChatModel, ChatRequest,
    ChatResponse, ContentBlock, DegradationPolicy, DiscoveredModel, EmbeddingModel,
    EmbeddingRequest, EmbeddingResponse, ErrorProvenance, FinishReason, LlmError,
    LocalModelInstance, MediaSource, Message, ModelCapabilities, ModelDiscovery, ModelLifecycle,
    ReasoningBlock, ReasoningEffort, ResponseFormat, ResponseMeta, Role, StreamEvent,
    TokenCountInput, TokenCountModel, TokenCountRequest, TokenCountResponse, ToolResultContent,
    Usage,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Ollama native lifecycle (`/api/tags` + `/api/ps` merged view, load/unload) and `/api/embed`.
#[derive(Clone)]
pub struct OllamaLifecycle {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
}

impl OllamaLifecycle {
    /// Builds the adapter for an Ollama server at `base_url` (for example `http://127.0.0.1:11434`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer` (usually a no-auth signer limited to loopback hosts);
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
        }
    }

    pub(crate) fn parse_discovery(
        tags_json: &[u8],
        ps_json: &[u8],
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        let tags: Value = serde_json::from_slice(tags_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid Ollama /api/tags JSON: {err}"))
        })?;
        let ps: Value = serde_json::from_slice(ps_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid Ollama /api/ps JSON: {err}"))
        })?;

        struct PsEntry {
            vram: Option<u64>,
            ctx_len: Option<u64>,
            quant: Option<String>,
        }

        let mut running: HashMap<String, PsEntry> = HashMap::new();
        if let Some(models) = ps.get("models").and_then(Value::as_array) {
            for m in models {
                if let Some(name) = m.get("name").and_then(Value::as_str) {
                    let vram = m.get("size_vram").and_then(Value::as_u64);
                    let ctx_len = m.get("context_length").and_then(Value::as_u64);
                    let quant = m
                        .get("details")
                        .and_then(|d| d.get("quantization_level"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    running.insert(
                        name.to_string(),
                        PsEntry {
                            vram,
                            ctx_len,
                            quant,
                        },
                    );
                }
            }
        }

        let mut instances = Vec::new();
        if let Some(models) = tags.get("models").and_then(Value::as_array) {
            for m in models {
                let id = m
                    .get("name")
                    .or_else(|| m.get("model"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tag_quant = m
                    .get("details")
                    .and_then(|d| d.get("quantization_level"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                if let Some(ps_entry) = running.remove(&id) {
                    instances.push({
                        let mut instance = LocalModelInstance::default();
                        instance.id = id;
                        instance.loaded = true;
                        instance.quantization = ps_entry.quant.or(tag_quant);
                        instance.active_context_window = ps_entry.ctx_len;
                        instance.vram_used_bytes = ps_entry.vram;
                        instance
                    });
                } else {
                    instances.push({
                        let mut instance = LocalModelInstance::default();
                        instance.id = id;
                        instance.quantization = tag_quant;
                        instance
                    });
                }
            }
        }

        // Include any running model missing from `/api/tags`.
        for (id, ps_entry) in running {
            instances.push({
                let mut instance = LocalModelInstance::default();
                instance.id = id;
                instance.loaded = true;
                instance.quantization = ps_entry.quant;
                instance.active_context_window = ps_entry.ctx_len;
                instance.vram_used_bytes = ps_entry.vram;
                instance
            });
        }

        Ok(instances)
    }
}

impl ModelLifecycle for OllamaLifecycle {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move {
            let tags_url = HttpTransport::join_endpoint_url(&self.base_url, "/api/tags")?;
            let ps_url = HttpTransport::join_endpoint_url(&self.base_url, "/api/ps")?;
            let (_, _, tags_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &tags_url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            let (_, _, ps_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &ps_url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            Self::parse_discovery(&tags_bytes, &ps_bytes)
        })
    }

    fn load_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/generate")?;
            let mut body = json!({ "model": model, "keep_alive": "5m" });
            if let Some(num_ctx) = context_window {
                body["options"] = json!({ "num_ctx": num_ctx });
            }
            let bytes = serde_json::to_vec(&body).unwrap_or_default();
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(model),
                    &url,
                    Method::POST,
                    &[],
                    Some(bytes),
                )
                .await?;
            Ok(())
        })
    }

    fn unload_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/generate")?;
            let bytes =
                serde_json::to_vec(&json!({ "model": model, "keep_alive": 0 })).unwrap_or_default();
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(model),
                    &url,
                    Method::POST,
                    &[],
                    Some(bytes),
                )
                .await?;
            Ok(())
        })
    }
}

impl EmbeddingModel for OllamaLifecycle {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/embed")?;
            let mut body = json!({
                "model": req.model,
                "input": req.inputs,
            });
            if let Some(dim) = req.dimensions {
                body["dimensions"] = json!(dim);
            }
            let body_bytes = json_body(&body, "Ollama embed request")?;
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
            let fail = |usage| {
                super::embedding_failure(&self.endpoint_id, &req.model, req_id.clone(), usage)
            };
            let val: Value =
                serde_json::from_slice(&resp_bytes).map_err(|_| fail(Usage::default()))?;
            let usage =
                super::embedding_usage(val.get("prompt_eval_count").and_then(Value::as_u64));
            let embeddings = val["embeddings"]
                .as_array()
                .ok_or_else(|| fail(usage.clone()))?
                .iter()
                .map(super::embedding_vector)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| fail(usage.clone()))?;
            super::validate_embeddings(&embeddings, Some(req.inputs.len()), req.dimensions)
                .map_err(|_| fail(usage.clone()))?;
            Ok({
                let mut resp = EmbeddingResponse::default();
                resp.dimensions = embeddings[0].len() as u32;
                resp.embeddings = embeddings;
                resp.usage = usage;
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "ollama_native".into();
                    meta.resolved_model = req.model;
                    meta.provider_request_id = req_id;
                    meta.total_latency_ms = started.elapsed().as_millis() as u64;
                    meta.attempt_count = 1;
                    meta
                };
                resp
            })
        })
    }
}

impl OllamaLifecycle {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

forward_raw_transport!(OllamaLifecycle);

/// What to send for a reasoning effort, given the settings an LM Studio model lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningPick {
    /// The list says nothing that changes what the adapter would send.
    Unchanged,
    /// Send this setting. `exact` is false when the model has no setting for the effort asked
    /// for and this is the nearest one.
    Send { level: &'static str, exact: bool },
    /// The model lists only `on` and `off`: send no effort, so its own default applies.
    ModelDefault,
}

/// Chooses the setting for `effort` from the ones `levels` lists (`off`, `on`, `low`, `medium`,
/// `high`, `xhigh`). `Minimal` is the lowest setting the model has and `Max` the highest. For
/// an effort the model lacks, the nearest setting is used, and the higher one when two are
/// equally near. A model that lists only `on` and `off` gets no effort.
pub(crate) fn pick_lmstudio_reasoning(effort: ReasoningEffort, levels: &[String]) -> ReasoningPick {
    const LADDER: [&str; 4] = ["low", "medium", "high", "xhigh"];
    if levels.is_empty() {
        return ReasoningPick::Unchanged;
    }
    let has = |name: &str| levels.iter().any(|l| l == name);
    let target = match effort {
        ReasoningEffort::None => {
            return if has("off") {
                ReasoningPick::Send {
                    level: "off",
                    exact: true,
                }
            } else {
                ReasoningPick::Unchanged
            };
        }
        ReasoningEffort::Minimal | ReasoningEffort::Low => 0,
        ReasoningEffort::Medium => 1,
        ReasoningEffort::High => 2,
        ReasoningEffort::XHigh | ReasoningEffort::Max => 3,
        // A newer effort level is left to the adapter.
        _ => return ReasoningPick::Unchanged,
    };
    let present: Vec<usize> = (0..LADDER.len()).filter(|i| has(LADDER[*i])).collect();
    let (Some(&lowest), Some(&highest)) = (present.first(), present.last()) else {
        return if has("on") {
            ReasoningPick::ModelDefault
        } else {
            ReasoningPick::Unchanged
        };
    };
    let (rank, exact) = match effort {
        ReasoningEffort::Minimal => (lowest, true),
        ReasoningEffort::Max => (highest, true),
        _ if present.contains(&target) => (target, true),
        // The distance picks the nearest; a tie goes to the higher setting.
        _ => (
            *present
                .iter()
                .min_by_key(|r| (r.abs_diff(target), usize::MAX - **r))
                .unwrap_or(&target),
            false,
        ),
    };
    ReasoningPick::Send {
        level: LADDER[rank],
        exact,
    }
}

/// LM Studio native adapter (`/api/v1/models`, `/api/v1/models/load`, `/api/v1/models/unload`,
/// `/api/v1/models/download`, `/api/v1/models/download/status/:job_id`, and `/api/v1/chat`).
#[derive(Clone)]
pub struct LmStudioLifecycle {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
}

impl LmStudioLifecycle {
    /// Builds the adapter for an LM Studio server at `base_url` (for example `http://127.0.0.1:1234`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer` (usually a no-auth signer limited to loopback hosts);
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
        }
    }

    pub(crate) fn parse_models_response(
        json_bytes: &[u8],
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        let val: Value = serde_json::from_slice(json_bytes).map_err(|err| {
            LlmError::invalid_request(format!("invalid LM Studio /api/v1/models JSON: {err}"))
        })?;

        let arr = val
            .get("models")
            .or_else(|| val.get("data"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                LlmError::invalid_request("LM Studio models response missing `models` array")
            })?;

        let mut out = Vec::with_capacity(arr.len());
        for m in arr {
            let id = m
                .get("key")
                .or_else(|| m.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let quant = m
                .get("quantization")
                .and_then(|q| q.get("name").or(Some(q)))
                .and_then(Value::as_str)
                .map(str::to_string);
            let loaded_instances = m.get("loaded_instances").and_then(Value::as_array);
            let loaded = loaded_instances.is_some_and(|a| !a.is_empty());
            let active_ctx = loaded_instances
                .and_then(|a| a.first())
                .and_then(|inst| inst.get("config"))
                .and_then(|c| c.get("context_length"))
                .and_then(Value::as_u64);

            let reasoning = m.get("capabilities").and_then(|c| c.get("reasoning"));
            let reasoning_levels: Vec<String> = reasoning
                .and_then(|r| r.get("allowed_options"))
                .and_then(Value::as_array)
                .map(|options| {
                    options
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let reasoning_default = reasoning
                .and_then(|r| r.get("default"))
                .and_then(Value::as_str)
                .map(str::to_string);

            out.push({
                let mut instance = LocalModelInstance::default();
                instance.id = id;
                instance.loaded = loaded;
                instance.quantization = quant;
                instance.active_context_window = active_ctx;
                instance.reasoning_levels = reasoning_levels;
                instance.reasoning_default = reasoning_default;
                instance
            });
        }
        Ok(out)
    }

    pub(crate) fn build_chat_request_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        stream: bool,
    ) -> Result<(Value, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let folded = crate::protocols::tool_changes::fold_tool_changes(
            ctx,
            &self.endpoint_id,
            "LM Studio native chat",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        let in_place = crate::protocols::tool_changes::in_place_system_as_user(
            ctx,
            &self.endpoint_id,
            "LM Studio native chat",
            req,
            &mut warnings,
        )?;
        let req = in_place.as_ref().unwrap_or(req);
        crate::protocols::drop_builtin_tools(
            ctx,
            req,
            &self.endpoint_id,
            "LM Studio native /api/v1/chat",
            &mut warnings,
        )?;
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "LM Studio native /api/v1/chat",
            &mut warnings,
        )?;
        crate::protocols::drop_provider_betas(
            ctx,
            req,
            &self.endpoint_id,
            "LM Studio native /api/v1/chat",
            &mut warnings,
        )?;
        for msg in &req.messages {
            for block in &msg.content {
                if let ContentBlock::Opaque { provider, item } = block {
                    crate::protocols::replay_opaque("lmstudio", provider, item, &mut warnings);
                }
            }
        }

        if !req.tools.is_empty() {
            if ctx.degradation == DegradationPolicy::Strict {
                return Err(LlmError::unsupported(
                    "tools on LM Studio native /api/v1/chat (use OpenAI-compatible or Anthropic-compatible LM Studio endpoint)",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(
                "LM Studio native /api/v1/chat does not support client tool definitions; omitting tools"
                    .into(),
            );
        }

        if matches!(req.response_format, Some(ResponseFormat::JsonSchema { .. })) {
            if ctx.degradation == DegradationPolicy::Strict {
                return Err(LlmError::unsupported(
                    "json_schema on LM Studio native /api/v1/chat (use OpenAI-compatible LM Studio endpoint)",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(
                "LM Studio native /api/v1/chat does not support native json_schema; omitting response_format"
                    .into(),
            );
        }

        let mut system_parts: Vec<String> = Vec::new();
        let mut non_system: Vec<&Message> = Vec::new();
        for msg in &req.messages {
            match msg.role {
                Role::System | Role::Developer => {
                    for block in &msg.content {
                        if let ContentBlock::Text { text, .. } = block
                            && !text.is_empty()
                        {
                            system_parts.push(text.clone());
                        }
                    }
                }
                _ => non_system.push(msg),
            }
        }

        let selected_msgs: &[&Message] = if req.previous_response_id.is_some() {
            if let Some((last, _)) = non_system.split_last() {
                std::slice::from_ref(last)
            } else {
                &[]
            }
        } else {
            &non_system
        };

        let input_value = if selected_msgs.is_empty() {
            Value::String(String::new())
        } else if selected_msgs.len() == 1 {
            encode_lmstudio_single_message(selected_msgs[0], &mut warnings)
        } else {
            // LM Studio's native /api/v1/chat takes one `input` (a string or typed parts), not a
            // role-tagged history; multi-turn state lives server-side behind
            // `previous_response_id`. Without one, earlier turns are flattened into labelled text.
            warnings.push(
                "LM Studio native /api/v1/chat has no structured message history; flattened earlier turns into one input string (use previous_response_id or the OpenAI-compatible endpoint to keep roles)"
                    .into(),
            );
            let mut turns = Vec::with_capacity(selected_msgs.len());
            for msg in selected_msgs {
                let text = extract_message_text(msg);
                let label = match msg.role {
                    Role::User => "User",
                    Role::Assistant => "Assistant",
                    Role::Tool => "Tool",
                    Role::System | Role::Developer => "System",
                    _ => {
                        return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                    }
                };
                if !text.is_empty() {
                    turns.push(format!("{label}: {text}"));
                }
            }
            Value::String(turns.join("\n"))
        };

        let mut body = Map::new();
        body.insert("model".into(), Value::String(req.model.clone()));
        body.insert("input".into(), input_value);

        let system_prompt = system_parts.join("\n\n");
        if !system_prompt.is_empty() {
            body.insert("system_prompt".into(), Value::String(system_prompt));
        }
        if let Some(prev_id) = &req.previous_response_id {
            body.insert(
                "previous_response_id".into(),
                Value::String(prev_id.clone()),
            );
        }
        if let Some(temp) = req.temperature {
            body.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = req.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(max_tok) = req.max_output_tokens {
            body.insert("max_output_tokens".into(), json!(max_tok));
        }

        if let Some(raw_reasoning) = req.extra_params.get("reasoning") {
            body.insert("reasoning".into(), raw_reasoning.clone());
        } else if let Some(reasoning) = &req.reasoning
            && let Some(eff) = reasoning.effort
        {
            // LM Studio takes `off`, `low`, `medium`, `high` or `on`
            // (<https://lmstudio.ai/docs/developer/rest/chat>). `Minimal` and `Max` are the
            // lowest and highest level; `xhigh` has no equivalent.
            let setting = match eff {
                ReasoningEffort::None => Some("off"),
                ReasoningEffort::Minimal | ReasoningEffort::Low => Some("low"),
                ReasoningEffort::Medium => Some("medium"),
                ReasoningEffort::High | ReasoningEffort::Max => Some("high"),
                ReasoningEffort::XHigh => {
                    if matches!(ctx.degradation, DegradationPolicy::Strict) {
                        return Err(LlmError::unsupported(
                            "reasoning effort `xhigh`",
                            self.endpoint_id.clone(),
                            req.model.clone(),
                        ));
                    }
                    warnings.push("LM Studio has no `xhigh` reasoning level; sent `high`".into());
                    Some("high")
                }
                // A newer effort level is left to the runtime default.
                _ => None,
            };
            if let Some(setting) = setting {
                body.insert("reasoning".into(), Value::String(setting.into()));
            }
        }

        let mut integrations: Vec<Value> = Vec::with_capacity(req.mcp_servers.len());
        for server in &req.mcp_servers {
            let mut entry = json!({
                "type": "ephemeral_mcp",
                "server_label": server.server_label,
                "server_url": server.server_url,
            });
            if !server.allowed_tools.is_empty() {
                entry["allowed_tools"] = json!(server.allowed_tools);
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
                entry["headers"] = Value::Object(hdrs);
            }
            integrations.push(entry);
        }
        if let Some(Value::Array(extra_int)) = req.extra_params.get("integrations") {
            integrations.extend(extra_int.iter().cloned());
        }
        if !integrations.is_empty() {
            body.insert("integrations".into(), Value::Array(integrations));
        }

        if stream {
            body.insert("stream".into(), Value::Bool(true));
        }

        for (k, v) in &req.extra_params {
            super::validate_extra(k)?;
            if !body.contains_key(k) {
                body.insert(k.clone(), v.clone());
            }
        }

        Ok((Value::Object(body), warnings))
    }

    pub(crate) fn parse_chat_response(
        &self,
        body: &[u8],
        fallback_model: &str,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid LM Studio /api/v1/chat JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(fallback_model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;

        let resolved_model = val
            .get("model_instance_id")
            .and_then(Value::as_str)
            .unwrap_or(fallback_model)
            .to_string();
        let provider_response_id = val
            .get("response_id")
            .and_then(Value::as_str)
            .map(str::to_string);

        let mut blocks = Vec::new();
        if let Some(output) = val.get("output").and_then(Value::as_array) {
            for (idx, item) in output.iter().enumerate() {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                match item_type {
                    "reasoning" => {
                        let content = item.get("content").and_then(Value::as_str).unwrap_or("");
                        if !content.is_empty() {
                            blocks.push(ContentBlock::Reasoning(ReasoningBlock::text(content)));
                        }
                    }
                    "message" => {
                        let content = item.get("content").and_then(Value::as_str).unwrap_or("");
                        if !content.is_empty() {
                            blocks.push(ContentBlock::text(content));
                        }
                    }
                    "tool_call" => {
                        let name = item
                            .get("tool")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let id = item
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("mcp_call_{idx}"));
                        let server_label = item
                            .get("provider_info")
                            .and_then(|p| p.get("server_label"))
                            .and_then(Value::as_str);
                        let input = match item.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        blocks.push(ContentBlock::ToolUse {
                            id: id.clone(),
                            name,
                            input,
                            provider_item_id: server_label.map(|s| format!("mcp:{s}")),
                            extra: Default::default(),
                        });
                        if let Some(tool_out) = item.get("output").filter(|v| !v.is_null()) {
                            let content = match tool_out {
                                Value::String(s) => {
                                    vec![ToolResultContent::Text { text: s.clone() }]
                                }
                                Value::Object(_) | Value::Array(_) => {
                                    vec![ToolResultContent::Json {
                                        value: tool_out.clone(),
                                    }]
                                }
                                other => vec![ToolResultContent::Text {
                                    text: other.to_string(),
                                }],
                            };
                            blocks.push(ContentBlock::ToolResult {
                                extra: Default::default(),
                                tool_use_id: id,
                                content,
                                is_error: false,
                                cache_control: None,
                            });
                        }
                    }
                    "invalid_tool_call" => {
                        let err_text = item
                            .get("reason")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| item.to_string());
                        blocks.push(ContentBlock::ToolResult {
                            extra: Default::default(),
                            tool_use_id: format!("mcp_invalid_{idx}"),
                            content: vec![ToolResultContent::Text { text: err_text }],
                            is_error: true,
                            cache_control: None,
                        });
                    }
                    _ => {}
                }
            }
        }

        let (usage, ttft_ms) = val
            .get("stats")
            .map(parse_lmstudio_stats)
            .unwrap_or_default();

        Ok({
            let mut resp = ChatResponse::new(
                Message::new(Role::Assistant, blocks),
                lmstudio_finish_reason(&val),
            );
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "lmstudio_native".into();
                meta.resolved_model = resolved_model;
                meta.provider_request_id = provider_request_id;
                meta.provider_response_id = provider_response_id;
                meta.ttft_ms = ttft_ms;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta
            };
            resp.raw = Some(val);
            resp
        })
    }

    /// Triggers a model download on the local LM Studio instance via `POST /api/v1/models/download`.
    pub async fn download_model(&self, ctx: &CallContext, model: &str) -> Result<Value, LlmError> {
        let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/models/download")?;
        let body_bytes = serde_json::to_vec(&json!({ "model": model })).unwrap_or_default();
        let (_, _, bytes) = self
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
        serde_json::from_slice(&bytes).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid LM Studio /api/v1/models/download JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string()),
            ),
        })
    }

    /// Queries a model download job status via `GET /api/v1/models/download/status/:job_id`.
    pub async fn download_status(
        &self,
        ctx: &CallContext,
        job_id: &str,
    ) -> Result<Value, LlmError> {
        let encoded = percent_encode_path_segment(job_id);
        let path = format!("/api/v1/models/download/status/{encoded}");
        let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
        let (_, _, bytes) = self
            .transport
            .send_json(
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
        serde_json::from_slice(&bytes).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid LM Studio download status JSON: {err}"),
            provenance: Box::new(ErrorProvenance::for_endpoint(self.endpoint_id.clone())),
        })
    }

    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

fn extract_message_text(msg: &Message) -> String {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } if !text.is_empty() => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn encode_lmstudio_single_message(msg: &Message, warnings: &mut Vec<String>) -> Value {
    let has_media = msg
        .content
        .iter()
        .any(|b| matches!(b, ContentBlock::Media { .. }));
    if !has_media {
        return Value::String(extract_message_text(msg));
    }

    let mut parts: Vec<Value> = Vec::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text, .. } => {
                if !text.is_empty() {
                    parts.push(json!({ "type": "text", "content": text }));
                }
            }
            ContentBlock::Media { source, .. } => match source {
                MediaSource::Bytes { mime_type, data } => {
                    parts.push(json!({
                        "type": "image",
                        "data_url": crate::protocols::data_url(mime_type, data),
                    }));
                }
                MediaSource::Url { url, .. } => {
                    parts.push(json!({
                        "type": "image",
                        "data_url": url,
                    }));
                }
                MediaSource::ProviderFileRef { .. } => {
                    warnings.push(
                        "LM Studio native /api/v1/chat ignores ProviderFileRef media blocks".into(),
                    );
                }
                _ => warnings.push(
                    "LM Studio native /api/v1/chat ignores media of an unknown source kind".into(),
                ),
            },
            _ => {}
        }
    }
    Value::Array(parts)
}

pub(crate) fn parse_lmstudio_stats(stats: &Value) -> (Usage, Option<u64>) {
    let input_tokens = stats
        .get("input_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = stats
        .get("total_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = stats.get("reasoning_output_tokens").and_then(Value::as_u64);
    let ttft_ms = stats
        .get("time_to_first_token_seconds")
        .and_then(Value::as_f64)
        .map(|s| (s * 1000.0).round().max(0.0) as u64);

    let mut usage = Usage::default();
    usage.mark_counts(
        stats.get("input_tokens").is_some_and(Value::is_u64),
        stats.get("total_output_tokens").is_some_and(Value::is_u64),
    );
    usage.input_tokens = input_tokens;
    usage.output_tokens = output_tokens;
    usage.reasoning_tokens = reasoning_tokens;
    (usage, ttft_ms)
}

/// Finish reason from an LM Studio response or `chat.end` result. The v1 API documents no stop
/// reason; when one is present (`stop_reason` or `stats.stop_reason`, as in the v0 API) it is
/// mapped, otherwise the reason is `Unknown` rather than an assumed `Stop`.
fn lmstudio_finish_reason(result: &Value) -> FinishReason {
    let reason = result
        .get("stop_reason")
        .or_else(|| result.get("stats").and_then(|s| s.get("stop_reason")))
        .and_then(Value::as_str);
    match reason {
        Some("eosFound" | "stopStringFound") => FinishReason::Stop,
        Some("maxPredictedTokensReached" | "contextLengthReached") => FinishReason::Length,
        Some("toolCalls") => FinishReason::ToolCalls,
        Some("userStopped") => FinishReason::Cancelled,
        Some("failed") => FinishReason::Error,
        _ => FinishReason::Unknown,
    }
}

/// Incremental SSE decoder for LM Studio native `POST /api/v1/chat` (`stream: true`).
pub(crate) struct LmStudioStreamDecoder {
    meta: StreamMeta,
    usage: Usage,
    next_block: usize,
    reasoning_block: Option<usize>,
    text_block: Option<usize>,
    active_tool_block: Option<usize>,
    tool_call_seq: usize,
    parser: SseParser,
}

impl LmStudioStreamDecoder {
    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            meta: StreamMeta::new(
                "lmstudio_native",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            usage: Usage::default(),
            next_block: 0,
            reasoning_block: None,
            text_block: None,
            active_tool_block: None,
            tool_call_seq: 0,
            parser: SseParser::new(),
        }
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        self.decode_frames(frames, &mut out);
        if let Some(err) = parse_err {
            let err = self
                .meta
                .malformed("LM Studio /api/v1/chat SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage)
    }

    /// Ends the stream; without a `chat.end` event the stream was cut off and an error is
    /// returned instead of `MessageEnd`.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut out = Vec::new();
        self.decode_frames(tail.into_iter().collect(), &mut out);
        if !self.meta.is_finished() {
            let err = self.meta.truncated("`chat.end`", &self.usage);
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn ensure_started(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        self.meta.ensure_started(out);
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
            let val: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(err) => {
                    let err = self.meta.malformed("LM Studio /api/v1/chat SSE JSON", err);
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
                "chat.start" => {
                    if let Some(m) = val.get("model_instance_id").and_then(Value::as_str) {
                        self.meta.model = m.to_string();
                    }
                    self.ensure_started(out);
                }
                "reasoning.delta" => {
                    if let Some(content) = val.get("content").and_then(Value::as_str)
                        && !content.is_empty()
                    {
                        self.ensure_started(out);
                        self.meta.mark_first_token();
                        let idx = *self.reasoning_block.get_or_insert_with(|| {
                            let i = self.next_block;
                            self.next_block += 1;
                            i
                        });
                        out.push(Ok(StreamEvent::ReasoningDelta {
                            block_index: idx,
                            text_delta: Some(content.to_string()),
                            summary_delta: None,
                            summary_index: 0,
                        }));
                    }
                }
                "message.delta" => {
                    if let Some(content) = val.get("content").and_then(Value::as_str)
                        && !content.is_empty()
                    {
                        self.ensure_started(out);
                        self.meta.mark_first_token();
                        let idx = *self.text_block.get_or_insert_with(|| {
                            let i = self.next_block;
                            self.next_block += 1;
                            i
                        });
                        out.push(Ok(StreamEvent::TextDelta {
                            block_index: idx,
                            text: content.to_string(),
                            logprob: None,
                        }));
                    }
                }
                "chat.end" => {
                    let result = val.get("result").unwrap_or(&val);
                    if let Some(m) = result.get("model_instance_id").and_then(Value::as_str) {
                        self.meta.model = m.to_string();
                    }
                    if let Some(resp_id) = result.get("response_id").and_then(Value::as_str) {
                        self.meta.provider_response_id = Some(resp_id.to_string());
                    }
                    let (usage, ttft_ms) = result
                        .get("stats")
                        .map(parse_lmstudio_stats)
                        .unwrap_or_default();
                    self.usage = usage;
                    if let Some(ms) = ttft_ms {
                        self.meta.set_ttft_ms(ms);
                    }
                    self.ensure_started(out);
                    out.push(Ok(StreamEvent::UsageUpdate {
                        usage: self.usage.clone(),
                    }));
                    if let Some(block_index) = self.active_tool_block.take() {
                        out.push(Ok(StreamEvent::ToolUseEnd { block_index }));
                    }
                    self.meta
                        .end(lmstudio_finish_reason(result), self.usage.clone(), out);
                }
                "tool_call.start" => {
                    self.ensure_started(out);
                    self.meta.mark_first_token();
                    let idx = self.next_block;
                    self.next_block += 1;
                    self.tool_call_seq += 1;
                    let id = val
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("mcp_call_{}", self.tool_call_seq));
                    let name = val
                        .get("tool")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let server_label = val
                        .get("provider_info")
                        .and_then(|p| p.get("server_label"))
                        .and_then(Value::as_str);
                    self.active_tool_block = Some(idx);
                    out.push(Ok(StreamEvent::ToolUseStart {
                        block_index: idx,
                        id,
                        name,
                        provider_item_id: server_label.map(|s| format!("mcp:{s}")),
                    }));
                }
                "tool_call.arguments" => {
                    if let Some(block_index) = self.active_tool_block {
                        let partial_json = match val.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => String::new(),
                        };
                        if !partial_json.is_empty() {
                            out.push(Ok(StreamEvent::ToolUseInputDelta {
                                block_index,
                                partial_json,
                            }));
                        }
                    }
                }
                "tool_call.success" | "tool_call.failure" => {
                    if let Some(block_index) = self.active_tool_block.take() {
                        out.push(Ok(StreamEvent::ToolUseEnd { block_index }));
                    }
                }
                "error" => {
                    let err = self.meta.stream_error(val.get("error").unwrap_or(&val));
                    self.meta.fail(err, out);
                }
                _ => {
                    // Ignore prompt_processing.*, reasoning.start/end, message.start/end.
                }
            }
        }
    }
}

impl ChatModel for LmStudioLifecycle {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some({
            let mut caps = ModelCapabilities::default();
            caps.streaming = CapabilityLevel::Native;
            caps.reasoning = CapabilityLevel::Native;
            caps.vision = CapabilityLevel::Native;
            caps.local = true;
            caps.zdr = true;
            caps
        })
    }

    fn chat<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (body, warnings) = self.build_chat_request_body(ctx, &req, false)?;
            let body_bytes = json_body(&body, "LM Studio /api/v1/chat request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/chat")?;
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
            self.parse_chat_response(
                &resp_bytes,
                &req.model,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
        })
    }

    fn chat_stream<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move {
            let (body, warnings) = self.build_chat_request_body(ctx, &req, true)?;
            let body_bytes = json_body(&body, "LM Studio /api/v1/chat stream request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/chat")?;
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
            let mut decoder = LmStudioStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                req_id,
                warnings,
            );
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

forward_raw_transport!(LmStudioLifecycle);

impl ModelLifecycle for LmStudioLifecycle {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/models")?;
            let (_, _, bytes) = self
                .transport
                .send_json(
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
            Self::parse_models_response(&bytes)
        })
    }

    fn load_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/models/load")?;
            let mut body = json!({ "model": model });
            if let Some(ctx_len) = context_window {
                body["context_length"] = json!(ctx_len);
            }
            let bytes = serde_json::to_vec(&body).unwrap_or_default();
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(model),
                    &url,
                    Method::POST,
                    &[],
                    Some(bytes),
                )
                .await?;
            Ok(())
        })
    }

    fn unload_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/api/v1/models/unload")?;
            let bytes = serde_json::to_vec(&json!({ "instance_id": model })).unwrap_or_default();
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    Some(model),
                    &url,
                    Method::POST,
                    &[],
                    Some(bytes),
                )
                .await?;
            Ok(())
        })
    }
}

/// llama.cpp server native lifecycle (`/props` + `/slots` queue depth & context length).
#[derive(Clone)]
pub struct LlamaCppLifecycle {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
}

impl LlamaCppLifecycle {
    /// Builds the adapter for a llama.cpp `llama-server` at `base_url` (for example `http://127.0.0.1:8080`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer` (usually a no-auth signer limited to loopback hosts);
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
        }
    }

    pub(crate) fn parse_props_and_slots(
        props_json: &[u8],
        slots_json: &[u8],
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        let props: Value = serde_json::from_slice(props_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid llama.cpp /props JSON: {err}"))
        })?;
        let slots: Value = serde_json::from_slice(slots_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid llama.cpp /slots JSON: {err}"))
        })?;

        let id = props
            .get("model_alias")
            .or_else(|| props.get("model_path"))
            .and_then(Value::as_str)
            .unwrap_or("llama.cpp")
            .to_string();
        let active_ctx = props
            .get("default_generation_settings")
            .and_then(|d| d.get("n_ctx"))
            .and_then(Value::as_u64);
        let busy_slots = Self::parse_busy_slots_value(&slots);

        Ok(vec![{
            let mut instance = LocalModelInstance::default();
            instance.id = id;
            instance.loaded = true;
            instance.active_context_window = active_ctx;
            instance.queue_depth = Some(busy_slots);
            instance
        }])
    }

    fn parse_busy_slots_value(slots: &Value) -> u32 {
        slots
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter(|s| {
                        s.get("is_processing")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    })
                    .count() as u32
            })
            .unwrap_or(0)
    }

    fn parse_busy_slots(slots_json: &[u8]) -> u32 {
        serde_json::from_slice::<Value>(slots_json)
            .ok()
            .map(|v| Self::parse_busy_slots_value(&v))
            .unwrap_or(0)
    }

    /// Parses llama.cpp `/v1/models` when `/props` is unavailable. llama.cpp reports the
    /// model's training context as `meta.n_ctx_train` (`meta` is `null` while a model
    /// loads); the context the server runs with is only in `/props`, so the training context
    /// stands in for it here.
    fn parse_models_fallback(
        models_json: &[u8],
        slots_json: &[u8],
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        let val: Value = serde_json::from_slice(models_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid llama.cpp /v1/models JSON: {err}"))
        })?;
        let arr = val.get("data").and_then(Value::as_array).ok_or_else(|| {
            LlmError::invalid_request("llama.cpp /v1/models missing `data` array")
        })?;
        let busy_slots = Self::parse_busy_slots(slots_json);
        let mut out = Vec::with_capacity(arr.len());
        for m in arr {
            let Some(id) = m
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            out.push({
                let mut instance = LocalModelInstance::default();
                instance.id = id.to_string();
                instance.loaded = true;
                instance.active_context_window = m
                    .pointer("/meta/n_ctx")
                    .or_else(|| m.pointer("/meta/n_ctx_train"))
                    .and_then(Value::as_u64);
                instance.queue_depth = Some(busy_slots);
                instance
            });
        }
        Ok(out)
    }

    /// Parses the router's `GET /models` (llama-server started with `--models-*`), whose
    /// entries carry `status.value` (`loaded`, `loading`, `unloaded`, `sleeping`,
    /// `downloading`, ...). Returns `None` for a single-model server, whose entries have no
    /// status.
    pub(crate) fn parse_router_models(
        models_json: &[u8],
    ) -> Option<Vec<(LocalModelInstance, bool)>> {
        let val: Value = serde_json::from_slice(models_json).ok()?;
        let arr = val.get("data")?.as_array()?;
        if !arr
            .iter()
            .any(|m| m.get("status").is_some_and(Value::is_object))
        {
            return None;
        }
        Some(
            arr.iter()
                .filter_map(|m| {
                    let id = m.get("id")?.as_str()?.trim();
                    if id.is_empty() {
                        return None;
                    }
                    let status = m.pointer("/status/value").and_then(Value::as_str);
                    let loaded = status == Some("loaded");
                    let mut instance = LocalModelInstance::default();
                    instance.id = id.to_string();
                    instance.loaded = loaded;
                    Some((instance, loaded))
                })
                .collect(),
        )
    }

    /// `GET path` against the server (with `?model=` for a router's per-model endpoint),
    /// returning the body or `None` on any failure.
    async fn get_optional(
        &self,
        ctx: &CallContext,
        path: &str,
        model: Option<&str>,
    ) -> Option<Vec<u8>> {
        let mut url = HttpTransport::join_endpoint_url(&self.base_url, path).ok()?;
        if let Some(model) = model {
            url = append_query_pair(&url, "model", model).ok()?;
        }
        self.transport
            .send_json(
                ctx,
                self.signer.as_ref(),
                &self.endpoint_id,
                None,
                &url,
                Method::GET,
                &[],
                None,
            )
            .await
            .ok()
            .map(|(_, _, bytes)| bytes.to_vec())
    }

    /// `POST /models/{action}` with `{"model": model}`, which only a router-mode server
    /// serves; a 404 or 405 means the server runs a single model.
    async fn router_action(
        &self,
        ctx: &CallContext,
        model: &str,
        action: &str,
        path: &str,
    ) -> Result<(), LlmError> {
        let url = HttpTransport::join_endpoint_url(&self.base_url, path)?;
        let body = json_body(&json!({ "model": model }), "llama.cpp router request")?;
        let result = self
            .transport
            .send_json(
                ctx,
                self.signer.as_ref(),
                &self.endpoint_id,
                Some(model),
                &url,
                Method::POST,
                &[],
                Some(body),
            )
            .await;
        let bytes = match result {
            Ok((_, _, bytes)) => bytes,
            Err(err)
                if err
                    .provenance()
                    .and_then(|p| p.http_status)
                    .is_some_and(|s| s == 404 || s == 405) =>
            {
                return Err(LlmError::unsupported(
                    format!("llama.cpp {action}_model outside router mode"),
                    self.endpoint_id.clone(),
                    model.to_string(),
                ));
            }
            Err(err) => return Err(err),
        };
        let val: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        if val.get("success").and_then(Value::as_bool) == Some(true) {
            Ok(())
        } else {
            Err(LlmError::invalid_request(format!(
                "llama.cpp router did not {action} `{model}`: {}",
                String::from_utf8_lossy(&bytes)
            )))
        }
    }

    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    pub(crate) fn build_tokenize_request_body(
        &self,
        req: &TokenCountRequest,
    ) -> Result<Value, LlmError> {
        let content = match &req.input {
            TokenCountInput::Text { text } => text.clone(),
            TokenCountInput::Chat(chat_req) => render_chat_as_plain_text(chat_req),
            _ => {
                return Err(unknown_input(
                    "token count input",
                    &self.endpoint_id,
                    &req.model,
                ));
            }
        };
        let mut body = json!({ "content": content });
        if let Some(add_special) = req.add_special_tokens {
            body["add_special"] = Value::Bool(add_special);
        }
        Ok(body)
    }

    pub(crate) fn parse_tokenize_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
    ) -> Result<TokenCountResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid llama.cpp /tokenize JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        let arr = val.get("tokens").and_then(Value::as_array).ok_or_else(|| {
            LlmError::InvalidRequest {
                message: "llama.cpp /tokenize response missing `tokens` array".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            }
        })?;
        let input_tokens = arr.len() as u64;
        let parsed_tokens: Option<Vec<u32>> = arr
            .iter()
            .map(|v| {
                v.as_u64()
                    .or_else(|| v.get("id").and_then(Value::as_u64))
                    .and_then(|n| u32::try_from(n).ok())
            })
            .collect();

        Ok({
            let mut resp = TokenCountResponse::default();
            resp.input_tokens = input_tokens;
            resp.tokens = parsed_tokens;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "llamacpp_native".into();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta
            };
            resp
        })
    }
}

fn render_tool_result_content(content: &[ToolResultContent]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            ToolResultContent::Text { text } => Some(text.clone()),
            ToolResultContent::Json { value } => serde_json::to_string(value).ok(),
            ToolResultContent::Media { .. } | ToolResultContent::Opaque { .. } => None,
            // A newer kind is rendered as its JSON form.
            other => serde_json::to_string(other).ok(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_chat_as_plain_text(req: &ChatRequest) -> String {
    let mut turns = Vec::with_capacity(req.messages.len());
    for msg in &req.messages {
        let mut parts = Vec::new();
        for block in &msg.content {
            match block {
                ContentBlock::Text { text, .. } if !text.is_empty() => {
                    parts.push(text.clone());
                }
                ContentBlock::ToolUse { name, input, .. } => {
                    parts.push(format!("{name}({input})"));
                }
                ContentBlock::ToolResult { content, .. } => {
                    let rendered = render_tool_result_content(content);
                    if !rendered.is_empty() {
                        parts.push(rendered);
                    }
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            turns.push(parts.join("\n"));
        }
    }
    turns.join("\n")
}

impl ModelLifecycle for LlamaCppLifecycle {
    /// In router mode, every model the router knows with its load status, and for loaded
    /// models the context size (`/props?model=`) and busy slots (`/slots?model=`). A
    /// single-model server reports its one model from `/props` and `/slots`, or from
    /// `/v1/models` when `/props` is unavailable.
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move {
            if let Some(models) = self
                .get_optional(ctx, "/models", None)
                .await
                .and_then(|bytes| Self::parse_router_models(&bytes))
            {
                let mut out = Vec::with_capacity(models.len());
                for (mut instance, loaded) in models {
                    if loaded {
                        let model = Some(instance.id.as_str());
                        if let Some(props) = self.get_optional(ctx, "/props", model).await {
                            instance.active_context_window =
                                serde_json::from_slice::<Value>(&props).ok().and_then(|p| {
                                    p.pointer("/default_generation_settings/n_ctx")
                                        .and_then(Value::as_u64)
                                });
                        }
                        if let Some(slots) = self.get_optional(ctx, "/slots", model).await {
                            instance.queue_depth = Some(Self::parse_busy_slots(&slots));
                        }
                    }
                    out.push(instance);
                }
                return Ok(out);
            }
            let slots = self
                .get_optional(ctx, "/slots", None)
                .await
                .unwrap_or_else(|| b"[]".to_vec());
            match self.get_optional(ctx, "/props", None).await {
                Some(props) => Self::parse_props_and_slots(&props, &slots),
                None => {
                    let models_url =
                        HttpTransport::join_endpoint_url(&self.base_url, "/v1/models")?;
                    let (_, _, models_bytes) = self
                        .transport
                        .send_json(
                            ctx,
                            self.signer.as_ref(),
                            &self.endpoint_id,
                            None,
                            &models_url,
                            Method::GET,
                            &[],
                            None,
                        )
                        .await?;
                    Self::parse_models_fallback(&models_bytes, &slots)
                }
            }
        })
    }

    /// Loads `model` through the router's `POST /models/load`. The router starts the model
    /// with its configured arguments, so `context_window` is not applied. Fails with
    /// `UnsupportedCapability` on a single-model server.
    fn load_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
        _context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move { self.router_action(ctx, model, "load", "/models/load").await })
    }

    /// Unloads `model` through the router's `POST /models/unload`, waiting for its process
    /// to exit. Fails with `UnsupportedCapability` on a single-model server.
    fn unload_model<'a>(
        &'a self,
        ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            self.router_action(ctx, model, "unload", "/models/unload?wait=1")
                .await
        })
    }
}

impl TokenCountModel for LlamaCppLifecycle {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let body = self.build_tokenize_request_body(&req)?;
            let body_bytes = json_body(&body, "llama.cpp /tokenize request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/tokenize")?;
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
            self.parse_tokenize_response(
                &req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
            )
        })
    }
}

forward_raw_transport!(LlamaCppLifecycle);

/// vLLM native lifecycle (`/v1/models` + Prometheus `/metrics` running/waiting queue depth).
#[derive(Clone)]
pub struct VllmLifecycle {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
}

impl VllmLifecycle {
    /// Builds the adapter for a vLLM server at `base_url` (for example `http://127.0.0.1:8000`), reported as `endpoint_id` in errors and telemetry.
    ///
    /// Requests are signed by `signer` (usually a no-auth signer limited to loopback hosts);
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
        }
    }

    pub(crate) fn parse_models_and_metrics(
        models_json: &[u8],
        metrics_text: &str,
    ) -> Result<Vec<LocalModelInstance>, LlmError> {
        let val: Value = serde_json::from_slice(models_json).map_err(|err| {
            LlmError::invalid_request(format!("invalid vLLM /v1/models JSON: {err}"))
        })?;

        let queue_depth = parse_vllm_queue_depth(metrics_text);
        let arr = val
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| LlmError::invalid_request("vLLM /v1/models missing `data` array"))?;

        let mut out = Vec::with_capacity(arr.len());
        for m in arr {
            let id = m
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let max_len = m.get("max_model_len").and_then(Value::as_u64);
            out.push({
                let mut instance = LocalModelInstance::default();
                instance.id = id;
                instance.loaded = true;
                instance.active_context_window = max_len;
                instance.queue_depth = Some(queue_depth);
                instance
            });
        }
        Ok(out)
    }

    pub(crate) fn build_tokenize_request_body(
        &self,
        req: &TokenCountRequest,
    ) -> Result<Value, LlmError> {
        let mut body = Map::new();
        if !req.model.is_empty() {
            body.insert("model".into(), Value::String(req.model.clone()));
        }
        match &req.input {
            TokenCountInput::Text { text } => {
                body.insert("prompt".into(), Value::String(text.clone()));
                if let Some(add_special) = req.add_special_tokens {
                    body.insert("add_special_tokens".into(), Value::Bool(add_special));
                }
            }
            TokenCountInput::Chat(chat_req) => {
                let mut msgs = Vec::with_capacity(chat_req.messages.len());
                for msg in &chat_req.messages {
                    match msg.role {
                        Role::System | Role::Developer | Role::User | Role::Assistant => {
                            let role_str = match msg.role {
                                Role::System => "system",
                                Role::Developer => "developer",
                                Role::User => "user",
                                Role::Assistant => "assistant",
                                _ => unreachable!(),
                            };
                            let mut text_parts = Vec::new();
                            let mut tool_calls = Vec::new();
                            let mut deferred_tools = Vec::new();
                            for block in &msg.content {
                                match block {
                                    ContentBlock::Text { text, .. } => {
                                        if !text.is_empty() {
                                            text_parts.push(text.as_str());
                                        }
                                    }
                                    ContentBlock::ToolUse {
                                        id, name, input, ..
                                    } => {
                                        let args = serde_json::to_string(input)
                                            .unwrap_or_else(|_| "{}".into());
                                        tool_calls.push(json!({
                                            "id": id,
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": args,
                                            }
                                        }));
                                    }
                                    ContentBlock::ToolResult {
                                        tool_use_id,
                                        content,
                                        ..
                                    } => {
                                        deferred_tools.push(json!({
                                            "role": "tool",
                                            "tool_call_id": tool_use_id,
                                            "content": render_tool_result_content(content),
                                        }));
                                    }
                                    _ => {}
                                }
                            }
                            if !text_parts.is_empty() || !tool_calls.is_empty() {
                                let mut obj = json!({
                                    "role": role_str,
                                    "content": text_parts.join("\n"),
                                });
                                if !tool_calls.is_empty() {
                                    obj["tool_calls"] = Value::Array(tool_calls);
                                }
                                msgs.push(obj);
                            }
                            msgs.extend(deferred_tools);
                        }
                        Role::Tool => {
                            let mut text_parts = Vec::new();
                            let mut pushed_tool_result = false;
                            for block in &msg.content {
                                match block {
                                    ContentBlock::ToolResult {
                                        tool_use_id,
                                        content,
                                        ..
                                    } => {
                                        pushed_tool_result = true;
                                        msgs.push(json!({
                                            "role": "tool",
                                            "tool_call_id": tool_use_id,
                                            "content": render_tool_result_content(content),
                                        }));
                                    }
                                    ContentBlock::Text { text, .. } if !text.is_empty() => {
                                        text_parts.push(text.as_str());
                                    }
                                    _ => {}
                                }
                            }
                            if !pushed_tool_result && !text_parts.is_empty() {
                                msgs.push(json!({
                                    "role": "tool",
                                    "content": text_parts.join("\n"),
                                }));
                            }
                        }
                        _ => {
                            return Err(unknown_input(
                                "message role",
                                &self.endpoint_id,
                                &req.model,
                            ));
                        }
                    }
                }
                body.insert("messages".into(), Value::Array(msgs));
                if !chat_req.tools.is_empty() {
                    let tools: Vec<Value> = chat_req
                        .tools
                        .iter()
                        .map(|t| {
                            let mut func = json!({
                                "name": t.name,
                                "parameters": t.parameters,
                            });
                            if let Some(desc) = &t.description {
                                func["description"] = Value::String(desc.clone());
                            }
                            json!({
                                "type": "function",
                                "function": func,
                            })
                        })
                        .collect();
                    body.insert("tools".into(), Value::Array(tools));
                }
                body.insert("add_generation_prompt".into(), Value::Bool(true));
                if let Some(add_special) = req.add_special_tokens {
                    body.insert("add_special_tokens".into(), Value::Bool(add_special));
                }
            }
            _ => {
                return Err(unknown_input(
                    "token count input",
                    &self.endpoint_id,
                    &req.model,
                ));
            }
        }
        Ok(Value::Object(body))
    }

    pub(crate) fn parse_tokenize_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
    ) -> Result<TokenCountResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid vLLM /tokenize JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        let tokens: Option<Vec<u32>> =
            val.get("tokens").and_then(Value::as_array).and_then(|arr| {
                arr.iter()
                    .map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                    .collect()
            });
        let input_tokens = val
            .get("count")
            .and_then(Value::as_u64)
            .or_else(|| tokens.as_ref().map(|t| t.len() as u64))
            .ok_or_else(|| LlmError::InvalidRequest {
                message: "vLLM /tokenize response missing `count` and `tokens`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            })?;
        let max_context_window = val.get("max_model_len").and_then(Value::as_u64);

        Ok({
            let mut resp = TokenCountResponse::default();
            resp.input_tokens = input_tokens;
            resp.max_context_window = max_context_window;
            resp.tokens = tokens;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "vllm_native".into();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta
            };
            resp
        })
    }
}

fn parse_vllm_queue_depth(metrics: &str) -> u32 {
    let mut total: f64 = 0.0;
    for line in metrics.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if (trimmed.starts_with("vllm:num_requests_running")
            || trimmed.starts_with("vllm:num_requests_waiting"))
            && let Some(val_str) = trimmed.split_whitespace().last()
            && let Ok(v) = val_str.parse::<f64>()
        {
            total += v;
        }
    }
    total.round().max(0.0) as u32
}

impl ModelLifecycle for VllmLifecycle {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
        Box::pin(async move {
            let models_url = HttpTransport::join_endpoint_url(&self.base_url, "/v1/models")?;
            let metrics_url = HttpTransport::join_endpoint_url(&self.base_url, "/metrics")?;
            let (_, _, models_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &models_url,
                    Method::GET,
                    &[],
                    None,
                )
                .await?;
            let metrics_text = match self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &metrics_url,
                    Method::GET,
                    &[],
                    None,
                )
                .await
            {
                Ok((_, _, bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
                Err(_) => String::new(),
            };
            Self::parse_models_and_metrics(&models_bytes, &metrics_text)
        })
    }

    fn load_model<'a>(
        &'a self,
        _ctx: &'a CallContext,
        model: &'a str,
        _context_window: Option<u64>,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            Err(LlmError::unsupported(
                "vLLM dynamic load_model",
                self.endpoint_id.clone(),
                model.to_string(),
            ))
        })
    }

    fn unload_model<'a>(
        &'a self,
        _ctx: &'a CallContext,
        model: &'a str,
    ) -> BoxFuture<'a, Result<(), LlmError>> {
        Box::pin(async move {
            Err(LlmError::unsupported(
                "vLLM dynamic unload_model",
                self.endpoint_id.clone(),
                model.to_string(),
            ))
        })
    }
}

impl TokenCountModel for VllmLifecycle {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let body = self.build_tokenize_request_body(&req)?;
            let body_bytes = json_body(&body, "vLLM /tokenize request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, "/tokenize")?;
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
            self.parse_tokenize_response(
                &req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
            )
        })
    }
}

impl VllmLifecycle {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

forward_raw_transport!(VllmLifecycle);

macro_rules! impl_local_model_discovery {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ModelDiscovery for $ty {
                fn list_models<'a>(
                    &'a self,
                    ctx: &'a CallContext,
                ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
                    Box::pin(async move {
                        let instances = ModelLifecycle::list_models(self, ctx).await?;
                        Ok(instances
                            .into_iter()
                            .map(DiscoveredModel::from_local)
                            .collect())
                    })
                }
            }
        )*
    };
}

impl_local_model_discovery!(
    OllamaLifecycle,
    LmStudioLifecycle,
    LlamaCppLifecycle,
    VllmLifecycle,
);

#[cfg(test)]
mod reasoning_pick_tests {
    use super::*;

    fn levels(of: &[&str]) -> Vec<String> {
        of.iter().map(|l| (*l).to_string()).collect()
    }

    fn pick(effort: ReasoningEffort, of: &[&str]) -> ReasoningPick {
        pick_lmstudio_reasoning(effort, &levels(of))
    }

    fn send(level: &'static str, exact: bool) -> ReasoningPick {
        ReasoningPick::Send { level, exact }
    }

    #[test]
    fn a_missing_setting_gets_the_nearest_one_and_ties_go_up() {
        // The list LM Studio gave for qwen/qwen4-35b-a3b.
        let qwen = ["off", "low", "high", "xhigh", "on"];
        assert_eq!(pick(ReasoningEffort::Medium, &qwen), send("high", false));
        assert_eq!(pick(ReasoningEffort::Low, &qwen), send("low", true));
        assert_eq!(pick(ReasoningEffort::High, &qwen), send("high", true));
        assert_eq!(pick(ReasoningEffort::XHigh, &qwen), send("xhigh", true));
        assert_eq!(pick(ReasoningEffort::Max, &qwen), send("xhigh", true));
        assert_eq!(pick(ReasoningEffort::Minimal, &qwen), send("low", true));
        assert_eq!(pick(ReasoningEffort::None, &qwen), send("off", true));
    }

    #[test]
    fn the_highest_setting_stands_in_for_one_above_it() {
        let lmh = ["low", "medium", "high"];
        assert_eq!(pick(ReasoningEffort::XHigh, &lmh), send("high", false));
        assert_eq!(pick(ReasoningEffort::Max, &lmh), send("high", true));
        assert_eq!(pick(ReasoningEffort::Minimal, &lmh), send("low", true));
    }

    #[test]
    fn a_model_with_only_on_and_off_gets_no_effort() {
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ] {
            assert_eq!(pick(effort, &["off", "on"]), ReasoningPick::ModelDefault);
        }
        assert_eq!(
            pick(ReasoningEffort::None, &["off", "on"]),
            send("off", true)
        );
    }

    #[test]
    fn nothing_listed_or_nothing_usable_changes_nothing() {
        assert_eq!(pick(ReasoningEffort::Medium, &[]), ReasoningPick::Unchanged);
        assert_eq!(
            pick(ReasoningEffort::Medium, &["on"]),
            ReasoningPick::ModelDefault
        );
        // A model that always reasons has no `off`: the adapter's own choice stands.
        assert_eq!(
            pick(ReasoningEffort::None, &["low", "high"]),
            ReasoningPick::Unchanged
        );
    }

    #[test]
    fn the_models_reply_lists_its_reasoning_settings() {
        let body = serde_json::json!({"models": [
            {"key": "qwen/qwen4-35b-a3b", "loaded_instances": [],
             "capabilities": {"reasoning": {"allowed_options": ["off", "low", "high", "xhigh", "on"], "default": "high"}}},
            {"key": "plain", "capabilities": {"vision": false}}
        ]});
        let models = LmStudioLifecycle::parse_models_response(body.to_string().as_bytes()).unwrap();
        assert_eq!(
            models[0].reasoning_levels,
            levels(&["off", "low", "high", "xhigh", "on"])
        );
        assert_eq!(models[0].reasoning_default.as_deref(), Some("high"));
        assert!(models[1].reasoning_levels.is_empty());
        assert_eq!(models[1].reasoning_default, None);
    }
}
