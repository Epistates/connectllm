#[cfg(feature = "batch")]
use crate::batch::{BatchRowRules, preflight_batch_submit, staged::Rows};
use crate::protocols::claude::{
    BLOCK_BINDING_BETA, ClaudeRules, apply_block_binding, degrade, downgrade_forced_tool_choice,
    drop_prefill, enforce_claude_sampling, excess_cache_breakpoints, parse_claude_model,
    plan_claude_thinking, strip_thinking_incompatible_sampling,
};
use crate::protocols::{
    MAX_DISCOVERY_PAGES, StreamMeta, append_query_pair, check_discovery_cancelled, json_body,
    unknown_input,
};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::transport::percent_encode_path_segment;
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use connectllm_core::{
    AuthSigner, BlobStager, BoxFuture, BoxStream, CallContext, CapabilityLevel, ChatModel,
    ChatRequest, ChatResponse, Citation, ContentBlock, DegradationPolicy, DiscoveredModel,
    EmbeddingModel, EmbeddingRequest, EmbeddingResponse, EmbeddingTask, ErrorProvenance,
    FinishReason, LlmError, MediaKind, MediaSource, Message, ModelCapabilities, ModelDiscovery,
    OpaqueToken, ReasoningBlock, ReasoningEffort, RerankModel, RerankRequest, RerankResponse,
    RerankResult, ResponseMeta, Role, SecretString, StreamEvent, TokenCountInput, TokenCountModel,
    TokenCountRequest, TokenCountResponse, ToolChoice, Usage, WireProtocol,
};
#[cfg(feature = "batch")]
use connectllm_core::{
    BatchCapabilities, BatchInput, BatchJob, BatchModel, BatchRowOutcome, BatchState,
    BatchSubmitRequest,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

const BEDROCK_API_KEY_ENV: &str = "AWS_BEARER_TOKEN_BEDROCK";

/// Adapter for AWS Bedrock: the Converse API for chat, plus embeddings, token counting,
/// rerank, model discovery and raw pass-through.
///
/// Chat uses `POST /model/{model}/converse` and `/converse-stream` (decoded from the binary AWS
/// EventStream framing) on the runtime host; embeddings use `/model/{model}/invoke`; token
/// counting uses `/model/{model}/count-tokens`; rerank uses `/rerank` on the agent-runtime host;
/// discovery lists foundation models and inference profiles on the control-plane host. With the
/// `batch` feature it also implements model invocation jobs (`/model-invocation-job`), which need
/// [`with_role_arn`](Self::with_role_arn) and, for inline or local-file input, a blob stager.
#[derive(Clone)]
pub struct BedrockConverseAdapter {
    endpoint_id: String,
    region: String,
    runtime_base_url: String,
    control_base_url: String,
    agent_runtime_base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
    #[cfg_attr(not(feature = "batch"), allow(dead_code))]
    role_arn: Option<String>,
    /// Stages batch input and output files; only the `batch` feature reads it.
    #[cfg_attr(not(feature = "batch"), allow(dead_code))]
    stager: Option<Arc<dyn BlobStager>>,
    #[cfg(feature = "batch")]
    batch_zdr: bool,
    #[cfg(feature = "batch")]
    batch_max_records: u64,
    capabilities: BTreeMap<String, ModelCapabilities>,
}

impl BedrockConverseAdapter {
    /// Builds an adapter for Bedrock in `region`, using the public hosts from
    /// [`default_hosts`](Self::default_hosts) over HTTPS.
    ///
    /// Requests are signed by `signer`: a SigV4 signer for IAM credentials, or a bearer signer
    /// holding a Bedrock API key (see [`api_key_from_env`](Self::api_key_from_env)). The
    /// transport rejects any URL whose host the signer's host policy does not allow.
    pub fn new(
        endpoint_id: impl Into<String>,
        region: impl Into<String>,
        transport: HttpTransport,
        signer: Arc<dyn AuthSigner>,
    ) -> Self {
        let region = region.into();
        let [runtime_base_url, control_base_url, agent_runtime_base_url] =
            Self::default_hosts(&region).map(|host| format!("https://{host}"));
        Self {
            endpoint_id: endpoint_id.into(),
            runtime_base_url,
            control_base_url,
            agent_runtime_base_url,
            region,
            transport,
            signer,
            role_arn: None,
            stager: None,
            #[cfg(feature = "batch")]
            batch_zdr: false,
            #[cfg(feature = "batch")]
            batch_max_records: BEDROCK_BATCH_MAX_RECORDS,
            capabilities: BTreeMap::new(),
        }
    }

    pub(crate) fn endpoint_id(&self) -> &str {
        &self.endpoint_id
    }

    pub(crate) fn runtime_base_url(&self) -> &str {
        &self.runtime_base_url
    }

    pub(crate) fn transport(&self) -> &HttpTransport {
        &self.transport
    }

    pub(crate) fn signer(&self) -> &Arc<dyn AuthSigner> {
        &self.signer
    }

    /// The runtime, control-plane and agent-runtime hosts for an AWS region.
    pub fn default_hosts(region: &str) -> [String; 3] {
        [
            format!("bedrock-runtime.{region}.amazonaws.com"),
            format!("bedrock.{region}.amazonaws.com"),
            format!("bedrock-agent-runtime.{region}.amazonaws.com"),
        ]
    }

    /// The Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`, when it is set and not blank.
    pub fn api_key_from_env() -> Option<SecretString> {
        std::env::var(BEDROCK_API_KEY_ENV)
            .ok()
            .filter(|key| !key.trim().is_empty())
            .map(SecretString::from)
    }

    /// Replaces the runtime (`bedrock-runtime`) and control-plane (`bedrock`) base URLs, for
    /// VPC endpoints, FIPS hosts or test servers. The signer's host policy must allow both hosts.
    pub fn with_base_urls(
        mut self,
        runtime_base_url: impl Into<String>,
        control_base_url: impl Into<String>,
    ) -> Self {
        self.runtime_base_url = runtime_base_url.into();
        self.control_base_url = control_base_url.into();
        self
    }

    /// Replaces the agent-runtime (`bedrock-agent-runtime`) base URL that rerank calls. The
    /// signer's host policy must allow its host.
    pub fn with_agent_runtime_base_url(
        mut self,
        agent_runtime_base_url: impl Into<String>,
    ) -> Self {
        self.agent_runtime_base_url = agent_runtime_base_url.into();
        self
    }

    /// Sets the IAM service role ARN that Bedrock assumes to read batch input from and write
    /// batch output to S3.
    ///
    /// Only the `batch` feature reads it; submitting a batch without it fails with
    /// `LlmError::InvalidRequest`.
    pub fn with_role_arn(mut self, role_arn: impl Into<String>) -> Self {
        self.role_arn = Some(role_arn.into());
        self
    }

    /// Sets the stager that uploads inline and local-file batch input to S3.
    ///
    /// Only the `batch` feature reads it. Without a stager, batches must reference input
    /// already in S3; inline or file input fails with
    /// `LlmError::UnsupportedCapability`.
    pub fn with_blob_stager(mut self, stager: Arc<dyn BlobStager>) -> Self {
        self.stager = Some(stager);
        self
    }

    /// Attests that this deployment, including staging and logging, meets the operator's
    /// retention policy for batch processing. Disabled by default.
    #[cfg(feature = "batch")]
    pub fn with_batch_zdr(mut self, enabled: bool) -> Self {
        self.batch_zdr = enabled;
        self
    }

    /// Sets the most records a batch may hold (default 100,000, the AWS default for "Records
    /// per batch inference job"), for accounts whose quota was raised or lowered. Inline
    /// batches over it are rejected before anything is staged.
    #[cfg(feature = "batch")]
    pub fn with_batch_max_records(mut self, max_records: u64) -> Self {
        self.batch_max_records = max_records;
        self
    }

    /// Overrides the capabilities reported for `model`; models without an override get
    /// defaults inferred from the model ID.
    pub fn with_model_capabilities(
        mut self,
        model: impl Into<String>,
        caps: ModelCapabilities,
    ) -> Self {
        self.capabilities.insert(model.into(), caps);
        self
    }

    /// Handles the request settings Converse has no field for: fast mode and inference
    /// geography (inference profiles choose the geography) follow the degradation policy;
    /// soft preferences are noted under `WarnAndDrop`.
    fn note_unmapped_options(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        warnings: &mut Vec<String>,
    ) -> Result<(), LlmError> {
        if req.speed.as_deref().is_some_and(|s| s != "standard") {
            degrade(
                ctx,
                &self.endpoint_id,
                &req.model,
                "speed on Bedrock Converse",
                "Bedrock Converse has no speed setting (see `performanceConfig` for latency-optimized inference); dropped",
                warnings,
            )?;
        }
        if req.inference_geo.is_some() {
            degrade(
                ctx,
                &self.endpoint_id,
                &req.model,
                "inference_geo on Bedrock Converse",
                "Bedrock Converse takes the inference geography from the inference profile (`us.`, `eu.`, `global.` …); dropped inference_geo",
                warnings,
            )?;
        }
        if matches!(ctx.degradation, DegradationPolicy::WarnAndDrop) {
            for (set, what) in [
                (
                    req.parallel_tool_calls == Some(false),
                    "parallel_tool_calls",
                ),
                (req.safety_identifier.is_some(), "safety_identifier"),
                (req.verbosity.is_some(), "verbosity"),
                (req.store.is_some(), "store"),
            ] {
                if set {
                    warnings.push(format!("Bedrock Converse has no {what} setting; dropped"));
                }
            }
        }
        Ok(())
    }

    /// The model id to invoke on demand. A bare id of a Claude model Bedrock serves only
    /// through an inference profile is mapped to the geographic profile for this Region
    /// (`us.`, `eu.`, `jp.`, …), with a warning, under the degradation policy: `Strict` fails
    /// with [`LlmError::UnsupportedCapability`] naming the profile to use instead. A Region
    /// with no geographic profile for the model fails either way, pointing at `global.`.
    pub(crate) fn on_demand_model_id<'m>(
        &self,
        ctx: &CallContext,
        model: &'m str,
        warnings: &mut Vec<String>,
    ) -> Result<std::borrow::Cow<'m, str>, LlmError> {
        let Some((offered, in_region)) = profile_only_claude(model) else {
            return Ok(model.into());
        };
        if in_region.contains(&self.region.as_str()) {
            return Ok(model.into());
        }
        let Some(geo) = geo_profile_prefix(&self.region, offered) else {
            return Err(LlmError::unsupported(
                format!(
                    "on-demand `{model}` in {} without an inference profile (use `global.{model}` or an inference profile ARN)",
                    self.region
                ),
                self.endpoint_id.clone(),
                model,
            ));
        };
        let profile = format!("{geo}.{model}");
        degrade(
            ctx,
            &self.endpoint_id,
            model,
            format!(
                "on-demand `{model}` without an inference profile (use `{profile}` or `global.{model}`)"
            ),
            format!(
                "Bedrock serves `{model}` on demand only through an inference profile; invoked `{profile}`"
            ),
            warnings,
        )?;
        Ok(profile.into())
    }

    pub(crate) fn build_converse_body(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
    ) -> Result<(Value, Option<String>, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let folded = crate::protocols::tool_changes::fold_tool_changes(
            ctx,
            &self.endpoint_id,
            "AWS Bedrock Converse",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        let in_place = crate::protocols::tool_changes::in_place_system_as_user(
            ctx,
            &self.endpoint_id,
            "AWS Bedrock Converse",
            req,
            &mut warnings,
        )?;
        let req = in_place.as_ref().unwrap_or(req);
        let caps = self.capabilities(&req.model);
        let schema_plan = preflight_response_format(
            WireProtocol::BedrockConverse,
            &self.endpoint_id,
            &req.model,
            caps.as_ref(),
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;
        crate::protocols::drop_builtin_tools(
            ctx,
            req,
            &self.endpoint_id,
            "AWS Bedrock Converse",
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
                "AWS Bedrock Converse does not support remote mcp_servers; omitting mcp_servers"
                    .into(),
            );
        }
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "AWS Bedrock Converse",
            &mut warnings,
        )?;

        let mut system_blocks: Vec<Value> = Vec::new();
        let mut messages: Vec<Value> = Vec::new();
        let mut media = BedrockMediaEncoder {
            degradation: ctx.degradation,
            endpoint_id: &self.endpoint_id,
            model: &req.model,
            documents: 0,
        };

        for msg in &req.messages {
            match msg.role {
                Role::System | Role::Developer => {
                    for block in &msg.content {
                        if let ContentBlock::Text {
                            text,
                            cache_control,
                            ..
                        } = block
                        {
                            system_blocks.push(json!({ "text": text }));
                            if let Some(cc) = cache_control {
                                system_blocks.push(encode_bedrock_cache_point(cc));
                            }
                        }
                    }
                }
                Role::User | Role::Assistant | Role::Tool => {
                    let role = match msg.role {
                        Role::Assistant => "assistant",
                        Role::User | Role::Tool => "user",
                        _ => unreachable!(),
                    };
                    let mut content_blocks: Vec<Value> = Vec::new();
                    for block in &msg.content {
                        match block {
                            ContentBlock::Text {
                                text,
                                cache_control,
                                citations,
                                extra,
                                ..
                            } => {
                                let cited = converse_citations_to_wire(citations);
                                if cited.is_empty() {
                                    content_blocks.push(json!({ "text": text }));
                                } else {
                                    content_blocks.push(json!({
                                        "citationsContent": {
                                            "content": generated_content(text, extra),
                                            "citations": cited,
                                        }
                                    }));
                                }
                                if let Some(cc) = cache_control {
                                    content_blocks.push(encode_bedrock_cache_point(cc));
                                }
                            }
                            ContentBlock::Reasoning(rb) => {
                                let own_signature = rb.signature.as_ref().filter(|sig| {
                                    sig.protocol == "bedrock" || sig.protocol == "anthropic"
                                });
                                match (own_signature, rb.redacted) {
                                    (Some(sig), true) => content_blocks.push(json!({
                                        "reasoningContent": { "redactedContent": sig.value }
                                    })),
                                    // Signed thinking is re-sent even with empty text (Claude
                                    // thinking `display: "omitted"` returns only a signature).
                                    (Some(sig), false) => content_blocks.push(json!({
                                        "reasoningContent": {
                                            "reasoningText": {
                                                "text": rb.text.as_deref().unwrap_or_default(),
                                                "signature": sig.value,
                                            }
                                        }
                                    })),
                                    // Another provider's signed reasoning can't be verified here.
                                    (None, _) if rb.signature.is_some() => {}
                                    (None, _) => {
                                        if let Some(text) = &rb.text {
                                            content_blocks.push(json!({
                                                "reasoningContent": {
                                                    "reasoningText": { "text": text }
                                                }
                                            }));
                                        }
                                    }
                                }
                            }
                            ContentBlock::ToolUse {
                                id, name, input, ..
                            } => {
                                content_blocks.push(json!({
                                    "toolUse": {
                                        "toolUseId": id,
                                        "name": name,
                                        "input": input,
                                    }
                                }));
                            }
                            ContentBlock::ToolResult {
                                extra: _,
                                tool_use_id,
                                is_error,
                                content,
                                cache_control,
                            } => {
                                let mut parts: Vec<Value> = Vec::with_capacity(content.len());
                                for c in content {
                                    match c {
                                        connectllm_core::ToolResultContent::Text { text } => {
                                            parts.push(json!({ "text": text }));
                                        }
                                        connectllm_core::ToolResultContent::Json { value } => {
                                            parts.push(json!({ "json": value }));
                                        }
                                        connectllm_core::ToolResultContent::Media {
                                            extra,
                                            kind,
                                            source,
                                        } => {
                                            if let Some(v) =
                                                media.encode(*kind, source, extra, &mut warnings)?
                                            {
                                                parts.push(v);
                                            }
                                        }
                                        connectllm_core::ToolResultContent::Opaque {
                                            provider,
                                            item,
                                        } => {
                                            if let Some(item) = crate::protocols::replay_opaque(
                                                "bedrock",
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
                                if parts.is_empty() {
                                    parts.push(json!({ "text": "" }));
                                }
                                content_blocks.push(json!({
                                    "toolResult": {
                                        "toolUseId": tool_use_id,
                                        "status": if *is_error { "error" } else { "success" },
                                        "content": parts,
                                    }
                                }));
                                if let Some(cc) = cache_control {
                                    content_blocks.push(encode_bedrock_cache_point(cc));
                                }
                            }
                            ContentBlock::Media {
                                kind,
                                source,
                                cache_control,
                                extra,
                                ..
                            } => {
                                if let Some(encoded) =
                                    media.encode(*kind, source, extra, &mut warnings)?
                                {
                                    content_blocks.push(encoded);
                                    if let Some(cc) = cache_control {
                                        content_blocks.push(encode_bedrock_cache_point(cc));
                                    }
                                }
                            }
                            ContentBlock::Compaction { .. } => {}
                            ContentBlock::Opaque { provider, item } => {
                                if let Some(item) = crate::protocols::replay_opaque(
                                    "bedrock",
                                    provider,
                                    item,
                                    &mut warnings,
                                ) {
                                    content_blocks.push(item.clone());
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
                        role,
                        "content",
                        content_blocks,
                    );
                }
                _ => {
                    return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                }
            }
        }

        let is_nova = req.model.to_ascii_lowercase().contains("nova");
        let claude_rules = (!is_nova && bedrock_may_be_claude(&req.model))
            .then(|| ClaudeRules::for_model_or_legacy(&req.model));
        if let Some(rules) = &claude_rules
            && messages.last().is_some_and(is_converse_prefill)
            && drop_prefill(
                ctx,
                &self.endpoint_id,
                &req.model,
                rules,
                "Bedrock",
                &mut warnings,
            )?
        {
            messages.pop();
        }

        let mut body = Map::new();
        body.insert("messages".into(), Value::Array(messages));
        if !system_blocks.is_empty() {
            body.insert("system".into(), Value::Array(system_blocks.clone()));
        }

        let mut inf_cfg = Map::new();
        if let Some(max_tok) = req.max_output_tokens {
            inf_cfg.insert("maxTokens".into(), json!(max_tok));
        }
        if let Some(temp) = req.temperature {
            inf_cfg.insert("temperature".into(), json!(temp));
        }
        if let Some(top_p) = req.top_p {
            inf_cfg.insert("topP".into(), json!(top_p));
        }
        if !req.stop_sequences.is_empty() {
            inf_cfg.insert("stopSequences".into(), json!(req.stop_sequences));
        }

        let mut tools: Vec<Value> = Vec::with_capacity(req.tools.len() + 1);
        for t in &req.tools {
            let mut spec = json!({
                "name": t.name,
                "inputSchema": { "json": t.parameters },
            });
            if t.strict {
                spec["strict"] = Value::Bool(true);
            }
            if let Some(desc) = &t.description {
                spec["description"] = Value::String(desc.clone());
            }
            tools.push(json!({ "toolSpec": spec }));
            if let Some(cc) = &t.cache_control {
                tools.push(encode_bedrock_cache_point(cc));
            }
        }

        let mut emulated_tool_name = None;
        let mut tool_cfg = Map::new();
        match schema_plan {
            SchemaPlan::EmulatedTool {
                name,
                description,
                schema,
            } => {
                let mut spec = json!({
                    "name": name,
                    "inputSchema": { "json": schema },
                });
                if let Some(desc) = description {
                    spec["description"] = Value::String(desc);
                }
                tools.push(json!({ "toolSpec": spec }));
                tool_cfg.insert("toolChoice".into(), json!({ "tool": { "name": name } }));
                emulated_tool_name = Some(name);
            }
            SchemaPlan::NativeSchema(schema) => {
                if let Some(connectllm_core::ResponseFormat::JsonSchema {
                    name, description, ..
                }) = &req.response_format
                {
                    let mut js = json!({
                        "name": name,
                        "schema": serde_json::to_string(&schema).unwrap_or_else(|_| "{}".into()),
                    });
                    if let Some(desc) = description {
                        js["description"] = Value::String(desc.clone());
                    }
                    body.insert(
                        "outputConfig".into(),
                        json!({
                            "textFormat": {
                                "type": "json_schema",
                                "structure": { "jsonSchema": js }
                            }
                        }),
                    );
                }
            }
            SchemaPlan::PromptHint(schema) => {
                system_blocks.push(json!({
                    "text": crate::schema::prompt_hint(&schema)
                }));
                body.insert("system".into(), Value::Array(system_blocks));
            }
            SchemaPlan::JsonObject | SchemaPlan::NoSchema => {
                if let Some(choice) = &req.tool_choice {
                    let tc = match choice {
                        ToolChoice::Auto => Some(json!({ "auto": {} })),
                        ToolChoice::Required => Some(json!({ "any": {} })),
                        ToolChoice::Named { name } => Some(json!({ "tool": { "name": name } })),
                        ToolChoice::None => {
                            // Converse has no `none` tool choice: withhold the tools instead.
                            // Converse requires `toolConfig` whenever the history holds tool
                            // blocks, so then the tools stay available.
                            let history_uses_tools = req.messages.iter().any(|m| {
                                m.content.iter().any(|b| {
                                    matches!(
                                        b,
                                        ContentBlock::ToolUse { .. }
                                            | ContentBlock::ToolResult { .. }
                                    )
                                })
                            });
                            if !history_uses_tools {
                                tools.clear();
                            } else if !tools.is_empty() {
                                if matches!(ctx.degradation, DegradationPolicy::Strict) {
                                    return Err(LlmError::unsupported(
                                        "tool_choice none with tool history on Bedrock Converse",
                                        self.endpoint_id.clone(),
                                        req.model.clone(),
                                    ));
                                }
                                warnings.push(
                                    "Bedrock Converse has no `none` tool choice and needs the tools while the history holds tool calls; tools left available"
                                        .into(),
                                );
                            }
                            None
                        }
                        _ => {
                            return Err(unknown_input(
                                "tool choice",
                                &self.endpoint_id,
                                &req.model,
                            ));
                        }
                    };
                    if let Some(v) = tc {
                        tool_cfg.insert("toolChoice".into(), v);
                    }
                }
            }
        }
        let forced_choice = |cfg: &Map<String, Value>| {
            cfg.get("toolChoice")
                .is_some_and(|c| c.get("any").is_some() || c.get("tool").is_some())
        };
        if let Some(rules) = &claude_rules
            && forced_choice(&tool_cfg)
            && downgrade_forced_tool_choice(
                ctx,
                &self.endpoint_id,
                &req.model,
                rules,
                "Bedrock",
                &mut warnings,
            )?
        {
            // `strict` keeps the arguments schema-valid once the model chooses the tool.
            if let Some(name) = tool_cfg
                .get("toolChoice")
                .and_then(|c| c.pointer("/tool/name"))
                .and_then(Value::as_str)
                && let Some(spec) = tools
                    .iter_mut()
                    .filter_map(|t| t.get_mut("toolSpec"))
                    .find(|spec| spec.get("name").and_then(Value::as_str) == Some(name))
                && spec.pointer("/inputSchema/json/additionalProperties")
                    == Some(&Value::Bool(false))
            {
                spec["strict"] = Value::Bool(true);
            }
            tool_cfg.insert("toolChoice".into(), json!({ "auto": {} }));
        }
        let forced_tool = forced_choice(&tool_cfg);
        if !tools.is_empty() {
            tool_cfg.insert("tools".into(), Value::Array(tools));
        }
        if !tool_cfg.is_empty() {
            body.insert("toolConfig".into(), Value::Object(tool_cfg));
        }

        if let Some(tier) = &req.service_tier {
            body.insert("serviceTier".into(), json!({ "type": tier }));
        }

        if let Some(rules) = &claude_rules {
            let mut plan = plan_claude_thinking(
                ctx,
                &self.endpoint_id,
                &req.model,
                rules,
                req.reasoning.as_ref(),
                forced_tool,
                req.max_output_tokens,
                "Bedrock",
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
                rules,
                &mut inf_cfg,
                &["temperature", "topP"],
                "Bedrock",
                &mut warnings,
            )?;
            if plan.thinking_on() {
                strip_thinking_incompatible_sampling(
                    &mut inf_cfg,
                    "temperature",
                    "topP",
                    "Bedrock",
                    &mut warnings,
                );
            }
            if let Some(thinking) = plan.thinking {
                let mut fields = json!({ "thinking": thinking });
                // The beta goes in the body here, not in a header.
                if req
                    .reasoning
                    .as_ref()
                    .is_some_and(|r| r.prefix_mismatch_behavior.is_some())
                {
                    fields["anthropic_beta"] = json!([BLOCK_BINDING_BETA]);
                }
                body.insert("additionalModelRequestFields".into(), fields);
            }
            let mut paths = Vec::new();
            if req
                .reasoning
                .as_ref()
                .is_some_and(|r| r.prefix_mismatch_behavior.is_some())
            {
                // Without the path the response leaves out which thinking blocks were dropped.
                paths.push("/input_transformations");
            }
            if !req.stop_sequences.is_empty() {
                // Without the path the response leaves out which stop sequence fired.
                paths.push("/stop_sequence");
            }
            if !paths.is_empty() {
                body.insert("additionalModelResponseFieldPaths".into(), json!(paths));
            }
            if let Some(eff) = plan.effort {
                // Converse takes effort natively, beside any `textFormat`.
                let output = body
                    .entry("outputConfig")
                    .or_insert_with(|| Value::Object(Map::new()));
                output["effort"] = Value::String(eff.into());
            }
            if let Some(max_tokens) = plan.max_tokens {
                inf_cfg.insert("maxTokens".into(), json!(max_tokens));
            }
        } else if let Some(reasoning) = &req.reasoning {
            if is_nova {
                let effort = reasoning.effort.and_then(|eff| match eff {
                    ReasoningEffort::None => None,
                    ReasoningEffort::Minimal | ReasoningEffort::Low => Some("low"),
                    ReasoningEffort::Medium => Some("medium"),
                    ReasoningEffort::High | ReasoningEffort::XHigh | ReasoningEffort::Max => {
                        Some("high")
                    }
                    // A newer effort level is left to the provider default.
                    _ => None,
                });
                if let Some(max_eff) = effort {
                    body.insert(
                        "additionalModelRequestFields".into(),
                        json!({ "reasoningConfig": { "type": "enabled", "maxReasoningEffort": max_eff } }),
                    );
                }
                // Nova 2 at high reasoning effort rejects temperature, topP and maxTokens.
                if effort == Some("high") {
                    for key in ["temperature", "topP", "maxTokens"] {
                        if inf_cfg.contains_key(key) {
                            degrade(
                                ctx,
                                &self.endpoint_id,
                                &req.model,
                                format!("`{key}` with high reasoning effort on {}", req.model),
                                format!(
                                    "Bedrock Nova rejects `{key}` at high reasoning effort; dropped"
                                ),
                                &mut warnings,
                            )?;
                            inf_cfg.remove(key);
                        }
                    }
                }
            } else {
                warnings.push(format!(
                    "Bedrock Converse has no reasoning settings for `{}`; omitted the reasoning config",
                    req.model
                ));
            }
        }
        self.note_unmapped_options(ctx, req, &mut warnings)?;
        if !inf_cfg.is_empty() {
            body.insert("inferenceConfig".into(), Value::Object(inf_cfg));
        }

        for (k, v) in &req.extra_params {
            super::validate_extra(k)?;
            body.insert(k.clone(), v.clone());
        }

        if !req.provider_betas.is_empty() {
            if claude_rules.is_some() {
                let fields = body
                    .entry("additionalModelRequestFields")
                    .or_insert_with(|| Value::Object(Map::new()));
                let mut betas: Vec<String> = fields
                    .get("anthropic_beta")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|b| b.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                for beta in req.provider_betas.iter().flat_map(|b| b.split(',')) {
                    let beta = beta.trim();
                    if !beta.is_empty() && !betas.iter().any(|b| b == beta) {
                        betas.push(beta.to_string());
                    }
                }
                fields["anthropic_beta"] = json!(betas);
            } else {
                crate::protocols::drop_provider_betas(
                    ctx,
                    req,
                    &self.endpoint_id,
                    "AWS Bedrock Converse on a model that is not Claude",
                    &mut warnings,
                )?;
            }
        }

        if claude_rules.is_some() {
            cap_converse_cache_points(
                ctx,
                &self.endpoint_id,
                &req.model,
                &mut body,
                &mut warnings,
            )?;
        }

        Ok((Value::Object(body), emulated_tool_name, warnings))
    }

    pub(crate) fn parse_converse_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        emulated_tool_name: Option<&str>,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid Bedrock Converse JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        self.parse_converse_response_value(
            model,
            val,
            provider_request_id,
            total_latency_ms,
            emulated_tool_name,
            warnings,
        )
    }

    /// [`Self::parse_converse_response`] for a body that is already parsed, such as one row of a batch
    /// result file.
    pub(crate) fn parse_converse_response_value(
        &self,
        model: &str,
        val: Value,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        emulated_tool_name: Option<&str>,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let mut blocks: Vec<ContentBlock> = Vec::new();
        let mut extracted_schema = false;

        if let Some(items) = val
            .get("output")
            .and_then(|o| o.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        {
            for item in items {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    blocks.push(ContentBlock::text(t));
                } else if let Some(cited) = item.get("citationsContent") {
                    blocks.push(citations_content_block(cited));
                } else if let Some(rc) = item.get("reasoningContent") {
                    if let Some(rt) = rc.get("reasoningText") {
                        let text = rt.get("text").and_then(Value::as_str).map(str::to_string);
                        let signature = rt
                            .get("signature")
                            .and_then(Value::as_str)
                            .map(|s| OpaqueToken::new("bedrock", s));
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.text = text;
                            block.signature = signature;
                            block
                        }));
                    } else if let Some(redacted) = rc.get("redactedContent").and_then(Value::as_str)
                    {
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.signature = Some(OpaqueToken::new("bedrock", redacted));
                            block.redacted = true;
                            block
                        }));
                    }
                } else if let Some(tu) = item.get("toolUse") {
                    let id = tu
                        .get("toolUseId")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let name = tu
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let input = tu.get("input").cloned().unwrap_or(Value::Null);
                    if emulated_tool_name.is_some_and(|em| em == name) {
                        extracted_schema = true;
                        let json_text =
                            serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                        blocks.push(ContentBlock::text(json_text));
                    } else {
                        blocks.push(ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            provider_item_id: None,
                            extra: Default::default(),
                        });
                    }
                }
            }
        }

        let finish_reason = if extracted_schema {
            FinishReason::Stop
        } else {
            map_bedrock_stop_reason(val.get("stopReason").and_then(Value::as_str))
        };

        let mut usage = val.get("usage").map(parse_usage).unwrap_or_default();
        usage.service_tier = served_tier(&val);

        Ok({
            let mut resp = ChatResponse::new(Message::new(Role::Assistant, blocks), finish_reason);
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "bedrock_converse".into();
                meta.resolved_model = model.to_string();
                meta.provider_request_id = provider_request_id;
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta.input_transformations =
                    converse_input_transformations(val.get("additionalModelResponseFields"));
                meta.stop_sequence =
                    converse_stop_sequence(val.get("additionalModelResponseFields"));
                meta
            };
            resp.raw = Some(val);
            resp
        })
    }

    #[cfg(feature = "batch")]
    pub(crate) fn build_batch_jsonl_line(custom_id: &str, converse_body: Value) -> String {
        serde_json::to_string(&json!({
            "recordId": custom_id,
            "modelInput": converse_body,
        }))
        .unwrap_or_default()
    }

    #[cfg(feature = "batch")]
    pub(crate) fn build_create_job_body(
        model: &str,
        input_uri: &str,
        output_uri: &str,
        role_arn: &str,
        idempotency_key: &str,
        timeout_hours: Option<u32>,
    ) -> Value {
        let mut body = json!({
            "jobName": format!("connectllm-{}", sanitize_job_name(idempotency_key)),
            "modelId": model,
            // Rows are Converse request bodies; the default, `InvokeModel`, would reject them.
            "modelInvocationType": "Converse",
            "roleArn": role_arn,
            "clientRequestToken": idempotency_key,
            "inputDataConfig": {
                "s3InputDataConfig": { "s3Uri": input_uri }
            },
            "outputDataConfig": {
                "s3OutputDataConfig": { "s3Uri": output_uri }
            },
        });
        if let Some(hours) = timeout_hours {
            body["timeoutDurationInHours"] = json!(hours.clamp(24, 168));
        }
        body
    }

    #[cfg(feature = "batch")]
    pub(crate) fn parse_batch_job_response(&self, bytes: &[u8]) -> Result<BatchJob, LlmError> {
        let val: Value = serde_json::from_slice(bytes).map_err(|err| {
            LlmError::invalid_request(format!("invalid Bedrock batch job JSON: {err}"))
        })?;
        let id = val
            .get("jobArn")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let state = match val.get("status").and_then(Value::as_str) {
            Some("Submitted") | Some("Validating") => BatchState::Validating,
            Some("Scheduled") | Some("InProgress") => BatchState::InProgress,
            Some("PartiallyCompleted") | Some("Completed") => BatchState::Completed,
            Some("Failed") => BatchState::Failed,
            Some("Stopping") => BatchState::Cancelling,
            Some("Stopped") => BatchState::Cancelled,
            Some("Expired") => BatchState::Expired,
            _ => BatchState::InProgress,
        };
        let output_uri = val
            .get("outputDataConfig")
            .and_then(|o| o.get("s3OutputDataConfig"))
            .and_then(|s| s.get("s3Uri"))
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok({
            let mut job = BatchJob::new(id, self.endpoint_id.clone(), state);
            job.output_uri = output_uri;
            job
        })
    }

    #[cfg(feature = "batch")]
    pub(crate) fn parse_batch_output_line(&self, model: &str, line: &str) -> BatchRowOutcome {
        let Ok(mut val) = serde_json::from_str::<Value>(line) else {
            return BatchRowOutcome::failure(
                String::new(),
                format!("invalid Bedrock batch output JSONL line: {line}"),
                connectllm_core::ErrorDisposition::HaltPipeline,
            );
        };
        let custom_id = val
            .get("recordId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if let Some(err) = val.get("error").filter(|e| !e.is_null()) {
            let msg = err
                .get("errorMessage")
                .and_then(Value::as_str)
                .unwrap_or("Bedrock batch row error")
                .to_string();
            // `errorCode` is an HTTP status (`400`) or an exception name.
            let code = err.get("errorCode");
            let disposition = crate::batch::batch_row_disposition(
                code.and_then(|c| {
                    c.as_i64()
                        .or_else(|| c.as_str().and_then(|s| s.trim().parse().ok()))
                }),
                code.and_then(Value::as_str),
            );
            return BatchRowOutcome::failure(custom_id, msg, disposition);
        }
        // The output moves out of the parsed line rather than being serialized and parsed again.
        let output = val
            .get_mut("modelOutput")
            .map(Value::take)
            .unwrap_or_default();
        match self.parse_converse_response_value(model, output, None, 0, None, Vec::new()) {
            Ok(resp) => BatchRowOutcome::success(custom_id, resp),
            Err(err) => BatchRowOutcome::failure(custom_id, err.to_string(), err.disposition()),
        }
    }

    /// GetModelInvocationJob, without the manifest counts `batch_status` adds.
    #[cfg(feature = "batch")]
    async fn job_status(&self, ctx: &CallContext, job_id: &str) -> Result<BatchJob, LlmError> {
        let encoded = percent_encode_path_segment(job_id);
        let path = format!("/model-invocation-job/{encoded}");
        let url = HttpTransport::join_endpoint_url(&self.control_base_url, &path)?;
        let (_, _, resp) = self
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
        self.parse_batch_job_response(&resp)
    }

    /// The `manifest.json.out` in a job's output directory.
    #[cfg(feature = "batch")]
    async fn read_manifest(
        &self,
        ctx: &CallContext,
        stager: &dyn BlobStager,
        output_dir: &str,
    ) -> Result<BedrockBatchManifest, LlmError> {
        let bytes = crate::batch::staged::read_small_object(
            ctx,
            stager,
            &format!("{output_dir}manifest.json.out"),
            1024 * 1024,
        )
        .await?;
        parse_bedrock_batch_manifest(&bytes)
    }
}

/// The AWS default quota for "Records per batch inference job".
#[cfg(feature = "batch")]
const BEDROCK_BATCH_MAX_RECORDS: u64 = 100_000;
/// The AWS default quota for "Batch inference input file size" (1 GB). Inline batches are
/// staged as one file.
#[cfg(feature = "batch")]
const BEDROCK_BATCH_MAX_FILE_BYTES: u64 = 1_000_000_000;
/// The AWS quota for "Minimum number of records per batch inference job".
#[cfg(feature = "batch")]
const BEDROCK_BATCH_MIN_RECORDS: u64 = 100;

/// The job ID in a model invocation job ARN (its last segment), which names the job's
/// directory under the output prefix.
#[cfg(feature = "batch")]
fn bedrock_job_id(job_arn: &str) -> &str {
    job_arn.rsplit('/').next().unwrap_or(job_arn)
}

/// The directory a job writes its output to: `{output prefix}/{job ID}/`. Jobs that share an
/// output prefix each get their own directory, so their rows never mix.
#[cfg(feature = "batch")]
fn bedrock_job_output_dir(output_uri: &str, job_arn: &str) -> String {
    format!(
        "{}/{}/",
        output_uri.trim_end_matches('/'),
        bedrock_job_id(job_arn)
    )
}

/// A job's `manifest.json.out`: record counts written when the job ends.
#[cfg(feature = "batch")]
struct BedrockBatchManifest {
    total: u64,
    processed: u64,
    succeeded: u64,
    errored: u64,
}

#[cfg(feature = "batch")]
fn parse_bedrock_batch_manifest(bytes: &[u8]) -> Result<BedrockBatchManifest, LlmError> {
    let val: Value = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::transient(format!("invalid Bedrock batch manifest JSON: {err}"))
    })?;
    let count = |name: &str| {
        val.get(name)
            .and_then(Value::as_u64)
            .ok_or_else(|| LlmError::transient(format!("Bedrock batch manifest has no `{name}`")))
    };
    let succeeded = count("successRecordCount")?;
    let errored = count("errorRecordCount")?;
    Ok(BedrockBatchManifest {
        total: count("totalRecordCount")?,
        processed: val
            .get("processedRecordCount")
            .and_then(Value::as_u64)
            .unwrap_or(succeeded.saturating_add(errored)),
        succeeded,
        errored,
    })
}

#[cfg(feature = "batch")]
fn sanitize_job_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(40)
        .collect();
    if cleaned.is_empty() {
        "job".into()
    } else {
        cleaned
    }
}

/// Claude models Bedrock serves on demand only through an inference profile, from the model
/// cards in the Bedrock user guide: the bare base name, the geographic profile prefixes
/// offered, and the Regions where the bare id also works in-Region.
const PROFILE_ONLY_CLAUDE: &[(&str, &[&str], &[&str])] = &[
    ("claude-opus-4-7", &["us", "eu", "jp", "au"], &[]),
    ("claude-opus-4-8", &["us", "eu", "jp", "au"], &[]),
    (
        "claude-sonnet-4-6",
        &["us", "eu", "jp", "au"],
        &["eu-west-2"],
    ),
    ("claude-haiku-4-5", &["us", "eu", "jp", "au", "in"], &[]),
    (
        "claude-opus-5",
        &["us", "eu", "au", "in"],
        &["ap-northeast-2"],
    ),
    (
        "claude-sonnet-5",
        &["us", "eu", "au", "in"],
        &["eu-west-2", "ap-northeast-2", "ap-southeast-1"],
    ),
    ("claude-opus-5-5", &["us", "eu", "jp", "au"], &["eu-west-2"]),
    ("claude-sonnet-5-5", &["us", "eu", "jp", "au", "ca"], &[]),
    ("claude-haiku-5-5", &["us", "eu", "jp", "au", "ca"], &[]),
    ("claude-fable-5", &["us"], &[]),
    ("claude-fable-5-1", &["us"], &[]),
    ("claude-fable-5-2", &["us"], &[]),
    ("claude-mythos-5-2", &["us"], &[]),
];

/// The geographic inference profile prefix for calls from `region`, among `offered`.
fn geo_profile_prefix(region: &str, offered: &[&str]) -> Option<&'static str> {
    let geo = match region {
        "us-east-1" | "us-east-2" | "us-west-1" | "us-west-2" => "us",
        // Canadian Regions have their own profile where one is offered, else use `us.`.
        "ca-central-1" | "ca-west-1" if offered.contains(&"ca") => "ca",
        "ca-central-1" | "ca-west-1" => "us",
        "eu-central-1" | "eu-central-2" | "eu-north-1" | "eu-south-1" | "eu-south-2"
        | "eu-west-1" | "eu-west-2" | "eu-west-3" => "eu",
        "ap-northeast-1" | "ap-northeast-3" => "jp",
        "ap-southeast-2" | "ap-southeast-4" => "au",
        "ap-south-1" | "ap-south-2" => "in",
        _ => return None,
    };
    offered.contains(&geo).then_some(geo)
}

/// For a bare `anthropic.claude-*` id of a model Bedrock serves on demand only through an
/// inference profile, called from a Region without in-Region support: the offered profile
/// prefixes and the in-Region exceptions. `None` for anything else (profile ids, ARNs, other
/// models).
fn profile_only_claude(model: &str) -> Option<(&'static [&'static str], &'static [&'static str])> {
    let name = model.strip_prefix("anthropic.")?;
    PROFILE_ONLY_CLAUDE
        .iter()
        .find(|(base, _, _)| {
            name.strip_prefix(base).is_some_and(|rest| {
                // The base name alone, or followed by a date or version (`-20251001-v1:0`).
                rest.is_empty()
                    || rest.starts_with(':')
                    || rest.starts_with("-v")
                    || rest.starts_with("-20")
            })
        })
        .map(|(_, geos, in_region)| (*geos, *in_region))
}

/// Whether a Bedrock model id may name a Claude model, and so takes Anthropic thinking fields.
///
/// Inference-profile ARNs are opaque (`…:application-inference-profile/abc123`), so they get the
/// benefit of the doubt; an unparsed Claude id falls back to the budget form of thinking.
fn bedrock_may_be_claude(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("claude") || lower.contains("anthropic") || lower.starts_with("arn:")
}

/// Whether an encoded Converse message is an assistant prefill: a trailing assistant turn
/// holding only text, reasoning or cache points.
fn is_converse_prefill(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) == Some("assistant")
        && message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().all(|b| {
                    b.get("text").is_some()
                        || b.get("reasoningContent").is_some()
                        || b.get("cachePoint").is_some()
                })
            })
}

/// Keeps at most four `cachePoint` blocks (Claude's limit), dropping the earliest in render
/// order (tools, system, messages), subject to the degradation policy.
fn cap_converse_cache_points(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    body: &mut Map<String, Value>,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    fn arrays(body: &mut Map<String, Value>) -> Vec<&mut Vec<Value>> {
        let (mut tools, mut system, mut messages) = (None, None, None);
        for (key, value) in body.iter_mut() {
            match key.as_str() {
                "toolConfig" => tools = value.get_mut("tools").and_then(Value::as_array_mut),
                "system" => system = value.as_array_mut(),
                "messages" => messages = value.as_array_mut(),
                _ => {}
            }
        }
        let message_contents = messages
            .into_iter()
            .flatten()
            .filter_map(|m| m.get_mut("content").and_then(Value::as_array_mut));
        tools
            .into_iter()
            .chain(system)
            .chain(message_contents)
            .collect()
    }
    let is_point = |v: &Value| v.get("cachePoint").is_some();
    let found = arrays(body)
        .iter()
        .map(|blocks| blocks.iter().filter(|b| is_point(b)).count())
        .sum();
    let mut excess = excess_cache_breakpoints(ctx, endpoint, model, found, "Bedrock", warnings)?;
    for blocks in arrays(body) {
        blocks.retain(|b| {
            if excess > 0 && is_point(b) {
                excess -= 1;
                false
            } else {
                true
            }
        });
    }
    Ok(())
}

fn bedrock_supports_native_json_schema(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("claude-opus-4")
        || m.contains("claude-sonnet-4")
        || m.contains("claude-haiku-4")
        || m.contains("nova")
        || parse_claude_model(&m).is_some_and(|c| c.major >= 5)
}

impl ChatModel for BedrockConverseAdapter {
    fn capabilities(&self, model: &str) -> Option<ModelCapabilities> {
        self.capabilities.get(model).cloned().or_else(|| {
            let lower = model.to_ascii_lowercase();
            Some({
                let mut caps = ModelCapabilities::default();
                caps.streaming = CapabilityLevel::Native;
                caps.tools = CapabilityLevel::Native;
                caps.json_schema = if bedrock_supports_native_json_schema(model) {
                    CapabilityLevel::Native
                } else {
                    CapabilityLevel::Emulated
                };
                caps.reasoning = CapabilityLevel::Native;
                caps.prompt_caching = CapabilityLevel::Native;
                caps.vision = CapabilityLevel::Native;
                caps.embeddings = if lower.contains("embed") {
                    CapabilityLevel::Native
                } else {
                    CapabilityLevel::Unsupported
                };
                caps.rerank = if lower.contains("rerank") {
                    CapabilityLevel::Native
                } else {
                    CapabilityLevel::Unsupported
                };
                #[cfg(feature = "batch")]
                {
                    caps.batch = self.batch_capabilities(model);
                }
                caps.zdr = false;
                caps.preserved_thinking =
                    ClaudeRules::for_model(model).is_some_and(|r| r.preserved_thinking);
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
            let (body, emulated_tool_name, mut warnings) = self.build_converse_body(ctx, &req)?;
            let model_id = self.on_demand_model_id(ctx, &req.model, &mut warnings)?;
            let body_bytes = json_body(&body, "Bedrock Converse request")?;
            let encoded_model = percent_encode_path_segment(&model_id);
            let path = format!("/model/{encoded_model}/converse");
            let url = HttpTransport::join_endpoint_url(&self.runtime_base_url, &path)?;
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
            self.parse_converse_response(
                &req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                emulated_tool_name.as_deref(),
                warnings,
            )
            .map_err(|err| {
                super::chat_decode_failure(
                    err,
                    connectllm_core::WireProtocol::BedrockConverse,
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
            let (body, emulated_tool_name, mut warnings) = self.build_converse_body(ctx, &req)?;
            let model_id = self.on_demand_model_id(ctx, &req.model, &mut warnings)?;
            let body_bytes = json_body(&body, "Bedrock Converse stream request")?;
            let encoded_model = percent_encode_path_segment(&model_id);
            let path = format!("/model/{encoded_model}/converse-stream");
            let url = HttpTransport::join_endpoint_url(&self.runtime_base_url, &path)?;
            let headers_in = vec![(
                "accept".to_string(),
                "application/vnd.amazon.eventstream".to_string(),
            )];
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
            let mut decoder = BedrockConverseStreamDecoder::new(
                self.endpoint_id.clone(),
                req.model.clone(),
                req_id,
                warnings,
            )
            .with_emulated_tool(emulated_tool_name);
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

#[cfg(feature = "batch")]
impl BatchModel for BedrockConverseAdapter {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = self.stager.is_some();
        caps.supports_file_upload = self.stager.is_some();
        caps.supports_external_uri = true;
        caps.min_items = Some(BEDROCK_BATCH_MIN_RECORDS);
        caps.max_items = Some(self.batch_max_records);
        caps.max_bytes = Some(BEDROCK_BATCH_MAX_FILE_BYTES);
        caps.zdr_compatible = self.batch_zdr;
        caps
    }

    fn submit_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: BatchSubmitRequest,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let caps = self.batch_capabilities(&req.model);
            preflight_batch_submit(ctx, &caps, &self.endpoint_id, &req)?;

            let role_arn = self.role_arn.as_deref().ok_or_else(|| {
                LlmError::invalid_request(
                    "Bedrock batch requires `role_arn` configured on BedrockConverseAdapter",
                )
            })?;

            let (input_uri, output_uri) = match &req.input {
                BatchInput::ExternalUri {
                    input_uri,
                    output_uri,
                } => (input_uri.clone(), output_uri.clone()),
                input @ (BatchInput::Inline { .. } | BatchInput::JsonlPath { .. }) => {
                    let stager = self.stager.as_ref().ok_or_else(|| {
                        LlmError::unsupported(
                            "Bedrock staged batch without BlobStager",
                            self.endpoint_id.clone(),
                            req.model.clone(),
                        )
                    })?;
                    let in_uri = crate::batch::staged::upload(
                        ctx,
                        stager.as_ref(),
                        &req.idempotency_key,
                        match input {
                            BatchInput::Inline { items } => Rows::Items(items),
                            BatchInput::JsonlPath { path } => Rows::File {
                                path,
                                rules: BatchRowRules::new(&caps, &self.endpoint_id, &req.model),
                            },
                            _ => unreachable!("matched above"),
                        },
                        caps.max_bytes,
                        |item| {
                            let (body, _, _) = self.build_converse_body(ctx, &item.request)?;
                            Ok(Self::build_batch_jsonl_line(&item.custom_id, body))
                        },
                    )
                    .await?;
                    let out_uri = format!("{}-out/", in_uri.trim_end_matches(".jsonl"));
                    (in_uri, out_uri)
                }
                _ => unreachable!("caught by preflight"),
            };

            let body = Self::build_create_job_body(
                &req.model,
                &input_uri,
                &output_uri,
                role_arn,
                &req.idempotency_key,
                req.completion_window_hours,
            );
            let body_bytes = serde_json::to_vec(&body).unwrap_or_default();
            let url =
                HttpTransport::join_endpoint_url(&self.control_base_url, "/model-invocation-job")?;
            let (_, _, resp) = self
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
            let mut job = self.parse_batch_job_response(&resp)?;
            if job.output_uri.is_none() {
                job.output_uri = Some(output_uri);
            }
            Ok(job)
        })
    }

    /// The job, with its record counts from `manifest.json.out` once it has ended and a
    /// stager can read the manifest. GetModelInvocationJob itself reports no counts.
    fn batch_status<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let mut job = self.job_status(ctx, job_id).await?;
            let ended = matches!(
                job.state,
                BatchState::Completed | BatchState::Cancelled | BatchState::Expired
            );
            if ended && let (Some(stager), Some(output_uri)) = (&self.stager, &job.output_uri) {
                let output_dir = bedrock_job_output_dir(output_uri, &job.id);
                if let Ok(manifest) = self.read_manifest(ctx, stager.as_ref(), &output_dir).await {
                    job.total = manifest.total;
                    job.completed = manifest.succeeded;
                    // Errored rows, plus rows a stopped or expired job never ran.
                    job.failed = manifest
                        .errored
                        .saturating_add(manifest.total.saturating_sub(manifest.processed));
                }
            }
            Ok(job)
        })
    }

    fn cancel_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let encoded = percent_encode_path_segment(job_id);
            let path = format!("/model-invocation-job/{encoded}/stop");
            let url = HttpTransport::join_endpoint_url(&self.control_base_url, &path)?;
            self.transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::POST,
                    &[],
                    None,
                )
                .await?;
            self.batch_status(ctx, job_id).await
        })
    }

    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let stager = self.stager.as_ref().ok_or_else(|| {
                LlmError::unsupported(
                    "Bedrock stream_batch_results requires BlobStager",
                    self.endpoint_id.clone(),
                    "",
                )
            })?;
            let job = self.job_status(ctx, job_id).await?;
            let output_uri = job.output_uri.as_deref().ok_or_else(|| {
                LlmError::invalid_request(format!("Bedrock batch job `{job_id}` has no output_uri"))
            })?;
            let output_dir = bedrock_job_output_dir(output_uri, &job.id);
            // A finished job's manifest gives the row count to check at EOF. A stopped or
            // expired job may have none; its rows are still checked for IDs and duplicates.
            let expected = match self.read_manifest(ctx, stager.as_ref(), &output_dir).await {
                Ok(manifest) => Some(manifest.processed),
                Err(err) if job.state == BatchState::Completed => return Err(err),
                Err(_) => None,
            };
            let adapter = self.clone();
            crate::batch::staged::results(
                ctx,
                stager.clone(),
                &output_dir,
                expected,
                |shards| shards,
                move |line| adapter.parse_batch_output_line("bedrock", line),
            )
            .await
        })
    }
}

impl BedrockConverseAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.runtime_base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    pub(crate) fn control_raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.control_base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    pub(crate) fn agent_runtime_raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.agent_runtime_base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }

    fn raw_endpoint_for_path(&self, relative_path: &str) -> RawHttpEndpoint {
        let path_only = relative_path.split('?').next().unwrap_or(relative_path);
        const CONTROL_PREFIXES: &[&str] = &[
            "/foundation-models",
            "/inference-profiles",
            "/model-invocation-jobs",
            "/custom-models",
            "/provisioned-model-throughputs",
            "/guardrails",
            "/logging",
            "/evaluation-jobs",
        ];
        if CONTROL_PREFIXES
            .iter()
            .any(|prefix| path_only == *prefix || path_only.starts_with(&format!("{prefix}/")))
        {
            return self.control_raw_endpoint();
        }
        const AGENT_PREFIXES: &[&str] = &["/rerank", "/retrieve"];
        if AGENT_PREFIXES
            .iter()
            .any(|prefix| path_only == *prefix || path_only.starts_with(&format!("{prefix}/")))
        {
            return self.agent_runtime_raw_endpoint();
        }
        self.raw_endpoint()
    }
}

forward_raw_transport!(BedrockConverseAdapter, |adapter, req| (
    adapter.raw_endpoint_for_path(&req.relative_path),
    req
));

impl EmbeddingModel for BedrockConverseAdapter {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let model_lower = req.model.to_ascii_lowercase();
            let encoded_model = percent_encode_path_segment(&req.model);
            let path = format!("/model/{encoded_model}/invoke");
            let url = HttpTransport::join_endpoint_url(&self.runtime_base_url, &path)?;

            if req.dimensions.is_some() && !model_lower.contains("titan-embed-text-v2") {
                return Err(LlmError::unsupported(
                    "embedding dimensions",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            if model_lower.contains("cohere") {
                let input_type = match req.task {
                    EmbeddingTask::RetrievalQuery => "search_query",
                    EmbeddingTask::Classification => "classification",
                    EmbeddingTask::Clustering => "clustering",
                    // RetrievalDocument, SemanticSimilarity, Unspecified and any newer task.
                    _ => "search_document",
                };
                let body = json!({
                    "texts": req.inputs,
                    "input_type": input_type,
                });
                let body_bytes = json_body(&body, "Bedrock Cohere embed request")?;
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
                let usage = super::embedding_usage(
                    val.pointer("/meta/billed_units/input_tokens")
                        .and_then(Value::as_u64),
                );
                let rows = val["embeddings"]
                    .as_array()
                    .or_else(|| val.pointer("/embeddings/float").and_then(Value::as_array))
                    .ok_or_else(|| fail(usage.clone()))?;
                let embeddings = rows
                    .iter()
                    .map(super::embedding_vector)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| fail(usage.clone()))?;
                super::validate_embeddings(&embeddings, Some(req.inputs.len()), req.dimensions)
                    .map_err(|_| fail(usage.clone()))?;
                return Ok({
                    let mut resp = EmbeddingResponse::default();
                    resp.dimensions = embeddings[0].len() as u32;
                    resp.embeddings = embeddings;
                    resp.usage = usage;
                    resp.meta = {
                        let mut meta = ResponseMeta::default();
                        meta.resolved_endpoint = self.endpoint_id.clone();
                        meta.resolved_protocol = "bedrock_invoke".into();
                        meta.resolved_model = req.model;
                        meta.provider_request_id = req_id;
                        meta.total_latency_ms = started.elapsed().as_millis() as u64;
                        meta.attempt_count = 1;
                        meta
                    };
                    resp
                });
            }

            let mut embeddings = Vec::with_capacity(req.inputs.len());
            let mut total_input_tokens = Some(0u64);
            let mut last_req_id = None;
            let is_titan_v2 = model_lower.contains("titan-embed-text-v2");

            for text in &req.inputs {
                let mut body = json!({ "inputText": text });
                if let Some(dim) = req.dimensions {
                    body["dimensions"] = json!(dim);
                }
                if is_titan_v2 {
                    body["normalize"] = json!(true);
                }
                let body_bytes = json_body(&body, "Bedrock embed request")?;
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
                if last_req_id.is_none() {
                    last_req_id = extract_request_id(&headers);
                }
                let fail = |count| {
                    super::embedding_failure(
                        &self.endpoint_id,
                        &req.model,
                        last_req_id.clone(),
                        super::embedding_usage(count),
                    )
                };
                let val: Value = serde_json::from_slice(&resp_bytes).map_err(|_| fail(None))?;
                total_input_tokens = total_input_tokens
                    .zip(val.get("inputTextTokenCount").and_then(Value::as_u64))
                    .map(|(n, t)| n.saturating_add(t));
                let vector = val
                    .get("embedding")
                    .or_else(|| val.pointer("/embeddings/0"))
                    .ok_or_else(|| fail(total_input_tokens))?;
                let emb = super::embedding_vector(vector).map_err(|_| fail(total_input_tokens))?;
                if req.dimensions.is_some_and(|d| d as usize != emb.len()) {
                    return Err(fail(total_input_tokens));
                }
                embeddings.push(emb);
            }

            let usage = super::embedding_usage(total_input_tokens);
            super::validate_embeddings(&embeddings, Some(req.inputs.len()), req.dimensions)
                .map_err(|_| {
                    super::embedding_failure(
                        &self.endpoint_id,
                        &req.model,
                        last_req_id.clone(),
                        usage.clone(),
                    )
                })?;
            Ok({
                let mut resp = EmbeddingResponse::default();
                resp.dimensions = embeddings[0].len() as u32;
                resp.embeddings = embeddings;
                resp.usage = usage;
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "bedrock_invoke".into();
                    meta.resolved_model = req.model;
                    meta.provider_request_id = last_req_id;
                    meta.total_latency_ms = started.elapsed().as_millis() as u64;
                    meta.attempt_count = 1;
                    meta
                };
                resp
            })
        })
    }
}

impl TokenCountModel for BedrockConverseAdapter {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (converse_input, warnings) = match req.input {
                TokenCountInput::Chat(chat_req) => {
                    let (mut body, _, warnings) = self.build_converse_body(ctx, &chat_req)?;
                    let mut converse = Map::new();
                    if let Some(obj) = body.as_object_mut() {
                        for k in [
                            "messages",
                            "system",
                            "toolConfig",
                            "additionalModelRequestFields",
                        ] {
                            if let Some(v) = obj.remove(k) {
                                converse.insert(k.to_string(), v);
                            }
                        }
                    }
                    (Value::Object(converse), warnings)
                }
                TokenCountInput::Text { text } => (
                    json!({
                        "messages": [{
                            "role": "user",
                            "content": [{ "text": text }]
                        }]
                    }),
                    Vec::new(),
                ),
                _ => {
                    return Err(unknown_input(
                        "token count input",
                        &self.endpoint_id,
                        &req.model,
                    ));
                }
            };
            let payload = json!({
                "input": {
                    "converse": converse_input
                }
            });
            let body_bytes = json_body(&payload, "Bedrock count-tokens request")?;
            let encoded_model = percent_encode_path_segment(&req.model);
            let path = format!("/model/{encoded_model}/count-tokens");
            let url = HttpTransport::join_endpoint_url(&self.runtime_base_url, &path)?;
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
            let val: Value = serde_json::from_slice(&resp_bytes).map_err(|err| {
                LlmError::invalid_request(format!("invalid Bedrock count-tokens JSON: {err}"))
            })?;
            let input_tokens = val
                .get("inputTokens")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    LlmError::invalid_request("Bedrock count-tokens response missing `inputTokens`")
                })?;
            Ok({
                let mut resp = TokenCountResponse::default();
                resp.input_tokens = input_tokens;
                resp.max_context_window = self.capabilities(&req.model).map(|c| c.context_window);
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "bedrock_converse".into();
                    meta.resolved_model = req.model;
                    meta.provider_request_id = req_id;
                    meta.total_latency_ms = started.elapsed().as_millis() as u64;
                    meta.attempt_count = 1;
                    meta.warnings = warnings;
                    meta
                };
                resp
            })
        })
    }
}

impl RerankModel for BedrockConverseAdapter {
    fn rerank<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: RerankRequest,
    ) -> BoxFuture<'a, Result<RerankResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let model_arn = if req.model.starts_with("arn:") {
                req.model.clone()
            } else {
                format!(
                    "arn:aws:bedrock:{}::foundation-model/{}",
                    self.region, req.model
                )
            };
            let sources: Vec<Value> = req
                .documents
                .iter()
                .map(|doc| {
                    json!({
                        "type": "INLINE",
                        "inlineDocumentSource": {
                            "type": "TEXT",
                            "textDocument": { "text": doc }
                        }
                    })
                })
                .collect();
            let mut bedrock_cfg = json!({
                "modelConfiguration": { "modelArn": model_arn }
            });
            if let Some(top_n) = req.top_n {
                bedrock_cfg["numberOfResults"] = json!(top_n);
            }
            let body = json!({
                "queries": [{
                    "type": "TEXT",
                    "textQuery": { "text": req.query }
                }],
                "sources": sources,
                "rerankingConfiguration": {
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": bedrock_cfg
                }
            });
            let body_bytes = json_body(&body, "Bedrock rerank request")?;
            let url = HttpTransport::join_endpoint_url(&self.agent_runtime_base_url, "/rerank")?;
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
            let val: Value = serde_json::from_slice(&resp_bytes).map_err(|err| {
                LlmError::invalid_request(format!("invalid Bedrock rerank JSON: {err}"))
            })?;
            let results: Vec<RerankResult> = val
                .get("results")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|item| {
                            let index = item.get("index").and_then(Value::as_u64)? as usize;
                            let relevance_score =
                                item.get("relevanceScore").and_then(Value::as_f64)? as f32;
                            Some(RerankResult {
                                index,
                                relevance_score,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok({
                let mut resp = RerankResponse::default();
                resp.results = results;
                resp.meta = {
                    let mut meta = ResponseMeta::default();
                    meta.resolved_endpoint = self.endpoint_id.clone();
                    meta.resolved_protocol = "bedrock_agent_rerank".into();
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

/// Encodes media blocks for one Converse request. Document names must be unique within a
/// request, so it numbers them.
struct BedrockMediaEncoder<'a> {
    degradation: DegradationPolicy,
    endpoint_id: &'a str,
    model: &'a str,
    documents: usize,
}

impl BedrockMediaEncoder<'_> {
    fn unsupported(&self, capability: String, warnings: &mut Vec<String>) -> Result<(), LlmError> {
        if matches!(self.degradation, DegradationPolicy::Strict) {
            return Err(LlmError::UnsupportedCapability {
                capability,
                endpoint: self.endpoint_id.to_string(),
                model: self.model.to_string(),
            });
        }
        warnings.push(format!(
            "AWS Bedrock Converse does not support {capability}; omitted the media block"
        ));
        Ok(())
    }

    fn encode(
        &mut self,
        kind: MediaKind,
        source: &MediaSource,
        extra: &Map<String, Value>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Value>, LlmError> {
        let mime = match source {
            MediaSource::Bytes { mime_type, .. } => Some(mime_type.as_str()),
            MediaSource::Url { mime_type, .. } | MediaSource::ProviderFileRef { mime_type, .. } => {
                mime_type.as_deref()
            }
            _ => return Err(unknown_input("media source", self.endpoint_id, self.model)),
        };
        let (block_key, format) = match kind {
            MediaKind::Image => ("image", mime.map_or(Some("png"), bedrock_image_format)),
            MediaKind::Document => (
                "document",
                mime.map_or(Some("pdf"), bedrock_document_format),
            ),
            MediaKind::Audio => ("audio", mime.and_then(bedrock_audio_format)),
            MediaKind::Video => ("video", mime.map_or(Some("mp4"), bedrock_video_format)),
            _ => return Err(unknown_input("media kind", self.endpoint_id, self.model)),
        };
        let Some(format) = format else {
            self.unsupported(
                format!("{block_key} type `{}`", mime.unwrap_or("unknown")),
                warnings,
            )?;
            return Ok(None);
        };

        let src_val = match source {
            MediaSource::Bytes { data, .. } => json!({ "bytes": STANDARD.encode(data) }),
            MediaSource::Url { url, .. } if url.starts_with("s3://") => {
                json!({ "s3Location": { "uri": url } })
            }
            MediaSource::ProviderFileRef {
                provider, file_id, ..
            } if matches!(provider.as_str(), "s3" | "bedrock") => {
                json!({ "s3Location": { "uri": file_id } })
            }
            MediaSource::Url { .. } | MediaSource::ProviderFileRef { .. } => {
                self.unsupported(
                    "non-S3 remote media URL on Bedrock Converse".into(),
                    warnings,
                )?;
                return Ok(None);
            }
            _ => return Err(unknown_input("media source", self.endpoint_id, self.model)),
        };

        let mut block = json!({ "format": format, "source": src_val });
        if kind == MediaKind::Document {
            self.documents += 1;
            block["name"] = Value::String(format!("document-{}", self.documents));
            // Anthropic's `citations: {"enabled": true}` and `context` on a document carry over.
            // Cited answers come back as `citationsContent` blocks.
            if extra.get("citations").and_then(|c| c.get("enabled")) == Some(&Value::Bool(true)) {
                block["citations"] = json!({ "enabled": true });
            }
            if let Some(context) = extra.get("context").and_then(Value::as_str) {
                block["context"] = Value::String(context.into());
            }
        }
        Ok(Some(json!({ block_key: block })))
    }
}

fn mime_essence(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

fn bedrock_image_format(mime: &str) -> Option<&'static str> {
    match mime_essence(mime).as_str() {
        "image/png" => Some("png"),
        "image/jpeg" | "image/jpg" => Some("jpeg"),
        "image/gif" => Some("gif"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

/// `DocumentBlock.format`: pdf, csv, doc, docx, xls, xlsx, html, txt, md.
fn bedrock_document_format(mime: &str) -> Option<&'static str> {
    match mime_essence(mime).as_str() {
        "application/pdf" => Some("pdf"),
        "text/csv" => Some("csv"),
        "application/msword" => Some("doc"),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => Some("docx"),
        "application/vnd.ms-excel" => Some("xls"),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => Some("xlsx"),
        "text/html" => Some("html"),
        "text/plain" => Some("txt"),
        "text/markdown" | "text/x-markdown" => Some("md"),
        _ => None,
    }
}

fn bedrock_audio_format(mime: &str) -> Option<&'static str> {
    match mime_essence(mime).as_str() {
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/wav" | "audio/wave" | "audio/x-wav" => Some("wav"),
        "audio/ogg" => Some("ogg"),
        "audio/opus" => Some("opus"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        "audio/aac" => Some("aac"),
        "audio/x-aac" => Some("x-aac"),
        "audio/mp4" => Some("mp4"),
        "audio/m4a" | "audio/x-m4a" => Some("m4a"),
        "audio/webm" => Some("webm"),
        "audio/pcm" | "audio/l16" => Some("pcm"),
        _ => None,
    }
}

fn bedrock_video_format(mime: &str) -> Option<&'static str> {
    match mime_essence(mime).as_str() {
        "video/mp4" => Some("mp4"),
        "video/quicktime" => Some("mov"),
        "video/x-matroska" => Some("mkv"),
        "video/webm" => Some("webm"),
        "video/x-flv" => Some("flv"),
        "video/mpeg" => Some("mpeg"),
        "video/x-ms-wmv" => Some("wmv"),
        "video/3gpp" => Some("three_gp"),
        _ => None,
    }
}

/// A Converse citation as a [`Citation`]: its `title` is typed, `kind` names the location
/// (`web`, `documentChar`, `documentPage`, `documentChunk` or `searchResultLocation`), and
/// `source`, `sourceContent` and `location` stay in `extra` as Converse sent them.
fn converse_citation(wire: &Value) -> Option<Citation> {
    let mut citation = Citation::from_wire("bedrock", wire)?;
    citation.kind = wire
        .get("location")
        .and_then(Value::as_object)
        .and_then(|loc| loc.keys().next().cloned())
        .unwrap_or_default();
    Some(citation)
}

/// The Converse objects of the citations `bedrock` issued. Converse citations have no `type`.
fn converse_citations_to_wire(citations: &[Citation]) -> Vec<Value> {
    Citation::list_to_wire("bedrock", citations)
        .into_iter()
        .map(|mut wire| {
            if let Some(obj) = wire.as_object_mut() {
                obj.remove("type");
            }
            wire
        })
        .collect()
}

/// The `content` of a `citationsContent` block for `text`: the parts Converse sent when they
/// still add up to the text, one part otherwise.
fn generated_content(text: &str, extra: &Map<String, Value>) -> Value {
    let parts = extra.get("content").and_then(Value::as_array);
    let joined: Option<String> = parts.map(|parts| {
        parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect()
    });
    match (parts, joined) {
        (Some(parts), Some(joined)) if joined == text => Value::Array(parts.clone()),
        _ => json!([{ "text": text }]),
    }
}

/// The text block a `citationsContent` block decodes to.
fn citations_content_block(block: &Value) -> ContentBlock {
    let parts = block
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let text: String = parts
        .iter()
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .collect();
    let citations = block
        .get("citations")
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(converse_citation).collect())
        .unwrap_or_default();
    let mut out = ContentBlock::text_with_citations(text, citations);
    if let ContentBlock::Text { extra, .. } = &mut out {
        extra.insert("content".into(), Value::Array(parts));
    }
    out
}

/// The `input_transformations` of a Converse `additionalModelResponseFields`.
fn converse_input_transformations(
    fields: Option<&Value>,
) -> Vec<connectllm_core::InputTransformation> {
    connectllm_core::InputTransformation::list_from_value(
        fields.and_then(|f| f.get("input_transformations")),
    )
}

/// The `stop_sequence` of a Converse `additionalModelResponseFields`: the one that fired.
fn converse_stop_sequence(fields: Option<&Value>) -> Option<String> {
    fields
        .and_then(|f| f.get("stop_sequence"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// A `citation` delta of a ConverseStream text block.
fn citation_event(block_index: usize, citation: &Value) -> StreamEvent {
    let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_string);
    StreamEvent::Citation {
        block_index,
        title: text(citation.get("title")),
        url: text(citation.pointer("/location/web/url")),
        span: None,
        citation: converse_citation(citation),
    }
}

fn encode_bedrock_cache_point(cc: &connectllm_core::CacheControl) -> Value {
    match cc.ttl {
        connectllm_core::CacheTtl::Ephemeral1h => {
            json!({ "cachePoint": { "type": "default", "ttl": "1h" } })
        }
        _ => json!({ "cachePoint": { "type": "default" } }),
    }
}

/// Parses a Bedrock Converse `usage` (`TokenUsage`) object, including per-TTL `cacheDetails`.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let uncached = u.get("inputTokens").and_then(Value::as_u64).unwrap_or(0);
    let cache_read = u.get("cacheReadInputTokens").and_then(Value::as_u64);
    let cache_write = u.get("cacheWriteInputTokens").and_then(Value::as_u64);
    let total_input = uncached
        .saturating_add(cache_read.unwrap_or(0))
        .saturating_add(cache_write.unwrap_or(0));
    let mut cache_write_5m: Option<u64> = None;
    let mut cache_write_1h: Option<u64> = None;
    for detail in u
        .get("cacheDetails")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let tokens = detail
            .get("inputTokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let slot = match detail.get("ttl").and_then(Value::as_str) {
            Some("1h") => &mut cache_write_1h,
            Some("5m") => &mut cache_write_5m,
            _ => continue,
        };
        *slot = Some(slot.unwrap_or(0).saturating_add(tokens));
    }
    {
        let mut usage = Usage::default();
        usage.mark_counts(
            u.get("inputTokens").is_some_and(Value::is_u64),
            u.get("outputTokens").is_some_and(Value::is_u64),
        );
        usage.input_tokens = total_input;
        usage.output_tokens = u.get("outputTokens").and_then(Value::as_u64).unwrap_or(0);
        usage.cached_input_tokens = cache_read;
        usage.cache_write_tokens = cache_write;
        usage.cache_write_5m_tokens = cache_write_5m;
        usage.cache_write_1h_tokens = cache_write_1h;
        usage
    }
}

/// The service tier that served a Converse response or stream `metadata` event
/// (`serviceTier.type`), for billing.
fn served_tier(val: &Value) -> Option<String> {
    val.pointer("/serviceTier/type")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn map_bedrock_stop_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("content_filtered" | "guardrail_intervened") => FinishReason::ContentFilter,
        Some("malformed_model_output" | "malformed_tool_use") => FinishReason::Error,
        other => crate::protocols::claude::map_claude_stop_reason(other),
    }
}

/// Computes IEEE 802.3 CRC-32 (polynomial 0xEDB88320) for AWS EventStream framing.
pub(crate) fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Encodes an AWS EventStream binary frame with string headers and payload. Tests use it to
/// build decoder input.
#[cfg(test)]
pub(crate) fn encode_event_stream_message(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut hdr_buf = Vec::new();
    for &(k, v) in headers {
        let kb = k.as_bytes();
        let vb = v.as_bytes();
        hdr_buf.push(kb.len() as u8);
        hdr_buf.extend_from_slice(kb);
        hdr_buf.push(7u8); // string header value type
        hdr_buf.extend_from_slice(&(vb.len() as u16).to_be_bytes());
        hdr_buf.extend_from_slice(vb);
    }
    let headers_len = hdr_buf.len() as u32;
    let total_len = (12 + hdr_buf.len() + payload.len() + 4) as u32;

    let mut msg = Vec::with_capacity(total_len as usize);
    msg.extend_from_slice(&total_len.to_be_bytes());
    msg.extend_from_slice(&headers_len.to_be_bytes());
    let prelude_crc = crc32_ieee(&msg[..8]);
    msg.extend_from_slice(&prelude_crc.to_be_bytes());
    msg.extend_from_slice(&hdr_buf);
    msg.extend_from_slice(payload);
    let msg_crc = crc32_ieee(&msg);
    msg.extend_from_slice(&msg_crc.to_be_bytes());
    msg
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AwsEventStreamFrame {
    pub headers: HashMap<String, String>,
    pub payload: Vec<u8>,
}

const MAX_EVENTSTREAM_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Incremental binary AWS EventStream decoder supporting arbitrary TCP chunk boundaries
/// with full prelude CRC32 and message CRC32 verification.
#[derive(Debug, Default)]
pub(crate) struct AwsEventStreamDecoder {
    buf: Vec<u8>,
}

impl AwsEventStreamDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feeds the next chunk and returns the frames it completed. On a malformed frame the
    /// frames decoded before it are returned along with the error.
    pub(crate) fn push_bytes(
        &mut self,
        chunk: &[u8],
    ) -> (Vec<AwsEventStreamFrame>, Option<String>) {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();
        let err = self.drain_frames(&mut frames).err();
        if err.is_some() {
            self.buf.clear();
        }
        (frames, err)
    }

    fn drain_frames(&mut self, frames: &mut Vec<AwsEventStreamFrame>) -> Result<(), String> {
        // Borrow complete frames, then move the partial tail only once per chunk.
        let mut remaining = self.buf.as_slice();
        while remaining.len() >= 12 {
            let total_len =
                u32::from_be_bytes([remaining[0], remaining[1], remaining[2], remaining[3]])
                    as usize;
            let headers_len =
                u32::from_be_bytes([remaining[4], remaining[5], remaining[6], remaining[7]])
                    as usize;
            let prelude_crc =
                u32::from_be_bytes([remaining[8], remaining[9], remaining[10], remaining[11]]);

            if !(16..=MAX_EVENTSTREAM_MESSAGE_BYTES).contains(&total_len) {
                return Err(format!("invalid AWS EventStream total_length={total_len}"));
            }
            if headers_len > total_len - 16 {
                return Err(format!(
                    "invalid AWS EventStream headers_length={headers_len} for total={total_len}"
                ));
            }
            let expected_prelude = crc32_ieee(&remaining[..8]);
            if prelude_crc != expected_prelude {
                return Err("AWS EventStream prelude CRC32 mismatch".into());
            }

            if remaining.len() < total_len {
                break;
            }

            let (frame_bytes, rest) = remaining.split_at(total_len);
            remaining = rest;
            let msg_crc = u32::from_be_bytes([
                frame_bytes[total_len - 4],
                frame_bytes[total_len - 3],
                frame_bytes[total_len - 2],
                frame_bytes[total_len - 1],
            ]);
            let expected_msg = crc32_ieee(&frame_bytes[..total_len - 4]);
            if msg_crc != expected_msg {
                return Err("AWS EventStream message CRC32 mismatch".into());
            }

            let hdr_slice = &frame_bytes[12..12 + headers_len];
            let headers = parse_eventstream_headers(hdr_slice)?;
            let payload = frame_bytes[12 + headers_len..total_len - 4].to_vec();
            frames.push(AwsEventStreamFrame { headers, payload });
        }

        self.buf.drain(..self.buf.len() - remaining.len());
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

fn parse_eventstream_headers(bytes: &[u8]) -> Result<HashMap<String, String>, String> {
    let mut headers = HashMap::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let name_len = *bytes
            .get(pos)
            .ok_or_else(|| "truncated EventStream header name length".to_string())?
            as usize;
        pos += 1;
        let name_end = pos + name_len;
        if name_end > bytes.len() {
            return Err("truncated EventStream header name".into());
        }
        let name = String::from_utf8_lossy(&bytes[pos..name_end]).into_owned();
        pos = name_end;

        let val_type = *bytes
            .get(pos)
            .ok_or_else(|| "truncated EventStream header value type".to_string())?;
        pos += 1;

        match val_type {
            0 => {
                headers.insert(name, "true".into());
            }
            1 => {
                headers.insert(name, "false".into());
            }
            2 => {
                if pos + 1 > bytes.len() {
                    return Err("truncated EventStream byte header".into());
                }
                pos += 1;
            }
            3 => {
                if pos + 2 > bytes.len() {
                    return Err("truncated EventStream short header".into());
                }
                pos += 2;
            }
            4 => {
                if pos + 4 > bytes.len() {
                    return Err("truncated EventStream int header".into());
                }
                pos += 4;
            }
            5 | 8 => {
                if pos + 8 > bytes.len() {
                    return Err("truncated EventStream long/timestamp header".into());
                }
                pos += 8;
            }
            6 | 7 => {
                if pos + 2 > bytes.len() {
                    return Err("truncated EventStream string/bytes length".into());
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                pos += 2;
                if pos + len > bytes.len() {
                    return Err("truncated EventStream string/bytes payload".into());
                }
                if val_type == 7 {
                    let s = String::from_utf8_lossy(&bytes[pos..pos + len]).into_owned();
                    headers.insert(name, s);
                }
                pos += len;
            }
            9 => {
                if pos + 16 > bytes.len() {
                    return Err("truncated EventStream UUID header".into());
                }
                pos += 16;
            }
            other => {
                return Err(format!("unknown AWS EventStream header type {other}"));
            }
        }
    }
    Ok(headers)
}

/// Decodes AWS Bedrock ConverseStream binary EventStream chunks into `StreamEvent`s.
pub(crate) struct BedrockConverseStreamDecoder {
    meta: StreamMeta,
    usage: Usage,
    /// Set by `messageStop`; `MessageEnd` follows the `metadata` event (or end of stream).
    finish_reason: Option<FinishReason>,
    /// `input_transformations` from `messageStop`'s `additionalModelResponseFields`.
    input_transformations: Vec<connectllm_core::InputTransformation>,
    /// `stop_sequence` from `messageStop`'s `additionalModelResponseFields`.
    stop_sequence: Option<String>,
    emulated_tool_name: Option<String>,
    emulated_tool_block: Option<usize>,
    open_tool_blocks: std::collections::BTreeSet<usize>,
    decoder: AwsEventStreamDecoder,
}

impl BedrockConverseStreamDecoder {
    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            meta: StreamMeta::new(
                "bedrock_converse",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            usage: Usage::default(),
            finish_reason: None,
            input_transformations: Vec::new(),
            stop_sequence: None,
            emulated_tool_name: None,
            emulated_tool_block: None,
            open_tool_blocks: std::collections::BTreeSet::new(),
            decoder: AwsEventStreamDecoder::new(),
        }
    }

    pub(crate) fn with_emulated_tool(mut self, name: Option<String>) -> Self {
        self.emulated_tool_name = name;
        self
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        if self.meta.is_finished() {
            return out;
        }
        let (frames, frame_err) = self.decoder.push_bytes(bytes);

        for frame in frames {
            if self.meta.is_finished() {
                break;
            }
            let msg_type = frame
                .headers
                .get(":message-type")
                .map(String::as_str)
                .unwrap_or("event");
            if msg_type == "exception" || msg_type == "error" {
                let err = self.exception_error(&frame);
                self.meta.fail(err, &mut out);
                break;
            }

            let ev_type = frame
                .headers
                .get(":event-type")
                .map(String::as_str)
                .unwrap_or("");
            let val: Value = if frame.payload.is_empty() {
                Value::Null
            } else {
                match serde_json::from_slice(&frame.payload) {
                    Ok(v) => v,
                    Err(err) => {
                        let err = self.meta.malformed("Bedrock EventStream JSON payload", err);
                        self.meta.fail(err, &mut out);
                        break;
                    }
                }
            };

            match ev_type {
                "messageStart" => self.meta.ensure_started(&mut out),
                "contentBlockStart" => {
                    let idx = val
                        .get("contentBlockIndex")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    if let Some(tu) = val.get("start").and_then(|s| s.get("toolUse")) {
                        let id = tu
                            .get("toolUseId")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let name = tu
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if self.emulated_tool_name.as_deref() == Some(name.as_str()) {
                            self.emulated_tool_block = Some(idx);
                        } else {
                            self.open_tool_blocks.insert(idx);
                            out.push(Ok(StreamEvent::ToolUseStart {
                                block_index: idx,
                                id,
                                name,
                                provider_item_id: None,
                            }));
                        }
                    }
                }
                "contentBlockDelta" => {
                    let idx = val
                        .get("contentBlockIndex")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    let Some(delta) = val.get("delta") else {
                        continue;
                    };
                    if let Some(t) = delta.get("text").and_then(Value::as_str) {
                        self.meta.mark_first_token();
                        out.push(Ok(StreamEvent::TextDelta {
                            block_index: idx,
                            text: t.to_string(),
                            logprob: None,
                        }));
                    }
                    if let Some(citation) = delta.get("citation") {
                        out.push(Ok(citation_event(idx, citation)));
                    }
                    if let Some(rc) = delta.get("reasoningContent") {
                        if let Some(t) = rc.get("text").and_then(Value::as_str) {
                            self.meta.mark_first_token();
                            out.push(Ok(StreamEvent::ReasoningDelta {
                                block_index: idx,
                                text_delta: Some(t.to_string()),
                                summary_delta: None,
                                summary_index: 0,
                            }));
                        }
                        if let Some(sig) = rc.get("signature").and_then(Value::as_str) {
                            out.push(Ok(StreamEvent::ReasoningSignature {
                                block_index: idx,
                                signature: OpaqueToken::new("bedrock", sig),
                                redacted: false,
                            }));
                        }
                        if let Some(red) = rc.get("redactedContent").and_then(Value::as_str) {
                            out.push(Ok(StreamEvent::ReasoningSignature {
                                block_index: idx,
                                signature: OpaqueToken::new("bedrock", red),
                                redacted: true,
                            }));
                        }
                    }
                    if let Some(inp) = delta
                        .get("toolUse")
                        .and_then(|tu| tu.get("input"))
                        .and_then(Value::as_str)
                    {
                        if self.emulated_tool_block == Some(idx) {
                            self.meta.mark_first_token();
                            out.push(Ok(StreamEvent::TextDelta {
                                block_index: idx,
                                text: inp.to_string(),
                                logprob: None,
                            }));
                        } else {
                            out.push(Ok(StreamEvent::ToolUseInputDelta {
                                block_index: idx,
                                partial_json: inp.to_string(),
                            }));
                        }
                    }
                }
                "contentBlockStop" => {
                    let idx = val
                        .get("contentBlockIndex")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as usize;
                    if self.emulated_tool_block == Some(idx) {
                        self.emulated_tool_block = None;
                    } else if self.open_tool_blocks.remove(&idx) {
                        out.push(Ok(StreamEvent::ToolUseEnd { block_index: idx }));
                    }
                }
                "messageStop" => {
                    self.input_transformations =
                        converse_input_transformations(val.get("additionalModelResponseFields"));
                    self.stop_sequence =
                        converse_stop_sequence(val.get("additionalModelResponseFields"));
                    let sr = val.get("stopReason").and_then(Value::as_str);
                    self.finish_reason = Some(
                        if self.emulated_tool_name.is_some() && sr == Some("tool_use") {
                            FinishReason::Stop
                        } else {
                            map_bedrock_stop_reason(sr)
                        },
                    );
                }
                "metadata" => {
                    self.usage = val.get("usage").map(parse_usage).unwrap_or_default();
                    self.usage.service_tier = served_tier(&val);
                    self.emit_end(&mut out);
                }
                _ => {}
            }
        }
        if let Some(msg) = frame_err {
            let err = self.meta.malformed("AWS EventStream frame", msg);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage)
    }

    /// Ends the stream. A cut-off EventStream frame or a stream that ended before
    /// `messageStop` yields an error instead of `MessageEnd`.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        if self.meta.is_finished() {
            return out;
        }
        if !self.decoder.is_empty() {
            let err = self
                .meta
                .truncated("the last EventStream frame was complete", &self.usage);
            self.meta.fail(err, &mut out);
        } else if self.finish_reason.is_some() {
            self.emit_end(&mut out);
        } else {
            let err = self.meta.truncated("`messageStop`", &self.usage);
            self.meta.fail(err, &mut out);
        }
        out
    }

    fn exception_error(&self, frame: &AwsEventStreamFrame) -> LlmError {
        let exc = frame
            .headers
            .get(":exception-type")
            .or_else(|| frame.headers.get(":error-code"))
            .cloned()
            .unwrap_or_else(|| "BedrockStreamException".into());
        let payload: Value = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
        let message = payload
            .get("message")
            .or_else(|| payload.get("Message"))
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| frame.headers.get(":error-message").cloned())
            .unwrap_or_else(|| {
                crate::transport::redact_secrets(&String::from_utf8_lossy(&frame.payload))
            });
        self.meta
            .stream_error(&json!({ "type": exc, "message": message }))
    }

    fn emit_end(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        self.meta.ensure_started(out);
        let open: Vec<usize> = std::mem::take(&mut self.open_tool_blocks)
            .into_iter()
            .collect();
        for block_index in open {
            out.push(Ok(StreamEvent::ToolUseEnd { block_index }));
        }
        let finish_reason = self.finish_reason.unwrap_or(FinishReason::Unknown);
        let from = out.len();
        self.meta.end(finish_reason, self.usage.clone(), out);
        if let Some(Ok(StreamEvent::MessageEnd { meta, .. })) = out.get_mut(from) {
            meta.input_transformations = std::mem::take(&mut self.input_transformations);
            meta.stop_sequence = self.stop_sequence.take();
        }
    }
}

fn infer_bedrock_profile_owner(profile_id: &str, item: &Value) -> Option<String> {
    let lower = profile_id.to_ascii_lowercase();
    for owner in [
        "anthropic",
        "amazon",
        "meta",
        "mistral",
        "cohere",
        "deepseek",
        "qwen",
        "ai21",
        "stability",
    ] {
        if lower.contains(&format!(".{owner}.")) || lower.starts_with(&format!("{owner}.")) {
            return Some(owner.to_string());
        }
    }
    item.get("type")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
}

fn is_bedrock_auth_or_forbidden(err: &LlmError) -> bool {
    matches!(err, LlmError::AuthExpired { .. })
        || err
            .provenance()
            .and_then(|p| p.http_status)
            .is_some_and(|s| s == 401 || s == 403)
}

pub(crate) fn parse_bedrock_foundation_models_response(
    endpoint_id: &str,
    body: &[u8],
) -> Result<Vec<DiscoveredModel>, LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid Bedrock /foundation-models JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let items = val
        .get("modelSummaries")
        .and_then(|d| d.as_array())
        .ok_or_else(|| LlmError::Transient {
            message: "Bedrock /foundation-models response missing `modelSummaries` array".into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        })?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item
            .get("modelId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let is_active = item
            .get("modelLifecycle")
            .and_then(|l| l.get("status"))
            .and_then(|s| s.as_str())
            .is_none_or(|s| s.eq_ignore_ascii_case("ACTIVE"));
        if !is_active {
            continue;
        }
        let display_name = item
            .get("modelName")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let owned_by = item
            .get("providerName")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let output_modalities = item.get("outputModalities").and_then(|v| v.as_array());
        let supports_embeddings = output_modalities.is_some_and(|arr| {
            arr.iter().any(|m| {
                m.as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("EMBEDDING"))
            })
        });
        let supports_chat = output_modalities.is_none_or(|arr| {
            arr.iter()
                .any(|m| m.as_str().is_some_and(|s| s.eq_ignore_ascii_case("TEXT")))
        });

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id.to_string();
            model.display_name = display_name;
            model.owned_by = owned_by;
            model.supports_chat = supports_chat;
            model.supports_embeddings = supports_embeddings;
            model
        });
    }
    Ok(out)
}

pub(crate) fn parse_bedrock_inference_profiles_response(
    endpoint_id: &str,
    body: &[u8],
) -> Result<(Vec<DiscoveredModel>, Option<String>), LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid Bedrock /inference-profiles JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let items = val
        .get("inferenceProfileSummaries")
        .and_then(|d| d.as_array())
        .ok_or_else(|| LlmError::Transient {
            message:
                "Bedrock /inference-profiles response missing `inferenceProfileSummaries` array"
                    .into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        })?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item
            .get("inferenceProfileId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let is_active = item
            .get("status")
            .and_then(|s| s.as_str())
            .is_none_or(|s| s.eq_ignore_ascii_case("ACTIVE"));
        if !is_active {
            continue;
        }
        let display_name = item
            .get("inferenceProfileName")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let owned_by = infer_bedrock_profile_owner(id, item);

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id.to_string();
            model.display_name = display_name;
            model.owned_by = owned_by;
            model.is_inference_profile = true;
            model.supports_chat = true;
            model
        });
    }

    let next_token = val
        .get("nextToken")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    Ok((out, next_token))
}

impl BedrockConverseAdapter {
    async fn list_foundation_models(
        &self,
        ctx: &CallContext,
    ) -> Result<Vec<DiscoveredModel>, LlmError> {
        check_discovery_cancelled(ctx)?;
        let url = HttpTransport::join_endpoint_url(
            &self.control_base_url,
            "/foundation-models?byInferenceType=ON_DEMAND",
        )?;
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
        parse_bedrock_foundation_models_response(&self.endpoint_id, &bytes)
    }

    async fn list_inference_profiles(
        &self,
        ctx: &CallContext,
    ) -> Result<Vec<DiscoveredModel>, LlmError> {
        let base_url =
            HttpTransport::join_endpoint_url(&self.control_base_url, "/inference-profiles")?;
        let first_url = append_query_pair(&base_url, "maxResults", "100")?;
        let mut all = Vec::new();
        let mut seen_tokens = HashSet::new();
        let mut next_token: Option<String> = None;

        for _ in 0..MAX_DISCOVERY_PAGES {
            check_discovery_cancelled(ctx)?;
            let url = match &next_token {
                Some(tok) => append_query_pair(&first_url, "nextToken", tok)?,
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
                    &[],
                    None,
                )
                .await?;
            let (models, next) =
                parse_bedrock_inference_profiles_response(&self.endpoint_id, &bytes)?;
            all.extend(models);
            match next {
                Some(tok) if seen_tokens.insert(tok.clone()) => next_token = Some(tok),
                _ => break,
            }
        }
        Ok(all)
    }
}

impl ModelDiscovery for BedrockConverseAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            let (profiles_res, foundation_res) = tokio::join!(
                self.list_inference_profiles(ctx),
                self.list_foundation_models(ctx)
            );

            let (profiles, foundation) = match (profiles_res, foundation_res) {
                (Ok(p), Ok(f)) => (p, f),
                (Ok(p), Err(e)) if is_bedrock_auth_or_forbidden(&e) => (p, Vec::new()),
                (Err(e), Ok(f)) if is_bedrock_auth_or_forbidden(&e) => (Vec::new(), f),
                (Err(e), Ok(_)) | (Ok(_), Err(e)) => return Err(e),
                (Err(e1), Err(_)) => return Err(e1),
            };

            let mut seen_ids = HashSet::new();
            let mut merged = Vec::with_capacity(profiles.len() + foundation.len());
            for m in profiles.into_iter().chain(foundation) {
                if seen_ids.insert(m.id.clone()) {
                    merged.push(m);
                }
            }
            Ok(merged)
        })
    }
}
