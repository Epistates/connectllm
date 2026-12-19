#[cfg(feature = "batch")]
use crate::batch::preflight_batch_submit;
use crate::protocols::sse::{SseFrame, SseParser};
use crate::protocols::{
    MAX_DISCOVERY_PAGES, StreamMeta, append_query_pair, check_discovery_cancelled,
    encode_model_path_segment, json_body, unknown_input,
};
use crate::schema::{SchemaPlan, preflight_response_format};
use crate::transport::{HttpTransport, RawHttpEndpoint, extract_request_id, forward_raw_transport};
use connectllm_core::{
    AuthSigner, BoxFuture, BoxStream, BuiltinTool, CallContext, CapabilityLevel, ChatModel,
    ChatRequest, ChatResponse, ContentBlock, DiscoveredModel, EmbeddingModel, EmbeddingRequest,
    EmbeddingResponse, EmbeddingTask, ErrorProvenance, FinishReason, LlmError, MediaSource,
    Message, ModelCapabilities, ModelDiscovery, OpaqueToken, ReasoningBlock, ReasoningEffort,
    ResponseMeta, Role, StreamEvent, TokenCountInput, TokenCountModel, TokenCountRequest,
    TokenCountResponse, TokenLogProb, ToolChoice, TopLogProb, Usage, WireProtocol,
};
#[cfg(feature = "batch")]
use connectllm_core::{
    BatchCapabilities, BatchInput, BatchItem, BatchJob, BatchModel, BatchRowOutcome, BatchState,
    BatchSubmitRequest,
};
use futures_util::StreamExt;
use http::Method;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Adapter for the Google Gemini API (AI Studio, `generateContent`).
///
/// Implements chat (`/models/{model}:generateContent`, and `:streamGenerateContent?alt=sse` for
/// streaming), embeddings (`:embedContent`), token counting (`:countTokens`), model discovery
/// (`/models`) and raw pass-through, all relative to the base URL. With the `batch` feature it
/// also implements `:batchGenerateContent` batches. The Vertex AI adapter reuses this codec.
#[derive(Clone)]
pub struct GeminiAdapter {
    endpoint_id: String,
    base_url: String,
    transport: HttpTransport,
    signer: Arc<dyn AuthSigner>,
    capabilities: BTreeMap<String, ModelCapabilities>,
    vertex_mode: bool,
    /// On Vertex AI, the configured location when it is not `global`: Flex PayGo is served
    /// only from `global`.
    vertex_regional_location: Option<String>,
    max_continuations: u32,
    /// Hold streamed output back to each mid-stream checkpoint so a dropped stream can resume
    /// from it (off by default; see [`GeminiAdapter::with_stream_resume`]).
    resume_streams: bool,
}

/// How many `CONTINUATION` follow-up requests a Gemini adapter makes per call by default.
pub(crate) const DEFAULT_GEMINI_MAX_CONTINUATIONS: u32 = 16;

pub(crate) fn normalize_gemini_model(model: &str) -> &str {
    model
        .strip_prefix("publishers/google/models/")
        .or_else(|| model.strip_prefix("models/"))
        .unwrap_or(model)
}

/// The model id as a percent-encoded `/models/{model}` path segment.
pub(crate) fn gemini_model_path(endpoint: &str, model: &str) -> Result<String, LlmError> {
    encode_model_path_segment(endpoint, normalize_gemini_model(model))
}

static GEMINI_CALL_ID_SEQ: AtomicU64 = AtomicU64::new(0);

/// The dummy thought signature Google documents for function calls that a model did not sign
/// (injected calls, or history from another model); it skips signature validation
/// (<https://aistudio.google.com/docs/thought-signatures>).
pub(crate) const SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// A prefix that makes the ids synthesised for one response's id-less `functionCall`s unique
/// across responses, so a tool result can't be matched to a call from another turn.
fn synthetic_call_id_prefix() -> String {
    let seq = GEMINI_CALL_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("call_{nanos:x}{seq:x}")
}

/// Gemini 2.5 thinking budget range for a model: `(min, max, can_disable)`.
fn gemini_25_budget_range(model: &str) -> (u32, u32, bool) {
    let m = normalize_gemini_model(model);
    if m.contains("flash-lite") {
        (512, 24_576, true)
    } else if m.contains("flash") {
        (1, 24_576, true)
    } else {
        // 2.5 Pro: 128..=32768, thinking cannot be turned off.
        (128, 32_768, false)
    }
}

/// The `(major, minor)` version in a Gemini model id such as `gemini-3.8-flash` (3, 8) or
/// `gemini-4-neon` (4, 0), or `None` for an id that is not `gemini-<version>-…`.
fn gemini_version(model: &str) -> Option<(u32, u32)> {
    let rest = normalize_gemini_model(model).strip_prefix("gemini-")?;
    let version = rest.split('-').next()?;
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn is_gemini_3_or_newer(model: &str) -> bool {
    gemini_version(model).is_some_and(|(major, _)| major >= 3)
}

/// A Gemini part for media: `inlineData` for bytes, `fileData` for a URL (public or signed
/// HTTPS, YouTube) or a Files API reference. The MIME type is the given one, else inferred
/// from the URL's extension, else left for Gemini to detect.
fn media_part(source: &MediaSource) -> Option<Value> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let file_data = |uri: &str, mime_type: Option<&str>| {
        let mut data = Map::new();
        if let Some(mime) = mime_type.or_else(|| mime_from_extension(uri)) {
            data.insert("mimeType".into(), Value::String(mime.into()));
        }
        data.insert("fileUri".into(), Value::String(uri.into()));
        json!({ "fileData": data })
    };
    match source {
        MediaSource::Bytes { mime_type, data } => Some(json!({
            "inlineData": { "mimeType": mime_type, "data": STANDARD.encode(data) }
        })),
        MediaSource::Url { url, mime_type } => Some(file_data(url, mime_type.as_deref())),
        MediaSource::ProviderFileRef {
            file_id, mime_type, ..
        } => Some(file_data(file_id, mime_type.as_deref())),
        _ => None,
    }
}

/// The MIME type for a URL's file extension, for the formats Gemini reads.
pub(crate) fn mime_from_extension(uri: &str) -> Option<&'static str> {
    let path = uri.split(['?', '#']).next()?;
    let ext = path.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "gif" => "image/gif",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "md" => "text/markdown",
        "html" | "htm" => "text/html",
        "csv" => "text/csv",
        "mp3" => "audio/mp3",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "ogg" => "audio/ogg",
        "aac" => "audio/aac",
        "mp4" => "video/mp4",
        "mov" => "video/mov",
        "webm" => "video/webm",
        "mpeg" | "mpg" => "video/mpeg",
        _ => return None,
    })
}

/// The Gemini `mediaResolution.level` for a media block's `detail`: `low`, `medium`, `high`
/// or `ultra_high`; `auto` and anything else keep the default.
fn media_resolution(detail: &str) -> Option<&'static str> {
    match detail.to_ascii_lowercase().as_str() {
        "low" => Some("MEDIA_RESOLUTION_LOW"),
        "medium" => Some("MEDIA_RESOLUTION_MEDIUM"),
        "high" => Some("MEDIA_RESOLUTION_HIGH"),
        "ultra_high" | "ultra" => Some("MEDIA_RESOLUTION_ULTRA_HIGH"),
        _ => None,
    }
}

/// How an embedding request states its task: `taskType` for most models, or a text prefix
/// for `gemini-embedding-2`, which takes no `taskType` and documents task instructions in
/// the text instead
/// (<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-multimodal-embeddings>).
pub(crate) struct EmbeddingTaskEncoding {
    /// The `taskType` / `task_type` value, for models that take one.
    pub(crate) task_type: Option<&'static str>,
    /// The prefix to put before each text, for models that take the task in the text.
    prefix: Option<&'static str>,
}

impl EmbeddingTaskEncoding {
    pub(crate) fn for_model(model: &str, task: EmbeddingTask) -> Self {
        if normalize_gemini_model(model).starts_with("gemini-embedding-2") {
            let prefix = match task {
                EmbeddingTask::RetrievalQuery => Some("task: search result | query: "),
                EmbeddingTask::RetrievalDocument => Some("title: none | text: "),
                EmbeddingTask::SemanticSimilarity => Some("task: sentence similarity | query: "),
                EmbeddingTask::Classification => Some("task: classification | query: "),
                EmbeddingTask::Clustering => Some("task: clustering | query: "),
                _ => None,
            };
            return Self {
                task_type: None,
                prefix,
            };
        }
        let task_type = match task {
            EmbeddingTask::RetrievalQuery => Some("RETRIEVAL_QUERY"),
            EmbeddingTask::RetrievalDocument => Some("RETRIEVAL_DOCUMENT"),
            EmbeddingTask::SemanticSimilarity => Some("SEMANTIC_SIMILARITY"),
            EmbeddingTask::Classification => Some("CLASSIFICATION"),
            EmbeddingTask::Clustering => Some("CLUSTERING"),
            // Unspecified, and a newer task the API has no name for here.
            _ => None,
        };
        Self {
            task_type,
            prefix: None,
        }
    }

    /// `text` with the task prefix, if the model takes one.
    pub(crate) fn text(&self, text: &str) -> String {
        match self.prefix {
            Some(prefix) => format!("{prefix}{text}"),
            None => text.to_string(),
        }
    }
}

/// The Gemini service tier for [`ChatRequest::service_tier`]: `standard`, `flex` (half
/// price, may be refused under load) or `priority` (1.8x, downgraded to standard under load)
/// (<https://aistudio.google.com/docs/flex-inference>). `auto` and `default` keep the
/// provider's default; another value fails under `Strict` and is dropped with a warning
/// otherwise.
pub(crate) fn gemini_service_tier(
    ctx: &CallContext,
    req: &ChatRequest,
    endpoint: &str,
    warnings: &mut Vec<String>,
) -> Result<Option<&'static str>, LlmError> {
    let Some(tier) = req.service_tier.as_deref() else {
        return Ok(None);
    };
    match tier.to_ascii_lowercase().as_str() {
        "standard" => Ok(Some("standard")),
        "flex" => Ok(Some("flex")),
        "priority" => Ok(Some("priority")),
        "auto" | "default" => Ok(None),
        _ if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) => {
            Err(LlmError::unsupported(
                format!("service tier `{tier}`"),
                endpoint,
                req.model.clone(),
            ))
        }
        _ => {
            warnings.push(format!(
                "Gemini has no service tier `{tier}`; omitted service_tier"
            ));
            Ok(None)
        }
    }
}

/// Gemini 3.6 Flash, 3.5 Flash-Lite and every later model reject a trailing `model` turn
/// (prefill) and ignore `temperature`, `topP` and `topK`
/// (<https://aistudio.google.com/docs/whats-new-gemini-3.6>).
pub(crate) fn is_gemini_36_rules(model: &str) -> bool {
    gemini_version(model).is_some_and(|v| v >= (3, 6))
        || normalize_gemini_model(model).starts_with("gemini-3.5-flash-lite")
}

/// The most output tokens a non-streaming Gemini API call may ask for without a continuation
/// token: 32,768 on Gemini 4 Carbon and Argon, which answer a larger `maxOutputTokens` with a
/// 400 (<https://aistudio.google.com/docs/long-decode?generate-content=true>). Streaming calls
/// and the other models are not capped this way.
pub(crate) fn unary_output_cap(model: &str) -> Option<u32> {
    let m = normalize_gemini_model(model);
    (m.starts_with("gemini-4-carbon") || m.starts_with("gemini-4-argon")).then_some(32_768)
}

/// A Gemini 3+ `thinkingLevel`, lowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl ThinkingLevel {
    pub(crate) fn wire(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
            Self::XHigh => "XHIGH",
        }
    }
}

/// The `thinkingLevel` values a Gemini 3+ model accepts, lowest first, from the thinking guide
/// (<https://aistudio.google.com/docs/thinking>, December 2026). None of these models can turn
/// thinking off; `MINIMAL` is the closest where it exists. Unknown 3.x models are assumed to
/// take the Flash set, and unknown later models the Gemini 4 Carbon set, which every Gemini 4
/// model accepts.
pub(crate) fn gemini_thinking_levels(model: &str) -> &'static [ThinkingLevel] {
    use ThinkingLevel::*;
    const LMH: &[ThinkingLevel] = &[Low, Medium, High];
    const LMHX: &[ThinkingLevel] = &[Low, Medium, High, XHigh];
    const MIN_LMH: &[ThinkingLevel] = &[Minimal, Low, Medium, High];
    let m = normalize_gemini_model(model);
    if m.starts_with("gemini-4-neon") || m.starts_with("gemini-4-hydrogen") {
        LMHX
    } else if m.starts_with("gemini-3-pro") {
        &[Low, High]
    } else if m.starts_with("gemini-3.8-flash") || m.starts_with("gemini-3.1-pro") {
        LMH
    } else if gemini_version(m).is_some_and(|(major, _)| major == 3) {
        MIN_LMH
    } else {
        LMH
    }
}

/// The level `effort` asks for on a model accepting `levels`, and whether that level had to
/// change to one the model accepts. `Minimal` and `Max` are the model's lowest and highest
/// level, as [`ReasoningEffort`] documents; `None` asks for `MINIMAL`, the closest Gemini 3+
/// comes to no thinking.
pub(crate) fn requested_thinking_level(
    effort: ReasoningEffort,
    levels: &[ThinkingLevel],
) -> Option<(ThinkingLevel, bool)> {
    let lowest = *levels.first()?;
    let highest = *levels.last()?;
    let wanted = match effort {
        ReasoningEffort::Minimal => return Some((lowest, false)),
        ReasoningEffort::Max => return Some((highest, false)),
        ReasoningEffort::None => ThinkingLevel::Minimal,
        ReasoningEffort::Low => ThinkingLevel::Low,
        ReasoningEffort::Medium => ThinkingLevel::Medium,
        ReasoningEffort::High => ThinkingLevel::High,
        ReasoningEffort::XHigh => ThinkingLevel::XHigh,
        // A newer effort level is left to the provider default.
        _ => return None,
    };
    Some(nearest_thinking_level(wanted, levels))
}

/// The accepted level nearest `wanted` (the higher one on a tie), and whether it differs.
pub(crate) fn nearest_thinking_level(
    wanted: ThinkingLevel,
    levels: &[ThinkingLevel],
) -> (ThinkingLevel, bool) {
    if levels.contains(&wanted) {
        return (wanted, false);
    }
    let distance = |l: ThinkingLevel| (l as i32 - wanted as i32).unsigned_abs();
    let nearest = levels
        .iter()
        .copied()
        .min_by_key(|l| (distance(*l), std::cmp::Reverse(*l)))
        .unwrap_or(wanted);
    (nearest, true)
}

impl GeminiAdapter {
    /// Builds an adapter for the Gemini API at `base_url`, which includes the API version
    /// (for example `https://generativelanguage.googleapis.com/v1beta`).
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
            vertex_mode: false,
            vertex_regional_location: None,
            max_continuations: DEFAULT_GEMINI_MAX_CONTINUATIONS,
            resume_streams: false,
        }
    }

    #[cfg(feature = "vertex")]
    pub(crate) fn with_vertex_mode(mut self) -> Self {
        self.vertex_mode = true;
        self
    }

    /// Records the Vertex AI location requests go to, so Flex PayGo, served only from `global`
    /// (<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo>), is refused or
    /// dropped elsewhere.
    #[cfg(feature = "vertex")]
    pub(crate) fn with_vertex_location(mut self, location: &str) -> Self {
        self.vertex_regional_location = (location != "global").then(|| location.to_string());
        self
    }

    #[cfg(feature = "vertex")]
    pub(crate) fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Sets how many follow-up requests one call may make to continue a long response
    /// (default 16).
    ///
    /// Gemini 4 stops a response that reaches the per-request output limit (32,768 or 65,536
    /// tokens) with finish reason `CONTINUATION` and a `continuationToken`. The adapter then
    /// resends the same request with that token, up to this many times, and returns the hops
    /// as one response (unary) or one stream: content in order, usage added up across hops.
    /// `maxOutputTokens` stays the caller's total for all hops, as Google requires. `0`
    /// turns this off, and a response still stopped by `CONTINUATION` ends with
    /// [`FinishReason::Length`].
    ///
    /// Gemini 4 Carbon and Argon refuse a non-streaming `maxOutputTokens` above 32,768
    /// without a token, so a larger unary budget asks for 32,768 on the first request and
    /// continues from where it stops with the full budget. With continuations off, that budget
    /// is lowered to 32,768 with a warning, or refused under `DegradationPolicy::Strict`.
    pub fn with_max_continuations(mut self, max: u32) -> Self {
        self.max_continuations = max;
        self
    }

    /// Resumes a stream that drops after a mid-stream checkpoint (off by default).
    ///
    /// Once a Gemini 4 response is long, its stream carries a checkpoint about every 5,000
    /// tokens, and a dropped stream can be resumed from the latest one, with the output since
    /// generated again (<https://aistudio.google.com/docs/long-decode?generate-content=true>).
    /// To resume without showing text that is then replaced, the stream holds the output after
    /// each checkpoint back until the next, so it arrives in bursts. Off, output streams as it
    /// arrives, and a dropped stream ends with its partial output and a retryable
    /// [`LlmError::Transient`]. Resuming counts against
    /// [`with_max_continuations`](Self::with_max_continuations).
    pub fn with_stream_resume(mut self, on: bool) -> Self {
        self.resume_streams = on;
        self
    }

    /// Overrides the capabilities reported for `model`.
    ///
    /// Lookups try the model ID as given, then without a `models/` or
    /// `publishers/google/models/` prefix. Models without an override report native streaming,
    /// tools, JSON schema, reasoning, prompt caching, logprobs, vision, audio input and
    /// embeddings.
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
    ) -> Result<(Value, Vec<String>), LlmError> {
        let mut warnings = Vec::new();
        let folded = crate::protocols::tool_changes::fold_tool_changes(
            ctx,
            &self.endpoint_id,
            "Gemini generateContent",
            req,
            &mut warnings,
        )?;
        let req = folded.as_ref().unwrap_or(req);
        let in_place = crate::protocols::tool_changes::in_place_system_as_user(
            ctx,
            &self.endpoint_id,
            "Gemini generateContent",
            req,
            &mut warnings,
        )?;
        let req = in_place.as_ref().unwrap_or(req);
        let norm_model = normalize_gemini_model(&req.model);
        let caps = self
            .capabilities
            .get(&req.model)
            .or_else(|| self.capabilities.get(norm_model));
        let schema_plan = preflight_response_format(
            WireProtocol::GeminiGenerate,
            &self.endpoint_id,
            &req.model,
            caps,
            req.response_format.as_ref(),
            ctx.degradation,
            &mut warnings,
        )?;
        let builtin_tools = self.builtin_tool_specs(ctx, req, &mut warnings)?;
        if !req.mcp_servers.is_empty() {
            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    "mcp_servers",
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(
                "Gemini GenerateContent does not support remote mcp_servers; omitting mcp_servers"
                    .into(),
            );
        }
        crate::protocols::drop_context_management(
            ctx,
            req,
            &self.endpoint_id,
            "Gemini GenerateContent",
            &mut warnings,
        )?;
        crate::protocols::drop_provider_betas(
            ctx,
            req,
            &self.endpoint_id,
            "Gemini GenerateContent",
            &mut warnings,
        )?;

        // Filled while walking the history, so a tool result resolves to the nearest earlier
        // call with its id even when ids repeat across turns.
        let mut tool_names: HashMap<&str, &str> = HashMap::new();

        let mut system_parts: Vec<Value> = Vec::new();
        let mut contents: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System | Role::Developer => {
                    for block in &msg.content {
                        if let ContentBlock::Text { text, .. } = block {
                            system_parts.push(json!({ "text": text }));
                        }
                    }
                }
                Role::User | Role::Assistant | Role::Tool => {
                    let role = match msg.role {
                        Role::Assistant => "model",
                        Role::User | Role::Tool => "user",
                        _ => unreachable!(),
                    };
                    let mut parts: Vec<Value> = Vec::new();
                    // A Gemini thought signature with no thought text belongs on the next part
                    // (Gemini attaches it to a functionCall or text part).
                    let mut pending_signature: Option<&str> = None;
                    for block in &msg.content {
                        match block {
                            ContentBlock::Text { text, .. } => {
                                let mut part = json!({ "text": text });
                                if let Some(sig) = pending_signature.take() {
                                    part["thoughtSignature"] = Value::String(sig.to_string());
                                }
                                parts.push(part);
                            }
                            ContentBlock::Reasoning(rb) => {
                                // Only Gemini's own signed thoughts go back to Gemini; reasoning
                                // from other providers (or unsigned summaries) is dropped.
                                let Some(sig) = rb
                                    .signature
                                    .as_ref()
                                    .filter(|sig| sig.protocol == "gemini" && !rb.redacted)
                                else {
                                    continue;
                                };
                                match rb.text.as_deref().filter(|t| !t.is_empty()) {
                                    Some(text) => {
                                        if let Some(prev) = pending_signature.take() {
                                            parts.push(
                                                json!({ "text": "", "thoughtSignature": prev }),
                                            );
                                        }
                                        parts.push(json!({
                                            "thought": true,
                                            "text": text,
                                            "thoughtSignature": sig.value,
                                        }));
                                    }
                                    None => {
                                        if let Some(prev) = pending_signature.replace(&sig.value) {
                                            parts.push(
                                                json!({ "text": "", "thoughtSignature": prev }),
                                            );
                                        }
                                    }
                                }
                            }
                            ContentBlock::ToolUse {
                                id, name, input, ..
                            } => {
                                tool_names.insert(id.as_str(), name.as_str());
                                let mut fc = Map::new();
                                if !id.is_empty() {
                                    fc.insert("id".into(), Value::String(id.clone()));
                                }
                                fc.insert("name".into(), Value::String(name.clone()));
                                fc.insert("args".into(), input.clone());
                                let mut part = json!({ "functionCall": Value::Object(fc) });
                                if let Some(sig) = pending_signature.take() {
                                    part["thoughtSignature"] = Value::String(sig.to_string());
                                }
                                parts.push(part);
                            }
                            ContentBlock::ToolResult {
                                tool_use_id,
                                is_error,
                                content,
                                ..
                            } => {
                                let mut combined = String::new();
                                let mut json_resp = None;
                                let mut media_parts: Vec<Value> = Vec::new();
                                for c in content {
                                    match c {
                                        connectllm_core::ToolResultContent::Text { text } => {
                                            if !combined.is_empty() {
                                                combined.push('\n');
                                            }
                                            combined.push_str(text);
                                        }
                                        connectllm_core::ToolResultContent::Json { value } => {
                                            json_resp = Some(value.clone());
                                        }
                                        connectllm_core::ToolResultContent::Media {
                                            source,
                                            ..
                                        } => {
                                            media_parts.push(media_part(source).ok_or_else(
                                                || {
                                                    unknown_input(
                                                        "media source",
                                                        &self.endpoint_id,
                                                        &req.model,
                                                    )
                                                },
                                            )?);
                                        }
                                        connectllm_core::ToolResultContent::Opaque {
                                            provider,
                                            ..
                                        } => warnings.push(format!(
                                            "dropped a `{provider}` opaque tool result part that gemini cannot replay"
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
                                let resp_obj = match json_resp {
                                    Some(Value::Object(m)) => Value::Object(m),
                                    Some(other) => {
                                        if *is_error {
                                            json!({ "error": other })
                                        } else {
                                            json!({ "result": other })
                                        }
                                    }
                                    None => {
                                        if *is_error {
                                            json!({ "error": combined })
                                        } else {
                                            json!({ "result": combined })
                                        }
                                    }
                                };
                                let fn_name = tool_names
                                    .get(tool_use_id.as_str())
                                    .copied()
                                    .or(msg.name.as_deref())
                                    .unwrap_or(tool_use_id.as_str());
                                let mut fr = Map::new();
                                if !tool_use_id.is_empty() {
                                    fr.insert("id".into(), Value::String(tool_use_id.clone()));
                                }
                                fr.insert("name".into(), Value::String(fn_name.to_string()));
                                fr.insert("response".into(), resp_obj);
                                if !media_parts.is_empty() {
                                    fr.insert("parts".into(), Value::Array(media_parts));
                                }
                                parts.push(json!({ "functionResponse": Value::Object(fr) }));
                            }
                            ContentBlock::Media { source, detail, .. } => {
                                let mut part = media_part(source).ok_or_else(|| {
                                    unknown_input("media source", &self.endpoint_id, &req.model)
                                })?;
                                if let Some(level) = detail.as_deref().and_then(media_resolution) {
                                    // Per-part resolution is a Gemini 3+ field of the Gemini
                                    // API (v1beta); Vertex AI does not document it.
                                    if is_gemini_3_or_newer(&req.model) && !self.vertex_mode {
                                        part["mediaResolution"] = json!({ "level": level });
                                    } else {
                                        warnings.push(format!(
                                            "per-part media resolution is not available for `{}` on this endpoint; omitted detail",
                                            req.model
                                        ));
                                    }
                                }
                                parts.push(part);
                            }
                            ContentBlock::Compaction { .. } => {}
                            ContentBlock::Opaque { provider, item } => {
                                if let Some(item) = crate::protocols::replay_opaque(
                                    "gemini",
                                    provider,
                                    item,
                                    &mut warnings,
                                ) {
                                    parts.push(item.clone());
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
                    if let Some(sig) = pending_signature.take() {
                        parts.push(json!({ "text": "", "thoughtSignature": sig }));
                    }
                    crate::protocols::push_merging_role(&mut contents, role, "parts", parts);
                }
                _ => {
                    return Err(unknown_input("message role", &self.endpoint_id, &req.model));
                }
            }
        }

        if is_gemini_3_or_newer(&req.model) {
            self.preflight_history(ctx, &req.model, &mut contents, &mut warnings)?;
        }

        let mut body = Map::new();
        body.insert("contents".into(), Value::Array(contents));
        if !system_parts.is_empty() {
            body.insert("systemInstruction".into(), json!({ "parts": system_parts }));
        }

        let mut gen_cfg = Map::new();
        if let Some(max_tok) = req.max_output_tokens {
            gen_cfg.insert("maxOutputTokens".into(), json!(max_tok));
        }
        if is_gemini_36_rules(&req.model) {
            // Ignored by these models, and documented to become a 400 in later ones.
            let sampling: Vec<&str> = [
                req.temperature.map(|_| "temperature"),
                req.top_p.map(|_| "top_p"),
            ]
            .into_iter()
            .flatten()
            .collect();
            if !sampling.is_empty() {
                warnings.push(format!(
                    "`{}` ignores sampling parameters; omitted {}",
                    req.model,
                    sampling.join(", ")
                ));
            }
        } else {
            if let Some(temp) = req.temperature {
                gen_cfg.insert("temperature".into(), json!(temp));
            }
            if let Some(top_p) = req.top_p {
                gen_cfg.insert("topP".into(), json!(top_p));
            }
        }
        if !req.stop_sequences.is_empty() {
            gen_cfg.insert("stopSequences".into(), json!(req.stop_sequences));
        }
        if let Some(lp) = &req.logprobs {
            gen_cfg.insert("responseLogprobs".into(), Value::Bool(true));
            gen_cfg.insert("logprobs".into(), json!(lp.top_logprobs));
        }
        if let Some(reasoning) = &req.reasoning {
            let mut tc = Map::new();
            if is_gemini_3_or_newer(&req.model) {
                let levels = gemini_thinking_levels(&req.model);
                if let Some(eff) = reasoning.effort {
                    if let Some((level, changed)) = requested_thinking_level(eff, levels) {
                        if changed {
                            // The API returns 400 for a level the model does not accept.
                            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict)
                            {
                                return Err(LlmError::unsupported(
                                    format!("reasoning effort `{}`", eff.as_str()),
                                    self.endpoint_id.clone(),
                                    req.model.clone(),
                                ));
                            }
                            warnings.push(format!(
                                "`{}` does not accept reasoning effort `{}`{}; sent thinkingLevel {} instead",
                                req.model,
                                eff.as_str(),
                                if eff == ReasoningEffort::None {
                                    " (its thinking cannot be turned off)"
                                } else {
                                    ""
                                },
                                level.wire(),
                            ));
                        }
                        tc.insert("thinkingLevel".into(), Value::String(level.wire().into()));
                    }
                    if reasoning.budget_tokens.is_some() {
                        warnings.push(
                            "Gemini 3/4 uses thinkingLevel instead of thinkingBudget; ignoring thinkingBudget"
                                .into(),
                        );
                    }
                } else if let Some(budget) = reasoning.budget_tokens {
                    // Sending thinkingBudget to Gemini 3+ is deprecated (and a 400 next to a
                    // thinkingLevel), so a budget picks the nearest level the model accepts.
                    let wanted = match budget {
                        0..=2_048 => ThinkingLevel::Low,
                        2_049..=8_192 => ThinkingLevel::Medium,
                        8_193..=24_576 => ThinkingLevel::High,
                        _ => ThinkingLevel::XHigh,
                    };
                    let (level, _) = nearest_thinking_level(wanted, levels);
                    tc.insert("thinkingLevel".into(), Value::String(level.wire().into()));
                    warnings.push(format!(
                        "Gemini 3/4 deprecates thinkingBudget; mapped {budget} to thinkingLevel {}",
                        level.wire()
                    ));
                }
            } else {
                // Gemini 2.5 takes `thinkingBudget` and rejects `thinkingLevel`.
                let (min, max, can_disable) = gemini_25_budget_range(&req.model);
                let requested = reasoning.budget_tokens.or_else(|| {
                    reasoning.effort.and_then(|eff| match eff {
                        ReasoningEffort::None => Some(0),
                        // A small budget, raised to the model's minimum below.
                        ReasoningEffort::Minimal => Some(512),
                        ReasoningEffort::Low => Some(1_024),
                        ReasoningEffort::Medium => Some(8_192),
                        ReasoningEffort::High => Some(24_576),
                        ReasoningEffort::XHigh | ReasoningEffort::Max => Some(max),
                        // A newer effort level is left to the provider default.
                        _ => None,
                    })
                });
                if let Some(requested) = requested {
                    let budget = if requested == 0 && can_disable {
                        0
                    } else {
                        requested.clamp(min, max)
                    };
                    if budget != requested {
                        warnings.push(format!(
                            "Gemini thinkingBudget for `{}` must be {}{min}..={max}; clamped {requested} to {budget}",
                            req.model,
                            if can_disable { "0 or " } else { "" },
                        ));
                    }
                    if reasoning.budget_tokens.is_some() && reasoning.effort.is_some() {
                        warnings.push(
                            "Gemini 2.5 takes thinkingBudget only; used budget_tokens and ignored effort"
                                .into(),
                        );
                    }
                    tc.insert("thinkingBudget".into(), json!(budget));
                }
            }
            if let Some(inc) = reasoning.include_thoughts {
                tc.insert("includeThoughts".into(), Value::Bool(inc));
            }
            if !tc.is_empty() {
                gen_cfg.insert("thinkingConfig".into(), Value::Object(tc));
            }
        }

        match schema_plan {
            SchemaPlan::NoSchema => {}
            SchemaPlan::JsonObject => {
                gen_cfg.insert(
                    "responseMimeType".into(),
                    Value::String("application/json".into()),
                );
            }
            SchemaPlan::NativeSchema(schema) => {
                gen_cfg.insert(
                    "responseMimeType".into(),
                    Value::String("application/json".into()),
                );
                let field = if is_gemini_3_or_newer(&req.model) {
                    "responseJsonSchema"
                } else {
                    "responseSchema"
                };
                gen_cfg.insert(field.into(), schema);
            }
            SchemaPlan::PromptHint(schema) => {
                system_parts.push(json!({
                    "text": crate::schema::prompt_hint(&schema)
                }));
                body.insert("systemInstruction".into(), json!({ "parts": system_parts }));
            }
            SchemaPlan::EmulatedTool { .. } => {}
        }

        if !gen_cfg.is_empty() {
            body.insert("generationConfig".into(), Value::Object(gen_cfg));
        }

        if !req.tools.is_empty() {
            let decls: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    let mut d = json!({
                        "name": t.name,
                        "parameters": crate::schema::normalize_for_gemini(&t.parameters),
                    });
                    if let Some(desc) = &t.description {
                        d["description"] = Value::String(desc.clone());
                    }
                    d
                })
                .collect();
            body.insert("tools".into(), json!([{ "functionDeclarations": decls }]));
        }
        if !builtin_tools.is_empty() {
            let tools = body.entry("tools").or_insert_with(|| json!([]));
            if let Some(tools) = tools.as_array_mut() {
                tools.extend(builtin_tools);
            }
        }

        if let Some(choice) = &req.tool_choice {
            let cfg = match choice {
                ToolChoice::Auto => json!({ "mode": "AUTO" }),
                ToolChoice::None => json!({ "mode": "NONE" }),
                ToolChoice::Required => json!({ "mode": "ANY" }),
                ToolChoice::Named { name } => {
                    json!({ "mode": "ANY", "allowedFunctionNames": [name] })
                }
                _ => {
                    return Err(unknown_input("tool choice", &self.endpoint_id, &req.model));
                }
            };
            body.insert("toolConfig".into(), json!({ "functionCallingConfig": cfg }));
        }

        if let Some(store) = req.store {
            if self.vertex_mode {
                warnings.push("Vertex AI has no per-request `store` setting; omitted store".into());
            } else {
                // Overrides the project's logging setting for this request; projects created
                // from 26 October 2026 log by default, kept 55 days.
                body.insert("store".into(), Value::Bool(store));
            }
        }
        let mut tier = gemini_service_tier(ctx, req, &self.endpoint_id, &mut warnings)?;
        if tier == Some("flex")
            && let Some(location) = &self.vertex_regional_location
        {
            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    format!(
                        "service tier `flex` on Vertex AI location `{location}` \
                         (Flex PayGo is served only from `global`)"
                    ),
                    &self.endpoint_id,
                    req.model.clone(),
                ));
            }
            warnings.push(format!(
                "Vertex AI serves Flex PayGo only from the `global` location, not \
                 `{location}`; omitted service_tier"
            ));
            tier = None;
        }
        if let Some(tier) = tier
            && !self.vertex_mode
        {
            // Vertex AI selects the tier with request headers instead (`request_headers`).
            body.insert("serviceTier".into(), Value::String(tier.into()));
        }

        for (k, v) in &req.extra_params {
            super::validate_extra(k)?;
            body.insert(k.clone(), v.clone());
        }

        Ok((Value::Object(body), warnings))
    }

    /// The Gemini tools for [`ChatRequest::builtin_tools`]: Google Search grounding
    /// (`google_search`), `url_context`, `code_execution`, and `gemini` provider tools
    /// verbatim. Others, and web-search options Gemini has no field for, fail under `Strict`
    /// and are dropped with a warning otherwise.
    fn builtin_tool_specs(
        &self,
        ctx: &CallContext,
        req: &ChatRequest,
        warnings: &mut Vec<String>,
    ) -> Result<Vec<Value>, LlmError> {
        let strict = matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict);
        let unsupported = |what: String, warnings: &mut Vec<String>| {
            if strict {
                return Err(LlmError::unsupported(
                    what,
                    self.endpoint_id.clone(),
                    req.model.clone(),
                ));
            }
            warnings.push(format!(
                "Gemini GenerateContent does not support {what}; omitted"
            ));
            Ok(())
        };
        let mut specs = Vec::with_capacity(req.builtin_tools.len());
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
                        unsupported(
                            "web_search limits, domain filters or user location".into(),
                            warnings,
                        )?;
                    }
                    specs.push(json!({ "google_search": {} }));
                }
                BuiltinTool::UrlContext {} => specs.push(json!({ "url_context": {} })),
                BuiltinTool::CodeExecution {} => specs.push(json!({ "code_execution": {} })),
                BuiltinTool::Provider { provider, spec } if provider == "gemini" => {
                    specs.push(spec.clone());
                }
                other => unsupported(format!("builtin tool `{}`", other.name()), warnings)?,
            }
        }
        Ok(specs)
    }

    /// Extra headers for a chat request: on Vertex AI, the Flex or Priority PayGo tier
    /// (<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/flex-paygo>), which the
    /// Gemini API takes as the body's `serviceTier` instead. Flex is left out outside the
    /// `global` location, where `build_request_body` has already refused or dropped it.
    fn request_headers(&self, req: &ChatRequest) -> Vec<(String, String)> {
        let tier = req.service_tier.as_deref().map(str::to_ascii_lowercase);
        match tier.as_deref() {
            Some("flex") if self.vertex_regional_location.is_some() => Vec::new(),
            Some(tier @ ("flex" | "priority")) if self.vertex_mode => vec![
                ("x-vertex-ai-llm-request-type".into(), "shared".into()),
                ("x-vertex-ai-llm-shared-request-type".into(), tier.into()),
            ],
            _ => Vec::new(),
        }
    }

    /// Fixes, before sending, history that Gemini 3 and later reject with a 400:
    ///
    /// - The first `functionCall` of each model step in the current turn (everything after
    ///   the last user content that is not only function responses) must carry a thought
    ///   signature. History from another provider, after a failover for example, has none, so
    ///   the documented dummy signature that skips validation is added, with a warning.
    /// - Gemini 3.6 Flash, 3.5 Flash-Lite and later reject a trailing `model` turn (prefill).
    ///   It is an error under `Strict` and dropped with a warning otherwise.
    fn preflight_history(
        &self,
        ctx: &CallContext,
        model: &str,
        contents: &mut Vec<Value>,
        warnings: &mut Vec<String>,
    ) -> Result<(), LlmError> {
        let is_function_response = |part: &Value| part.get("functionResponse").is_some();
        let turn_start = contents
            .iter()
            .rposition(|c| {
                c["role"] == "user"
                    && c["parts"]
                        .as_array()
                        .is_some_and(|parts| !parts.iter().all(is_function_response))
            })
            .map_or(0, |i| i + 1);
        let mut unsigned = 0;
        for content in &mut contents[turn_start..] {
            if content["role"] != "model" {
                continue;
            }
            let first_call = content["parts"]
                .as_array_mut()
                .and_then(|parts| parts.iter_mut().find(|p| p.get("functionCall").is_some()));
            if let Some(part) = first_call
                && part.get("thoughtSignature").is_none()
            {
                part["thoughtSignature"] = Value::String(SKIP_THOUGHT_SIGNATURE_VALIDATOR.into());
                unsigned += 1;
            }
        }
        if unsigned > 0 {
            warnings.push(format!(
                "{unsigned} function call(s) in the current turn had no Gemini thought signature \
                 (history from another model?); sent the documented `{SKIP_THOUGHT_SIGNATURE_VALIDATOR}` \
                 signature, which may lower reasoning quality"
            ));
        }

        if is_gemini_36_rules(model) && contents.last().is_some_and(|c| c["role"] == "model") {
            if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                return Err(LlmError::unsupported(
                    "a trailing assistant message (prefill)",
                    self.endpoint_id.clone(),
                    model.to_string(),
                ));
            }
            contents.pop();
            warnings.push(format!(
                "`{model}` rejects a trailing model turn (prefill); dropped the last assistant message"
            ));
        }
        Ok(())
    }

    pub(crate) fn build_count_tokens_body(
        &self,
        ctx: &CallContext,
        req: &TokenCountRequest,
    ) -> Result<(Value, Vec<String>), LlmError> {
        let chat_req = match &req.input {
            TokenCountInput::Chat(chat_req) => {
                let mut cloned = (**chat_req).clone();
                if !req.model.is_empty() {
                    cloned.model = req.model.clone();
                }
                cloned
            }
            TokenCountInput::Text { text } => {
                ChatRequest::new(req.model.clone(), vec![Message::user(text.clone())])
            }
            _ => {
                return Err(unknown_input(
                    "token count input",
                    &self.endpoint_id,
                    &req.model,
                ));
            }
        };
        let (mut gen_body, warnings) = self.build_request_body(ctx, &chat_req)?;
        if self.vertex_mode {
            return Ok((gen_body, warnings));
        }
        let is_contents_only = gen_body
            .as_object()
            .is_some_and(|obj| obj.len() == 1 && obj.contains_key("contents"));
        if is_contents_only {
            return Ok((gen_body, warnings));
        }
        if let Some(obj) = gen_body.as_object_mut() {
            obj.insert(
                "model".into(),
                Value::String(format!(
                    "models/{}",
                    normalize_gemini_model(&chat_req.model)
                )),
            );
        }
        Ok((json!({ "generateContentRequest": gen_body }), warnings))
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
            message: format!("invalid Gemini countTokens JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        let input_tokens = val
            .get("totalTokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| LlmError::InvalidRequest {
                message: "Gemini countTokens response missing `totalTokens`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string())
                        .with_provider_request_id(provider_request_id.clone()),
                ),
            })?;
        let cached_input_tokens = val.get("cachedContentTokenCount").and_then(Value::as_u64);
        let resolved_protocol = if self.vertex_mode {
            "vertex_generate"
        } else {
            "gemini_generate"
        };

        Ok({
            let mut resp = TokenCountResponse::default();
            resp.input_tokens = input_tokens;
            resp.cached_input_tokens = cached_input_tokens;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = resolved_protocol.into();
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

    pub(crate) fn parse_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid Gemini JSON: {err}"),
            provenance: Box::new(
                ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                    .with_model(model.to_string())
                    .with_provider_request_id(provider_request_id.clone()),
            ),
        })?;
        self.parse_response_value(model, val, provider_request_id, total_latency_ms, warnings)
    }

    /// [`Self::parse_response`] for a body that is already parsed, such as one row of a batch
    /// result file.
    pub(crate) fn parse_response_value(
        &self,
        model: &str,
        val: Value,
        provider_request_id: Option<String>,
        total_latency_ms: u64,
        warnings: Vec<String>,
    ) -> Result<ChatResponse, LlmError> {
        let candidate = match val
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            Some(c) => c,
            None => {
                if let Some(reason) = val
                    .get("promptFeedback")
                    .and_then(|pf| pf.get("blockReason"))
                    .and_then(Value::as_str)
                {
                    return Err(LlmError::ContentFiltered {
                        message: format!("Gemini blocked prompt: {reason}"),
                        provenance: Box::new(
                            ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                                .with_model(model.to_string())
                                .with_provider_request_id(provider_request_id),
                        ),
                    });
                }
                return Err(LlmError::InvalidRequest {
                    message: "Gemini response missing `candidates[0]`".into(),
                    provenance: Box::new(
                        ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                            .with_model(model.to_string())
                            .with_provider_request_id(provider_request_id),
                    ),
                });
            }
        };

        let mut blocks: Vec<ContentBlock> = Vec::new();
        let mut saw_tool_call = false;
        let mut tool_idx = 0usize;
        let mut call_id_prefix: Option<String> = None;

        if let Some(parts) = candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        {
            for part in parts {
                let sig = part
                    .get("thoughtSignature")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let is_thought = part
                    .get("thought")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                if is_thought {
                    let text = part.get("text").and_then(Value::as_str).map(str::to_string);
                    blocks.push(ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.text = text;
                        block.signature = sig.map(|s| OpaqueToken::new("gemini", s));
                        block
                    }));
                } else if let Some(fc) = part.get("functionCall") {
                    saw_tool_call = true;
                    tool_idx += 1;
                    if let Some(s) = sig {
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.signature = Some(OpaqueToken::new("gemini", s));
                            block
                        }));
                    }
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            let prefix =
                                call_id_prefix.get_or_insert_with(synthetic_call_id_prefix);
                            format!("{prefix}_{tool_idx}")
                        });
                    let name = fc
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let args = fc.get("args").cloned().unwrap_or(json!({}));
                    blocks.push(ContentBlock::ToolUse {
                        id,
                        name,
                        input: args,
                        provider_item_id: None,
                        extra: Default::default(),
                    });
                } else if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if let Some(s) = sig {
                        blocks.push(ContentBlock::Reasoning({
                            let mut block = ReasoningBlock::default();
                            block.signature = Some(OpaqueToken::new("gemini", s));
                            block
                        }));
                    }
                    blocks.push(ContentBlock::text(text));
                } else if part.as_object().is_some_and(|o| !o.is_empty()) {
                    // Code execution, inline media and other parts the IR does not model are
                    // kept whole, thought signature included, and replayed verbatim.
                    blocks.push(ContentBlock::opaque("gemini", part.clone()));
                }
            }
        }

        let logprobs = parse_gemini_logprobs(candidate.get("logprobsResult"));
        let finish_reason = finish_with_tool_calls(
            map_finish_reason(candidate.get("finishReason").and_then(Value::as_str)),
            saw_tool_call,
        );
        let mut usage = val
            .get("usageMetadata")
            .map(parse_usage)
            .unwrap_or_default();
        if let Some(grounding) = candidate.get("groundingMetadata") {
            let searches = grounding_search_calls(model, grounding);
            if searches > 0 {
                usage
                    .server_tool_calls
                    .insert("web_search".into(), searches);
            }
        }
        let resolved_model = val
            .get("modelVersion")
            .and_then(Value::as_str)
            .unwrap_or(model)
            .to_string();

        Ok({
            let mut resp = ChatResponse::new(Message::new(Role::Assistant, blocks), finish_reason);
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "gemini_generate".into();
                meta.resolved_model = resolved_model;
                meta.provider_request_id = provider_request_id;
                meta.provider_response_id = val
                    .get("responseId")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                meta.total_latency_ms = total_latency_ms;
                meta.attempt_count = 1;
                meta.warnings = warnings;
                meta.stop_details = stop_details(candidate);
                meta
            };
            resp.logprobs = logprobs;
            resp.raw = Some(val);
            resp
        })
    }

    pub(crate) fn build_embed_request_body(
        &self,
        req: &EmbeddingRequest,
    ) -> Result<(String, Value), LlmError> {
        let model = normalize_gemini_model(&req.model);
        let model_segment = gemini_model_path(&self.endpoint_id, model)?;
        let task = EmbeddingTaskEncoding::for_model(model, req.task);
        let task_type = task.task_type;
        let inputs: Vec<String> = req.inputs.iter().map(|t| task.text(t)).collect();

        if inputs.len() == 1 {
            let mut body = json!({
                "model": format!("models/{model}"),
                "content": { "parts": [{ "text": inputs[0] }] },
            });
            if let Some(tt) = task_type {
                body["taskType"] = Value::String(tt.into());
            }
            if let Some(dim) = req.dimensions {
                body["outputDimensionality"] = json!(dim);
            }
            Ok((format!("/models/{model_segment}:embedContent"), body))
        } else {
            let requests: Vec<Value> = inputs
                .iter()
                .map(|text| {
                    let mut item = json!({
                        "model": format!("models/{model}"),
                        "content": { "parts": [{ "text": text }] },
                    });
                    if let Some(tt) = task_type {
                        item["taskType"] = Value::String(tt.into());
                    }
                    if let Some(dim) = req.dimensions {
                        item["outputDimensionality"] = json!(dim);
                    }
                    item
                })
                .collect();
            Ok((
                format!("/models/{model_segment}:batchEmbedContents"),
                json!({ "requests": requests }),
            ))
        }
    }

    pub(crate) fn parse_embed_response(
        &self,
        model: &str,
        body: &[u8],
        provider_request_id: Option<String>,
        total_latency_ms: u64,
    ) -> Result<EmbeddingResponse, LlmError> {
        let fail = |usage| {
            super::embedding_failure(&self.endpoint_id, model, provider_request_id.clone(), usage)
        };
        let val: Value = serde_json::from_slice(body).map_err(|_| fail(Usage::default()))?;
        let usage = val
            .get("usageMetadata")
            .map(parse_usage)
            .unwrap_or_default();
        let rows = val
            .get("embedding")
            .map(std::slice::from_ref)
            .or_else(|| val["embeddings"].as_array().map(Vec::as_slice))
            .ok_or_else(|| fail(usage.clone()))?;
        let embeddings = rows
            .iter()
            .map(|obj| super::embedding_vector(&obj["values"]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| fail(usage.clone()))?;
        super::validate_embeddings(&embeddings, None, None).map_err(|_| fail(usage.clone()))?;
        Ok({
            let mut resp = EmbeddingResponse::default();
            resp.dimensions = embeddings[0].len() as u32;
            resp.embeddings = embeddings;
            resp.usage = usage;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = "gemini_generate".into();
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

/// Maps a Gemini `finishReason` (<https://aistudio.google.com/api-reference/generate-content>).
///
/// `CONTINUATION` reaches here only when the adapter did not follow it (continuations
/// disabled or the hop limit reached), so the output is cut short: `Length`.
fn map_finish_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("STOP") => FinishReason::Stop,
        Some("MAX_TOKENS" | "CONTINUATION") => FinishReason::Length,
        // Filters outside the model: safety, recitation, blocklists, PII, unsupported
        // languages, escalation rules and account-level Prohibited Use Policy limits.
        Some(
            "SAFETY"
            | "RECITATION"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "LANGUAGE"
            | "ESCALATION"
            | "PUP_LIMITED_DISABLED"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT"
            | "IMAGE_RECITATION",
        ) => FinishReason::ContentFilter,
        // The model produced an unusable tool call or response, or no image when one was
        // expected; nothing to act on.
        Some(
            "MALFORMED_FUNCTION_CALL"
            | "UNEXPECTED_TOOL_CALL"
            | "TOO_MANY_TOOL_CALLS"
            | "MISSING_THOUGHT_SIGNATURE"
            | "MALFORMED_RESPONSE"
            | "NO_IMAGE"
            | "IMAGE_OTHER",
        ) => FinishReason::Error,
        // `OTHER` is documented as "Unknown reason".
        _ => FinishReason::Unknown,
    }
}

/// The candidate's `finishReason` and `finishMessage` for [`ResponseMeta::stop_details`],
/// when it stopped for anything but `STOP` or `MAX_TOKENS`.
fn stop_details(candidate: &Value) -> Option<Value> {
    let reason = candidate.get("finishReason").and_then(Value::as_str)?;
    if matches!(reason, "STOP" | "MAX_TOKENS") {
        return None;
    }
    let mut details = Map::new();
    details.insert("finishReason".into(), Value::String(reason.into()));
    if let Some(message) = candidate.get("finishMessage").filter(|m| m.is_string()) {
        details.insert("finishMessage".into(), message.clone());
    }
    Some(Value::Object(details))
}

/// The token to continue a response that stopped with `CONTINUATION`
/// (<https://aistudio.google.com/docs/long-decode>), sent back as the top-level
/// `continuationToken` of an otherwise identical request.
fn continuation_token(response: &Value) -> Option<&str> {
    resumable_token(response, false)
}

/// The candidate's `continuationToken` when it stopped with `CONTINUATION`, or also with
/// `MAX_TOKENS` when `after_max_tokens` is set: a response cut at its `maxOutputTokens` still
/// carries a token, and the same request with that token and a higher `maxOutputTokens`
/// goes on from there (<https://aistudio.google.com/docs/long-decode?generate-content=true>).
fn resumable_token(response: &Value, after_max_tokens: bool) -> Option<&str> {
    let candidate = response.get("candidates")?.as_array()?.first()?;
    match candidate.get("finishReason").and_then(Value::as_str) {
        Some("CONTINUATION") => {}
        Some("MAX_TOKENS") if after_max_tokens => {}
        _ => return None,
    }
    candidate
        .get("continuationToken")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
}

/// Adds the counts in `usage` (a `usageMetadata` object) to `total`. Google bills every
/// continuation hop and reports each hop's usage on its own, so the hops' fields add up to
/// the bill. Non-numeric fields (such as `serviceTier`) keep the latest value.
fn add_usage_metadata(total: &mut Map<String, Value>, usage: &Value) {
    let Some(usage) = usage.as_object() else {
        return;
    };
    for (key, value) in usage {
        match (total.get_mut(key), value.as_u64()) {
            (Some(Value::Number(sum)), Some(add)) => {
                *sum = sum.as_u64().unwrap_or(0).saturating_add(add).into();
            }
            _ => {
                total.insert(key.clone(), value.clone());
            }
        }
    }
}

/// A text part with nothing but `text` and an optional `thought` flag: no signature, so it can
/// be joined to a neighbour of the same kind without breaking a signature's part.
fn is_plain_text_part(part: &Value) -> bool {
    part.as_object().is_some_and(|o| {
        o.get("text").is_some_and(Value::is_string)
            && o.keys().all(|k| k == "text" || k == "thought")
    })
}

/// Joins the hops of a continued response into one response: the parts of every hop in order,
/// as one model turn (unsigned text continuing unsigned text of the same kind is joined, and
/// empty unsigned text parts are dropped), the last hop's finish reason, and the hops' usage
/// added up.
fn merge_continuation_hops(mut hops: Vec<Value>) -> Value {
    let mut parts: Vec<Value> = Vec::new();
    let mut usage = Map::new();
    for hop in &hops {
        if let Some(u) = hop.get("usageMetadata") {
            add_usage_metadata(&mut usage, u);
        }
        let hop_parts = hop
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array);
        for part in hop_parts.into_iter().flatten() {
            if is_plain_text_part(part) && part["text"] == "" {
                continue;
            }
            match parts.last_mut() {
                Some(prev)
                    if is_plain_text_part(prev)
                        && is_plain_text_part(part)
                        && prev.get("thought") == part.get("thought") =>
                {
                    let joined = format!(
                        "{}{}",
                        prev["text"].as_str().unwrap_or(""),
                        part["text"].as_str().unwrap_or("")
                    );
                    prev["text"] = Value::String(joined);
                }
                _ => parts.push(part.clone()),
            }
        }
    }
    let mut candidate = hops
        .last()
        .and_then(|h| h.pointer("/candidates/0"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(c) = candidate.as_object_mut() {
        c.remove("continuationToken");
        c.insert("content".into(), json!({ "role": "model", "parts": parts }));
    }
    let mut merged = hops.swap_remove(0);
    merged["candidates"] = json!([candidate]);
    if !usage.is_empty() {
        merged["usageMetadata"] = Value::Object(usage);
    }
    merged
}

/// A response that produced function calls reports them as `ToolCalls` unless Gemini gave a
/// more specific reason than `STOP`.
fn finish_with_tool_calls(reason: FinishReason, saw_tool_call: bool) -> FinishReason {
    if saw_tool_call && matches!(reason, FinishReason::Stop | FinishReason::Unknown) {
        FinishReason::ToolCalls
    } else {
        reason
    }
}

/// Parses a Gemini / Vertex `usageMetadata` object. Output tokens include thinking tokens.
pub(crate) fn parse_usage(u: &Value) -> Usage {
    let candidates = u
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = u.get("thoughtsTokenCount").and_then(Value::as_u64);
    let mut usage = Usage::default();
    usage.mark_counts(
        u.get("promptTokenCount").is_some_and(Value::is_u64),
        u.get("candidatesTokenCount").is_some_and(Value::is_u64),
    );
    // Tool-use prompt tokens (search results, fetched URLs) are counted apart from the
    // prompt and billed at the input rate.
    usage.input_tokens = u
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .saturating_add(
            u.get("toolUsePromptTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
    usage.output_tokens = candidates.saturating_add(thoughts.unwrap_or(0));
    usage.reasoning_tokens = thoughts;
    usage.cached_input_tokens = u.get("cachedContentTokenCount").and_then(Value::as_u64);
    usage.service_tier = served_tier(u);
    usage
}

/// The tier that served a request, from the Gemini API's `usageMetadata.serviceTier` or
/// Vertex AI's `usageMetadata.trafficType`, as `standard`, `flex`, `priority` or
/// `provisioned`.
fn served_tier(u: &Value) -> Option<String> {
    if let Some(tier) = u.get("serviceTier").and_then(Value::as_str) {
        let tier = tier.to_ascii_lowercase();
        let tier = tier.strip_prefix("service_tier_").unwrap_or(&tier);
        return match tier {
            "" | "unspecified" => None,
            tier => Some(tier.to_string()),
        };
    }
    match u.get("trafficType").and_then(Value::as_str)? {
        "ON_DEMAND" => Some("standard".into()),
        "ON_DEMAND_FLEX" => Some("flex".into()),
        "ON_DEMAND_PRIORITY" => Some("priority".into()),
        "PROVISIONED_THROUGHPUT" => Some("provisioned".into()),
        _ => None,
    }
}

/// Billable Google Search grounding calls in a candidate's `groundingMetadata`: one per
/// search query on Gemini 3 and later, one per grounded prompt on earlier models
/// (<https://aistudio.google.com/docs/pricing>).
fn grounding_search_calls(model: &str, grounding: &Value) -> u64 {
    let queries = grounding
        .get("webSearchQueries")
        .and_then(Value::as_array)
        .map_or(0, |q| {
            q.iter()
                .filter(|q| q.as_str().is_some_and(|q| !q.is_empty()))
                .count() as u64
        });
    if queries == 0 || is_gemini_3_or_newer(model) {
        queries
    } else {
        1
    }
}

fn parse_gemini_logprobs(val: Option<&Value>) -> Vec<TokenLogProb> {
    let Some(lp) = val else {
        return Vec::new();
    };
    let chosen = lp
        .get("chosenCandidates")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let top_arr = lp
        .get("topCandidates")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    chosen
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let token = c.get("token")?.as_str()?.to_string();
            let logprob = c.get("logProbability")?.as_f64()?;
            let top_logprobs = top_arr
                .get(i)
                .and_then(|t| t.get("candidates"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|cand| {
                            Some(TopLogProb {
                                token: cand.get("token")?.as_str()?.to_string(),
                                logprob: cand.get("logProbability")?.as_f64()?,
                                bytes: None,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            Some(TokenLogProb {
                token,
                logprob,
                bytes: None,
                top_logprobs,
            })
        })
        .collect()
}

pub(crate) struct GeminiStreamDecoder {
    meta: StreamMeta,
    finish_reason: Option<FinishReason>,
    usage: Usage,
    saw_tool_call: bool,
    tool_seq: usize,
    call_id_prefix: Option<String>,
    next_block: usize,
    reasoning_block: Option<usize>,
    reasoning_sig: Option<String>,
    text: Option<OpenText>,
    parser: SseParser,
    /// The usage of the continuation hops before the current one, added up.
    usage_before: Map<String, Value>,
    /// The current hop's latest `usageMetadata` (cumulative within a hop's stream).
    hop_usage: Option<Value>,
    /// The `continuationToken` of a hop that finished with `CONTINUATION`.
    continuation: Option<String>,
    /// The candidate's `finishReason` and `finishMessage`, for `ResponseMeta::stop_details`.
    stop_details: Option<Value>,
    late_warnings: Vec<String>,
    /// The latest `groundingMetadata`, turned into citations and search counts at the end.
    grounding: Option<Value>,
    /// The latest mid-stream checkpoint of the current hop, and the decoder's state there.
    resume: Option<Box<Resume>>,
    /// Events decoded since the latest checkpoint, held back until the next one.
    pending: Vec<Result<StreamEvent, LlmError>>,
    /// The checkpoint token of the frame being decoded.
    frame_checkpoint: Option<String>,
    /// Whether checkpoints are recorded (and output held back to them) for resuming.
    checkpoints: bool,
}

/// A mid-stream checkpoint: Gemini 4 streams carry a `continuationToken` on a chunk without a
/// `finishReason` every 5,000 tokens or so once a response is long (after the first 32,768
/// tokens on Carbon and Argon, 65,536 on Neon and Hydrogen). A dropped stream resumes from
/// the latest one with that token, and the output since it is discarded
/// (<https://aistudio.google.com/docs/long-decode?generate-content=true>).
struct Resume {
    token: String,
    at: DecoderSnapshot,
}

/// The decoder state that output changes: what a resume rolls back to.
struct DecoderSnapshot {
    usage: Usage,
    saw_tool_call: bool,
    tool_seq: usize,
    next_block: usize,
    reasoning_block: Option<usize>,
    reasoning_sig: Option<String>,
    text: Option<OpenText>,
    hop_usage: Option<Value>,
    grounding: Option<Value>,
}

/// The text block a stream is appending to. Gemini streams one logical text part over several
/// chunks and may put its thought signature on any of them, often on a final part with empty
/// text, so each text block reserves the index before it for that signature. Replay then puts
/// the signature back on the text part, as in a unary response.
#[derive(Clone, Copy)]
struct OpenText {
    signature_slot: usize,
    index: usize,
    signed: bool,
}

impl GeminiStreamDecoder {
    pub(crate) fn new(
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            meta: StreamMeta::new(
                "gemini_generate",
                endpoint_id,
                model,
                provider_request_id,
                warnings,
            ),
            finish_reason: None,
            usage: Usage::default(),
            saw_tool_call: false,
            tool_seq: 0,
            call_id_prefix: None,
            next_block: 0,
            reasoning_block: None,
            reasoning_sig: None,
            text: None,
            parser: SseParser::new(),
            usage_before: Map::new(),
            hop_usage: None,
            continuation: None,
            stop_details: None,
            late_warnings: Vec::new(),
            grounding: None,
            resume: None,
            pending: Vec::new(),
            frame_checkpoint: None,
            checkpoints: false,
        }
    }

    /// Records mid-stream checkpoints, holding the output after each back until the next, so
    /// a dropped stream can resume from the latest.
    pub(crate) fn with_checkpoints(mut self, on: bool) -> Self {
        self.checkpoints = on;
        self
    }

    fn snapshot(&self) -> DecoderSnapshot {
        DecoderSnapshot {
            usage: self.usage.clone(),
            saw_tool_call: self.saw_tool_call,
            tool_seq: self.tool_seq,
            next_block: self.next_block,
            reasoning_block: self.reasoning_block,
            reasoning_sig: self.reasoning_sig.clone(),
            text: self.text,
            hop_usage: self.hop_usage.clone(),
            grounding: self.grounding.clone(),
        }
    }

    /// When the stream ended (dropped, or closed without a `finishReason`) after a mid-stream
    /// checkpoint, the token to resume with. The output since the checkpoint has not been
    /// emitted.
    pub(crate) fn resume_token(&self) -> Option<&str> {
        if self.meta.is_finished() || self.finish_reason.is_some() {
            return None;
        }
        self.resume.as_ref().map(|r| r.token.as_str())
    }

    /// Rolls back to the latest checkpoint, discarding the output held back since, and starts
    /// decoding the resumed stream as the next hop: its usage adds to the usage up to the
    /// checkpoint, which Google bills.
    pub(crate) fn resume_from_checkpoint(&mut self) {
        let Some(resume) = self.resume.take() else {
            return;
        };
        let at = resume.at;
        self.pending.clear();
        self.usage = at.usage;
        self.saw_tool_call = at.saw_tool_call;
        self.tool_seq = at.tool_seq;
        self.next_block = at.next_block;
        self.reasoning_block = at.reasoning_block;
        self.reasoning_sig = at.reasoning_sig;
        self.text = at.text;
        self.hop_usage = at.hop_usage;
        self.grounding = at.grounding;
        self.begin_continuation();
    }

    /// The output held back since the latest checkpoint, for a stream that ends without
    /// resuming: it is part of the partial response.
    pub(crate) fn take_pending(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        self.resume = None;
        std::mem::take(&mut self.pending)
    }

    fn alloc_block(&mut self) -> usize {
        let idx = self.next_block;
        self.next_block += 1;
        idx
    }

    /// Allocates a block that is not text or reasoning (a tool call, an opaque part), which
    /// ends the open text and reasoning blocks: later text or thoughts start new ones, keeping
    /// the parts in order.
    fn alloc_other_block(&mut self) -> usize {
        self.text = None;
        self.reasoning_block = None;
        self.reasoning_sig = None;
        self.alloc_block()
    }

    /// The open text block, opening one (with its signature slot) if none is.
    fn open_text(&mut self) -> OpenText {
        if let Some(open) = self.text {
            return open;
        }
        self.reasoning_block = None;
        self.reasoning_sig = None;
        let signature_slot = self.alloc_block();
        let open = OpenText {
            signature_slot,
            index: self.alloc_block(),
            signed: false,
        };
        self.text = Some(open);
        open
    }

    /// Records the thought signature of a text part on the open text block's slot. A second
    /// signature means a second part, so it starts a new text block.
    fn sign_text(&mut self, sig: &str, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        if self.text.is_some_and(|open| open.signed) {
            self.text = None;
        }
        let open = self.open_text();
        self.text = Some(OpenText {
            signed: true,
            ..open
        });
        out.push(Ok(StreamEvent::ReasoningSignature {
            block_index: open.signature_slot,
            signature: OpaqueToken::new("gemini", sig),
            redacted: false,
        }));
    }

    fn emit_reasoning_sig(&mut self, sig: &str, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        if self.reasoning_sig.as_deref() == Some(sig) {
            return;
        }
        let block_idx = match self.reasoning_block {
            Some(idx) if self.reasoning_sig.is_none() => idx,
            _ => {
                self.text = None;
                let new_idx = self.alloc_block();
                self.reasoning_block = Some(new_idx);
                new_idx
            }
        };
        self.reasoning_sig = Some(sig.to_string());
        out.push(Ok(StreamEvent::ReasoningSignature {
            block_index: block_idx,
            signature: OpaqueToken::new("gemini", sig),
            redacted: false,
        }));
    }

    /// The token to continue with when the current hop ended with `CONTINUATION` and the
    /// stream is otherwise intact.
    pub(crate) fn pending_continuation(&mut self) -> Option<String> {
        if self.meta.is_finished() {
            return None;
        }
        self.continuation.take()
    }

    /// Starts decoding the next hop of a continued response: its events extend the same
    /// message, and its usage adds to the earlier hops'.
    pub(crate) fn begin_continuation(&mut self) {
        if let Some(u) = self.hop_usage.take() {
            add_usage_metadata(&mut self.usage_before, &u);
        }
        self.finish_reason = None;
        self.stop_details = None;
        self.parser = SseParser::new();
    }

    /// Emits a `Citation` for each source of each grounded text segment, and counts the
    /// billable searches into the usage.
    fn emit_grounding(&mut self, grounding: &Value, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        let searches = grounding_search_calls(&self.meta.model, grounding);
        if searches > 0 {
            self.usage
                .server_tool_calls
                .insert("web_search".into(), searches);
        }
        let block_index = self.text.map_or(0, |t| t.index);
        let chunks = grounding.get("groundingChunks").and_then(Value::as_array);
        let supports = grounding.get("groundingSupports").and_then(Value::as_array);
        for support in supports.into_iter().flatten() {
            let segment = &support["segment"];
            let span = segment["endIndex"].as_u64().map(|end| {
                (
                    segment["startIndex"].as_u64().unwrap_or(0) as usize,
                    end as usize,
                )
            });
            let indices = support["groundingChunkIndices"].as_array();
            for idx in indices.into_iter().flatten().filter_map(Value::as_u64) {
                let Some(chunk) = chunks.and_then(|c| c.get(idx as usize)) else {
                    continue;
                };
                let source = chunk
                    .get("web")
                    .or_else(|| chunk.get("retrievedContext"))
                    .unwrap_or(chunk);
                out.push(Ok(StreamEvent::Citation {
                    block_index,
                    title: source
                        .get("title")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    url: source
                        .get("uri")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    span,
                    citation: None,
                }));
            }
        }
    }

    /// Adds a warning to the final `MessageEnd`.
    pub(crate) fn warn(&mut self, warning: String) {
        self.late_warnings.push(warning);
    }

    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> Vec<Result<StreamEvent, LlmError>> {
        let mut out = Vec::new();
        let (frames, parse_err) = self.parser.push_bytes_partial(bytes);
        self.decode_frames(frames, &mut out);
        if let Some(err) = parse_err {
            let err = self.meta.malformed("Gemini SSE stream", err);
            self.meta.fail(err, &mut out);
        }
        out
    }

    /// A transport error that cut the stream, carrying the usage seen so far.
    pub(crate) fn interrupted(&self, err: LlmError) -> LlmError {
        self.meta.interrupted(err, &self.usage)
    }

    /// Ends the stream. `MessageEnd` is emitted only if a candidate carried a `finishReason`;
    /// otherwise the stream was cut off and an error is returned instead.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, LlmError>> {
        let tail = self.parser.finish_event();
        let mut decoded = Vec::new();
        self.decode_frames(tail.into_iter().collect(), &mut decoded);
        let mut out = self.take_pending();
        out.extend(decoded);
        if self.meta.is_finished() {
            return out;
        }
        match self.finish_reason {
            Some(reason) => {
                self.meta.ensure_started(&mut out);
                let finish = finish_with_tool_calls(reason, self.saw_tool_call);
                if let Some(grounding) = self.grounding.take() {
                    self.emit_grounding(&grounding, &mut out);
                }
                self.meta.end(finish, self.usage.clone(), &mut out);
                if let Some(Ok(StreamEvent::MessageEnd { meta, .. })) = out.last_mut() {
                    meta.stop_details = self.stop_details.take();
                    meta.warnings.append(&mut self.late_warnings);
                }
            }
            None => {
                let err = self
                    .meta
                    .truncated("a candidate `finishReason`", &self.usage);
                self.meta.fail(err, &mut out);
            }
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
            let mut frame_out = Vec::new();
            self.decode_frame(frame, &mut frame_out);
            let failed = frame_out.iter().any(Result::is_err);
            let checkpoint = self.frame_checkpoint.take();
            if self.resume.is_some() && !failed && self.finish_reason.is_none() {
                // Output after a checkpoint is held back until the next one: if the stream
                // drops, it is discarded and generated again from the checkpoint.
                self.pending.append(&mut frame_out);
            } else {
                out.append(&mut self.pending);
                out.append(&mut frame_out);
            }
            if self.finish_reason.is_some() || failed {
                self.resume = None;
            } else if let Some(token) = checkpoint {
                out.append(&mut self.pending);
                self.resume = Some(Box::new(Resume {
                    token,
                    at: self.snapshot(),
                }));
            }
        }
    }

    /// Decodes one SSE frame (one `GenerateContentResponse` chunk).
    fn decode_frame(&mut self, frame: SseFrame, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        let trimmed = frame.data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return;
        }
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let err = self.meta.malformed("Gemini SSE JSON", err);
                self.meta.fail(err, out);
                return;
            }
        };

        if let Some(err_obj) = val.get("error").filter(|e| e.is_object()) {
            let err = self.meta.stream_error(err_obj);
            self.meta.fail(err, out);
            return;
        }

        if let Some(mv) = val.get("modelVersion").and_then(Value::as_str) {
            self.meta.model = mv.to_string();
        }
        if self.meta.provider_response_id.is_none() {
            self.meta.provider_response_id = val
                .get("responseId")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        self.meta.ensure_started(out);

        if let Some(u) = val.get("usageMetadata") {
            let mut total = self.usage_before.clone();
            add_usage_metadata(&mut total, u);
            self.hop_usage = Some(u.clone());
            self.usage = parse_usage(&Value::Object(total));
            out.push(Ok(StreamEvent::UsageUpdate {
                usage: self.usage.clone(),
            }));
        }

        let cand = match val
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            Some(c) => c,
            None => {
                if let Some(reason) = val
                    .get("promptFeedback")
                    .and_then(|pf| pf.get("blockReason"))
                    .and_then(Value::as_str)
                {
                    let err = LlmError::ContentFiltered {
                        message: format!("Gemini blocked prompt: {reason}"),
                        provenance: self.meta.provenance(),
                    };
                    self.meta.fail(err, out);
                    return;
                }
                return;
            }
        };

        if let Some(grounding) = cand.get("groundingMetadata") {
            self.grounding = Some(grounding.clone());
        }
        if self.checkpoints
            && cand.get("finishReason").is_none()
            && let Some(token) = cand
                .get("continuationToken")
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
        {
            // A checkpoint: if the stream drops later, generation resumes from here.
            self.frame_checkpoint = Some(token.to_string());
        }
        if let Some(fr) = cand.get("finishReason").and_then(Value::as_str) {
            self.finish_reason = Some(map_finish_reason(Some(fr)));
            self.stop_details = stop_details(cand);
            self.continuation = (fr == "CONTINUATION")
                .then(|| cand.get("continuationToken").and_then(Value::as_str))
                .flatten()
                .filter(|t| !t.is_empty())
                .map(str::to_string);
        }
        let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        else {
            return;
        };
        for part in parts {
            let signature = part.get("thoughtSignature").and_then(Value::as_str);
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if is_thought {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    self.meta.mark_first_token();
                    let idx = match self.reasoning_block {
                        Some(i) => i,
                        None => {
                            self.text = None;
                            let i = self.alloc_block();
                            self.reasoning_block = Some(i);
                            i
                        }
                    };
                    out.push(Ok(StreamEvent::ReasoningDelta {
                        block_index: idx,
                        text_delta: Some(t.to_string()),
                        summary_delta: None,
                        summary_index: 0,
                    }));
                }
                if let Some(sig) = signature {
                    self.emit_reasoning_sig(sig, out);
                }
            } else if let Some(fc) = part.get("functionCall") {
                self.saw_tool_call = true;
                self.tool_seq += 1;
                if let Some(sig) = signature {
                    // The call's signature travels in its own reasoning block, placed just
                    // before the call so replay can put it back on the functionCall part.
                    let sig_idx = self.alloc_other_block();
                    out.push(Ok(StreamEvent::ReasoningSignature {
                        block_index: sig_idx,
                        signature: OpaqueToken::new("gemini", sig),
                        redacted: false,
                    }));
                }
                let idx = self.alloc_other_block();
                let id = match fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    Some(id) => id.to_string(),
                    None => {
                        let prefix = self
                            .call_id_prefix
                            .get_or_insert_with(synthetic_call_id_prefix);
                        format!("{prefix}_{}", self.tool_seq)
                    }
                };
                let name = fc
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args_json = serde_json::to_string(
                    fc.get("args").unwrap_or(&Value::Object(Default::default())),
                )
                .unwrap_or_else(|_| "{}".into());
                out.push(Ok(StreamEvent::ToolUseStart {
                    block_index: idx,
                    id,
                    name,
                    provider_item_id: None,
                }));
                out.push(Ok(StreamEvent::ToolUseInputDelta {
                    block_index: idx,
                    partial_json: args_json,
                }));
                out.push(Ok(StreamEvent::ToolUseEnd { block_index: idx }));
            } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                if let Some(sig) = signature {
                    if t.is_empty() && !self.text.is_some_and(|open| !open.signed) {
                        // An empty part with its own signature and no unsigned text before it
                        // to trail is a part of its own. Keep it whole, so replay does not
                        // move the signature to the part after it.
                        self.meta.mark_first_token();
                        let idx = self.alloc_other_block();
                        out.push(Ok(StreamEvent::OpaqueBlock {
                            block_index: idx,
                            provider: "gemini".into(),
                            item: part.clone(),
                        }));
                        continue;
                    }
                    self.sign_text(sig, out);
                }
                if t.is_empty() {
                    continue;
                }
                self.meta.mark_first_token();
                let txt_idx = self.open_text().index;
                out.push(Ok(StreamEvent::TextDelta {
                    block_index: txt_idx,
                    text: t.to_string(),
                    logprob: None,
                }));
            } else if part.as_object().is_some_and(|o| !o.is_empty()) {
                // Code execution, inline media and other parts the IR does not model are
                // kept whole, thought signature included, and replayed verbatim.
                self.meta.mark_first_token();
                let idx = self.alloc_other_block();
                out.push(Ok(StreamEvent::OpaqueBlock {
                    block_index: idx,
                    provider: "gemini".into(),
                    item: part.clone(),
                }));
            }
        }
    }
}

impl ChatModel for GeminiAdapter {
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
                    caps.logprobs = CapabilityLevel::Native;
                    caps.vision = CapabilityLevel::Native;
                    caps.audio_in = CapabilityLevel::Native;
                    caps.embeddings = CapabilityLevel::Native;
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
            let (mut body, mut warnings) = self.build_request_body(ctx, &req)?;
            let model = normalize_gemini_model(&req.model);
            // The caller's total output budget, when a capped model's first hop has to ask for
            // less: later hops carry a token, which lifts the cap, and ask for the total again.
            let mut restore_max_output = None;
            if let Some(cap) = unary_output_cap(model).filter(|_| !self.vertex_mode)
                && let Some(total) = req.max_output_tokens.filter(|total| *total > cap)
            {
                if self.max_continuations > 0 {
                    restore_max_output = Some(total);
                } else if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
                    return Err(LlmError::unsupported(
                        format!(
                            "max_output_tokens above {cap} on a non-streaming call with continuations off"
                        ),
                        self.endpoint_id.clone(),
                        req.model.clone(),
                    ));
                } else {
                    warnings.push(format!(
                        "`{model}` takes at most {cap} output tokens on a non-streaming call without \
                         continuations; lowered max_output_tokens from {total}"
                    ));
                }
                body["generationConfig"]["maxOutputTokens"] = json!(cap);
            }
            let path = format!(
                "/models/{}:generateContent",
                gemini_model_path(&self.endpoint_id, model)?
            );
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            // Each hop is part of this call: the transport reports every request and status
            // to the call's attempt, and the hops' usage is added up below.
            let extra_headers = self.request_headers(&req);
            let mut hops: Vec<Value> = Vec::new();
            let (req_id, resp_bytes) = loop {
                let body_bytes = json_body(&body, "Gemini request")?;
                let (_, headers, resp_bytes) = self
                    .transport
                    .send_json(
                        ctx,
                        self.signer.as_ref(),
                        &self.endpoint_id,
                        Some(model),
                        &url,
                        Method::POST,
                        &extra_headers,
                        Some(body_bytes),
                    )
                    .await?;
                let req_id = extract_request_id(&headers);
                let Ok(val) = serde_json::from_slice::<Value>(&resp_bytes) else {
                    break (req_id, resp_bytes.to_vec());
                };
                let token = match restore_max_output.take() {
                    Some(total) => resumable_token(&val, true).inspect(|_| {
                        body["generationConfig"]["maxOutputTokens"] = json!(total);
                    }),
                    None => continuation_token(&val),
                };
                match token.map(str::to_string) {
                    Some(token) if hops.len() < self.max_continuations as usize => {
                        if ctx.cancel.is_cancelled() {
                            return Err(LlmError::Cancelled);
                        }
                        body["continuationToken"] = Value::String(token);
                        hops.push(val);
                    }
                    token => {
                        if token.is_some() && self.max_continuations > 0 {
                            warnings.push(format!(
                                "Gemini response still incomplete after {} continuations; stopped",
                                self.max_continuations
                            ));
                        }
                        if hops.is_empty() {
                            break (req_id, resp_bytes.to_vec());
                        }
                        hops.push(val);
                        let merged = merge_continuation_hops(std::mem::take(&mut hops));
                        break (req_id, serde_json::to_vec(&merged).unwrap_or_default());
                    }
                }
            };
            self.parse_response(
                model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
            .map_err(|err| {
                super::chat_decode_failure(
                    err,
                    connectllm_core::WireProtocol::GeminiGenerate,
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
            let (mut body, warnings) = self.build_request_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Gemini stream request")?;
            let model = normalize_gemini_model(&req.model).to_string();
            let path = format!(
                "/models/{}:streamGenerateContent?alt=sse",
                gemini_model_path(&self.endpoint_id, &model)?
            );
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            let extra_headers = self.request_headers(&req);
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
                    &extra_headers,
                    Some(body_bytes),
                )
                .await?;
            let req_id = extract_request_id(&headers);
            let mut decoder =
                GeminiStreamDecoder::new(self.endpoint_id.clone(), model.clone(), req_id, warnings)
                    .with_checkpoints(self.resume_streams);
            decoder.meta.started = dispatch_started;
            let adapter = self.clone();
            let ctx = ctx.clone();
            let stream = async_stream::stream! {
                let mut continuations = 0u32;
                loop {
                    let mut dropped = None;
                    while let Some(chunk_res) = byte_stream.next().await {
                        match chunk_res {
                            Ok(bytes) => {
                                for item in decoder.push_bytes(&bytes) {
                                    yield item;
                                }
                            }
                            Err(err) => {
                                dropped = Some(err);
                                break;
                            }
                        }
                    }
                    // A stream that dropped (or closed early) after a mid-stream checkpoint
                    // resumes from it; the output since was held back, and is generated again.
                    let resume = decoder.resume_token().map(str::to_string);
                    let token = match resume {
                        Some(token)
                            if continuations < adapter.max_continuations
                                && !ctx.cancel.is_cancelled() =>
                        {
                            decoder.warn(format!(
                                "the Gemini stream {} after a checkpoint; resumed from it",
                                if dropped.is_some() { "dropped" } else { "ended early" }
                            ));
                            Some((token, true))
                        }
                        _ => {
                            if let Some(err) = dropped {
                                // Partial output (and its usage events) first, then the
                                // transport error, which is retryable.
                                for item in decoder.take_pending() {
                                    yield item;
                                }
                                yield Err(decoder.interrupted(err));
                                return;
                            }
                            // A hop that stopped with CONTINUATION goes on in a follow-up
                            // stream whose events continue this one. The stream's attempt
                            // accounts for it through the cumulative usage events.
                            decoder.pending_continuation().map(|token| (token, false))
                        }
                    };
                    let Some((token, resuming)) = token else {
                        break;
                    };
                    if continuations >= adapter.max_continuations || ctx.cancel.is_cancelled() {
                        if continuations > 0 || adapter.max_continuations > 0 {
                            decoder.warn(format!(
                                "Gemini response still incomplete after {continuations} continuations; stopped"
                            ));
                        }
                        break;
                    }
                    continuations += 1;
                    body["continuationToken"] = Value::String(token);
                    let sent = match json_body(&body, "Gemini stream request") {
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
                                    &extra_headers,
                                    Some(bytes),
                                )
                                .await
                        }
                        Err(err) => Err(err),
                    };
                    match sent {
                        Ok((_, _, next)) => {
                            byte_stream = next;
                            if resuming {
                                decoder.resume_from_checkpoint();
                            } else {
                                decoder.begin_continuation();
                            }
                        }
                        Err(err) => {
                            for item in decoder.take_pending() {
                                yield item;
                            }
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

impl EmbeddingModel for GeminiAdapter {
    fn embed<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: EmbeddingRequest,
    ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (path, body) = self.build_embed_request_body(&req)?;
            let body_bytes = json_body(&body, "Gemini embedding request")?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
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
            let result = self.parse_embed_response(
                &req.model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
            )?;
            super::check_embedding_response(&result, req.inputs.len(), req.dimensions)?;
            Ok(result)
        })
    }
}

impl GeminiAdapter {
    fn raw_endpoint(&self) -> RawHttpEndpoint {
        RawHttpEndpoint {
            endpoint_id: self.endpoint_id.clone(),
            base_url: self.base_url.clone(),
            transport: self.transport.clone(),
            signer: self.signer.clone(),
        }
    }
}

impl TokenCountModel for GeminiAdapter {
    fn count_tokens<'a>(
        &'a self,
        ctx: &'a CallContext,
        req: TokenCountRequest,
    ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
        Box::pin(async move {
            let started = Instant::now();
            let (body, warnings) = self.build_count_tokens_body(ctx, &req)?;
            let body_bytes = json_body(&body, "Gemini countTokens request")?;
            let model = normalize_gemini_model(&req.model);
            let path = format!(
                "/models/{}:countTokens",
                gemini_model_path(&self.endpoint_id, model)?
            );
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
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
            self.parse_count_tokens_response(
                model,
                &resp_bytes,
                req_id,
                started.elapsed().as_millis() as u64,
                warnings,
            )
        })
    }
}

forward_raw_transport!(GeminiAdapter);

pub(crate) fn parse_gemini_models_response(
    endpoint_id: &str,
    body: &[u8],
) -> Result<(Vec<DiscoveredModel>, Option<String>), LlmError> {
    let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::Transient {
        message: format!("invalid Gemini /models JSON: {err}"),
        provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
    })?;

    let items = val
        .get("models")
        .and_then(|d| d.as_array())
        .ok_or_else(|| LlmError::Transient {
            message: "Gemini /models response missing `models` array".into(),
            provenance: Box::new(ErrorProvenance::for_endpoint(endpoint_id.to_string())),
        })?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(raw_name) = item
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let id = normalize_gemini_model(raw_name).to_string();
        if id.is_empty() {
            continue;
        }
        let display_name = item
            .get("displayName")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let context_window = item.get("inputTokenLimit").and_then(|v| v.as_u64());
        let max_output_tokens = item.get("outputTokenLimit").and_then(|v| v.as_u64());
        let methods = item
            .get("supportedGenerationMethods")
            .and_then(|v| v.as_array());
        let has_method = |target: &str| {
            methods.is_some_and(|arr| arr.iter().any(|m| m.as_str().is_some_and(|s| s == target)))
        };
        let supports_chat = has_method("generateContent");
        let supports_embeddings = has_method("embedContent");

        out.push({
            let mut model = DiscoveredModel::default();
            model.id = id;
            model.display_name = display_name;
            model.owned_by = Some("google".into());
            model.context_window = context_window;
            model.max_output_tokens = max_output_tokens;
            model.supports_chat = supports_chat;
            model.supports_embeddings = supports_embeddings;
            model
        });
    }

    let next_page = val
        .get("nextPageToken")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    Ok((out, next_page))
}

impl ModelDiscovery for GeminiAdapter {
    fn list_models<'a>(
        &'a self,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async move {
            let base_models_url = HttpTransport::join_endpoint_url(&self.base_url, "/models")?;
            let first_url = append_query_pair(&base_models_url, "pageSize", "100")?;
            let mut all = Vec::new();
            let mut seen_tokens = HashSet::new();
            let mut page_token: Option<String> = None;

            for _ in 0..MAX_DISCOVERY_PAGES {
                check_discovery_cancelled(ctx)?;
                let url = match &page_token {
                    Some(tok) => append_query_pair(&first_url, "pageToken", tok)?,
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
                let (models, next) = parse_gemini_models_response(&self.endpoint_id, &bytes)?;
                all.extend(models);
                match next {
                    Some(tok) if seen_tokens.insert(tok.clone()) => page_token = Some(tok),
                    _ => break,
                }
            }

            Ok(all)
        })
    }
}

#[cfg(feature = "batch")]
fn normalize_gemini_batch_path(endpoint: &str, job_id: &str) -> Result<String, LlmError> {
    let trimmed = job_id.trim().trim_start_matches('/');
    let name = trimmed.strip_prefix("batches/").unwrap_or(trimmed);
    Ok(format!(
        "/batches/{}",
        encode_model_path_segment(endpoint, name)?
    ))
}

#[cfg(feature = "batch")]
fn json_u64_or_str(val: Option<&Value>) -> u64 {
    match val {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0),
        Some(Value::String(s)) => s.trim().parse::<u64>().unwrap_or(0),
        _ => 0,
    }
}

#[cfg(feature = "batch")]
impl GeminiAdapter {
    pub(crate) fn build_batch_submit_body(
        &self,
        ctx: &CallContext,
        display_name: &str,
        items: &[BatchItem],
    ) -> Result<Value, LlmError> {
        let mut requests = Vec::with_capacity(items.len());
        for item in items {
            let (gen_body, _) = self.build_request_body(ctx, &item.request)?;
            requests.push(json!({
                "metadata": { "key": item.custom_id },
                "request": gen_body,
            }));
        }
        Ok(json!({
            "batch": {
                "display_name": display_name,
                "input_config": {
                    "requests": {
                        "requests": requests,
                    }
                }
            }
        }))
    }

    pub(crate) fn parse_batch_job(&self, body: &[u8]) -> Result<BatchJob, LlmError> {
        let val: Value = serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
            message: format!("invalid Gemini batch job JSON: {err}"),
            provenance: Box::new(ErrorProvenance::for_endpoint(self.endpoint_id.clone())),
        })?;
        let id = val
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let state_str = val.get("state").and_then(Value::as_str).or_else(|| {
            val.get("metadata")
                .and_then(|m| m.get("state"))
                .and_then(Value::as_str)
        });
        let state = match state_str {
            Some("BATCH_STATE_PENDING" | "JOB_STATE_PENDING" | "JOB_STATE_QUEUED") => {
                BatchState::Validating
            }
            Some("BATCH_STATE_RUNNING" | "JOB_STATE_RUNNING") => BatchState::InProgress,
            Some("BATCH_STATE_SUCCEEDED" | "JOB_STATE_SUCCEEDED") => BatchState::Completed,
            Some("BATCH_STATE_FAILED" | "JOB_STATE_FAILED") => BatchState::Failed,
            Some(
                "BATCH_STATE_CANCELLED"
                | "JOB_STATE_CANCELLED"
                | "BATCH_STATE_CANCELLING"
                | "JOB_STATE_CANCELLING",
            ) => {
                if state_str.is_some_and(|s| s.ends_with("CANCELLING")) {
                    BatchState::Cancelling
                } else {
                    BatchState::Cancelled
                }
            }
            Some("BATCH_STATE_EXPIRED" | "JOB_STATE_EXPIRED") => BatchState::Expired,
            _ => {
                if val.get("done").and_then(Value::as_bool) == Some(true) {
                    if val.get("error").is_some_and(|e| e.is_object()) {
                        BatchState::Failed
                    } else {
                        BatchState::Completed
                    }
                } else {
                    BatchState::InProgress
                }
            }
        };

        let stats = val
            .get("metadata")
            .and_then(|m| m.get("batchStats"))
            .or_else(|| val.get("batchStats"))
            .unwrap_or(&Value::Null);
        let total = json_u64_or_str(stats.get("requestCount"));
        let completed = json_u64_or_str(stats.get("successfulRequestCount"));
        let failed = json_u64_or_str(stats.get("failedRequestCount"));

        let output_uri = val
            .get("dest")
            .and_then(|d| d.get("fileName"))
            .and_then(Value::as_str)
            .or_else(|| {
                val.get("response")
                    .and_then(|r| r.get("responsesFile"))
                    .and_then(Value::as_str)
            })
            .map(str::to_string);

        Ok({
            let mut job = BatchJob::new(id, self.endpoint_id.clone(), state);
            job.total = total;
            job.completed = completed;
            job.failed = failed;
            job.output_uri = output_uri;
            job
        })
    }

    pub(crate) fn parse_batch_inlined_responses(
        &self,
        model: &str,
        body: &[u8],
    ) -> Result<Vec<BatchRowOutcome>, LlmError> {
        let mut val: Value =
            serde_json::from_slice(body).map_err(|err| LlmError::InvalidRequest {
                message: format!("invalid Gemini batch results JSON: {err}"),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string()),
                ),
            })?;

        const DEST: &str = "/dest/inlinedResponses/inlinedResponses";
        let items_at = if val.pointer(DEST).is_some_and(Value::is_array) {
            DEST
        } else {
            "/response/inlinedResponses/inlinedResponses"
        };
        let items = val
            .pointer_mut(items_at)
            .and_then(Value::as_array_mut)
            .ok_or_else(|| LlmError::InvalidRequest {
                message: "Gemini batch job does not contain `inlinedResponses`".into(),
                provenance: Box::new(
                    ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                        .with_model(model.to_string()),
                ),
            })?;

        let mut outcomes = Vec::with_capacity(items.len());
        for item in items {
            // The key is echoed from the request's `metadata`. A row without one cannot be
            // matched to its request, so it keeps an empty ID, which the result stream rejects.
            let custom_id = item
                .get("metadata")
                .and_then(|m| m.get("key"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();

            if let Some(err) = item.get("error").filter(|v| !v.is_null()) {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("Gemini batch item error")
                    .to_string();
                let disposition = crate::batch::batch_row_disposition(
                    err.get("code").and_then(Value::as_i64),
                    err.get("status").and_then(Value::as_str),
                );
                outcomes.push(BatchRowOutcome::failure(custom_id, msg, disposition));
                continue;
            }

            // The response moves out of the parsed body rather than being serialized and parsed
            // again.
            let response = item
                .get_mut("response")
                .map(Value::take)
                .unwrap_or_default();
            match self.parse_response_value(model, response, None, 0, Vec::new()) {
                Ok(chat_resp) => outcomes.push(BatchRowOutcome::success(custom_id, chat_resp)),
                Err(err) => outcomes.push(BatchRowOutcome::failure(
                    custom_id,
                    err.to_string(),
                    err.disposition(),
                )),
            }
        }
        Ok(outcomes)
    }
}

#[cfg(feature = "batch")]
impl BatchModel for GeminiAdapter {
    fn batch_capabilities(&self, _model: &str) -> BatchCapabilities {
        let mut caps = BatchCapabilities::default();
        caps.supported = true;
        caps.supports_inline = true;
        caps.min_items = Some(1);
        caps.max_items = Some(50_000);
        caps.max_bytes = Some(20 * 1024 * 1024);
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

            let items = match &req.input {
                BatchInput::Inline { items } => items,
                _ => unreachable!("caught by preflight"),
            };

            let body = self.build_batch_submit_body(ctx, &req.idempotency_key, items)?;
            let body_bytes = json_body(&body, "Gemini batchGenerateContent request")?;
            let model = normalize_gemini_model(&req.model);
            let path = format!(
                "/models/{}:batchGenerateContent",
                gemini_model_path(&self.endpoint_id, model)?
            );
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            let (_, _, resp_bytes) = self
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
            self.parse_batch_job(&resp_bytes)
        })
    }

    fn batch_status<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let path = normalize_gemini_batch_path(&self.endpoint_id, job_id)?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            let (_, _, resp_bytes) = self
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
            self.parse_batch_job(&resp_bytes)
        })
    }

    fn cancel_batch<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BatchJob, LlmError>> {
        Box::pin(async move {
            let path = format!(
                "{}:cancel",
                normalize_gemini_batch_path(&self.endpoint_id, job_id)?
            );
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            let (_, _, resp_bytes) = self
                .transport
                .send_json(
                    ctx,
                    self.signer.as_ref(),
                    &self.endpoint_id,
                    None,
                    &url,
                    Method::POST,
                    &[],
                    Some(b"{}".to_vec()),
                )
                .await?;
            if let Ok(val) = serde_json::from_slice::<Value>(&resp_bytes)
                && val.get("name").is_some()
            {
                return self.parse_batch_job(&resp_bytes);
            }
            Ok(BatchJob::new(
                job_id.to_string(),
                self.endpoint_id.clone(),
                BatchState::Cancelling,
            ))
        })
    }

    fn stream_batch_results<'a>(
        &'a self,
        ctx: &'a CallContext,
        job_id: &'a str,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<BatchRowOutcome, LlmError>>, LlmError>>
    {
        Box::pin(async move {
            let path = normalize_gemini_batch_path(&self.endpoint_id, job_id)?;
            let url = HttpTransport::join_endpoint_url(&self.base_url, &path)?;
            let (_, _, resp_bytes) = self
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
            let model = serde_json::from_slice::<Value>(&resp_bytes)
                .ok()
                .and_then(|val| {
                    val.get("model")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            val.get("metadata")
                                .and_then(|m| m.get("model"))
                                .and_then(Value::as_str)
                        })
                        .map(|m| normalize_gemini_model(m).to_string())
                })
                .unwrap_or_else(|| "gemini".to_string());
            let expected = self.parse_batch_job(&resp_bytes)?.total;
            let outcomes = self.parse_batch_inlined_responses(&model, &resp_bytes)?;
            // Like the file-based readers: every row needs a distinct ID, and the row count
            // must match the job's request count, checked once every row has been yielded.
            let stream = async_stream::try_stream! {
                let mut seen = std::collections::HashSet::new();
                for outcome in outcomes {
                    if outcome.custom_id.is_empty() || !seen.insert(outcome.custom_id.clone()) {
                        Err(LlmError::transient("missing or duplicate batch result ID"))?;
                    }
                    yield outcome;
                }
                if expected > 0 && seen.len() as u64 != expected {
                    Err(LlmError::transient("batch result count does not match submitted count"))?;
                }
            };
            Ok(Box::pin(stream) as BoxStream<'static, Result<BatchRowOutcome, LlmError>>)
        })
    }
}
