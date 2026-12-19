//! Protocol adapters: each one implements the `connectllm-core` model traits for one provider
//! wire protocol, plus the local runtime lifecycles and an incremental SSE parser.
//!
//! Every item lives directly in this module; the per-protocol files are private.
//!
//! Most callers never build an adapter directly: the `ClientBuilder` methods build the right
//! adapter, transport and signer for a provider and register it as an endpoint. Build one here
//! when you need a configuration those methods don't offer, and register it with an
//! `EndpointEntry`.
//!
//! | Adapter | Wire protocol | Cargo feature |
//! |---|---|---|
//! | `OpenResponsesAdapter` | OpenAI Responses | `openai` |
//! | `OpenAiChatAdapter` | OpenAI Chat Completions, Azure OpenAI | `openai` or `local` |
//! | `AnthropicAdapter` | Anthropic Messages | `anthropic` |
//! | `GeminiAdapter` | Google Gemini `generateContent` | `gemini` |
//! | `GeminiInteractionsAdapter` | Google Gemini Interactions (`/interactions`) | `gemini-interactions` |
//! | `VertexAdapter` | Gemini on Vertex AI | `vertex` |
//! | `BedrockConverseAdapter` | AWS Bedrock Converse | `bedrock` |
//! | `BedrockInvokeAdapter` | AWS Bedrock InvokeModel (Claude) | `bedrock` |
//! | `OllamaLifecycle`, `LmStudioLifecycle`, `LlamaCppLifecycle`, `VllmLifecycle` | native runtime APIs: model lifecycle, discovery, embeddings or token counting, and LM Studio chat | `local` |
//! | [`HttpRerankAdapter`] | Cohere-style `/rerank` | always |
//! | [`InProcessModelAdapter`] | none: an in-process engine | always |
//!
//! Every HTTP adapter sends requests through an `HttpTransport` and signs them with an
//! `AuthSigner`. The transport checks each URL against the signer's host policy before and
//! after signing, so a misconfigured base URL fails instead of sending credentials to an
//! unexpected host. Every HTTP adapter also implements `RawTransport`, which sends a caller-built
//! request to a path under the adapter's base URL with the same signer and host checks.

#[cfg(feature = "anthropic")]
pub(crate) mod anthropic;
#[cfg(feature = "anthropic")]
mod anthropic_context;
#[cfg(feature = "bedrock")]
pub(crate) mod bedrock;
#[cfg(feature = "bedrock")]
pub(crate) mod bedrock_invoke;
#[cfg(any(feature = "anthropic", feature = "bedrock"))]
pub(crate) mod claude;
#[cfg(feature = "gemini")]
pub(crate) mod gemini;
#[cfg(feature = "gemini-interactions")]
pub(crate) mod gemini_interactions;
mod in_process;
#[cfg(feature = "local")]
pub(crate) mod local;
#[cfg(feature = "openai")]
pub(crate) mod open_responses;
#[cfg(any(feature = "openai", feature = "local"))]
pub(crate) mod openai_chat;
mod rerank;
pub(crate) mod sse;
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "gemini-interactions",
    feature = "bedrock"
))]
pub(crate) mod tool_changes;
#[cfg(feature = "vertex")]
mod vertex;

#[cfg(feature = "anthropic")]
pub use anthropic::{AnthropicAdapter, merge_anthropic_usage};
#[cfg(feature = "bedrock")]
pub use bedrock::BedrockConverseAdapter;
#[cfg(feature = "bedrock")]
pub use bedrock_invoke::BedrockInvokeAdapter;
#[cfg(feature = "gemini")]
pub use gemini::GeminiAdapter;
#[cfg(feature = "gemini-interactions")]
pub use gemini_interactions::GeminiInteractionsAdapter;
pub use in_process::{InProcessBackend, InProcessModelAdapter};
#[cfg(feature = "local")]
pub use local::{LlamaCppLifecycle, LmStudioLifecycle, OllamaLifecycle, VllmLifecycle};
#[cfg(feature = "local")]
pub(crate) use local::{ReasoningPick, pick_lmstudio_reasoning};
#[cfg(feature = "openai")]
pub use open_responses::{OpenResponsesAdapter, compaction_token, reasoning_token};
#[cfg(any(feature = "openai", feature = "local"))]
pub use openai_chat::{MaxTokensField, OpenAiChatAdapter};
pub use rerank::HttpRerankAdapter;
#[cfg(all(feature = "batch", any(feature = "anthropic", feature = "openai")))]
pub(crate) use sse::JsonlParser;
pub use sse::{SseEventTooLarge, SseFrame, SseParser};
#[cfg(feature = "vertex")]
pub use vertex::VertexAdapter;

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use connectllm_core::{CallContext, ErrorProvenance, FinishReason, ResponseMeta, StreamEvent};
use connectllm_core::{LlmError, Usage, WireProtocol};
#[cfg(any(feature = "openai", feature = "local"))]
use connectllm_core::{TokenLogProb, TopLogProb};
use serde_json::Value;
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use serde_json::json;
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
use std::time::Instant;

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) const MAX_DISCOVERY_PAGES: usize = 20;

/// Appends a `{"role": role, key: items}` message, or extends the previous message's `key`
/// array when it has the same role: Anthropic, Gemini and Bedrock want roles to alternate.
#[cfg(any(feature = "anthropic", feature = "gemini", feature = "bedrock"))]
pub(crate) fn push_merging_role(
    messages: &mut Vec<Value>,
    role: &str,
    key: &str,
    items: Vec<Value>,
) {
    if items.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(arr) = last.get_mut(key).and_then(Value::as_array_mut)
    {
        arr.extend(items);
        return;
    }
    let mut message = serde_json::Map::new();
    message.insert("role".into(), role.into());
    message.insert(key.into(), Value::Array(items));
    messages.push(Value::Object(message));
}

/// Inline media as a `data:{mime_type};base64,…` URL.
#[cfg(any(feature = "openai", feature = "local"))]
pub(crate) fn data_url(mime_type: &str, data: &[u8]) -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    format!("data:{mime_type};base64,{}", STANDARD.encode(data))
}

/// `value` serialized to JSON bytes (a request body, say); `what` names it in the error.
pub(crate) fn json_body<T: serde::Serialize + ?Sized>(
    value: &T,
    what: &str,
) -> Result<Vec<u8>, LlmError> {
    serde_json::to_vec(value)
        .map_err(|err| LlmError::invalid_request(format!("failed serializing {what}: {err}")))
}

/// The error for request input that this version of the engine cannot encode: an IR variant
/// that `connectllm-core` added after this engine was built. Adapters refuse the request rather
/// than drop content they do not understand.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn unknown_input(what: &str, endpoint: &str, model: &str) -> LlmError {
    LlmError::unsupported(
        format!("{what} of a kind this version of connectllm-engine does not know"),
        endpoint,
        model,
    )
}

/// The OpenAI reasoning effort to send for `model`.
///
/// Some OpenAI models reject efforts the API otherwise accepts: GPT-6 Astra, GPT-6.1 Sol,
/// GPT-6.2 Astra and Sol, and GPT-6.3 Astra return HTTP 400 for `none`, and GPT-6.1 Sol and
/// GPT-6.3 Astra also reject `minimal` (see the OpenAI reasoning guide). For those models an
/// unsupported effort is an error under [`DegradationPolicy::Strict`] and is raised to `low`
/// with a warning otherwise. Unknown model names, such as Azure deployment names, are sent
/// unchanged.
///
/// [`DegradationPolicy::Strict`]: connectllm_core::DegradationPolicy::Strict
#[cfg(any(feature = "openai", feature = "local"))]
pub(crate) fn openai_reasoning_effort(
    ctx: &CallContext,
    endpoint: &str,
    model: &str,
    effort: connectllm_core::ReasoningEffort,
    warnings: &mut Vec<String>,
) -> Result<&'static str, LlmError> {
    use connectllm_core::ReasoningEffort;
    let name = model.rsplit('/').next().unwrap_or(model);
    let family = |ids: &[&str]| {
        ids.iter().any(|id| {
            name == *id
                || name
                    .strip_prefix(id)
                    .is_some_and(|rest| rest.starts_with('-'))
        })
    };
    let rejects_none = family(&[
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    ]);
    let rejects_minimal = family(&["gpt-6.1-sol", "gpt-6.3-astra"]);
    let unsupported = match effort {
        ReasoningEffort::None => rejects_none,
        ReasoningEffort::Minimal => rejects_minimal,
        _ => false,
    };
    if !unsupported {
        return Ok(effort.as_str());
    }
    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(
            format!("reasoning effort `{}`", effort.as_str()),
            endpoint,
            model,
        ));
    }
    warnings.push(format!(
        "{model} does not accept reasoning effort `{}`; sent `low`",
        effort.as_str()
    ));
    Ok(ReasoningEffort::Low.as_str())
}

/// Refuses [`ChatRequest::builtin_tools`] the adapter for `protocol` does not map: an error
/// under [`DegradationPolicy::Strict`], otherwise a warning per dropped tool, so a hosted tool
/// is never ignored silently.
#[cfg(any(feature = "openai", feature = "local", feature = "bedrock"))]
pub(crate) fn drop_builtin_tools(
    ctx: &CallContext,
    req: &connectllm_core::ChatRequest,
    endpoint: &str,
    protocol: &str,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    let Some(first) = req.builtin_tools.first() else {
        return Ok(());
    };
    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(
            format!("builtin tool `{}`", first.name()),
            endpoint,
            req.model.clone(),
        ));
    }
    for tool in &req.builtin_tools {
        warnings.push(format!(
            "{protocol} adapter does not support builtin tool `{}`; omitted",
            tool.name()
        ));
    }
    Ok(())
}

/// Refuses the Anthropic context features an adapter for `protocol` can't express:
/// [`ChatRequest::context_edits`](connectllm_core::ChatRequest::context_edits) and
/// [`ChatRequest::refusal_fallbacks`](connectllm_core::ChatRequest::refusal_fallbacks) fail under
/// [`DegradationPolicy::Strict`](connectllm_core::DegradationPolicy::Strict) and are otherwise
/// dropped with a warning. A request for a summary
/// ([`ChatRequest::compaction`](connectllm_core::ChatRequest::compaction)) always fails, since
/// an ordinary reply is not one.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn drop_context_management(
    ctx: &CallContext,
    req: &connectllm_core::ChatRequest,
    endpoint: &str,
    protocol: &str,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    if req.compaction.is_some() {
        return Err(LlmError::unsupported(
            format!("on-demand compaction on {protocol}"),
            endpoint,
            req.model.clone(),
        ));
    }
    let strict = matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict);
    if let Some(first) = req.context_edits.first() {
        if strict {
            return Err(LlmError::unsupported(
                format!("context edit `{}`", first.name()),
                endpoint,
                req.model.clone(),
            ));
        }
        for edit in &req.context_edits {
            warnings.push(format!(
                "{protocol} adapter does not support context edit `{}`; omitted",
                edit.name()
            ));
        }
    }
    if req.refusal_fallbacks.is_some() {
        if strict {
            return Err(LlmError::unsupported(
                "server-side refusal fallbacks",
                endpoint,
                req.model.clone(),
            ));
        }
        warnings.push(format!(
            "{protocol} adapter does not support server-side refusal fallbacks; omitted"
        ));
    }
    Ok(())
}

/// Leaves out [`ChatRequest::provider_betas`](connectllm_core::ChatRequest::provider_betas) on
/// a protocol with no beta flags: a warning, or an error under `Strict`.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn drop_provider_betas(
    ctx: &CallContext,
    req: &connectllm_core::ChatRequest,
    endpoint: &str,
    protocol: &str,
    warnings: &mut Vec<String>,
) -> Result<(), LlmError> {
    if req.provider_betas.is_empty() {
        return Ok(());
    }
    if matches!(ctx.degradation, connectllm_core::DegradationPolicy::Strict) {
        return Err(LlmError::unsupported(
            "per-request provider betas",
            endpoint,
            req.model.clone(),
        ));
    }
    warnings.push(format!(
        "{protocol} has no beta flags; left out provider_betas ({})",
        req.provider_betas.join(", ")
    ));
    Ok(())
}

/// The item of a [`ContentBlock::Opaque`](connectllm_core::ContentBlock::Opaque) to replay
/// verbatim when it came from `protocol`, else `None` after a warning that it was dropped.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn replay_opaque<'a>(
    protocol: &str,
    provider: &str,
    item: &'a Value,
    warnings: &mut Vec<String>,
) -> Option<&'a Value> {
    if provider == protocol {
        return Some(item);
    }
    warnings.push(format!(
        "dropped a `{provider}` opaque block that {protocol} cannot replay"
    ));
    None
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn check_discovery_cancelled(ctx: &CallContext) -> Result<(), LlmError> {
    if ctx.cancel.is_cancelled() {
        return Err(LlmError::Cancelled);
    }
    Ok(())
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn append_query_pair(url: &str, key: &str, val: &str) -> Result<String, LlmError> {
    let mut parsed = url::Url::parse(url)
        .map_err(|err| LlmError::invalid_request(format!("invalid URL `{url}`: {err}")))?;
    parsed.query_pairs_mut().append_pair(key, val);
    Ok(parsed.into())
}

/// Parses the token usage a provider reports in one JSON value, using the same rules the
/// adapters use for billing.
///
/// `value` may be a whole unary response body or one decoded stream event:
/// - OpenAI Chat: the response, or the final `include_usage` chunk (`usage`, with the
///   value's `service_tier`).
/// - OpenAI Responses: the response (`usage`), or a `response.completed` /
///   `response.incomplete` event (`response.usage`), with the response's `service_tier`.
/// - Anthropic Messages: the response (`usage`), a `message_start` event (`message.usage`) or a
///   `message_delta` event (`usage`, whose counts are cumulative for the message).
/// - Gemini and Vertex: the response or any stream chunk (`usageMetadata`).
/// - Gemini Interactions: the interaction (`usage`), an `interaction.completed` event
///   (`interaction.usage`), or a `step.stop` or `interaction.status_update` event (`usage`,
///   cumulative within one interaction).
/// - Bedrock Converse: the response or the stream `metadata` event (`usage`).
/// - LM Studio native: the response or the `chat.end` event (`stats` / `result.stats`).
///
/// Returns `None` when the value carries no usage object, the protocol has no usage parser, or
/// the protocol's cargo feature is disabled.
pub fn parse_usage(protocol: WireProtocol, value: &Value) -> Option<Usage> {
    #[cfg_attr(
        not(any(
            feature = "openai",
            feature = "local",
            feature = "anthropic",
            feature = "gemini",
            feature = "bedrock"
        )),
        allow(unused_variables)
    )]
    let find = |paths: &[&[&str]]| -> Option<&Value> {
        paths.iter().find_map(|path| {
            path.iter()
                .try_fold(value, |v, key| v.get(*key))
                .filter(|v| v.is_object())
        })
    };
    match protocol {
        #[cfg(any(feature = "openai", feature = "local"))]
        WireProtocol::OpenAiChat => find(&[&["usage"]]).map(|u| {
            let mut usage = openai_chat::parse_usage(u);
            usage.service_tier = openai_chat::response_service_tier(value);
            usage
        }),
        #[cfg(feature = "openai")]
        WireProtocol::OpenResponses => find(&[&["usage"], &["response", "usage"]]).map(|u| {
            let mut usage = open_responses::parse_usage(u);
            usage.service_tier = openai_chat::response_service_tier(
                value
                    .get("response")
                    .filter(|r| r.is_object())
                    .unwrap_or(value),
            );
            usage
        }),
        #[cfg(feature = "anthropic")]
        WireProtocol::AnthropicMessages | WireProtocol::BedrockInvoke => {
            find(&[&["usage"], &["message", "usage"]]).map(anthropic::parse_usage)
        }
        #[cfg(feature = "gemini")]
        WireProtocol::GeminiGenerate | WireProtocol::VertexGenerate => {
            find(&[&["usageMetadata"]]).map(gemini::parse_usage)
        }
        #[cfg(feature = "gemini-interactions")]
        WireProtocol::GeminiInteractions => {
            find(&[&["usage"], &["interaction", "usage"]]).map(|u| {
                let mut usage = gemini_interactions::parse_usage(u);
                usage.service_tier = value
                    .get("interaction")
                    .filter(|i| i.is_object())
                    .unwrap_or(value)
                    .get("service_tier")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .map(str::to_ascii_lowercase);
                usage
            })
        }
        #[cfg(feature = "bedrock")]
        WireProtocol::BedrockConverse => find(&[&["usage"]]).map(bedrock::parse_usage),
        #[cfg(feature = "local")]
        WireProtocol::LmStudioNative => {
            find(&[&["stats"], &["result", "stats"]]).map(|s| local::parse_lmstudio_stats(s).0)
        }
        // Protocols without a usage parser, and protocols whose feature is disabled.
        _ => None,
    }
}

/// Serializes a tool call's input as the OpenAI `arguments` string. Arguments that were not
/// valid JSON when received (for example a call cut off by the output limit) are kept as
/// `Value::String` by the decoders and stream accumulator; they go back verbatim instead of
/// being JSON-encoded a second time.
#[cfg(any(feature = "openai", feature = "local"))]
pub fn tool_arguments_string(input: &Value) -> String {
    match input {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}

/// Parses one OpenAI-style token logprob entry (shared by Chat Completions and Responses).
#[cfg(any(feature = "openai", feature = "local"))]
pub(crate) fn parse_logprob_entry(lp: &Value) -> Option<TokenLogProb> {
    let token = lp.get("token")?.as_str()?.to_string();
    let logprob = lp.get("logprob")?.as_f64()?;
    let bytes = parse_logprob_bytes(lp);
    let top_logprobs = lp
        .get("top_logprobs")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    Some(TopLogProb {
                        token: t.get("token")?.as_str()?.to_string(),
                        logprob: t.get("logprob")?.as_f64()?,
                        bytes: parse_logprob_bytes(t),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Some(TokenLogProb {
        token,
        logprob,
        bytes,
        top_logprobs,
    })
}

#[cfg(any(feature = "openai", feature = "local"))]
fn parse_logprob_bytes(lp: &Value) -> Option<Vec<u8>> {
    lp.get("bytes").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()))
            .collect()
    })
}

/// Percent-encodes a model id for use as one URL path segment.
///
/// Rejects ids that could change the request's path, query or fragment once a server or the
/// `url` crate normalises them (`..` segments, `?`, `#`, backslashes, control characters).
#[cfg(feature = "gemini")]
pub(crate) fn encode_model_path_segment(endpoint: &str, model: &str) -> Result<String, LlmError> {
    let invalid = |reason: &str| LlmError::InvalidRequest {
        message: format!("model id `{model}` {reason}"),
        provenance: Box::new(
            ErrorProvenance::for_endpoint(endpoint.to_string()).with_model(model.to_string()),
        ),
    };
    if model.is_empty() {
        return Err(invalid("is empty"));
    }
    if model
        .chars()
        .any(|c| matches!(c, '?' | '#' | '\\' | '/' | '%') || c.is_control())
    {
        return Err(invalid(
            "contains a character not allowed in a model path segment",
        ));
    }
    if model == "." || model == ".." {
        return Err(invalid("is a relative path segment"));
    }
    Ok(crate::transport::percent_encode_path_segment(model))
}

/// Validates and percent-encodes a slash-separated provider resource name (for example a batch
/// job name such as `projects/p/locations/l/batchPredictionJobs/123`), segment by segment.
#[cfg(all(feature = "vertex", feature = "batch"))]
pub(crate) fn encode_resource_path(endpoint: &str, resource: &str) -> Result<String, LlmError> {
    let segments: Vec<&str> = resource.trim_start_matches('/').split('/').collect();
    let mut out = Vec::with_capacity(segments.len());
    for segment in segments {
        let encoded =
            encode_model_path_segment(endpoint, segment).map_err(|_| LlmError::InvalidRequest {
                message: format!("resource name `{resource}` is not a valid URL path"),
                provenance: Box::new(ErrorProvenance::for_endpoint(endpoint.to_string())),
            })?;
        out.push(encoded);
    }
    Ok(out.join("/"))
}

/// Per-stream bookkeeping shared by every streaming decoder: the `MessageStart` and
/// `MessageEnd` events, the `ResponseMeta` they carry, error provenance, and whether the stream
/// has reached a terminal event.
///
/// A decoder emits `MessageEnd` only after the provider's own terminal signal. When the bytes
/// run out first, [`StreamMeta::truncated`] produces the error to yield instead.
#[derive(Debug)]
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) struct StreamMeta {
    pub endpoint_id: String,
    pub model: String,
    pub provider_request_id: Option<String>,
    pub provider_response_id: Option<String>,
    pub model_fingerprint: Option<String>,
    protocol: &'static str,
    started: Instant,
    ttft_ms: Option<u64>,
    warnings: Vec<String>,
    /// Rate-limit headers of the response, for the final `MessageEnd`.
    pub rate_limits: Option<connectllm_core::RateLimits>,
    emitted_start: bool,
    finished: bool,
}

#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
impl StreamMeta {
    pub(crate) fn new(
        protocol: &'static str,
        endpoint_id: String,
        model: String,
        provider_request_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            endpoint_id,
            model,
            provider_request_id,
            provider_response_id: None,
            model_fingerprint: None,
            protocol,
            started: Instant::now(),
            ttft_ms: None,
            warnings,
            rate_limits: None,
            emitted_start: false,
            finished: false,
        }
    }

    /// True once `MessageEnd` or a stream error has been emitted; later frames are ignored.
    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn mark_first_token(&mut self) {
        if self.ttft_ms.is_none() {
            self.ttft_ms = Some(self.elapsed_ms());
        }
    }

    #[cfg(feature = "local")]
    pub(crate) fn set_ttft_ms(&mut self, ttft_ms: u64) {
        self.ttft_ms = Some(ttft_ms);
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Pushes `MessageStart` the first time it is called.
    pub(crate) fn ensure_started(&mut self, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        if !self.emitted_start {
            self.emitted_start = true;
            out.push(Ok(StreamEvent::MessageStart {
                endpoint: self.endpoint_id.clone(),
                model: self.model.clone(),
                provider_request_id: self.provider_request_id.clone(),
            }));
        }
    }

    /// Pushes the terminal `MessageEnd` (once).
    pub(crate) fn end(
        &mut self,
        finish_reason: FinishReason,
        usage: Usage,
        out: &mut Vec<Result<StreamEvent, LlmError>>,
    ) {
        if self.finished {
            return;
        }
        self.finished = true;
        out.push(Ok(StreamEvent::MessageEnd {
            finish_reason,
            usage,
            meta: {
                let mut meta = ResponseMeta::default();
                meta.resolved_endpoint = self.endpoint_id.clone();
                meta.resolved_protocol = self.protocol.into();
                meta.resolved_model = self.model.clone();
                meta.model_fingerprint = self.model_fingerprint.clone();
                meta.provider_request_id = self.provider_request_id.clone();
                meta.provider_response_id = self.provider_response_id.clone();
                meta.ttft_ms = self.ttft_ms;
                meta.total_latency_ms = self.elapsed_ms();
                meta.attempt_count = 1;
                meta.warnings = std::mem::take(&mut self.warnings);
                meta.rate_limits = self.rate_limits.take();
                meta
            },
        }));
    }

    /// Pushes a terminal error; no `MessageEnd` follows it.
    pub(crate) fn fail(&mut self, err: LlmError, out: &mut Vec<Result<StreamEvent, LlmError>>) {
        if self.finished {
            return;
        }
        self.finished = true;
        out.push(Err(err));
    }

    pub(crate) fn provenance(&self) -> Box<ErrorProvenance> {
        Box::new(
            ErrorProvenance::for_endpoint(self.endpoint_id.clone())
                .with_model(self.model.clone())
                .with_provider_request_id(self.provider_request_id.clone()),
        )
    }

    /// A frame the decoder could not parse. Not terminal on its own.
    pub(crate) fn malformed(&self, what: &str, detail: impl std::fmt::Display) -> LlmError {
        LlmError::Transient {
            message: format!("invalid {what}: {detail}"),
            provenance: self.provenance(),
        }
    }

    /// The error to yield when the byte stream ends before the provider's terminal event. It
    /// carries `usage`, the counts seen before the stream stopped, so they are not lost.
    pub(crate) fn truncated(&self, terminal: &str, usage: &Usage) -> LlmError {
        self.interrupted(
            LlmError::Transient {
                message: format!(
                    "{} stream from {} ended before {terminal}; the response is incomplete",
                    self.protocol, self.endpoint_id
                ),
                provenance: self.provenance(),
            },
            usage,
        )
    }

    /// Attaches the `usage` seen so far to `err`, a failure that cut the stream short (the
    /// transport dropping the connection, or the stream ending early), so that accounting and
    /// budgets see the tokens the provider had already counted. Usage the error already
    /// carries is kept; an error without provenance, or with no usage seen, is unchanged.
    pub(crate) fn interrupted(&self, mut err: LlmError, usage: &Usage) -> LlmError {
        if !usage.missing()
            && let Some(provenance) = err.provenance_mut()
            && provenance.usage.is_none()
        {
            provenance.usage = Some(usage.clone());
        }
        err
    }

    /// Classifies a provider error object received mid-stream (see [`classify_stream_error`]).
    pub(crate) fn stream_error(&self, err_obj: &Value) -> LlmError {
        classify_stream_error(
            err_obj,
            &self.endpoint_id,
            &self.model,
            self.provider_request_id.as_deref(),
        )
    }
}

/// Classifies an error object that a provider sent inside a stream (an OpenAI Chat
/// `{"error":…}` chunk, an Anthropic `error` event, an OpenAI Responses `error` or
/// `response.failed` event, a Gemini `{"error":…}` chunk, or a Bedrock exception frame).
///
/// The object's numeric code or its error type is mapped to the HTTP status the provider uses
/// for the same error, and the result goes through the transport's HTTP error classification,
/// so a mid-stream error gets the same `LlmError` variant as the same error before the stream.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
pub(crate) fn classify_stream_error(
    err_obj: &Value,
    endpoint: &str,
    model: &str,
    provider_request_id: Option<&str>,
) -> LlmError {
    let numeric = ["code", "status"]
        .iter()
        .filter_map(|k| err_obj.get(*k))
        .find_map(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
        })
        .and_then(|n| u16::try_from(n).ok())
        .filter(|n| (400..600).contains(n));
    let kind_strings: Vec<&str> = ["type", "code", "status", "__type"]
        .iter()
        .filter_map(|k| err_obj.get(*k).and_then(Value::as_str))
        .collect();
    let status = numeric
        .or_else(|| kind_strings.iter().find_map(|k| status_for_error_kind(k)))
        .unwrap_or(500);
    let status = http::StatusCode::from_u16(status).unwrap_or(http::StatusCode::BAD_GATEWAY);
    let body = serde_json::to_vec(&json!({ "error": err_obj })).unwrap_or_default();
    let mut err = crate::transport::classify_http_error(
        status,
        &http::HeaderMap::new(),
        &body,
        endpoint,
        Some(model),
    );
    if let Some(req_id) = provider_request_id
        && let Some(prov) = err.provenance_mut()
    {
        prov.provider_request_id
            .get_or_insert_with(|| req_id.to_string());
    }
    err
}

/// HTTP status a provider uses for a named error type or code.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn status_for_error_kind(kind: &str) -> Option<u16> {
    let k = kind.to_ascii_lowercase();
    let status = match k.as_str() {
        "rate_limit_error"
        | "rate_limit_exceeded"
        | "resource_exhausted"
        | "throttlingexception"
        | "too_many_requests"
        | "insufficient_quota"
        | "quota_exceeded"
        | "billing_error" => 429,
        "overloaded_error" => 529,
        "authentication_error" | "authentication" | "invalid_api_key" | "unauthenticated" => 401,
        "payment_required" => 402,
        "permission_error" | "permission_denied" | "accessdeniedexception" => 403,
        "not_found_error" | "not_found" | "model_not_found" | "resourcenotfoundexception" => 404,
        "request_too_large" => 413,
        "invalid_request_error"
        | "invalid_request"
        | "parameter_unknown"
        | "invalid_argument"
        | "failed_precondition"
        | "validationexception"
        | "invalid_prompt"
        | "context_length_exceeded"
        | "content_filter"
        | "servicequotaexceededexception" => 400,
        "timeout_error" | "deadline_exceeded" | "modeltimeoutexception" => 504,
        "unavailable"
        | "service_unavailable"
        | "serviceunavailableexception"
        | "modelnotreadyexception" => 503,
        "unimplemented" => 501,
        "api_error"
        | "server_error"
        | "internal"
        | "internal_error"
        | "internalserverexception"
        | "modelstreamerrorexception" => 500,
        _ => return None,
    };
    Some(status)
}

/// Preserve routing and accounting fields after policy checks.
#[allow(dead_code)]
fn validate_extra(key: &str) -> Result<(), connectllm_core::LlmError> {
    match key {
        "model"
        | "modelId"
        | "messages"
        | "contents"
        | "input"
        | "stream"
        | "max_tokens"
        | "max_completion_tokens"
        | "max_output_tokens"
        | "maxOutputTokens"
        | "generationConfig"
        | "inferenceConfig"
        | "n"
        | "best_of" => Err(connectllm_core::LlmError::invalid_request(format!(
            "reserved request parameter {key}"
        ))),
        _ => Ok(()),
    }
}

#[allow(dead_code)]
fn embedding_vector(value: &serde_json::Value) -> Result<Vec<f32>, connectllm_core::LlmError> {
    <Vec<f32> as serde::Deserialize>::deserialize(value)
        .ok()
        .filter(|v| !v.is_empty() && v.iter().all(|x| x.is_finite()))
        .ok_or_else(|| connectllm_core::LlmError::transient("invalid upstream embedding vector"))
}
pub(crate) fn validate_embeddings(
    rows: &[Vec<f32>],
    expected: Option<usize>,
    width: Option<u32>,
) -> Result<(), connectllm_core::LlmError> {
    if rows.is_empty()
        || expected.is_some_and(|n| n != rows.len())
        || width.is_some_and(|n| n as usize != rows[0].len())
        || rows
            .iter()
            .any(|v| v.is_empty() || v.len() != rows[0].len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err(connectllm_core::LlmError::transient(
            "invalid upstream embedding shape",
        ));
    }
    Ok(())
}

#[cfg(any(feature = "bedrock", feature = "local", feature = "vertex"))]
fn embedding_usage(input: Option<u64>) -> connectllm_core::Usage {
    let mut usage = connectllm_core::Usage::default();
    usage.input_tokens = input.unwrap_or_default();
    usage.reported = input.is_some();
    usage
}

/// Recover counters on the exceptional path only. A decoding failure after
/// generation must not trigger a second paid generation.
#[cfg(any(
    feature = "openai",
    feature = "local",
    feature = "anthropic",
    feature = "gemini",
    feature = "bedrock"
))]
fn chat_decode_failure(
    mut error: connectllm_core::LlmError,
    protocol: WireProtocol,
    body: &[u8],
    endpoint: &str,
    model: &str,
) -> connectllm_core::LlmError {
    let Some(p) = error.provenance_mut() else {
        return error;
    };
    if p.http_status.is_some_and(|s| s >= 400) {
        return error;
    }
    p.http_status = Some(200);
    p.endpoint = Some(endpoint.to_owned());
    p.model = Some(model.to_owned());
    p.usage = Some(
        serde_json::from_slice(body)
            .ok()
            .and_then(|value| parse_usage(protocol, &value))
            .unwrap_or_default(),
    );
    if let connectllm_core::LlmError::InvalidRequest { provenance, .. } = error {
        return connectllm_core::LlmError::Transient {
            message: "invalid upstream generation response".into(),
            provenance,
        };
    }
    error
}

/// A malformed success still represents upstream work. Preserve its accounting
/// separately from the invalid vector payload.
pub(crate) fn embedding_failure(
    endpoint: &str,
    model: &str,
    request_id: Option<String>,
    usage: connectllm_core::Usage,
) -> connectllm_core::LlmError {
    let mut provenance = connectllm_core::ErrorProvenance::for_endpoint(endpoint)
        .with_model(model)
        .with_http_status(200)
        .with_provider_request_id(request_id);
    provenance.usage = Some(usage);
    connectllm_core::LlmError::Transient {
        message: "invalid upstream embedding response".into(),
        provenance: Box::new(provenance),
    }
}

pub(crate) fn check_embedding_response(
    response: &connectllm_core::EmbeddingResponse,
    count: usize,
    width: Option<u32>,
) -> Result<(), connectllm_core::LlmError> {
    if validate_embeddings(&response.embeddings, Some(count), width).is_err()
        || (response.dimensions != 0
            && response.dimensions as usize != response.embeddings[0].len())
    {
        return Err(embedding_failure(
            &response.meta.resolved_endpoint,
            &response.meta.resolved_model,
            response.meta.provider_request_id.clone(),
            response.usage.clone(),
        ));
    }
    Ok(())
}
