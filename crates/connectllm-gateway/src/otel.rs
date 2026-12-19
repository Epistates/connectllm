use crate::config::EndpointConfig;
use crate::ledger::AuditEntry;
use connectllm_core::{CallContext, TrustedHostPolicy, WireProtocol};
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use http::HeaderMap;
use http::Method;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// W3C trace context for one gateway request: the incoming `traceparent` (if any) as parent,
/// and a fresh span id for the gateway's own span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TraceContext {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub flags: u8,
}

impl TraceContext {
    /// Continues the trace from a valid `traceparent` header, or starts a new sampled trace.
    pub(crate) fn from_headers(headers: &HeaderMap) -> Self {
        let parent = headers
            .get("traceparent")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_traceparent);
        match parent {
            Some((trace_id, parent_span_id, flags)) => Self {
                trace_id,
                span_id: random_hex::<8>(),
                parent_span_id: Some(parent_span_id),
                flags,
            },
            None => Self {
                trace_id: random_hex::<16>(),
                span_id: random_hex::<8>(),
                parent_span_id: None,
                flags: 1,
            },
        }
    }

    /// The `traceparent` header for upstream calls, with the gateway span as parent.
    pub(crate) fn traceparent(&self) -> String {
        format!("00-{}-{}-{:02x}", self.trace_id, self.span_id, self.flags)
    }
}

/// Parses a W3C `traceparent` value into `(trace_id, parent_id, flags)`.
fn parse_traceparent(raw: &str) -> Option<(String, String, u8)> {
    let raw = raw.trim();
    let mut parts = raw.splitn(5, '-');
    let version = parts.next()?;
    let trace_id = parts.next()?;
    let parent_id = parts.next()?;
    let flags = parts.next()?;
    let rest = parts.next();
    let is_lower_hex = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    if version.len() != 2 || !is_lower_hex(version) || version == "ff" {
        return None;
    }
    if version == "00" && rest.is_some() {
        return None;
    }
    if trace_id.len() != 32 || !is_lower_hex(trace_id) || trace_id.bytes().all(|b| b == b'0') {
        return None;
    }
    if parent_id.len() != 16 || !is_lower_hex(parent_id) || parent_id.bytes().all(|b| b == b'0') {
        return None;
    }
    if flags.len() != 2 || !is_lower_hex(flags) {
        return None;
    }
    let flags = u8::from_str_radix(flags, 16).ok()?;
    Some((trace_id.to_string(), parent_id.to_string(), flags))
}

fn random_hex<const N: usize>() -> String {
    use aws_lc_rs::rand::{SecureRandom, SystemRandom};
    let mut bytes = [0u8; N];
    if SystemRandom::new().fill(&mut bytes).is_err() || bytes.iter().all(|b| *b == 0) {
        // Never emit an all-zero (invalid) id.
        bytes[N - 1] = 1;
    }
    crate::auth::hex_encode(&bytes)
}

/// GenAI semantic-convention details of one call that are not part of the audit record.
#[derive(Debug, Clone)]
pub(crate) struct GenAiSpan {
    /// HTTP status before any stream errors or disconnects.
    pub http_status: u16,
    /// `gen_ai.operation.name`, such as `chat`, `generate_content` or `embeddings`.
    pub operation: &'static str,
    /// `gen_ai.provider.name`, such as `openai`, `azure.ai.openai`, `anthropic`, `aws.bedrock`
    /// or `gcp.vertex_ai`.
    pub provider: String,
    /// `server.address`: the upstream host, when known.
    pub server_address: Option<String>,
    /// `server.port`, set with `server.address`.
    pub server_port: Option<u16>,
    /// `gen_ai.request.model`.
    pub request_model: String,
    /// `gen_ai.request.stream`: set only for streaming requests.
    pub stream: bool,
    /// `gen_ai.response.model`, when the upstream reported one.
    pub response_model: Option<String>,
    /// `gen_ai.response.id`, when the upstream reported one.
    pub response_id: Option<String>,
    /// `gen_ai.response.finish_reasons`, one per choice; `interrupted` or `error` when the
    /// generation did not finish.
    pub finish_reasons: Vec<String>,
    /// `error.type`: a low-cardinality code when the call failed.
    pub error_type: Option<String>,
    /// `gen_ai.usage.cache_write.input_tokens`.
    pub cache_write_input_tokens: u64,
    pub trace: TraceContext,
}

/// Maps an endpoint's wire protocol to the `gen_ai.provider.name` value. Used for endpoints the
/// gateway has no configuration for; [`EndpointTelemetry::from_config`] knows more.
pub(crate) fn genai_provider_name(protocol: WireProtocol, custom_protocol: Option<&str>) -> String {
    match protocol {
        WireProtocol::OpenResponses | WireProtocol::OpenAiChat => "openai",
        WireProtocol::AnthropicMessages => "anthropic",
        WireProtocol::GeminiGenerate | WireProtocol::GeminiInteractions => "gcp.gemini",
        WireProtocol::VertexGenerate => "gcp.vertex_ai",
        WireProtocol::BedrockConverse | WireProtocol::BedrockInvoke => "aws.bedrock",
        WireProtocol::OllamaNative => "ollama",
        WireProtocol::LmStudioNative => "lmstudio",
        WireProtocol::LlamaCppNative => "llama_cpp",
        WireProtocol::VllmNative => "vllm",
        WireProtocol::Custom => return custom_protocol.unwrap_or("custom").to_string(),
        other => return format!("{other:?}").to_ascii_lowercase(),
    }
    .to_string()
}

/// The provider and server attributes of one configured endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EndpointTelemetry {
    /// `gen_ai.provider.name`.
    pub provider: String,
    /// `server.address`.
    pub server_address: Option<String>,
    /// `server.port`.
    pub server_port: Option<u16>,
}

impl EndpointTelemetry {
    /// Works out the provider from the endpoint's protocol and upstream host, using the GenAI
    /// semantic conventions' well-known `gen_ai.provider.name` values, so OpenAI-compatible
    /// providers (Azure OpenAI, xAI, DeepSeek, Groq, …) are not all reported as `openai`.
    /// `otel_provider_name` overrides the result.
    pub(crate) fn from_config(ep: &EndpointConfig) -> Self {
        let (host, port) = upstream_host(ep);
        let by_host = host.as_deref().and_then(provider_for_host);
        let provider = ep
            .otel_provider_name
            .clone()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| {
                match ep.protocol.as_str() {
                    "azure_openai" => "azure.ai.openai",
                    "bedrock_converse" | "bedrock_invoke" => "aws.bedrock",
                    "vertex_generate" => "gcp.vertex_ai",
                    "gemini_generate" | "gemini_interactions" => by_host.unwrap_or("gcp.gemini"),
                    "anthropic_messages" => by_host.unwrap_or("anthropic"),
                    "ollama_native" => "ollama",
                    "lmstudio_native" => "lmstudio",
                    "llamacpp_native" => "llama_cpp",
                    "vllm_native" => "vllm",
                    "open_responses" | "openai_chat" => by_host.unwrap_or("openai"),
                    "rerank" => by_host.unwrap_or("rerank"),
                    custom => by_host.unwrap_or(custom),
                }
                .to_string()
            });
        Self {
            provider,
            server_port: host.as_ref().and(port),
            server_address: host,
        }
    }
}

/// The upstream host and port: from `base_url`, or the regional default for Bedrock and Vertex.
fn upstream_host(ep: &EndpointConfig) -> (Option<String>, Option<u16>) {
    if let Ok(uri) = ep.base_url.trim().parse::<http::Uri>()
        && let Some(host) = uri.host().filter(|h| !h.is_empty())
    {
        let port = uri.port_u16().or(match uri.scheme_str() {
            Some("https") => Some(443),
            Some("http") => Some(80),
            _ => None,
        });
        let host = host.trim_start_matches('[').trim_end_matches(']');
        return (Some(host.to_ascii_lowercase()), port);
    }
    match ep.protocol.as_str() {
        "bedrock_converse" | "bedrock_invoke" => (
            ep.region
                .as_ref()
                .map(|r| format!("bedrock-runtime.{r}.amazonaws.com")),
            Some(443),
        ),
        "vertex_generate" => (
            connectllm_engine::protocols::VertexAdapter::default_api_root(
                ep.location.as_deref().unwrap_or("us-central1"),
            )
            .strip_prefix("https://")
            .map(str::to_string),
            Some(443),
        ),
        _ => (None, None),
    }
}

/// Well-known `gen_ai.provider.name` values for hosted APIs, by host.
fn provider_for_host(host: &str) -> Option<&'static str> {
    let is = |domain: &str| host == domain || host.ends_with(&format!(".{domain}"));
    Some(
        if is("openai.azure.com") || is("cognitiveservices.azure.com") {
            "azure.ai.openai"
        } else if is("services.ai.azure.com") || is("inference.ai.azure.com") {
            "azure.ai.inference"
        } else if is("openai.com") {
            "openai"
        } else if is("anthropic.com") {
            "anthropic"
        } else if is("generativelanguage.googleapis.com") {
            "gcp.gemini"
        } else if is("aiplatform.googleapis.com")
            || (host.starts_with("aiplatform.") && host.ends_with(".rep.googleapis.com"))
        {
            "gcp.vertex_ai"
        } else if is("amazonaws.com") && host.contains("bedrock") {
            "aws.bedrock"
        } else if is("x.ai") {
            "x_ai"
        } else if is("deepseek.com") {
            "deepseek"
        } else if is("groq.com") {
            "groq"
        } else if is("mistral.ai") {
            "mistral"
        } else if is("perplexity.ai") {
            "perplexity"
        } else if is("cohere.com") || is("cohere.ai") {
            "cohere"
        } else if is("moonshot.ai") || is("moonshot.cn") {
            "moonshot_ai"
        } else if is("cloud.ibm.com") {
            "ibm.watsonx.ai"
        } else if is("together.xyz") || is("together.ai") {
            "together_ai"
        } else if is("fireworks.ai") {
            "fireworks_ai"
        } else if is("openrouter.ai") {
            "openrouter"
        } else {
            return None;
        },
    )
}

/// Emits a structured `tracing` event with OpenTelemetry GenAI attribute names.
pub(crate) fn emit_genai_telemetry(entry: &AuditEntry, span: &GenAiSpan) {
    let finish_reasons = (!span.finish_reasons.is_empty())
        .then(|| serde_json::to_string(&span.finish_reasons).unwrap_or_default());
    tracing::event!(
        target: "connectllm.genai",
        tracing::Level::INFO,
        gen_ai.operation.name = span.operation,
        gen_ai.provider.name = span.provider.as_str(),
        gen_ai.request.model = span.request_model.as_str(),
        gen_ai.request.stream = span.stream.then_some(true),
        gen_ai.response.model = span.response_model.as_deref().unwrap_or(entry.model.as_str()),
        gen_ai.response.id = span.response_id.as_deref(),
        gen_ai.response.finish_reasons = finish_reasons.as_deref(),
        gen_ai.usage.input_tokens = entry.input_tokens,
        gen_ai.usage.output_tokens = entry.output_tokens,
        gen_ai.usage.cache_read.input_tokens = entry.cached_input_tokens,
        gen_ai.usage.cache_write.input_tokens = span.cache_write_input_tokens,
        gen_ai.usage.reasoning.output_tokens = entry.reasoning_tokens,
        server.address = span.server_address.as_deref(),
        server.port = span.server_port,
        "error.type" = span.error_type.as_deref(),
        trace_id = span.trace.trace_id.as_str(),
        span_id = span.trace.span_id.as_str(),
        connectllm.request_id = entry.request_id.as_str(),
        connectllm.key_id = entry.key_id.as_str(),
        connectllm.endpoint = entry.endpoint.as_str(),
        connectllm.usage_source=entry.usage_source.as_deref().unwrap_or("unknown"),
        connectllm.cost_microdollars = entry.cost_microdollars,
        connectllm.latency_ms = entry.latency_ms,
        connectllm.status = entry.status,
        connectllm.ingress_dialect = entry.ingress_dialect.as_str(),
        connectllm.passthrough = entry.passthrough,
        connectllm.zdr = entry.zdr,
        "gen_ai.client.operation"
    );
}

/// Longest model label exported to Prometheus.
pub const MAX_MODEL_LABEL_LEN: usize = 128;

const LATENCY_BOUNDS: [u64; 13] = [
    1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 15000, 60000,
];
#[derive(Debug, Default, Clone)]
struct ModelRouteStats {
    latency_buckets: [u64; LATENCY_BOUNDS.len()],
    passthrough_total: u64,
    input_tokens_total: u64,
    output_tokens_total: u64,
    cached_input_tokens_total: u64,
    cost_microdollars_total: u64,
    latency_ms_sum: u64,
    latency_ms_count: u64,
}

#[derive(Debug, Default)]
struct MetricsInner {
    requests: BTreeMap<(String, String, u16), u64>,
    routes: BTreeMap<(String, String), ModelRouteStats>,
}

/// Thread-safe Prometheus text-format (`0.0.4`) gateway metrics collector.
#[derive(Debug, Default)]
pub struct GatewayMetrics {
    inner: Mutex<MetricsInner>,
}

impl GatewayMetrics {
    /// Records one call. `model_label` must come from a bounded set (catalog ids, a key's
    /// allowlist, or `other`); it is cut to [`MAX_MODEL_LABEL_LEN`] characters.
    pub(crate) fn record(&self, entry: &AuditEntry, model_label: &str) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        let model: String = model_label.chars().take(MAX_MODEL_LABEL_LEN).collect();
        let req_key = (entry.endpoint.clone(), model.clone(), entry.status);
        *guard.requests.entry(req_key).or_insert(0) += 1;

        let route_key = (entry.endpoint.clone(), model);
        let stats = guard.routes.entry(route_key).or_default();
        if entry.passthrough {
            stats.passthrough_total += 1;
        }
        stats.input_tokens_total = stats.input_tokens_total.saturating_add(entry.input_tokens);
        stats.output_tokens_total = stats
            .output_tokens_total
            .saturating_add(entry.output_tokens);
        stats.cached_input_tokens_total = stats
            .cached_input_tokens_total
            .saturating_add(entry.cached_input_tokens);
        stats.cost_microdollars_total = stats
            .cost_microdollars_total
            .saturating_add(entry.cost_microdollars);
        stats.latency_ms_sum = stats.latency_ms_sum.saturating_add(entry.latency_ms);
        stats.latency_ms_count += 1;
        for (bound, count) in LATENCY_BOUNDS.iter().zip(&mut stats.latency_buckets) {
            *count += u64::from(entry.latency_ms <= *bound);
        }
    }

    /// Renders every metric in the Prometheus text exposition format, as served on `/metrics`.
    /// Returns an empty string if the metrics lock is poisoned.
    pub fn render_prometheus(&self) -> String {
        let mut out = String::new();
        let Ok(guard) = self.inner.lock() else {
            return out;
        };

        let _ = writeln!(
            out,
            "# HELP connectllm_requests_total Total LLM gateway requests completed."
        );
        let _ = writeln!(out, "# TYPE connectllm_requests_total counter");
        for ((ep, model, status), count) in &guard.requests {
            let _ = writeln!(
                out,
                "connectllm_requests_total{{endpoint=\"{}\",model=\"{}\",status=\"{status}\"}} {count}",
                prom_escape(ep),
                prom_escape(model),
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_passthrough_total Total requests served via native same-dialect pass-through."
        );
        let _ = writeln!(out, "# TYPE connectllm_passthrough_total counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_passthrough_total{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.passthrough_total
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_input_tokens_total Total input tokens processed."
        );
        let _ = writeln!(out, "# TYPE connectllm_input_tokens_total counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_input_tokens_total{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.input_tokens_total
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_output_tokens_total Total output tokens generated."
        );
        let _ = writeln!(out, "# TYPE connectllm_output_tokens_total counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_output_tokens_total{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.output_tokens_total
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_cached_input_tokens_total Total cached input tokens served."
        );
        let _ = writeln!(out, "# TYPE connectllm_cached_input_tokens_total counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_cached_input_tokens_total{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.cached_input_tokens_total
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_cost_microdollars_total Cumulative estimated spend in microdollars ($1 = 1e6)."
        );
        let _ = writeln!(out, "# TYPE connectllm_cost_microdollars_total counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_cost_microdollars_total{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.cost_microdollars_total
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_latency_ms_sum Cumulative request latency in milliseconds."
        );
        let _ = writeln!(out, "# TYPE connectllm_latency_ms_sum counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_latency_ms_sum{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.latency_ms_sum
            );
        }

        let _ = writeln!(
            out,
            "# HELP connectllm_latency_ms_count Request latency observation count."
        );
        let _ = writeln!(out, "# TYPE connectllm_latency_ms_count counter");
        for ((ep, model), stats) in &guard.routes {
            let _ = writeln!(
                out,
                "connectllm_latency_ms_count{{endpoint=\"{}\",model=\"{}\"}} {}",
                prom_escape(ep),
                prom_escape(model),
                stats.latency_ms_count
            );
        }

        let _ = writeln!(out, "# TYPE connectllm_request_duration_seconds histogram");
        for ((ep, model), stats) in &guard.routes {
            let labels = format!(
                r#"endpoint="{}",model="{}""#,
                prom_escape(ep),
                prom_escape(model)
            );
            for (ms, n) in LATENCY_BOUNDS.iter().zip(stats.latency_buckets) {
                let _ = writeln!(
                    out,
                    r#"connectllm_request_duration_seconds_bucket{{{labels},le="{}"}} {n}"#,
                    *ms as f64 / 1000.
                );
            }
            let _ = writeln!(
                out,
                r#"connectllm_request_duration_seconds_bucket{{{labels},le="+Inf"}} {}"#,
                stats.latency_ms_count
            );
            let _ = writeln!(
                out,
                "connectllm_request_duration_seconds_count{{{labels}}} {}",
                stats.latency_ms_count
            );
            let _ = writeln!(
                out,
                "connectllm_request_duration_seconds_sum{{{labels}}} {}",
                stats.latency_ms_sum as f64 / 1000.
            );
        }
        out
    }
}

fn prom_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Builds an OTLP/HTTP JSON `ExportTraceServiceRequest` with one client span that follows the
/// OpenTelemetry GenAI semantic conventions.
pub(crate) fn build_otlp_genai_span_json(entry: &AuditEntry, span: &GenAiSpan) -> Value {
    let end_ns = entry.timestamp_ms.saturating_mul(1_000_000);
    let start_ns = entry
        .timestamp_ms
        .saturating_sub(entry.latency_ms)
        .saturating_mul(1_000_000);
    let response_model = span.response_model.as_deref().unwrap_or(&entry.model);

    let mut otlp_span = json!({
        "traceId": span.trace.trace_id,
        "spanId": span.trace.span_id,
        "flags": span.trace.flags,
        "name": format!("{} {}", span.operation, span.request_model),
        "kind": 3,
        "startTimeUnixNano": start_ns.to_string(),
        "endTimeUnixNano": end_ns.to_string(),
        "attributes": [
            { "key": "gen_ai.operation.name", "value": { "stringValue": span.operation } },
            { "key": "gen_ai.provider.name", "value": { "stringValue": span.provider } },
            { "key": "gen_ai.request.model", "value": { "stringValue": span.request_model } },
            { "key": "gen_ai.response.model", "value": { "stringValue": response_model } },
            { "key": "gen_ai.usage.input_tokens", "value": { "intValue": entry.input_tokens.to_string() } },
            { "key": "gen_ai.usage.output_tokens", "value": { "intValue": entry.output_tokens.to_string() } },
            { "key": "gen_ai.usage.cache_read.input_tokens", "value": { "intValue": entry.cached_input_tokens.to_string() } },
            { "key": "gen_ai.usage.cache_write.input_tokens", "value": { "intValue": span.cache_write_input_tokens.to_string() } },
            { "key": "gen_ai.usage.reasoning.output_tokens", "value": { "intValue": entry.reasoning_tokens.to_string() } },
            { "key": "connectllm.endpoint", "value": { "stringValue": entry.endpoint } },
            { "key": "connectllm.request_id", "value": { "stringValue": entry.request_id } },
            { "key": "connectllm.key_id", "value": { "stringValue": entry.key_id } },
            { "key": "connectllm.cost_microdollars", "value": { "intValue": entry.cost_microdollars.to_string() } },
            { "key": "connectllm.passthrough", "value": { "boolValue": entry.passthrough } },
            { "key": "connectllm.zdr", "value": { "boolValue": entry.zdr } },
            { "key":"connectllm.usage_source", "value":{"stringValue":entry.usage_source.as_deref().unwrap_or("unknown")} },
            { "key": "http.response.status_code", "value": { "intValue": span.http_status.to_string() } },
            { "key": "connectllm.completion_status", "value": { "intValue": entry.status.to_string() } }
        ],
        "status": {
            "code": if entry.status >= 400 { 2 } else { 1 }
        }
    });
    if let Some(attrs) = otlp_span["attributes"].as_array_mut() {
        let mut push = |key: &str, value: Value| attrs.push(json!({ "key": key, "value": value }));
        if span.stream {
            push("gen_ai.request.stream", json!({ "boolValue": true }));
        }
        if let Some(id) = &span.response_id {
            push("gen_ai.response.id", json!({ "stringValue": id }));
        }
        if !span.finish_reasons.is_empty() {
            let values: Vec<Value> = span
                .finish_reasons
                .iter()
                .map(|r| json!({ "stringValue": r }))
                .collect();
            push(
                "gen_ai.response.finish_reasons",
                json!({ "arrayValue": { "values": values } }),
            );
        }
        if let Some(address) = &span.server_address {
            push("server.address", json!({ "stringValue": address }));
            if let Some(port) = span.server_port {
                push("server.port", json!({ "intValue": port.to_string() }));
            }
        }
        if let Some(error_type) = &span.error_type {
            push("error.type", json!({ "stringValue": error_type }));
        }
    }
    if let (Some(parent), Some(obj)) = (&span.trace.parent_span_id, otlp_span.as_object_mut()) {
        obj.insert("parentSpanId".into(), json!(parent));
    }

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    { "key": "service.name", "value": { "stringValue": "connectllm-gateway" } }
                ]
            },
            "scopeSpans": [{
                "scope": { "name": "connectllm.genai", "version": env!("CARGO_PKG_VERSION") },
                "spans": [otlp_span]
            }]
        }]
    })
}

/// Non-blocking OTLP/HTTP JSON trace exporter backed by a bounded async channel.
#[derive(Clone)]
pub struct OtlpExporter {
    tx: mpsc::Sender<(AuditEntry, GenAiSpan)>,
}

impl OtlpExporter {
    /// Starts the exporter task on the current Tokio runtime. `transport` carries the
    /// gateway's upstream settings (proxy, CA bundle, timeouts), so collectors behind the same
    /// egress proxy are reachable.
    pub fn new(
        endpoint_url: impl Into<String>,
        allowed_hosts: Vec<String>,
        transport: TransportConfig,
    ) -> Result<Self, String> {
        let endpoint_url = endpoint_url.into();
        let policy = if allowed_hosts.is_empty() {
            TrustedHostPolicy::localhost_only()
        } else {
            TrustedHostPolicy::https_hosts(allowed_hosts)
        };
        policy
            .validate_url(&endpoint_url)
            .map_err(|e| format!("invalid OTLP endpoint `{endpoint_url}`: {e}"))?;

        let transport = HttpTransport::new(transport).map_err(|e| e.to_string())?;
        let signer = Arc::new(NoAuthSigner::with_policy(policy));
        let (tx, mut rx) = mpsc::channel::<(AuditEntry, GenAiSpan)>(1024);

        let handle = tokio::runtime::Handle::try_current()
            .map_err(|_| "the OTLP exporter must be created inside a Tokio runtime".to_string())?;
        handle.spawn(async move {
            while let Some((entry, span)) = rx.recv().await {
                let payload = build_otlp_genai_span_json(&entry, &span);
                if let Ok(body) = serde_json::to_vec(&payload) {
                    let ctx = CallContext::pinned("otlp", &entry.model);
                    if let Err(err) = transport
                        .send_json(
                            &ctx,
                            signer.as_ref(),
                            "otlp",
                            None,
                            &endpoint_url,
                            Method::POST,
                            &[],
                            Some(body),
                        )
                        .await
                    {
                        tracing::warn!(error = %err, "OTLP span export failed");
                    }
                }
            }
        });

        Ok(Self { tx })
    }

    pub(crate) fn try_emit(&self, entry: &AuditEntry, span: &GenAiSpan) {
        let _ = self.tx.try_send((entry.clone(), span.clone()));
    }
}
