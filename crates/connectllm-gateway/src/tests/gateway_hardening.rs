//! Regression tests for the gateway security, limits, metering and ledger fixes.

use serde_json::Value;

// ---------------------------------------------------------------------------------------------
// Helpers and mocks
// ---------------------------------------------------------------------------------------------

#[test]
fn otlp_span_uses_current_genai_conventions_and_incoming_parent() {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "traceparent",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
            .parse()
            .unwrap(),
    );
    let trace = crate::otel::TraceContext::from_headers(&headers);
    assert_eq!(trace.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(trace.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
    let span = crate::otel::GenAiSpan {
        http_status: 200,
        operation: "chat",
        provider: "aws.bedrock".into(),
        server_address: Some("bedrock-runtime.us-east-1.amazonaws.com".into()),
        server_port: Some(443),
        request_model: "claude-sonnet-4-6".into(),
        stream: true,
        response_model: Some("anthropic.claude-sonnet-4-6-v1:0".into()),
        response_id: Some("msg_1".into()),
        finish_reasons: vec!["error".into()],
        error_type: Some("502".into()),
        cache_write_input_tokens: 4,
        trace,
    };
    let mut failed_stream = entry(1, "k", 1);
    failed_stream.status = 502;
    let doc = crate::otel::build_otlp_genai_span_json(&failed_stream, &span);
    let s = &doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
    assert_eq!(s["name"], "chat claude-sonnet-4-6");
    assert_eq!(s["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(s["parentSpanId"], "00f067aa0ba902b7");
    let attrs: Vec<(String, Value)> = s["attributes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| (a["key"].as_str().unwrap().to_string(), a["value"].clone()))
        .collect();
    let attr = |k: &str| attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    assert_eq!(
        attr("gen_ai.operation.name").unwrap()["stringValue"],
        "chat"
    );
    assert_eq!(
        attr("gen_ai.provider.name").unwrap()["stringValue"],
        "aws.bedrock"
    );
    assert_eq!(
        attr("gen_ai.response.model").unwrap()["stringValue"],
        "anthropic.claude-sonnet-4-6-v1:0"
    );
    assert_eq!(
        attr("gen_ai.usage.cache_write.input_tokens").unwrap()["intValue"],
        "4"
    );
    assert!(attr("gen_ai.usage.cache_creation.input_tokens").is_none());
    assert_eq!(attr("gen_ai.request.stream").unwrap()["boolValue"], true);
    assert_eq!(attr("gen_ai.response.id").unwrap()["stringValue"], "msg_1");
    assert_eq!(
        attr("gen_ai.response.finish_reasons").unwrap()["arrayValue"]["values"][0]["stringValue"],
        "error"
    );
    assert_eq!(
        attr("server.address").unwrap()["stringValue"],
        "bedrock-runtime.us-east-1.amazonaws.com"
    );
    assert_eq!(attr("server.port").unwrap()["intValue"], "443");
    assert_eq!(attr("error.type").unwrap()["stringValue"], "502");
    assert!(attr("gen_ai.system").is_none());
    assert_eq!(
        attr("http.response.status_code").unwrap()["intValue"],
        "200"
    );
    assert_eq!(
        attr("connectllm.completion_status").unwrap()["intValue"],
        "502"
    );

    // An invalid traceparent starts a new trace.
    let mut bad = http::HeaderMap::new();
    bad.insert(
        "traceparent",
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01"
            .parse()
            .unwrap(),
    );
    assert!(
        crate::otel::TraceContext::from_headers(&bad)
            .parent_span_id
            .is_none()
    );
}

#[test]
fn provider_names_follow_the_genai_well_known_values() {
    let provider = |protocol: &str, base_url: &str| {
        let ep = crate::EndpointConfig {
            id: "ep".into(),
            protocol: protocol.into(),
            base_url: base_url.into(),
            ..Default::default()
        };
        let t = crate::otel::EndpointTelemetry::from_config(&ep);
        (t.provider, t.server_address, t.server_port)
    };
    let name = |protocol: &str, base_url: &str| provider(protocol, base_url).0;
    assert_eq!(
        name("azure_openai", "https://res.openai.azure.com"),
        "azure.ai.openai"
    );
    assert_eq!(
        name("openai_chat", "https://res.openai.azure.com/openai/v1"),
        "azure.ai.openai"
    );
    assert_eq!(name("openai_chat", "https://api.x.ai/v1"), "x_ai");
    assert_eq!(name("openai_chat", "https://api.deepseek.com"), "deepseek");
    assert_eq!(
        name("openai_chat", "https://api.groq.com/openai/v1"),
        "groq"
    );
    assert_eq!(
        name("open_responses", "https://api.openai.com/v1"),
        "openai"
    );
    assert_eq!(name("openai_chat", "http://127.0.0.1:8000/v1"), "openai");
    assert_eq!(
        name("anthropic_messages", "https://api.anthropic.com"),
        "anthropic"
    );
    assert_eq!(
        name(
            "gemini_generate",
            "https://generativelanguage.googleapis.com/v1beta"
        ),
        "gcp.gemini"
    );
    assert_eq!(
        name(
            "gemini_interactions",
            "https://generativelanguage.googleapis.com/v1"
        ),
        "gcp.gemini"
    );
    assert_eq!(name("ollama_native", "http://127.0.0.1:11434"), "ollama");
    assert_eq!(
        provider("vertex_generate", ""),
        (
            "gcp.vertex_ai".into(),
            Some("us-central1-aiplatform.googleapis.com".into()),
            Some(443)
        )
    );
    let vertex_at = |location: &str| {
        let ep = crate::EndpointConfig {
            id: "ep".into(),
            protocol: "vertex_generate".into(),
            location: Some(location.into()),
            ..Default::default()
        };
        let t = crate::otel::EndpointTelemetry::from_config(&ep);
        (t.provider, t.server_address)
    };
    for (location, host) in [
        ("global", "aiplatform.googleapis.com"),
        ("us", "aiplatform.us.rep.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
        ("europe-west4", "europe-west4-aiplatform.googleapis.com"),
    ] {
        assert_eq!(
            vertex_at(location),
            ("gcp.vertex_ai".into(), Some(host.into())),
            "{location}"
        );
    }
    assert_eq!(
        name("openai_chat", "https://aiplatform.eu.rep.googleapis.com/v1"),
        "gcp.vertex_ai"
    );
    assert_eq!(
        provider("openai_chat", "http://localhost:8000/v1"),
        ("openai".into(), Some("localhost".into()), Some(8000))
    );
    let ep = crate::EndpointConfig {
        id: "ep".into(),
        protocol: "openai_chat".into(),
        base_url: "https://llm.internal".into(),
        otel_provider_name: Some("acme".into()),
        ..Default::default()
    };
    assert_eq!(
        crate::otel::EndpointTelemetry::from_config(&ep).provider,
        "acme"
    );
}

#[test]
fn response_ids_and_finish_reasons_are_read_from_every_dialect() {
    use crate::dialects::IngressDialect;
    use serde_json::json;
    let read = |dialect, events: &[Value]| {
        let (mut id, mut reasons) = (None, Vec::new());
        for event in events {
            crate::metering::observe_response_identity(dialect, event, &mut id, &mut reasons);
        }
        (id, reasons)
    };
    assert_eq!(
        read(
            IngressDialect::OpenAiChat,
            &[
                json!({"id":"c1","choices":[{"delta":{"content":"x"},"finish_reason":null}]}),
                json!({"id":"c1","choices":[{"delta":{},"finish_reason":"stop"}]}),
            ]
        ),
        (Some("c1".into()), vec!["stop".to_string()])
    );
    assert_eq!(
        read(
            IngressDialect::AnthropicMessages,
            &[
                json!({"type":"message_start","message":{"id":"msg_1","stop_reason":null}}),
                json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"}}),
            ]
        ),
        (Some("msg_1".into()), vec!["max_tokens".to_string()])
    );
    assert_eq!(
        read(
            IngressDialect::OpenResponses,
            &[json!({"type":"response.completed","response":{"id":"resp_1","status":"completed"}})]
        ),
        (Some("resp_1".into()), vec!["completed".to_string()])
    );
    assert_eq!(
        read(
            IngressDialect::GeminiGenerate,
            &[json!({"responseId":"r1","candidates":[{"finishReason":"STOP"}]})]
        ),
        (Some("r1".into()), vec!["STOP".to_string()])
    );
}

fn entry(n: u64, key: &str, cost: u64) -> crate::AuditEntry {
    crate::AuditEntry {
        timestamp_ms: 1_000 + n,
        request_id: format!("gw_{n}"),
        key_id: key.into(),
        usage_source: None,
        ingress_dialect: "openai_chat".into(),
        endpoint: "ep".into(),
        model: "m".into(),
        input_tokens: 10,
        output_tokens: 5,
        cached_input_tokens: 0,
        reasoning_tokens: 0,
        cost_microdollars: cost,
        latency_ms: 3,
        status: 200,
        zdr: true,
        passthrough: false,
    }
}
