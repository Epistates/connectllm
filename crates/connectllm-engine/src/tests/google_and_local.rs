//! Gemini, Vertex AI and local-runtime adapters: request encoding against the provider docs as
//! of December 2026, response and stream decoding, and the multi-request flows (Gemini
//! continuation, Vertex embedding fan-out, the llama.cpp router lifecycle) against loopback
//! servers.

use super::common::{MockHttpServer, MockResp};
use super::dummy_transport;
use crate::auth::{BearerAuthSigner, NoAuthSigner};
use crate::protocols::gemini::GeminiStreamDecoder;
use crate::protocols::{GeminiAdapter, VertexAdapter};
use crate::transport::{HttpTransport, TransportConfig};
use connectllm_core::*;
use serde_json::{Value, json};
use std::sync::Arc;

fn bearer(host: &str) -> Arc<dyn connectllm_core::AuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "test-key",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

// ---- Vertex AI hosts ----

#[test]
fn vertex_hosts_cover_global_multi_region_and_regional_locations() {
    assert_eq!(
        VertexAdapter::default_api_root("global"),
        "https://aiplatform.googleapis.com"
    );
    assert_eq!(
        VertexAdapter::default_api_root("us"),
        "https://aiplatform.us.rep.googleapis.com"
    );
    assert_eq!(
        VertexAdapter::default_api_root("eu"),
        "https://aiplatform.eu.rep.googleapis.com"
    );
    assert_eq!(
        VertexAdapter::default_api_root("europe-west4"),
        "https://europe-west4-aiplatform.googleapis.com"
    );
    for ok in ["global", "us", "eu", "us-central1", "asia-northeast1"] {
        assert!(VertexAdapter::is_valid_location(ok), "{ok}");
    }
    for bad in ["", "-us", "us-", "US", "evil.com#", "a/b", "eu.rep"] {
        assert!(!VertexAdapter::is_valid_location(bad), "{bad}");
    }
}

/// The multi-region host is the one the request goes to, the path keeps `locations/eu`, and a
/// host policy built from the same root admits it.
#[tokio::test]
async fn vertex_eu_multi_region_requests_use_the_rep_host_and_locations_eu() {
    let root = VertexAdapter::default_api_root("eu");
    let policy = TrustedHostPolicy::for_base_url(&root).unwrap();
    policy
        .validate_url(&format!(
            "{root}/v1/projects/p/locations/eu/publishers/google/models/gemini-4-carbon:generateContent"
        ))
        .expect("policy from the default root admits the multi-region host");
    assert!(
        policy
            .validate_url("https://eu-aiplatform.googleapis.com/v1/x")
            .is_err()
    );

    // Refused before any I/O by a policy that trusts nothing real, so the error names the URL.
    let vertex = VertexAdapter::new(
        "vertex",
        "my-proj",
        "eu",
        dummy_transport(),
        Arc::new(NoAuthSigner::with_policy(TrustedHostPolicy::https_hosts([
            "example.invalid",
        ]))),
    );
    let err = vertex
        .count_tokens(
            &CallContext::pinned("vertex", "gemini-4-carbon"),
            TokenCountRequest::from_text("gemini-4-carbon", "hello"),
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("aiplatform.eu.rep.googleapis.com"), "{err}");

    // A test server in place of the root keeps the multi-region path.
    let srv = MockHttpServer::start(|_, _| MockResp::json(200, json!({ "totalTokens": 3 })));
    let vertex = VertexAdapter::new(
        "vertex",
        "my-proj",
        "eu",
        HttpTransport::new(TransportConfig::default()).unwrap(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(&srv.base_url);
    let resp = vertex
        .count_tokens(
            &CallContext::pinned("vertex", "gemini-4-carbon"),
            TokenCountRequest::from_text("gemini-4-carbon", "hello"),
        )
        .await
        .unwrap();
    assert_eq!(resp.input_tokens, 3);
    let target = srv.requests.lock().unwrap()[0].target.clone();
    assert!(
        target.starts_with(
            "/v1/projects/my-proj/locations/eu/publishers/google/models/gemini-4-carbon:countTokens"
        ),
        "{target}"
    );
}

#[test]
fn vertex_adc_rejects_a_location_that_is_not_a_location_id() {
    let err = crate::Client::builder()
        .with_vertex_adc("vertex", "p", "evil.example#")
        .err()
        .expect("a location that names another host is refused");
    assert!(
        err.to_string().contains("invalid Vertex AI location"),
        "{err}"
    );
}

// ---- Gemini thought signatures ----

fn gemini() -> GeminiAdapter {
    GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        bearer("generativelanguage.googleapis.com"),
    )
}

fn strict(model: &str) -> CallContext {
    CallContext::pinned("gemini", model)
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("gemini", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

/// Decodes SSE `chunks` with a fresh Gemini stream decoder and folds the events.
fn decode_stream(model: &str, chunks: &[&str]) -> ChatResponse {
    let mut dec = GeminiStreamDecoder::new("gemini".into(), model.into(), None, Vec::new());
    let mut acc = StreamAccumulator::new();
    for chunk in chunks {
        for ev in dec.push_bytes(format!("data: {chunk}\n\n").as_bytes()) {
            acc.push(&ev.unwrap());
        }
    }
    for ev in dec.finish() {
        acc.push(&ev.unwrap());
    }
    acc.finish()
}

/// The `parts` of the model turn the response replays as, in a follow-up request.
fn replayed_parts(model: &str, resp: &ChatResponse) -> Vec<Value> {
    let req = ChatRequest::new(
        model,
        vec![
            Message::user("Q"),
            resp.message.clone(),
            Message::user("next"),
        ],
    );
    let (body, _) = gemini().build_request_body(&strict(model), &req).unwrap();
    body["contents"][1]["parts"].as_array().unwrap().clone()
}

#[test]
fn gemini_streamed_text_signature_replays_on_the_text_part() {
    let model = "gemini-3.8-flash";
    // The signature arrives on a trailing part with empty text, after the text was streamed.
    let resp = decode_stream(
        model,
        &[
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]}}]}"#,
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":" world"}]}}]}"#,
            r#"{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"","thoughtSignature":"sig_text"}]}}]}"#,
        ],
    );
    assert_eq!(resp.text(), "Hello world");
    let parts = replayed_parts(model, &resp);
    assert_eq!(
        parts,
        vec![json!({"text": "Hello world", "thoughtSignature": "sig_text"})]
    );

    // The unary response with the same content replays identically.
    let unary = gemini()
        .parse_response(
            model,
            br#"{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"Hello world","thoughtSignature":"sig_text"}]}}]}"#,
            None,
            0,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(replayed_parts(model, &unary), parts);
}

#[test]
fn gemini_signatures_stay_on_their_parts_across_text_calls_and_code() {
    let model = "gemini-4-neon";
    let chunks = [
        r#"{"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"plan"}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Checking.","thoughtSignature":"sig_a"}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"f","args":{}},"thoughtSignature":"sig_fc"},{"functionCall":{"id":"c2","name":"g","args":{}}}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"executableCode":{"language":"PYTHON","code":"print(1)"}},{"codeExecutionResult":{"outcome":"OUTCOME_OK","output":"1"}}]}}]}"#,
        r#"{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"After."}]}}]}"#,
    ];
    let streamed = decode_stream(model, &chunks);
    let parts = replayed_parts(model, &streamed);
    assert_eq!(
        parts,
        vec![
            json!({"text": "Checking.", "thoughtSignature": "sig_a"}),
            json!({"functionCall": {"id": "c1", "name": "f", "args": {}}, "thoughtSignature": "sig_fc"}),
            json!({"functionCall": {"id": "c2", "name": "g", "args": {}}}),
            json!({"executableCode": {"language": "PYTHON", "code": "print(1)"}}),
            json!({"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}}),
            json!({"text": "After."}),
        ],
        "thought text without a signature is not replayed; everything else keeps its order"
    );

    // Unary: the same parts in one response replay the same way.
    let unary_parts: Vec<Value> = chunks
        .iter()
        .flat_map(|c| {
            serde_json::from_str::<Value>(c).unwrap()["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .clone()
        })
        .collect();
    let body = json!({"candidates": [{"finishReason": "STOP",
        "content": {"role": "model", "parts": unary_parts}}]});
    let unary = gemini()
        .parse_response(model, body.to_string().as_bytes(), None, 0, Vec::new())
        .unwrap();
    assert_eq!(replayed_parts(model, &unary), parts);
}

/// A signature on an empty text part that follows already signed text, or a call, is a part of
/// its own. Replay keeps it there and does not move it to the part after it.
#[test]
fn gemini_streamed_empty_signed_part_stays_a_part_of_its_own() {
    let model = "gemini-4-neon";
    let chunks = [
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"A","thoughtSignature":"sig_1"}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"sig_2"}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"c1","name":"f","args":{}}}]}}]}"#,
        r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"","thoughtSignature":"sig_3"}]}}]}"#,
        r#"{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":"After."}]}}]}"#,
    ];
    let streamed = decode_stream(model, &chunks);
    let parts = replayed_parts(model, &streamed);
    assert_eq!(
        parts,
        vec![
            json!({"text": "A", "thoughtSignature": "sig_1"}),
            json!({"text": "", "thoughtSignature": "sig_2"}),
            json!({"functionCall": {"id": "c1", "name": "f", "args": {}}}),
            json!({"text": "", "thoughtSignature": "sig_3"}),
            json!({"text": "After."}),
        ]
    );

    // The unary response with the same parts replays identically.
    let unary_parts: Vec<Value> = chunks
        .iter()
        .flat_map(|c| {
            serde_json::from_str::<Value>(c).unwrap()["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .clone()
        })
        .collect();
    let body = json!({"candidates": [{"finishReason": "STOP",
        "content": {"role": "model", "parts": unary_parts}}]});
    let unary = gemini()
        .parse_response(model, body.to_string().as_bytes(), None, 0, Vec::new())
        .unwrap();
    assert_eq!(replayed_parts(model, &unary), parts);
}

// ---- Gemini thinking levels ----

fn thinking_level(
    ctx: &CallContext,
    model: &str,
    effort: ReasoningEffort,
) -> Result<(Value, Vec<String>), LlmError> {
    let req = ChatRequest::new(model, vec![Message::user("Q")]).with_reasoning({
        let mut r = ReasoningConfig::default();
        r.effort = Some(effort);
        r.include_thoughts = Some(true);
        r
    });
    gemini()
        .build_request_body(ctx, &req)
        .map(|(body, w)| (body["generationConfig"]["thinkingConfig"].clone(), w))
}

/// Each model gets only the levels the thinking guide lists for it; an unsupported level is a
/// preflight error under Strict and the nearest accepted level, with a warning, otherwise.
#[test]
fn gemini_thinking_levels_follow_each_models_accepted_set() {
    use ReasoningEffort::*;
    // (model, effort, level sent, whether it was changed)
    let cases = [
        ("gemini-4-carbon", XHigh, "HIGH", true),
        ("gemini-4-argon", Low, "LOW", false),
        ("gemini-4-carbon", None, "LOW", true),
        ("gemini-4-carbon", Minimal, "LOW", false),
        ("gemini-4-carbon", Max, "HIGH", false),
        ("gemini-4-neon", XHigh, "XHIGH", false),
        ("gemini-4-hydrogen", Max, "XHIGH", false),
        ("gemini-4-hydrogen", Minimal, "LOW", false),
        ("gemini-3.8-flash", None, "LOW", true),
        ("gemini-3.8-flash", Minimal, "LOW", false),
        ("gemini-3.8-flash", XHigh, "HIGH", true),
        ("gemini-3.6-flash", None, "MINIMAL", false),
        ("gemini-3.5-flash-lite", Minimal, "MINIMAL", false),
        ("gemini-3.1-pro-preview", None, "LOW", true),
        ("gemini-3-flash-preview", Medium, "MEDIUM", false),
        ("gemini-3-pro-preview", Medium, "HIGH", true),
    ];
    for (model, effort, level, changed) in cases {
        let (tc, warnings) = thinking_level(&lenient(model), model, effort).unwrap();
        assert_eq!(tc["thinkingLevel"], level, "{model} {effort:?}");
        assert_eq!(tc["includeThoughts"], true, "{model}");
        assert_eq!(
            !warnings.is_empty(),
            changed,
            "{model} {effort:?}: {warnings:?}"
        );
        let strict_result = thinking_level(&strict(model), model, effort);
        if changed {
            assert!(
                matches!(strict_result, Err(LlmError::UnsupportedCapability { .. })),
                "{model} {effort:?}"
            );
        } else {
            assert_eq!(strict_result.unwrap().0["thinkingLevel"], level);
        }
    }
    // Gemini 2.5 keeps thinkingBudget.
    let (tc, _) = thinking_level(&strict("gemini-2.5-flash"), "gemini-2.5-flash", Medium).unwrap();
    assert_eq!(tc["thinkingBudget"], 8192);
    assert!(tc.get("thinkingLevel").is_none());
}

#[test]
fn gemini_thinking_budget_maps_to_an_accepted_level() {
    let req = ChatRequest::new("gemini-4-carbon", vec![Message::user("Q")]).with_reasoning({
        let mut r = ReasoningConfig::default();
        r.budget_tokens = Some(100_000);
        r
    });
    let (body, warnings) = gemini()
        .build_request_body(&strict("gemini-4-carbon"), &req)
        .unwrap();
    let tc = &body["generationConfig"]["thinkingConfig"];
    assert_eq!(tc["thinkingLevel"], "HIGH");
    assert!(tc.get("thinkingBudget").is_none());
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("deprecates thinkingBudget"))
    );
}

// ---- Gemini 3.6+/4 history preflight ----

fn call(id: &str, name: &str) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: name.into(),
        input: json!({}),
        provider_item_id: None,
        extra: Default::default(),
    }
}

/// History from another provider (no thought signatures) gets the documented dummy signature
/// on the first call of each step in the current turn only.
#[test]
fn gemini_unsigned_calls_in_the_current_turn_get_the_documented_dummy_signature() {
    let history = vec![
        Message::user("old question"),
        Message::new(Role::Assistant, vec![call("old", "f")]),
        Message::tool_result("old", "r0"),
        Message::user("new question"),
        Message::new(Role::Assistant, vec![call("a", "f"), call("b", "g")]),
        Message::tool_result("a", "r1"),
        Message::tool_result("b", "r2"),
        Message::new(Role::Assistant, vec![call("c", "f")]),
        Message::tool_result("c", "r3"),
    ];
    let req = ChatRequest::new("gemini-4-neon", history.clone());
    let (body, warnings) = gemini()
        .build_request_body(&strict("gemini-4-neon"), &req)
        .unwrap();
    // Consecutive user content (a tool result, then the new question) is one `user` turn.
    let contents = body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 7);
    // The earlier turn is not validated, so it is left alone.
    assert!(contents[1]["parts"][0].get("thoughtSignature").is_none());
    assert_eq!(
        contents[3]["parts"][0]["thoughtSignature"],
        "skip_thought_signature_validator"
    );
    // Only the first call of a parallel step carries a signature.
    assert!(contents[3]["parts"][1].get("thoughtSignature").is_none());
    assert_eq!(
        contents[5]["parts"][0]["thoughtSignature"],
        "skip_thought_signature_validator"
    );
    assert!(
        warnings.iter().any(|w| w.contains("2 function call(s)")),
        "{warnings:?}"
    );

    // A real signature is kept, and Gemini 2.5 is not touched.
    let mut signed = history.clone();
    signed[4] = Message::new(
        Role::Assistant,
        vec![
            ContentBlock::Reasoning({
                let mut b = ReasoningBlock::default();
                b.signature = Some(OpaqueToken::new("gemini", "real_sig"));
                b
            }),
            call("a", "f"),
            call("b", "g"),
        ],
    );
    let (body, _) = gemini()
        .build_request_body(
            &strict("gemini-4-neon"),
            &ChatRequest::new("gemini-4-neon", signed),
        )
        .unwrap();
    assert_eq!(
        body["contents"][3]["parts"][0]["thoughtSignature"],
        "real_sig"
    );
    let (body, warnings) = gemini()
        .build_request_body(
            &strict("gemini-2.5-flash"),
            &ChatRequest::new("gemini-2.5-flash", history),
        )
        .unwrap();
    assert!(
        body["contents"][3]["parts"][0]
            .get("thoughtSignature")
            .is_none()
    );
    assert!(warnings.is_empty());
}

#[test]
fn gemini_36_and_later_reject_prefill_and_ignore_sampling() {
    let req = |model: &str| {
        ChatRequest::new(
            model,
            vec![Message::user("Write JSON"), Message::assistant("{")],
        )
        .with_temperature(0.2)
        .with_top_p(0.9)
    };
    for model in [
        "gemini-4-carbon",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ] {
        let err = gemini()
            .build_request_body(&strict(model), &req(model))
            .unwrap_err();
        assert!(err.to_string().contains("prefill"), "{model}: {err}");
        let (body, warnings) = gemini()
            .build_request_body(&lenient(model), &req(model))
            .unwrap();
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 1, "{model}");
        assert_eq!(contents[0]["role"], "user");
        assert!(body["generationConfig"].get("temperature").is_none());
        assert!(body["generationConfig"].get("topP").is_none());
        assert!(
            warnings.iter().any(|w| w.contains("prefill")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("temperature, top_p")),
            "{warnings:?}"
        );
    }
    // Earlier models keep both.
    let (body, warnings) = gemini()
        .build_request_body(
            &strict("gemini-3-flash-preview"),
            &req("gemini-3-flash-preview"),
        )
        .unwrap();
    assert_eq!(body["contents"][1]["role"], "model");
    assert_eq!(body["generationConfig"]["topP"], json!(0.9f32));
    assert!(warnings.is_empty());
}

// ---- Gemini finish reasons and CONTINUATION ----

#[test]
fn gemini_finish_reasons_map_to_the_ir() {
    let reason = |fr: &str| {
        let body = json!({"candidates": [{"finishReason": fr, "finishMessage": "why",
            "content": {"role": "model", "parts": [{"text": "x"}]}}]});
        let resp = gemini()
            .parse_response(
                "gemini-4-neon",
                body.to_string().as_bytes(),
                None,
                0,
                Vec::new(),
            )
            .unwrap();
        (resp.finish_reason, resp.meta.stop_details)
    };
    use FinishReason::*;
    for (fr, want) in [
        ("STOP", Stop),
        ("MAX_TOKENS", Length),
        ("CONTINUATION", Length),
        ("SAFETY", ContentFilter),
        ("RECITATION", ContentFilter),
        ("LANGUAGE", ContentFilter),
        ("ESCALATION", ContentFilter),
        ("SPII", ContentFilter),
        ("PUP_LIMITED_DISABLED", ContentFilter),
        ("MALFORMED_FUNCTION_CALL", Error),
        ("NO_IMAGE", Error),
        ("IMAGE_OTHER", Error),
        ("OTHER", Unknown),
    ] {
        let (got, details) = reason(fr);
        assert_eq!(got, want, "{fr}");
        if matches!(fr, "STOP" | "MAX_TOKENS") {
            assert!(details.is_none());
        } else {
            assert_eq!(
                details,
                Some(json!({"finishReason": fr, "finishMessage": "why"})),
                "{fr}"
            );
        }
    }
}

fn hop(text: &str, finish: &str, token: Option<&str>, usage: Value) -> Value {
    let mut candidate = json!({"finishReason": finish,
        "content": {"role": "model", "parts": [{"text": text}]}});
    if let Some(token) = token {
        candidate["continuationToken"] = json!(token);
    }
    json!({"candidates": [candidate], "usageMetadata": usage, "modelVersion": "gemini-4-neon",
           "responseId": "resp_1"})
}

fn hop_usage(prompt: u64, out: u64, thoughts: u64) -> Value {
    json!({"promptTokenCount": prompt, "candidatesTokenCount": out,
           "thoughtsTokenCount": thoughts, "cachedContentTokenCount": prompt / 2})
}

fn gemini_client(base: &str, sink: Option<crate::accounting::AttemptSink>) -> crate::Client {
    let mut builder = crate::Client::builder();
    if let Some(sink) = sink {
        builder = builder.with_attempt_sink(sink);
    }
    builder
        .with_gemini("gemini", base, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build()
}

/// Approves every admission and collects receipts.
fn receipt_sink() -> (
    crate::accounting::AttemptSink,
    Arc<std::sync::Mutex<Vec<AttemptReceipt>>>,
) {
    use crate::accounting::{AttemptEvent, AttemptSink};
    let (sink, mut rx) = AttemptSink::channel(16, std::time::Duration::from_secs(2));
    let receipts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = receipts.clone();
    tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                AttemptEvent::Admit { reply, .. } => {
                    let _ = reply.send(true);
                }
                AttemptEvent::Receipt(r) => log.lock().unwrap().push(r),
            }
        }
    });
    (sink, receipts)
}

async fn settled(receipts: &std::sync::Mutex<Vec<AttemptReceipt>>) -> AttemptReceipt {
    for _ in 0..200 {
        if let Some(r) = receipts.lock().unwrap().first() {
            return r.clone();
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("no receipt");
}

/// Three hops of one long answer come back as one response with the usage of all hops, in one
/// attempt; each follow-up resends the identical request plus the latest token.
#[tokio::test]
async fn gemini_unary_continuation_follows_tokens_and_merges_hops() {
    let srv = MockHttpServer::start(|_, n| {
        MockResp::json(
            200,
            match n {
                0 => hop(
                    "Part one, ",
                    "CONTINUATION",
                    Some("tok_1"),
                    hop_usage(100, 10, 30),
                ),
                1 => hop(
                    "part two",
                    "CONTINUATION",
                    Some("tok_2"),
                    hop_usage(100, 20, 0),
                ),
                _ => hop(", end.", "STOP", None, hop_usage(100, 5, 0)),
            },
        )
    });
    let (sink, receipts) = receipt_sink();
    let client = gemini_client(&srv.base_url, Some(sink));
    let req = ChatRequest::new("gemini-4-neon", vec![Message::user("Write a lot")])
        .with_max_output_tokens(200_000);
    let resp = client
        .chat(&CallContext::pinned("gemini", "gemini-4-neon"), req)
        .await
        .unwrap();
    assert_eq!(resp.text(), "Part one, part two, end.");
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.usage.input_tokens, 300);
    assert_eq!(resp.usage.cached_input_tokens, Some(150));
    assert_eq!(resp.usage.output_tokens, 65);
    assert_eq!(resp.usage.reasoning_tokens, Some(30));
    assert_eq!(
        resp.message.content.len(),
        1,
        "the hops' text joins into one block"
    );

    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 3);
    let first = requests[0].json();
    assert!(first.get("continuationToken").is_none());
    for (req, token) in requests[1..].iter().zip(["tok_1", "tok_2"]) {
        let mut body = req.json();
        assert_eq!(body["continuationToken"], token);
        body.as_object_mut().unwrap().remove("continuationToken");
        assert_eq!(body, first, "a follow-up repeats the request exactly");
    }

    let receipt = settled(&receipts).await;
    assert_eq!(receipt.outcome, AttemptOutcome::Success);
    assert_eq!(receipt.usage.input_tokens, 300);
    assert_eq!(receipt.usage.output_tokens, 65);
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(
        receipts.lock().unwrap().len(),
        1,
        "the hops are one attempt"
    );
}

#[tokio::test]
async fn gemini_continuation_stops_at_the_limit_or_when_disabled() {
    let srv = MockHttpServer::start(|_, n| {
        MockResp::json(
            200,
            hop(
                &format!("h{n} "),
                "CONTINUATION",
                Some("tok"),
                hop_usage(1, 1, 0),
            ),
        )
    });
    let req = || ChatRequest::new("gemini-4-neon", vec![Message::user("Q")]);
    let ctx = CallContext::pinned("gemini", "gemini-4-neon");
    let adapter = GeminiAdapter::new(
        "gemini",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let resp = adapter
        .clone()
        .with_max_continuations(2)
        .chat(&ctx, req())
        .await
        .unwrap();
    assert_eq!(resp.text(), "h0 h1 h2 ");
    assert_eq!(resp.finish_reason, FinishReason::Length);
    assert!(
        resp.meta
            .warnings
            .iter()
            .any(|w| w.contains("after 2 continuations"))
    );
    assert_eq!(srv.requests.lock().unwrap().len(), 3);

    let resp = adapter
        .with_max_continuations(0)
        .chat(&ctx, req())
        .await
        .unwrap();
    assert_eq!(resp.text(), "h3 ");
    assert_eq!(resp.finish_reason, FinishReason::Length);
    assert!(resp.meta.warnings.is_empty());
    assert_eq!(srv.requests.lock().unwrap().len(), 4);
}

/// Carbon and Argon reject a non-streaming `maxOutputTokens` above 32,768 without a token: the
/// first hop asks for 32,768, and the hop it stops at continues with the caller's total.
#[tokio::test]
async fn gemini_carbon_unary_budget_above_the_cap_continues_from_a_capped_first_hop() {
    let srv = MockHttpServer::start(|req, _| {
        MockResp::json(
            200,
            if req.json().get("continuationToken").is_none() {
                hop(
                    "first ",
                    "MAX_TOKENS",
                    Some("tok_cap"),
                    hop_usage(10, 32_768, 0),
                )
            } else {
                hop("second", "STOP", None, hop_usage(10, 5_000, 0))
            },
        )
    });
    let adapter = GeminiAdapter::new(
        "gemini",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    for model in ["gemini-4-carbon", "models/gemini-4-argon"] {
        let before = srv.requests.lock().unwrap().len();
        let req = ChatRequest::new(model, vec![Message::user("Write a book")])
            .with_max_output_tokens(100_000);
        let resp = adapter.chat(&strict(model), req).await.unwrap();
        assert_eq!(resp.text(), "first second");
        assert_eq!(resp.finish_reason, FinishReason::Stop);
        assert_eq!(resp.usage.output_tokens, 37_768);
        assert!(resp.meta.warnings.is_empty(), "{:?}", resp.meta.warnings);
        let requests = srv.requests.lock().unwrap()[before..].to_vec();
        assert_eq!(requests.len(), 2);
        let (first, second) = (requests[0].json(), requests[1].json());
        assert_eq!(first["generationConfig"]["maxOutputTokens"], 32_768);
        assert!(first.get("continuationToken").is_none());
        assert_eq!(second["generationConfig"]["maxOutputTokens"], 100_000);
        assert_eq!(second["continuationToken"], "tok_cap");
    }

    // Within the cap, on other models, and when streaming, the budget is sent as given.
    let srv = MockHttpServer::start(|_, _| {
        MockResp::json(200, hop("done", "STOP", None, hop_usage(1, 1, 0)))
    });
    let adapter = GeminiAdapter::new(
        "gemini",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    for (model, budget) in [("gemini-4-carbon", 32_768), ("gemini-4-neon", 100_000)] {
        let req = ChatRequest::new(model, vec![Message::user("Q")]).with_max_output_tokens(budget);
        adapter.chat(&strict(model), req).await.unwrap();
        let last = srv.requests.lock().unwrap().last().unwrap().json();
        assert_eq!(last["generationConfig"]["maxOutputTokens"], budget);
    }
    let (body, _) = adapter
        .build_request_body(
            &strict("gemini-4-carbon"),
            &ChatRequest::new("gemini-4-carbon", vec![Message::user("Q")])
                .with_max_output_tokens(100_000),
        )
        .unwrap();
    assert_eq!(body["generationConfig"]["maxOutputTokens"], 100_000);

    // With continuations off the budget can't be honoured: lowered with a warning, or refused
    // under Strict before anything is sent.
    let off = adapter.with_max_continuations(0);
    let req = || {
        ChatRequest::new("gemini-4-carbon", vec![Message::user("Q")])
            .with_max_output_tokens(100_000)
    };
    let sent = srv.requests.lock().unwrap().len();
    let err = off
        .chat(&strict("gemini-4-carbon"), req())
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    assert_eq!(srv.requests.lock().unwrap().len(), sent);
    let resp = off.chat(&lenient("gemini-4-carbon"), req()).await.unwrap();
    assert!(resp.meta.warnings.iter().any(|w| w.contains("32768")));
    let last = srv.requests.lock().unwrap().last().unwrap().json();
    assert_eq!(last["generationConfig"]["maxOutputTokens"], 32_768);
}

fn sse(events: &[Value]) -> MockResp {
    let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    MockResp::text(200, "text/event-stream", body)
}

/// A streamed response that stops with CONTINUATION goes on in a follow-up stream, as one
/// stream to the caller: one start, one end, cumulative usage, one attempt.
#[tokio::test]
async fn gemini_streaming_continuation_extends_the_same_stream() {
    let srv = MockHttpServer::start(|_, n| match n {
        0 => sse(&[
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Alpha "}]}}],
                   "usageMetadata": hop_usage(50, 5, 0)}),
            json!({"candidates": [{"finishReason": "CONTINUATION", "continuationToken": "tok_s",
                   "content": {"role": "model", "parts": [{"text": "beta "}]}}],
                   "usageMetadata": hop_usage(50, 10, 4)}),
        ]),
        _ => sse(&[
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "gamma"}]}}],
                   "usageMetadata": hop_usage(50, 2, 0)}),
            json!({"candidates": [{"finishReason": "STOP",
                   "content": {"role": "model", "parts": [{"text": "", "thoughtSignature": "sig_end"}]}}],
                   "usageMetadata": hop_usage(50, 3, 0)}),
        ]),
    });
    let (sink, receipts) = receipt_sink();
    let client = gemini_client(&srv.base_url, Some(sink));
    let mut stream = client
        .chat_stream(
            &CallContext::pinned("gemini", "gemini-4-neon"),
            ChatRequest::new("gemini-4-neon", vec![Message::user("Write")]),
        )
        .await
        .unwrap();
    let mut acc = StreamAccumulator::new();
    let (mut starts, mut ends) = (0, 0);
    use futures_util::StreamExt;
    while let Some(ev) = stream.next().await {
        let ev = ev.unwrap();
        match &ev {
            StreamEvent::MessageStart { .. } => starts += 1,
            StreamEvent::MessageEnd { .. } => ends += 1,
            _ => {}
        }
        acc.push(&ev);
    }
    assert_eq!((starts, ends), (1, 1));
    let resp = acc.finish();
    assert_eq!(resp.text(), "Alpha beta gamma");
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    // Streams report cumulative usage per hop; hops add up.
    assert_eq!(resp.usage.input_tokens, 100);
    assert_eq!(resp.usage.output_tokens, 17);
    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].json()["continuationToken"], "tok_s");
    // The final signature belongs to the (single) text part.
    assert_eq!(
        replayed_parts("gemini-4-neon", &resp),
        vec![json!({"text": "Alpha beta gamma", "thoughtSignature": "sig_end"})]
    );
    let receipt = settled(&receipts).await;
    assert_eq!(receipt.outcome, AttemptOutcome::Success);
    assert_eq!(receipt.usage.input_tokens, 100);
    assert_eq!(receipt.usage.output_tokens, 17);
}

/// An SSE body that declares more bytes than it sends, so the connection drops mid-body.
fn sse_cut_off(events: &[Value]) -> MockResp {
    let mut resp = sse(events);
    let declared = resp.body.len() + 4096;
    resp.headers
        .push(("content-length".into(), declared.to_string()));
    resp
}

fn text_chunk(text: &str, checkpoint: Option<&str>, usage: Value) -> Value {
    let mut candidate = json!({"content": {"role": "model", "parts": [{"text": text}]}});
    if let Some(token) = checkpoint {
        candidate["continuationToken"] = json!(token);
    }
    json!({"candidates": [candidate], "usageMetadata": usage})
}

/// Collects a stream: every event, and the error that ended it, if any.
async fn drain(
    mut stream: BoxStream<'static, Result<StreamEvent, LlmError>>,
) -> (Vec<StreamEvent>, Option<LlmError>) {
    use futures_util::StreamExt;
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(ev) => events.push(ev),
            Err(err) => return (events, Some(err)),
        }
    }
    (events, None)
}

fn streamed_text(events: &[StreamEvent]) -> String {
    events
        .iter()
        .filter_map(|ev| match ev {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// Output after a checkpoint streams as it arrives unless stream resume is on, which holds it
/// back until the next checkpoint.
#[test]
fn gemini_checkpoints_hold_output_back_only_when_stream_resume_is_on() {
    let frame = |chunk: Value| format!("data: {chunk}\n\n");
    let text_of = |events: Vec<Result<StreamEvent, LlmError>>| {
        streamed_text(&events.into_iter().map(Result::unwrap).collect::<Vec<_>>())
    };
    for (on, shown_after) in [(false, "after"), (true, "")] {
        let mut dec =
            GeminiStreamDecoder::new("gemini".into(), "gemini-4-carbon".into(), None, Vec::new())
                .with_checkpoints(on);
        let before = dec.push_bytes(
            frame(text_chunk("before ", Some("ckpt_1"), hop_usage(50, 5, 0))).as_bytes(),
        );
        assert_eq!(text_of(before), "before ", "resume {on}");
        let after =
            dec.push_bytes(frame(text_chunk("after", None, hop_usage(50, 6, 0))).as_bytes());
        assert_eq!(text_of(after), shown_after, "resume {on}");
        assert_eq!(dec.resume_token().is_some(), on);
    }
}

/// With stream resume on, a stream that drops after a mid-stream checkpoint resumes from it:
/// the output after the checkpoint is never shown, the resumed stream continues the same
/// message, and usage is the dropped stream's up to the checkpoint plus the resumed stream's.
#[tokio::test]
async fn gemini_stream_dropped_after_a_checkpoint_resumes_from_it() {
    let srv = MockHttpServer::start(|req, _| {
        if req.json().get("continuationToken").is_none() {
            sse_cut_off(&[
                text_chunk("Alpha ", None, hop_usage(50, 5, 0)),
                text_chunk("beta ", Some("ckpt_1"), hop_usage(50, 10, 0)),
                text_chunk("LOST", None, hop_usage(50, 12, 0)),
            ])
        } else {
            sse(&[json!({"candidates": [{"finishReason": "STOP",
                     "content": {"role": "model", "parts": [{"text": "gamma"}]}}],
                     "usageMetadata": hop_usage(50, 3, 0)})])
        }
    });
    let (sink, receipts) = receipt_sink();
    let adapter = GeminiAdapter::new(
        "gemini",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_stream_resume(true);
    let client = crate::Client::builder()
        .with_attempt_sink(sink)
        .register_endpoint(crate::EndpointEntry::gemini(
            "gemini".into(),
            Arc::new(adapter),
        ))
        .build();
    let stream = client
        .chat_stream(
            &CallContext::pinned("gemini", "gemini-4-carbon"),
            ChatRequest::new("gemini-4-carbon", vec![Message::user("Write")])
                .with_max_output_tokens(500_000),
        )
        .await
        .unwrap();
    let (events, err) = drain(stream).await;
    assert!(err.is_none(), "{err:?}");
    assert_eq!(streamed_text(&events), "Alpha beta gamma");
    let mut acc = StreamAccumulator::new();
    for ev in &events {
        acc.push(ev);
    }
    let resp = acc.finish();
    assert_eq!(resp.text(), "Alpha beta gamma");
    assert_eq!(resp.message.content.len(), 1);
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.usage.input_tokens, 100);
    assert_eq!(resp.usage.output_tokens, 13);
    assert!(
        resp.meta
            .warnings
            .iter()
            .any(|w| w.contains("dropped after a checkpoint")),
        "{:?}",
        resp.meta.warnings
    );

    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    let mut resumed = requests[1].json();
    assert_eq!(resumed["continuationToken"], "ckpt_1");
    resumed.as_object_mut().unwrap().remove("continuationToken");
    assert_eq!(
        resumed,
        requests[0].json(),
        "the resume repeats the request"
    );
    let receipt = settled(&receipts).await;
    assert_eq!(receipt.outcome, AttemptOutcome::Success);
    assert_eq!(receipt.usage.output_tokens, 13);
}

/// A stream that drops with nothing to resume from fails with a retryable error after the
/// partial output and its usage, never with a clean finish.
#[tokio::test]
async fn gemini_stream_dropped_without_a_usable_checkpoint_fails_retryably() {
    let srv = MockHttpServer::start(|_, _| {
        sse_cut_off(&[
            text_chunk("Alpha ", None, hop_usage(50, 5, 0)),
            text_chunk("beta ", Some("ckpt_1"), hop_usage(50, 10, 0)),
            text_chunk("kept", None, hop_usage(50, 12, 0)),
        ])
    });
    let ctx = CallContext::pinned("gemini", "gemini-4-carbon");
    let req = || ChatRequest::new("gemini-4-carbon", vec![Message::user("Write")]);

    // Stream resume on but continuations off: the output held back since the checkpoint is
    // part of the partial response, followed by the transport error.
    let adapter = GeminiAdapter::new(
        "gemini",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_stream_resume(true)
    .with_max_continuations(0);
    let (events, err) = drain(adapter.chat_stream(&ctx, req()).await.unwrap()).await;
    let err = err.expect("a dropped stream is an error");
    assert!(
        matches!(err.disposition(), ErrorDisposition::RetryAfter(_)),
        "{err:?}"
    );
    assert_eq!(streamed_text(&events), "Alpha beta kept");
    let last_usage = events.iter().rev().find_map(|ev| match ev {
        StreamEvent::UsageUpdate { usage } => Some(usage.output_tokens),
        _ => None,
    });
    assert_eq!(last_usage, Some(12));
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, StreamEvent::MessageEnd { .. }))
    );
    assert_eq!(srv.requests.lock().unwrap().len(), 1);

    // Stream resume off (the default): checkpoints are not resumed from, even with
    // continuations on.
    let client = gemini_client(&srv.base_url, None);
    let (events, err) = drain(client.chat_stream(&ctx, req()).await.unwrap()).await;
    assert!(matches!(err, Some(LlmError::Transient { .. })), "{err:?}");
    assert_eq!(streamed_text(&events), "Alpha beta kept");
    assert_eq!(srv.requests.lock().unwrap().len(), 2);

    // No checkpoint yet: nothing to resume from, and the attempt records the partial usage.
    let early = MockHttpServer::start(|_, _| {
        sse_cut_off(&[text_chunk("Alpha ", None, hop_usage(50, 5, 0))])
    });
    let (sink, receipts) = receipt_sink();
    let client = gemini_client(&early.base_url, Some(sink));
    let (events, err) = drain(client.chat_stream(&ctx, req()).await.unwrap()).await;
    let err = err.expect("a dropped stream is an error");
    assert!(
        matches!(err.disposition(), ErrorDisposition::RetryAfter(_)),
        "{err:?}"
    );
    assert_eq!(streamed_text(&events), "Alpha ");
    assert_eq!(early.requests.lock().unwrap().len(), 1);
    let receipt = settled(&receipts).await;
    assert_ne!(receipt.outcome, AttemptOutcome::Success);
    assert_eq!(receipt.usage.output_tokens, 5);

    // A stream that closes cleanly without a finish reason is cut off too.
    let closed =
        MockHttpServer::start(|_, _| sse(&[text_chunk("Alpha ", None, hop_usage(50, 5, 0))]));
    let adapter = GeminiAdapter::new(
        "gemini",
        &closed.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let (_, err) = drain(adapter.chat_stream(&ctx, req()).await.unwrap()).await;
    assert!(matches!(err, Some(LlmError::Transient { .. })), "{err:?}");
}

// ---- Gemini built-in tools, retention, tiers and usage ----

#[test]
fn gemini_builtin_tools_map_to_google_tools() {
    let req = ChatRequest::new("gemini-4-neon", vec![Message::user("Q")])
        .with_tools(vec![ToolDefinition::new("f", json!({"type": "object"}))])
        .with_builtin_tool(BuiltinTool::web_search())
        .with_builtin_tool(BuiltinTool::UrlContext {})
        .with_builtin_tool(BuiltinTool::CodeExecution {})
        .with_builtin_tool(BuiltinTool::Provider {
            provider: "gemini".into(),
            spec: json!({"google_maps": {}}),
        });
    let (body, warnings) = gemini()
        .build_request_body(&strict("gemini-4-neon"), &req)
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools[0]["functionDeclarations"][0]["name"], "f");
    assert_eq!(
        tools[1..],
        [
            json!({"google_search": {}}),
            json!({"url_context": {}}),
            json!({"code_execution": {}}),
            json!({"google_maps": {}}),
        ]
    );

    // Tools and options Gemini has no field for fail under Strict and are dropped otherwise.
    let unmapped = ChatRequest::new("gemini-4-neon", vec![Message::user("Q")])
        .with_builtin_tool(BuiltinTool::WebFetch {
            max_uses: None,
            allowed_domains: vec![],
            blocked_domains: vec![],
        })
        .with_builtin_tool(BuiltinTool::WebSearch {
            max_uses: Some(2),
            allowed_domains: vec![],
            blocked_domains: vec![],
            user_location: None,
        })
        .with_builtin_tool(BuiltinTool::Provider {
            provider: "anthropic".into(),
            spec: json!({}),
        });
    let err = gemini()
        .build_request_body(&strict("gemini-4-neon"), &unmapped)
        .unwrap_err();
    assert!(err.to_string().contains("web_fetch"), "{err}");
    let (body, warnings) = gemini()
        .build_request_body(&lenient("gemini-4-neon"), &unmapped)
        .unwrap();
    assert_eq!(body["tools"], json!([{"google_search": {}}]));
    assert_eq!(warnings.len(), 3, "{warnings:?}");
}

#[test]
fn gemini_store_and_service_tier_are_sent_only_when_set() {
    let base = || ChatRequest::new("gemini-4-neon", vec![Message::user("Q")]);
    let (body, _) = gemini()
        .build_request_body(&strict("gemini-4-neon"), &base())
        .unwrap();
    assert!(body.get("store").is_none());
    assert!(body.get("serviceTier").is_none());

    let (body, _) = gemini()
        .build_request_body(
            &strict("gemini-4-neon"),
            &base().with_store(false).with_service_tier("Flex"),
        )
        .unwrap();
    assert_eq!(body["store"], false);
    assert_eq!(body["serviceTier"], "flex");

    let (body, _) = gemini()
        .build_request_body(&strict("gemini-4-neon"), &base().with_service_tier("auto"))
        .unwrap();
    assert!(body.get("serviceTier").is_none());
    assert!(
        gemini()
            .build_request_body(&strict("gemini-4-neon"), &base().with_service_tier("ultra"))
            .is_err()
    );
}

/// Vertex AI takes the tier as request headers, not a body field, and reports the tier it
/// used as `trafficType`.
#[tokio::test]
async fn vertex_flex_tier_is_sent_as_headers_and_traffic_type_is_parsed() {
    let srv = MockHttpServer::start(|_, _| {
        MockResp::json(
            200,
            json!({"candidates": [{"finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1,
                                  "trafficType": "ON_DEMAND_FLEX"}}),
        )
    });
    let vertex = VertexAdapter::new(
        "vertex",
        "p",
        "global",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(&srv.base_url);
    let resp = vertex
        .chat(
            &CallContext::pinned("vertex", "gemini-3.8-flash"),
            ChatRequest::new("gemini-3.8-flash", vec![Message::user("Q")])
                .with_service_tier("flex")
                .with_store(false),
        )
        .await
        .unwrap();
    assert_eq!(resp.usage.service_tier.as_deref(), Some("flex"));
    assert!(resp.meta.warnings.iter().any(|w| w.contains("store")));
    let req = srv.requests.lock().unwrap()[0].clone();
    assert_eq!(req.headers["x-vertex-ai-llm-shared-request-type"], "flex");
    assert_eq!(req.headers["x-vertex-ai-llm-request-type"], "shared");
    assert!(req.json().get("serviceTier").is_none());
    assert!(req.json().get("store").is_none());
}

/// Flex PayGo is served only from the `global` location: a regional or multi-region endpoint
/// refuses it under `Strict` and otherwise sends the request on the standard tier with a
/// warning. Priority is unaffected.
#[tokio::test]
async fn vertex_flex_outside_global_is_refused_or_dropped() {
    let srv = MockHttpServer::start(|_, _| {
        MockResp::json(
            200,
            json!({"candidates": [{"finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}}),
        )
    });
    let flex =
        || ChatRequest::new("gemini-3.8-flash", vec![Message::user("Q")]).with_service_tier("flex");
    for location in ["us-central1", "us", "eu"] {
        let vertex = VertexAdapter::new(
            "vertex",
            "p",
            location,
            dummy_transport(),
            Arc::new(NoAuthSigner::localhost()),
        )
        .with_base_url(&srv.base_url);
        let err = vertex
            .chat(&CallContext::pinned("vertex", "gemini-3.8-flash"), flex())
            .await
            .unwrap_err();
        assert!(
            matches!(err, LlmError::UnsupportedCapability { .. }),
            "{location}: {err:?}"
        );
        assert!(err.to_string().contains("global"), "{err}");

        let mut ctx = CallContext::pinned("vertex", "gemini-3.8-flash");
        ctx.degradation = DegradationPolicy::WarnAndDrop;
        let resp = vertex.chat(&ctx, flex()).await.unwrap();
        assert!(
            resp.meta.warnings.iter().any(|w| w.contains("Flex PayGo")),
            "{:?}",
            resp.meta.warnings
        );

        vertex
            .chat(
                &CallContext::pinned("vertex", "gemini-3.8-flash"),
                flex().with_service_tier("priority"),
            )
            .await
            .unwrap();
    }
    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 6, "the Strict refusals sent nothing");
    for (i, req) in requests.iter().enumerate() {
        let tier = req.headers.get("x-vertex-ai-llm-shared-request-type");
        if i % 2 == 0 {
            assert!(tier.is_none(), "dropped flex sent no tier headers");
            assert!(!req.headers.contains_key("x-vertex-ai-llm-request-type"));
        } else {
            assert_eq!(tier.map(String::as_str), Some("priority"));
        }
    }
}

#[test]
fn gemini_usage_counts_tool_prompt_tokens_tier_and_searches() {
    let body = json!({
        "candidates": [{"finishReason": "STOP",
            "content": {"role": "model", "parts": [{"text": "grounded"}]},
            "groundingMetadata": {"webSearchQueries": ["a", "b", ""]}}],
        "usageMetadata": {"promptTokenCount": 27, "toolUsePromptTokenCount": 10_309,
            "candidatesTokenCount": 50, "thoughtsTokenCount": 26,
            "cachedContentTokenCount": 7, "serviceTier": "priority"}
    });
    let resp = gemini()
        .parse_response(
            "gemini-4-neon",
            body.to_string().as_bytes(),
            None,
            0,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.usage.input_tokens, 10_336);
    assert_eq!(resp.usage.output_tokens, 76);
    assert_eq!(resp.usage.reasoning_tokens, Some(26));
    assert_eq!(resp.usage.cached_input_tokens, Some(7));
    assert_eq!(resp.usage.service_tier.as_deref(), Some("priority"));
    assert_eq!(resp.usage.server_tool_calls["web_search"], 2);
    // Gemini 2.5 bills grounding per prompt.
    let resp = gemini()
        .parse_response(
            "gemini-2.5-flash",
            body.to_string().as_bytes(),
            None,
            0,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.usage.server_tool_calls["web_search"], 1);

    // The catalog prices those searches and the flex tier.
    let catalog = crate::catalog::Catalog::builtin();
    let pricing = catalog
        .resolve("gemini-4-neon")
        .unwrap()
        .pricing
        .clone()
        .unwrap();
    assert_eq!(pricing.tool_call_micros["web_search"], 14_000);
    assert_eq!(pricing.multipliers_permille["tier:flex"], 500);
}

#[test]
fn gemini_streamed_grounding_becomes_citations_and_search_counts() {
    let resp = decode_stream(
        "gemini-4-neon",
        &[
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Rust 2.0 shipped."}]}}]}"#,
            r#"{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[{"text":""}]},"groundingMetadata":{"webSearchQueries":["rust release"],"groundingChunks":[{"web":{"uri":"https://example.com/rust","title":"example.com"}}],"groundingSupports":[{"segment":{"startIndex":0,"endIndex":17,"text":"Rust 2.0 shipped."},"groundingChunkIndices":[0]}]}}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":4}}"#,
        ],
    );
    assert_eq!(resp.usage.server_tool_calls["web_search"], 1);
    let events = &resp.raw.as_ref().unwrap()["stream_events"];
    assert_eq!(
        events[0],
        json!({"event": "citation", "block_index": 1, "title": "example.com",
               "url": "https://example.com/rust", "span": [0, 17]}),
        "the citation points at the text block"
    );
}

// ---- Gemini media ----

fn media_block(source: MediaSource, detail: Option<&str>) -> ContentBlock {
    ContentBlock::Media {
        extra: Default::default(),
        kind: MediaKind::Image,
        source,
        detail: detail.map(str::to_string),
        cache_control: None,
    }
}

#[test]
fn gemini_media_parts_use_file_data_and_per_part_resolution() {
    let url = |url: &str, mime: Option<&str>| MediaSource::Url {
        url: url.into(),
        mime_type: mime.map(str::to_string),
    };
    let req = |model: &str| {
        ChatRequest::new(
            model,
            vec![Message::new(
                Role::User,
                vec![
                    media_block(
                        url(
                            "https://bucket.s3.amazonaws.com/a.PNG?X-Amz-Signature=1",
                            None,
                        ),
                        Some("high"),
                    ),
                    media_block(url("https://www.youtube.com/watch?v=abc", None), None),
                    media_block(
                        url("https://example.com/doc", Some("application/pdf")),
                        Some("ultra_high"),
                    ),
                    media_block(
                        MediaSource::ProviderFileRef {
                            provider: "gemini".into(),
                            file_id: "https://generativelanguage.googleapis.com/v1beta/files/f1"
                                .into(),
                            mime_type: None,
                        },
                        Some("auto"),
                    ),
                ],
            )],
        )
    };
    let (body, warnings) = gemini()
        .build_request_body(&strict("gemini-4-neon"), &req("gemini-4-neon"))
        .unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let parts = &body["contents"][0]["parts"];
    assert_eq!(
        parts[0],
        json!({"fileData": {"mimeType": "image/png",
            "fileUri": "https://bucket.s3.amazonaws.com/a.PNG?X-Amz-Signature=1"},
            "mediaResolution": {"level": "MEDIA_RESOLUTION_HIGH"}})
    );
    assert_eq!(
        parts[1],
        json!({"fileData": {"fileUri": "https://www.youtube.com/watch?v=abc"}})
    );
    assert_eq!(parts[2]["fileData"]["mimeType"], "application/pdf");
    assert_eq!(
        parts[2]["mediaResolution"]["level"],
        "MEDIA_RESOLUTION_ULTRA_HIGH"
    );
    assert!(parts[3].get("mediaResolution").is_none());
    assert!(parts[3]["fileData"].get("mimeType").is_none());

    // Gemini 2.5 has no per-part resolution.
    let (body, warnings) = gemini()
        .build_request_body(&strict("gemini-2.5-flash"), &req("gemini-2.5-flash"))
        .unwrap();
    assert!(
        body["contents"][0]["parts"][0]
            .get("mediaResolution")
            .is_none()
    );
    assert_eq!(warnings.len(), 2, "{warnings:?}");

    // Tool results keep URL media too instead of dropping it.
    let tool = ChatRequest::new(
        "gemini-4-neon",
        vec![
            Message::user("Q"),
            Message::new(Role::Assistant, vec![call("c1", "shot")]),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "c1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Media {
                        extra: Default::default(),
                        kind: MediaKind::Image,
                        source: url("https://example.com/s.jpg", None),
                    }],
                    cache_control: None,
                }],
            ),
        ],
    );
    let (body, _) = gemini()
        .build_request_body(&lenient("gemini-4-neon"), &tool)
        .unwrap();
    assert_eq!(
        body["contents"][2]["parts"][0]["functionResponse"]["parts"][0],
        json!({"fileData": {"mimeType": "image/jpeg", "fileUri": "https://example.com/s.jpg"}})
    );
}

// ---- Embeddings ----

fn vertex_at(base: &str) -> VertexAdapter {
    VertexAdapter::new(
        "vertex",
        "p",
        "us-central1",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_url(base)
}

fn embed_request(model: &str, inputs: &[&str], task: EmbeddingTask) -> EmbeddingRequest {
    let mut req = EmbeddingRequest::new(model, inputs.iter().map(|s| s.to_string()).collect());
    req.task = task;
    req
}

/// gemini-embedding-001 takes one input per `:predict`, so the call fans out and the
/// vectors come back in input order with the usage summed, however the responses interleave.
#[tokio::test]
async fn vertex_gemini_embedding_001_fans_out_one_input_per_request() {
    let srv = MockHttpServer::start(|req, _| {
        let body = req.json();
        assert_eq!(body["instances"].as_array().unwrap().len(), 1);
        assert_eq!(body["instances"][0]["task_type"], "CLUSTERING");
        let text = body["instances"][0]["content"]
            .as_str()
            .unwrap()
            .to_string();
        let n: f32 = text.trim_start_matches("t").parse().unwrap();
        MockResp::json(
            200,
            json!({"predictions": [{"embeddings": {"values": [n, 1.0],
                "statistics": {"token_count": 2}}}]}),
        )
    });
    let inputs: Vec<String> = (0..20).map(|i| format!("t{i}")).collect();
    let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    let resp = vertex_at(&srv.base_url)
        .embed(
            &CallContext::pinned("vertex", "gemini-embedding-001"),
            embed_request("gemini-embedding-001", &refs, EmbeddingTask::Clustering),
        )
        .await
        .unwrap();
    assert_eq!(resp.embeddings.len(), 20);
    for (i, row) in resp.embeddings.iter().enumerate() {
        assert_eq!(row[0], i as f32, "order preserved");
    }
    assert_eq!(resp.usage.input_tokens, 40);
    assert!(resp.usage.reported);
    assert_eq!(srv.requests.lock().unwrap().len(), 20);
    assert!(
        srv.requests.lock().unwrap()[0]
            .target
            .ends_with("/models/gemini-embedding-001:predict")
    );
}

#[tokio::test]
async fn gemini_embedding_2_puts_the_task_in_the_text_on_vertex_and_the_gemini_api() {
    let srv = MockHttpServer::start(|_, _| {
        MockResp::json(
            200,
            json!({"embedding": {"values": [0.5, 0.25]},
                   "usageMetadata": {"promptTokenCount": 6}}),
        )
    });
    let mut req = embed_request(
        "gemini-embedding-2",
        &["what is rust", "a language"],
        EmbeddingTask::RetrievalQuery,
    );
    req.dimensions = Some(2);
    let resp = vertex_at(&srv.base_url)
        .embed(&CallContext::pinned("vertex", "gemini-embedding-2"), req)
        .await
        .unwrap();
    assert_eq!(resp.embeddings, vec![vec![0.5, 0.25], vec![0.5, 0.25]]);
    assert_eq!(resp.usage.input_tokens, 12);
    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[0]
            .target
            .ends_with("/models/gemini-embedding-2:embedContent")
    );
    assert_eq!(
        requests[0].json(),
        json!({"content": {"parts": [{"text": "task: search result | query: what is rust"}]},
               "embedContentConfig": {"outputDimensionality": 2}})
    );

    // The Gemini API: no taskType, the documented prefix instead.
    let (_, body) = gemini()
        .build_embed_request_body(&embed_request(
            "gemini-embedding-2",
            &["doc text"],
            EmbeddingTask::RetrievalDocument,
        ))
        .unwrap();
    assert!(body.get("taskType").is_none());
    assert_eq!(
        body["content"]["parts"][0]["text"],
        "title: none | text: doc text"
    );
    // Older models keep taskType and the text as is.
    let (_, body) = gemini()
        .build_embed_request_body(&embed_request(
            "gemini-embedding-001",
            &["doc text"],
            EmbeddingTask::RetrievalDocument,
        ))
        .unwrap();
    assert_eq!(body["taskType"], "RETRIEVAL_DOCUMENT");
    assert_eq!(body["content"]["parts"][0]["text"], "doc text");
}

// ---- llama.cpp router ----

/// A fake llama.cpp router: two models, one loaded; load and unload flip the status.
fn fake_llama_router() -> MockHttpServer {
    let loaded = Arc::new(std::sync::Mutex::new(vec!["qwen".to_string()]));
    MockHttpServer::start(move |req, _| {
        let mut loaded = loaded.lock().unwrap();
        let status = |id: &str, loaded: &[String]| {
            if loaded.iter().any(|m| m == id) {
                json!({"value": "loaded", "args": ["llama-server", "-c", "8192"]})
            } else {
                json!({"value": "unloaded"})
            }
        };
        match (req.method.as_str(), req.target.as_str()) {
            ("GET", "/models") => MockResp::json(
                200,
                json!({"data": [
                    {"id": "qwen", "path": "/m/qwen.gguf", "status": status("qwen", &loaded)},
                    {"id": "gemma", "path": "/m/gemma.gguf", "status": status("gemma", &loaded)},
                ]}),
            ),
            ("GET", "/props?model=qwen") => {
                MockResp::json(200, json!({"default_generation_settings": {"n_ctx": 8192}}))
            }
            ("GET", "/props?model=gemma") => {
                MockResp::json(200, json!({"default_generation_settings": {"n_ctx": 4096}}))
            }
            ("GET", t) if t.starts_with("/slots?model=") => MockResp::json(
                200,
                json!([{"id": 0, "is_processing": true}, {"id": 1, "is_processing": false}]),
            ),
            ("POST", "/models/load") => {
                let model = req.json()["model"].as_str().unwrap().to_string();
                if model == "missing" {
                    return MockResp::json(400, json!({"error": {"message": "model not found"}}));
                }
                loaded.push(model);
                MockResp::json(200, json!({"success": true}))
            }
            ("POST", "/models/unload?wait=1") => {
                let model = req.json()["model"].as_str().unwrap().to_string();
                loaded.retain(|m| m != &model);
                MockResp::json(200, json!({"success": true}))
            }
            _ => MockResp::text(404, "application/json", "{}"),
        }
    })
}

#[tokio::test]
async fn llamacpp_router_lists_status_and_loads_and_unloads_models() {
    let srv = fake_llama_router();
    let llama = crate::protocols::LlamaCppLifecycle::new(
        "llamacpp",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let ctx = CallContext::pinned("llamacpp", "qwen");
    let models = ModelLifecycle::list_models(&llama, &ctx).await.unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!((models[0].id.as_str(), models[0].loaded), ("qwen", true));
    assert_eq!(models[0].active_context_window, Some(8192));
    assert_eq!(models[0].queue_depth, Some(1));
    assert_eq!((models[1].id.as_str(), models[1].loaded), ("gemma", false));
    assert_eq!(models[1].active_context_window, None);

    llama.load_model(&ctx, "gemma", None).await.unwrap();
    llama.unload_model(&ctx, "qwen").await.unwrap();
    let models = ModelLifecycle::list_models(&llama, &ctx).await.unwrap();
    assert!(!models[0].loaded);
    assert!(models[1].loaded);
    assert_eq!(models[1].active_context_window, Some(4096));
    let requests = srv.requests.lock().unwrap().clone();
    let load = requests
        .iter()
        .find(|r| r.target == "/models/load")
        .unwrap();
    assert_eq!(load.json(), json!({"model": "gemma"}));

    assert!(llama.load_model(&ctx, "missing", None).await.is_err());
}

#[tokio::test]
async fn llamacpp_single_model_server_reports_load_as_unsupported() {
    let srv = MockHttpServer::start(|req, _| match req.target.as_str() {
        "/props" => MockResp::json(
            200,
            json!({"model_alias": "solo", "default_generation_settings": {"n_ctx": 2048}}),
        ),
        "/slots" => MockResp::json(200, json!([])),
        // A single-model server lists its model without a status.
        "/models" => MockResp::json(
            200,
            json!({"data": [{"id": "solo", "meta": {"n_ctx_train": 32768}}]}),
        ),
        _ => MockResp::text(404, "application/json", "{}"),
    });
    let llama = crate::protocols::LlamaCppLifecycle::new(
        "llamacpp",
        &srv.base_url,
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let ctx = CallContext::pinned("llamacpp", "solo");
    let models = ModelLifecycle::list_models(&llama, &ctx).await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].active_context_window, Some(2048));
    let err = llama.load_model(&ctx, "other", None).await.unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
}

// ---- LM Studio and Ollama ----

#[test]
fn lmstudio_reasoning_effort_maps_to_its_levels() {
    let lm = crate::protocols::LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let encode = |ctx: &CallContext, effort: ReasoningEffort| {
        let req = ChatRequest::new("qwen3", vec![Message::user("Q")]).with_reasoning({
            let mut r = ReasoningConfig::default();
            r.effort = Some(effort);
            r
        });
        lm.build_chat_request_body(ctx, &req, false)
    };
    let strict = CallContext::pinned("lmstudio", "qwen3");
    use ReasoningEffort::*;
    for (effort, level) in [
        (None, "off"),
        (Minimal, "low"),
        (Low, "low"),
        (Medium, "medium"),
        (High, "high"),
        (Max, "high"),
    ] {
        let (body, warnings) = encode(&strict, effort).unwrap();
        assert_eq!(body["reasoning"], level, "{effort:?}");
        assert!(warnings.is_empty());
    }
    assert!(encode(&strict, XHigh).is_err());
    let lenient = strict.with_degradation(DegradationPolicy::WarnAndDrop);
    let (body, warnings) = encode(&lenient, XHigh).unwrap();
    assert_eq!(body["reasoning"], "high");
    assert_eq!(warnings.len(), 1);
}

/// Ollama's OpenAI-compatible chat ignores tool_choice and returns no logprobs: Strict fails
/// before sending, otherwise both are removed and the response says so.
#[tokio::test]
async fn ollama_chat_warns_about_tool_choice_and_logprobs() {
    let srv = MockHttpServer::start(|req, _| {
        if req.target.contains("stream") || req.json()["stream"] == true {
            return MockResp::text(
                200,
                "text/event-stream",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            );
        }
        MockResp::json(
            200,
            json!({"choices": [{"message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        )
    });
    let client = crate::Client::builder()
        .with_ollama("ollama", &srv.base_url)
        .unwrap()
        .build();
    let req = || {
        ChatRequest::new("qwen3:8b", vec![Message::user("Q")])
            .with_tools(vec![ToolDefinition::new("f", json!({"type": "object"}))])
            .with_tool_choice(ToolChoice::Required)
            .with_logprobs(2)
    };
    let strict = CallContext::pinned("ollama", "qwen3:8b");
    let err = client.chat(&strict, req()).await.unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    assert!(srv.requests.lock().unwrap().is_empty(), "nothing is sent");

    let lenient = strict.with_degradation(DegradationPolicy::WarnAndDrop);
    let resp = client.chat(&lenient, req()).await.unwrap();
    assert_eq!(resp.text(), "ok");
    assert!(resp.meta.warnings.iter().any(|w| w.contains("tool_choice")));
    assert!(resp.meta.warnings.iter().any(|w| w.contains("logprobs")));
    let body = srv.requests.lock().unwrap()[0].json();
    assert!(body.get("tool_choice").is_none());
    assert!(body.get("logprobs").is_none());
    assert_eq!(body["tools"][0]["function"]["name"], "f");

    use futures_util::StreamExt;
    let mut stream = client.chat_stream(&lenient, req()).await.unwrap();
    let mut end_warnings = Vec::new();
    while let Some(ev) = stream.next().await {
        if let StreamEvent::MessageEnd { meta, .. } = ev.unwrap() {
            end_warnings = meta.warnings;
        }
    }
    assert!(
        end_warnings.iter().any(|w| w.contains("tool_choice")),
        "{end_warnings:?}"
    );
}

#[test]
fn a_lan_runtime_gets_an_actionable_error_and_a_working_trusted_route() {
    let lan = "http://192.168.1.20:11434";
    for err in [
        crate::Client::builder().with_ollama("o", lan).err(),
        crate::Client::builder().with_lmstudio("l", lan).err(),
        crate::Client::builder().with_llamacpp("c", lan).err(),
    ] {
        let message = err
            .expect("a LAN address is refused by the loopback builder")
            .to_string();
        assert!(message.contains(lan), "{message}");
        assert!(message.contains("_trusted"), "{message}");
        assert!(
            message.contains("TrustedHostPolicy::for_local_runtime"),
            "{message}"
        );
    }

    // The route the error names registers the endpoint.
    let policy = TrustedHostPolicy::for_local_runtime(lan).unwrap();
    assert!(
        crate::Client::builder()
            .with_ollama_trusted("o", lan, policy)
            .is_ok()
    );

    // Loopback keeps working, and a public host is not a LAN address.
    assert!(
        crate::Client::builder()
            .with_ollama("o", "http://127.0.0.1:11434")
            .is_ok()
    );
    assert!(
        crate::Client::builder()
            .with_ollama("o", "http://localhost:11434")
            .is_ok()
    );
    assert!(
        crate::Client::builder()
            .with_ollama("o", "https://ollama.example.com")
            .is_ok()
    );
}
