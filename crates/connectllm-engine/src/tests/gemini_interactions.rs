//! The Gemini Interactions API adapter: request encoding against the API reference as of
//! December 2026 (<https://aistudio.google.com/api-reference/interactions-api>), unary and
//! streamed decoding, and continuation hops against loopback servers.

use super::common::{MockHttpServer, MockResp};
use super::dummy_transport;
use crate::auth::{BearerAuthSigner, NoAuthSigner};
use crate::protocols::GeminiInteractionsAdapter;
use connectllm_core::*;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

fn adapter() -> GeminiInteractionsAdapter {
    GeminiInteractionsAdapter::new(
        "gi",
        "https://generativelanguage.googleapis.com/v1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            "test-key",
            TrustedHostPolicy::https_hosts(["generativelanguage.googleapis.com"]),
        )),
    )
}

fn strict(model: &str) -> CallContext {
    CallContext::pinned("gi", model)
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("gi", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn client(base: &str) -> crate::Client {
    crate::Client::builder()
        .with_gemini_interactions("gi", base, Arc::new(NoAuthSigner::localhost()))
        .unwrap()
        .build()
}

fn signed_thought(summary: &str, signature: &str) -> ContentBlock {
    let mut block = ReasoningBlock::default();
    block.summary = vec![summary.into()];
    block.signature = Some(OpaqueToken::new("gemini_interactions", signature));
    ContentBlock::Reasoning(block)
}

fn call(id: &str, name: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: name.into(),
        input,
        provider_item_id: None,
        extra: Default::default(),
    }
}

/// A signed thought goes back with one summary text item per stored part.
#[test]
fn interactions_thought_summary_keeps_its_parts() {
    let mut block = ReasoningBlock::default();
    block.summary = vec!["First.".into(), "Second.".into()];
    block.signature = Some(OpaqueToken::new("gemini_interactions", "sig_2"));
    let req = ChatRequest::new(
        "gemini-4-carbon",
        vec![
            Message::user("Q"),
            Message::new(Role::Assistant, vec![ContentBlock::Reasoning(block)]),
            Message::user("Go on"),
        ],
    );
    let (body, _) = adapter()
        .build_request_body(&strict("gemini-4-carbon"), &req)
        .unwrap();
    assert_eq!(
        body["input"][1],
        json!({"type": "thought", "signature": "sig_2",
               "summary": [{"type": "text", "text": "First."},
                           {"type": "text", "text": "Second."}]})
    );
}

/// A conversation with every kind of content goes out as the documented steps, with the
/// Gemini model rules applied to `generation_config`.
#[test]
fn interactions_request_encodes_history_as_steps() {
    let mut reasoning = ReasoningConfig::default();
    reasoning.effort = Some(ReasoningEffort::High);
    reasoning.include_thoughts = Some(true);
    let search_result = json!({"type": "google_search_result", "call_id": "s1",
        "result": [{"url": "https://example.com"}], "signature": "sig_search"});
    let req = ChatRequest::new(
        "models/gemini-4-carbon",
        vec![
            Message::system("Be brief."),
            Message::new(
                Role::User,
                vec![
                    ContentBlock::text("What is in this picture?"),
                    ContentBlock::Media {
                        extra: Default::default(),
                        kind: MediaKind::Image,
                        source: MediaSource::Url {
                            url: "https://example.com/cat.png".into(),
                            mime_type: None,
                        },
                        detail: Some("high".into()),
                        cache_control: None,
                    },
                ],
            ),
            Message::new(
                Role::Assistant,
                vec![
                    signed_thought("Looking at it", "sig_1"),
                    ContentBlock::text("A cat."),
                    ContentBlock::opaque("gemini_interactions", search_result.clone()),
                    // From another protocol: dropped.
                    ContentBlock::opaque("gemini", json!({"executableCode": {}})),
                    call("c1", "lookup", json!({"q": "cat"})),
                ],
            ),
            Message::tool_result("c1", "a small feline"),
        ],
    )
    .with_tools(vec![
        ToolDefinition::new(
            "lookup",
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        )
        .with_description("Looks things up"),
    ])
    .with_builtin_tool(BuiltinTool::web_search())
    .with_builtin_tool(BuiltinTool::CodeExecution {})
    .with_tool_choice(ToolChoice::Named {
        name: "lookup".into(),
    })
    .with_reasoning(reasoning)
    .with_max_output_tokens(4096)
    .with_stop_sequences(vec!["END".into()])
    .with_service_tier("flex")
    .with_response_format(ResponseFormat::JsonSchema {
        name: "Answer".into(),
        description: None,
        schema: json!({"type": "object", "properties": {"a": {"type": "string"}}}),
        strict: true,
    });
    let (body, warnings) = adapter()
        .build_request_body(&lenient("gemini-4-carbon"), &req)
        .unwrap();
    assert_eq!(
        body,
        json!({
            "model": "gemini-4-carbon",
            "system_instruction": "Be brief.",
            "input": [
                {"type": "user_input", "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image", "uri": "https://example.com/cat.png",
                     "mime_type": "image/png", "resolution": "high"},
                ]},
                {"type": "thought", "signature": "sig_1",
                 "summary": [{"type": "text", "text": "Looking at it"}]},
                {"type": "model_output", "content": [{"type": "text", "text": "A cat."}]},
                search_result,
                {"type": "function_call", "id": "c1", "name": "lookup", "arguments": {"q": "cat"}},
                {"type": "function_result", "call_id": "c1", "name": "lookup",
                 "result": "a small feline"},
            ],
            "tools": [
                {"type": "function", "name": "lookup", "description": "Looks things up",
                 "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"type": "google_search"},
                {"type": "code_execution"},
            ],
            "generation_config": {
                "max_output_tokens": 4096,
                "stop_sequences": ["END"],
                "thinking_level": "high",
                "thinking_summaries": "auto",
                "tool_choice": {"allowed_tools": {"mode": "any", "tools": ["lookup"]}},
            },
            "response_format": {"type": "text", "mime_type": "application/json",
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}}},
            "store": false,
            "service_tier": "flex",
        })
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("`gemini` opaque block"),
        "{warnings:?}"
    );
}

/// Nothing is stored by default; chaining from a stored interaction stores the next one, and
/// `store: false` with a chain or a background interaction is refused before sending.
#[test]
fn interactions_store_defaults_off_and_chains_only_stored_interactions() {
    let model = "gemini-4-neon";
    let base = || ChatRequest::new(model, vec![Message::user("Hi")]);
    let body = |req: ChatRequest| adapter().build_request_body(&strict(model), &req);

    let (plain, _) = body(base()).unwrap();
    assert_eq!(plain["store"], false);
    assert!(plain.get("previous_interaction_id").is_none());

    let (stored, _) = body(base().with_store(true)).unwrap();
    assert_eq!(stored["store"], true);

    let (chained, _) = body(base().with_previous_response_id("int_1")).unwrap();
    assert_eq!(chained["store"], true);
    assert_eq!(chained["previous_interaction_id"], "int_1");

    let err = body(base().with_previous_response_id("int_1").with_store(false)).unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    assert!(err.to_string().contains("store: false"), "{err}");

    // Background goes through `ChatRequest::background` and `submit_background` only.
    let mut background = base().with_store(true);
    background
        .extra_params
        .insert("background".into(), json!(true));
    let err = body(background).unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
}

/// Sampling and logprobs have no Interactions field: refused under `Strict`, dropped with a
/// warning otherwise. Levels a model does not accept follow the Gemini rules.
#[test]
fn interactions_unsupported_options_degrade_by_policy() {
    let model = "gemini-4-carbon";
    let req = ChatRequest::new(model, vec![Message::user("Hi")])
        .with_temperature(0.2)
        .with_logprobs(3);
    let err = adapter()
        .build_request_body(&strict(model), &req)
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    let (body, warnings) = adapter().build_request_body(&lenient(model), &req).unwrap();
    assert!(body.get("generation_config").is_none(), "{body}");
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings[0].contains("temperature"), "{warnings:?}");
    assert!(warnings[1].contains("logprobs"), "{warnings:?}");

    // Gemini 4 Carbon accepts low, medium and high: `xhigh` falls to `high`.
    let mut reasoning = ReasoningConfig::default();
    reasoning.effort = Some(ReasoningEffort::XHigh);
    let req = ChatRequest::new(model, vec![Message::user("Hi")]).with_reasoning(reasoning);
    assert!(adapter().build_request_body(&strict(model), &req).is_err());
    let (body, warnings) = adapter().build_request_body(&lenient(model), &req).unwrap();
    assert_eq!(body["generation_config"]["thinking_level"], "high");
    assert!(warnings[0].contains("xhigh"), "{warnings:?}");
}

fn interaction(id: &str, status: &str, steps: Value, usage: Value) -> Value {
    json!({"id": id, "object": "interaction", "status": status, "model": "gemini-4-carbon",
           "steps": steps, "usage": usage, "service_tier": "standard"})
}

fn usage(input: u64, output: u64, thought: u64) -> Value {
    json!({"total_input_tokens": input, "total_output_tokens": output,
           "total_thought_tokens": thought, "total_cached_tokens": input / 2,
           "total_tool_use_tokens": 5, "total_tokens": input + output + thought + 5,
           "grounding_tool_count": [{"type": "google_search", "count": 2}]})
}

/// A unary interaction becomes one response: thought, text, call and hosted tool steps in
/// order, usage with thought and tool-use tokens, the interaction id to chain from; and the
/// response replays as the same steps.
#[tokio::test]
async fn interactions_unary_response_decodes_and_replays() {
    let steps = json!([
        {"type": "thought", "signature": "sig_a",
         "summary": [{"type": "text", "text": "Need weather"}]},
        {"type": "google_search_call", "id": "s1", "arguments": {"queries": ["weather"]},
         "signature": "sig_s"},
        {"type": "google_search_result", "call_id": "s1", "result": [], "signature": "sig_r"},
        {"type": "model_output", "content": [{"type": "text", "text": "Checking."}]},
        {"type": "function_call", "id": "fc_1", "name": "get_weather",
         "arguments": {"city": "Paris"}},
    ]);
    let reply = interaction(
        "int_1",
        "requires_action",
        steps.clone(),
        usage(100, 20, 30),
    );
    let srv = MockHttpServer::start(move |_, _| MockResp::json(200, reply.clone()));
    let model = "gemini-4-carbon";
    let resp = client(&srv.base_url)
        .chat(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("Weather in Paris?")]),
        )
        .await
        .unwrap();

    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].target, "/interactions");
    assert_eq!(
        requests[0].json(),
        json!({"model": model, "store": false, "input": [
            {"type": "user_input", "content": [{"type": "text", "text": "Weather in Paris?"}]}
        ]})
    );

    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.text(), "Checking.");
    assert_eq!(resp.meta.resolved_protocol, "gemini_interactions");
    assert_eq!(resp.meta.provider_response_id.as_deref(), Some("int_1"));
    assert_eq!(resp.usage.input_tokens, 105);
    assert_eq!(resp.usage.output_tokens, 50);
    assert_eq!(resp.usage.reasoning_tokens, Some(30));
    assert_eq!(resp.usage.cached_input_tokens, Some(50));
    assert_eq!(resp.usage.server_tool_calls.get("web_search"), Some(&2));
    assert_eq!(resp.usage.service_tier.as_deref(), Some("standard"));
    let reasoning = resp.reasoning_blocks();
    assert_eq!(reasoning.len(), 1);
    assert_eq!(reasoning[0].summary, ["Need weather"]);
    assert_eq!(
        resp.tool_uses(),
        vec![("fc_1", "get_weather", &json!({"city": "Paris"}))]
    );

    // Replayed, the response is the same steps the API returned.
    let next = ChatRequest::new(
        model,
        vec![
            Message::user("Weather in Paris?"),
            resp.message.clone(),
            Message::tool_result("fc_1", "sunny"),
        ],
    );
    let (body, warnings) = adapter().build_request_body(&strict(model), &next).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let input = body["input"].as_array().unwrap();
    assert_eq!(&input[1..6], steps.as_array().unwrap().as_slice());
    assert_eq!(
        input[6],
        json!({"type": "function_result", "call_id": "fc_1", "name": "get_weather",
               "result": "sunny"})
    );
}

/// Blocked output is a content filter stop, and a failed interaction is the error it reports.
#[tokio::test]
async fn interactions_blocked_and_failed_statuses_map_to_the_ir() {
    let srv = MockHttpServer::start(|req, _| {
        let blocked = req.json()["input"][0]["content"][0]["text"] == "blocked";
        MockResp::json(
            200,
            if blocked {
                json!({"id": "int_b", "status": "incomplete", "steps": [],
                       "errors": [{"code": "safety", "message": "blocked"}]})
            } else {
                json!({"id": "int_f", "status": "failed", "steps": [],
                       "errors": [{"code": "rate_limit_exceeded", "message": "slow down"}]})
            },
        )
    });
    let model = "gemini-4-carbon";
    let client = client(&srv.base_url);
    let resp = client
        .chat(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("blocked")]),
        )
        .await
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ContentFilter);
    assert_eq!(
        resp.meta.stop_details,
        Some(json!({"status": "incomplete",
                    "errors": [{"code": "safety", "message": "blocked"}]}))
    );
    let err = client
        .chat(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("fails")]),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::RateLimited { .. }), "{err:?}");
}

fn text_step(text: &str) -> Value {
    json!([{"type": "model_output", "content": [{"type": "text", "text": text}]}])
}

/// An interaction that stops with `requires_continuation` continues: unstored, by resending
/// the input with the token; stored, by chaining from the hop with no input. The hops come
/// back as one response with their usage added up.
#[tokio::test]
async fn interactions_unary_continuation_follows_tokens_and_adds_usage() {
    for store in [false, true] {
        let srv = MockHttpServer::start(|_, n| {
            MockResp::json(
                200,
                match n {
                    0 => {
                        let mut hop = interaction(
                            "int_1",
                            "requires_continuation",
                            text_step("Part one, "),
                            usage(100, 10, 30),
                        );
                        hop["continuation_token"] = json!("tok_1");
                        hop
                    }
                    _ => interaction(
                        "int_2",
                        "completed",
                        text_step("part two."),
                        usage(100, 5, 0),
                    ),
                },
            )
        });
        let model = "gemini-4-carbon";
        let resp = client(&srv.base_url)
            .chat(
                &strict(model),
                ChatRequest::new(model, vec![Message::user("Write a lot")])
                    .with_store(store)
                    .with_max_output_tokens(100_000),
            )
            .await
            .unwrap();
        assert_eq!(resp.text(), "Part one, part two.");
        assert_eq!(resp.message.content.len(), 1, "the hops' text joins");
        assert_eq!(resp.finish_reason, FinishReason::Stop);
        assert_eq!(resp.meta.provider_response_id.as_deref(), Some("int_2"));
        assert_eq!(resp.usage.input_tokens, 210);
        assert_eq!(resp.usage.output_tokens, 45);
        assert_eq!(resp.usage.server_tool_calls.get("web_search"), Some(&4));

        let requests = srv.requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        let first = requests[0].json();
        let mut second = requests[1].json();
        assert_eq!(second["continuation_token"], "tok_1");
        second.as_object_mut().unwrap().remove("continuation_token");
        if store {
            assert_eq!(second["previous_interaction_id"], "int_1");
            assert!(second.get("input").is_none(), "{second}");
            let mut expected = first.clone();
            expected.as_object_mut().unwrap().remove("input");
            expected["previous_interaction_id"] = json!("int_1");
            assert_eq!(second, expected);
        } else {
            assert_eq!(second, first, "an unstored follow-up repeats the request");
        }
    }
}

/// SSE events for `events`, each as `event: <event_type>` and its JSON.
fn sse(events: &[Value]) -> MockResp {
    let mut body: String = events
        .iter()
        .map(|e| {
            format!(
                "event: {}\ndata: {e}\n\n",
                e["event_type"].as_str().unwrap()
            )
        })
        .collect();
    body.push_str("event: done\ndata: [DONE]\n\n");
    MockResp::text(200, "text/event-stream", body)
}

fn created(id: &str) -> Value {
    json!({"event_type": "interaction.created",
           "interaction": {"id": id, "status": "in_progress", "model": "gemini-4-carbon"}})
}

fn completed(id: &str, status: &str, usage: Value, token: Option<&str>) -> Value {
    let mut interaction = json!({"id": id, "status": status, "usage": usage});
    if let Some(token) = token {
        interaction["continuation_token"] = json!(token);
    }
    json!({"event_type": "interaction.completed", "interaction": interaction})
}

fn step_start(index: u64, step: Value) -> Value {
    json!({"event_type": "step.start", "index": index, "step": step})
}

fn step_delta(index: u64, delta: Value) -> Value {
    json!({"event_type": "step.delta", "index": index, "delta": delta})
}

fn step_stop(index: u64) -> Value {
    json!({"event_type": "step.stop", "index": index})
}

async fn collect(
    stream: BoxStream<'static, Result<StreamEvent, LlmError>>,
) -> (Vec<StreamEvent>, Option<LlmError>) {
    let mut stream = stream;
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        match item {
            Ok(ev) => events.push(ev),
            Err(err) => return (events, Some(err)),
        }
    }
    (events, None)
}

/// A streamed interaction decodes the documented events: thought summaries and signature, text
/// deltas, a function call's streamed arguments, and a hosted tool step assembled from its
/// deltas; it accumulates to the same response a unary call gives.
#[tokio::test]
async fn interactions_stream_decodes_steps_into_one_message() {
    let srv = MockHttpServer::start(|_, _| {
        sse(&[
            created("int_s"),
            step_start(0, json!({"type": "thought"})),
            step_delta(
                0,
                json!({"type": "thought_summary", "content": {"type": "text", "text": "Plan"}}),
            ),
            step_delta(
                0,
                json!({"type": "thought_signature", "signature": "sig_t"}),
            ),
            step_stop(0),
            step_start(
                1,
                json!({"type": "google_search_call", "id": "s1", "signature": ""}),
            ),
            step_delta(
                1,
                json!({"type": "google_search_call", "signature": "sig_s",
                       "arguments": {"queries": ["weather"]}}),
            ),
            step_stop(1),
            step_start(2, json!({"type": "model_output"})),
            step_delta(2, json!({"type": "text", "text": "Let me "})),
            step_delta(2, json!({"type": "text", "text": "check."})),
            step_stop(2),
            step_start(
                3,
                json!({"type": "function_call", "id": "fc_1", "name": "get_weather",
                       "arguments": {}}),
            ),
            step_delta(
                3,
                json!({"type": "arguments_delta", "arguments": "{\"city\":"}),
            ),
            step_delta(
                3,
                json!({"type": "arguments_delta", "arguments": "\"Paris\"}"}),
            ),
            step_stop(3),
            completed("int_s", "requires_action", usage(40, 12, 8), None),
        ])
    });
    let model = "gemini-4-carbon";
    let stream = client(&srv.base_url)
        .chat_stream(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("Weather?")]),
        )
        .await
        .unwrap();
    let (events, err) = collect(stream).await;
    assert!(err.is_none(), "{err:?}");
    assert_eq!(srv.requests.lock().unwrap()[0].json()["stream"], true);

    let mut acc = StreamAccumulator::new();
    for ev in &events {
        acc.push(ev);
    }
    let resp = acc.finish();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    assert_eq!(resp.text(), "Let me check.");
    assert_eq!(resp.meta.provider_response_id.as_deref(), Some("int_s"));
    assert_eq!(resp.usage.input_tokens, 45);
    assert_eq!(resp.usage.output_tokens, 20);
    let reasoning = resp.reasoning_blocks();
    assert_eq!(reasoning[0].summary, ["Plan"]);
    assert_eq!(
        reasoning[0].signature,
        Some(OpaqueToken::new("gemini_interactions", "sig_t"))
    );
    assert_eq!(
        resp.tool_uses(),
        vec![("fc_1", "get_weather", &json!({"city": "Paris"}))]
    );
    assert!(resp.message.content.iter().any(|b| matches!(
        b,
        ContentBlock::Opaque { provider, item }
            if provider == "gemini_interactions"
                && *item == json!({"type": "google_search_call", "id": "s1",
                                   "signature": "sig_s",
                                   "arguments": {"queries": ["weather"]}})
    )));
}

/// A streamed hop that stops with `requires_continuation` goes on in a follow-up stream, as
/// one stream to the caller with the hops' usage added up.
#[tokio::test]
async fn interactions_stream_continuation_extends_the_same_stream() {
    let srv = MockHttpServer::start(|_, n| match n {
        0 => sse(&[
            created("int_1"),
            step_start(0, json!({"type": "model_output"})),
            step_delta(0, json!({"type": "text", "text": "Alpha "})),
            step_stop(0),
            completed(
                "int_1",
                "requires_continuation",
                usage(50, 10, 0),
                Some("tok_s"),
            ),
        ]),
        _ => sse(&[
            created("int_2"),
            step_start(0, json!({"type": "model_output"})),
            step_delta(0, json!({"type": "text", "text": "beta"})),
            step_stop(0),
            completed("int_2", "completed", usage(50, 4, 0), None),
        ]),
    });
    let model = "gemini-4-carbon";
    let stream = client(&srv.base_url)
        .chat_stream(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("Write")]).with_store(true),
        )
        .await
        .unwrap();
    let (events, err) = collect(stream).await;
    assert!(err.is_none(), "{err:?}");
    let starts = events
        .iter()
        .filter(|e| matches!(e, StreamEvent::MessageStart { .. }))
        .count();
    assert_eq!(starts, 1);
    let mut acc = StreamAccumulator::new();
    for ev in &events {
        acc.push(ev);
    }
    let resp = acc.finish();
    assert_eq!(resp.text(), "Alpha beta");
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.usage.input_tokens, 110);
    assert_eq!(resp.usage.output_tokens, 14);
    assert_eq!(resp.meta.provider_response_id.as_deref(), Some("int_2"));

    let requests = srv.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    let second = requests[1].json();
    assert_eq!(second["continuation_token"], "tok_s");
    assert_eq!(second["previous_interaction_id"], "int_1");
    assert_eq!(second["stream"], true);
    assert!(second.get("input").is_none());
}

/// A stream that ends before `interaction.completed` fails with a retryable error after the
/// output it did carry; an `error` event is the error it names.
#[tokio::test]
async fn interactions_stream_cut_off_or_failing_ends_in_an_error() {
    let srv = MockHttpServer::start(|req, _| {
        if req.json()["input"][0]["content"][0]["text"] == "cut" {
            let body = [
                created("int_c"),
                step_start(0, json!({"type": "model_output"})),
                step_delta(0, json!({"type": "text", "text": "partial"})),
            ]
            .iter()
            .map(|e| {
                format!(
                    "event: {}\ndata: {e}\n\n",
                    e["event_type"].as_str().unwrap()
                )
            })
            .collect::<String>();
            MockResp::text(200, "text/event-stream", body)
        } else {
            sse(&[
                created("int_e"),
                json!({"event_type": "error",
                       "error": {"code": "invalid_request", "message": "bad step"}}),
            ])
        }
    });
    let model = "gemini-4-carbon";
    let client = client(&srv.base_url);
    let stream = client
        .chat_stream(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("cut")]),
        )
        .await
        .unwrap();
    let (events, err) = collect(stream).await;
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "partial");
    let err = err.expect("a truncated stream fails");
    assert!(matches!(err, LlmError::Transient { .. }), "{err:?}");
    assert!(matches!(err.disposition(), ErrorDisposition::RetryAfter(_)));

    // An error before any content is returned when the stream is opened, so a retry or
    // failover can still happen.
    let err = client
        .chat_stream(
            &strict(model),
            ChatRequest::new(model, vec![Message::user("error")]),
        )
        .await
        .err()
        .expect("an error event before any content fails the open");
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
}

/// `Provider::GEMINI_INTERACTIONS` is the GA `v1` API with the Gemini key header.
#[test]
fn interactions_provider_is_the_v1_api() {
    assert_eq!(
        crate::Provider::GEMINI_INTERACTIONS.base_url(),
        "https://generativelanguage.googleapis.com/v1"
    );
    let client = crate::Client::builder()
        .with_provider("gi", crate::Provider::GEMINI_INTERACTIONS, "key")
        .unwrap()
        .build();
    assert_eq!(
        client.endpoints()["gi"].protocol,
        WireProtocol::GeminiInteractions
    );
}

/// The public usage parser reads an interaction or an `interaction.completed` event.
#[test]
fn interactions_usage_parses_from_an_interaction_or_its_completed_event() {
    let parse = |value: Value| {
        crate::protocols::parse_usage(WireProtocol::GeminiInteractions, &value).unwrap()
    };
    let unary = parse(interaction(
        "int_1",
        "completed",
        json!([]),
        usage(10, 4, 6),
    ));
    assert_eq!((unary.input_tokens, unary.output_tokens), (15, 10));
    assert_eq!(unary.service_tier.as_deref(), Some("standard"));
    let event = parse(completed("int_1", "completed", usage(10, 4, 6), None));
    assert_eq!((event.input_tokens, event.output_tokens), (15, 10));
}

fn background_request(model: &str) -> ChatRequest {
    let mut req = ChatRequest::new(model, vec![Message::user("Summarize the archive.")]);
    req.background = Some(BackgroundOptions::new());
    req
}

/// A background interaction is submitted stored, polled and cancelled by id; a retrieved
/// interaction's echoed input is not part of the answer.
#[tokio::test]
async fn interactions_background_submits_polls_and_cancels() {
    let srv = MockHttpServer::start(|req, _| {
        let target = req.target.as_str();
        match (req.method.as_str(), target) {
            ("POST", "/interactions") => MockResp::json(
                200,
                json!({"id": "int_bg", "status": "in_progress", "model": "gemini-4-carbon"}),
            ),
            ("POST", "/interactions/int_bg/cancel") => MockResp::json(200, json!({})),
            ("GET", "/interactions/int_bg") => MockResp::json(
                200,
                interaction(
                    "int_bg",
                    "completed",
                    json!([
                        {"type": "user_input", "content": [{"type": "text",
                         "text": "Summarize the archive."}]},
                        {"type": "model_output", "content": [{"type": "text", "text": "Done."}]},
                    ]),
                    usage(100, 10, 0),
                ),
            ),
            _ => MockResp::json(
                404,
                json!({"error": {"code": "not_found", "message": target}}),
            ),
        }
    });
    let model = "gemini-4-carbon";
    let client = client(&srv.base_url);
    let submitted = client
        .submit_background(&strict(model), background_request(model))
        .await
        .unwrap();
    assert_eq!(submitted.id, "int_bg");
    assert_eq!(submitted.endpoint, "gi");
    assert_eq!(submitted.state, BackgroundState::InProgress);
    assert!(submitted.response.is_none());
    assert_eq!(
        srv.requests.lock().unwrap()[0].json(),
        json!({"model": model, "store": true, "background": true, "input": [
            {"type": "user_input", "content": [{"type": "text", "text": "Summarize the archive."}]}
        ]})
    );

    let done = client
        .retrieve_background(&strict(model), "gi", "int_bg")
        .await
        .unwrap();
    assert_eq!(done.state, BackgroundState::Completed);
    let resp = done.response.expect("a stopped interaction has its answer");
    assert_eq!(resp.text(), "Done.");
    assert_eq!(
        resp.message.content.len(),
        1,
        "the echoed input is left out"
    );
    assert_eq!(resp.usage.input_tokens, 105);

    // Cancel's body is undocumented; an empty one is followed by a read of the interaction.
    let cancelled = client
        .cancel_background(&strict(model), "gi", "int_bg")
        .await
        .unwrap();
    assert_eq!(cancelled.id, "int_bg");
    let requests = srv.requests.lock().unwrap().clone();
    let targets: Vec<_> = requests
        .iter()
        .map(|r| format!("{} {}", r.method, r.target))
        .collect();
    assert_eq!(
        targets,
        [
            "POST /interactions",
            "GET /interactions/int_bg",
            "POST /interactions/int_bg/cancel",
            "GET /interactions/int_bg",
        ]
    );
}

/// Google offers no completion window and runs only stored interactions in the background;
/// chat refuses a background request. All fail before anything is sent.
#[tokio::test]
async fn interactions_background_refuses_what_google_does_not_offer() {
    let srv = MockHttpServer::start(|_, _| MockResp::json(500, json!({})));
    let model = "gemini-4-carbon";
    let client = client(&srv.base_url);

    let mut windowed = background_request(model);
    windowed.background =
        Some(BackgroundOptions::new().with_completion_window(CompletionWindow::EightHours));
    let err = client
        .submit_background(&strict(model), windowed)
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );

    let unstored = background_request(model).with_store(false);
    let err = client
        .submit_background(&strict(model), unstored)
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");

    let mut grouped = background_request(model);
    grouped.background = Some(BackgroundOptions::new().with_continuation_id("task-1"));
    let err = client
        .submit_background(&strict(model), grouped)
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );

    let err = adapter()
        .chat(&strict(model), background_request(model))
        .await
        .unwrap_err();
    assert!(matches!(err, LlmError::InvalidRequest { .. }), "{err:?}");
    assert!(srv.requests.lock().unwrap().is_empty());
}

/// A streamed background interaction is named by its first event; numeric `event_id`s are
/// the resume positions, and a re-read starts after the given one.
#[tokio::test]
async fn interactions_background_stream_carries_event_ids_and_resumes() {
    let with_id = |mut event: Value, id: &str| {
        event["event_id"] = json!(id);
        event
    };
    let srv = MockHttpServer::start(move |req, _| {
        if req.method == "POST" {
            sse(&[
                with_id(created("int_s"), "1"),
                with_id(step_start(0, json!({"type": "model_output"})), "2"),
                with_id(step_delta(0, json!({"type": "text", "text": "Hel"})), "3"),
            ])
        } else {
            sse(&[
                with_id(step_delta(0, json!({"type": "text", "text": "lo"})), "4"),
                with_id(step_stop(0), "5"),
                with_id(completed("int_s", "completed", usage(10, 2, 0), None), "6"),
            ])
        }
    });
    let model = "gemini-4-carbon";
    let client = client(&srv.base_url);
    let stream = client
        .submit_background_stream(&strict(model), background_request(model))
        .await
        .unwrap();
    assert_eq!(stream.response.id, "int_s");
    let first: Vec<_> = stream.events.collect().await;
    let last_seen = first
        .iter()
        .filter_map(|ev| ev.as_ref().ok().and_then(|ev| ev.sequence_number))
        .max();
    assert_eq!(last_seen, Some(3));
    assert!(
        first.last().unwrap().is_err(),
        "the first connection ends before `interaction.completed`"
    );
    let posted = srv.requests.lock().unwrap()[0].json();
    assert_eq!(
        (posted["background"].clone(), posted["stream"].clone()),
        (json!(true), json!(true))
    );

    let resumed: Vec<_> = client
        .resume_background_stream(&strict(model), "gi", "int_s", last_seen)
        .await
        .unwrap()
        .collect()
        .await;
    let events: Vec<StreamEvent> = resumed.into_iter().map(|ev| ev.unwrap().event).collect();
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "lo");
    assert!(matches!(
        events.last(),
        Some(StreamEvent::MessageEnd { .. })
    ));
    assert_eq!(
        srv.requests.lock().unwrap()[1].target,
        "/interactions/int_s?stream=true&last_event_id=3"
    );
}
