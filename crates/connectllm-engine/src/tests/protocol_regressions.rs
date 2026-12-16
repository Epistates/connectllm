//! Hermetic regression tests for the provider protocol adapters: stream integrity, reasoning
//! replay, usage and finish reasons, request encoding, and the SSE parser.

use crate::auth::{BearerAuthSigner, NoAuthSigner};
use crate::cloud_auth::{AwsCredentials, AwsSigV4Signer, StaticAwsCredentials};
use crate::protocols::anthropic::AnthropicStreamDecoder;
use crate::protocols::bedrock::{BedrockConverseStreamDecoder, encode_event_stream_message};
use crate::protocols::gemini::GeminiStreamDecoder;
use crate::protocols::local::LmStudioStreamDecoder;
use crate::protocols::open_responses::OpenResponsesStreamDecoder;
use crate::protocols::openai_chat::OpenAiChatStreamDecoder;
use crate::protocols::{self, MaxTokensField, SseEventTooLarge, SseParser};
use crate::protocols::{
    AnthropicAdapter, BedrockConverseAdapter, GeminiAdapter, LmStudioLifecycle, OpenAiChatAdapter,
    OpenResponsesAdapter, VertexAdapter,
};
use crate::transport::{HttpTransport, TransportConfig};
use bytes::Bytes;
use connectllm_core::{
    CallContext, ChatRequest, ChatResponse, ContentBlock, DegradationPolicy, EmbeddingRequest,
    FinishReason, LlmError, MediaKind, MediaSource, Message, OpaqueToken, ReasoningBlock,
    ReasoningConfig, ReasoningEffort, Role, SecretString, StreamAccumulator, StreamEvent,
    ToolChoice, ToolDefinition, ToolResultContent, TrustedHostPolicy, WireProtocol,
};
use serde_json::{Value, json};
use std::sync::Arc;

type Events = Vec<Result<StreamEvent, LlmError>>;

fn transport() -> HttpTransport {
    HttpTransport::new(TransportConfig::default()).unwrap()
}

fn bearer(host: &str) -> Arc<dyn connectllm_core::AuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "test-token",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

fn chat() -> OpenAiChatAdapter {
    OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        transport(),
        bearer("api.openai.com"),
    )
}

fn responses() -> OpenResponsesAdapter {
    OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        transport(),
        bearer("api.openai.com"),
    )
}

fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com/v1",
        transport(),
        bearer("api.anthropic.com"),
    )
}

fn gemini() -> GeminiAdapter {
    GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        transport(),
        bearer("generativelanguage.googleapis.com"),
    )
}

fn bedrock() -> BedrockConverseAdapter {
    let creds = AwsCredentials {
        access_key_id: "AKIA".into(),
        secret_access_key: SecretString::from("SECRET"),
        session_token: None,
    };
    let signer = Arc::new(AwsSigV4Signer::bedrock(
        "us-east-1",
        Arc::new(StaticAwsCredentials(creds)),
    ));
    BedrockConverseAdapter::new("bedrock", "us-east-1", transport(), signer)
}

fn strict(model: &str) -> CallContext {
    CallContext::pinned("test", model)
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("test", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn reasoning(effort: ReasoningEffort) -> ReasoningConfig {
    let mut reasoning = ReasoningConfig::default();
    reasoning.effort = Some(effort);
    reasoning.include_thoughts = Some(true);
    reasoning
}

fn media(kind: MediaKind, mime: &str) -> ContentBlock {
    ContentBlock::Media {
        extra: Default::default(),
        kind,
        source: MediaSource::Bytes {
            mime_type: mime.into(),
            data: Bytes::from_static(b"\x00\x01"),
        },
        detail: None,
        cache_control: None,
    }
}

fn signed_empty_thinking(protocol: &str) -> ContentBlock {
    ContentBlock::Reasoning({
        let mut block = ReasoningBlock::default();
        block.signature = Some(OpaqueToken::new(protocol, "sig_omitted"));
        block
    })
}

/// Folds decoder output into a response, failing on any error event.
fn accumulate(events: Events) -> ChatResponse {
    let mut acc = StreamAccumulator::new();
    for ev in events {
        acc.push(&ev.unwrap());
    }
    acc.finish()
}

fn assert_terminal_error(events: &Events) -> &LlmError {
    let last = events.last().expect("decoder produced no events");
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Ok(StreamEvent::MessageEnd { .. }))),
        "no MessageEnd may be emitted on a failed or truncated stream: {events:?}"
    );
    last.as_ref().expect_err("the last event must be an error")
}

fn is_rate_limited(err: &LlmError) -> bool {
    matches!(err, LlmError::RateLimited { .. })
}

// ---------------------------------------------------------------------------------------------
// 1. Stream integrity: error frames and truncation
// ---------------------------------------------------------------------------------------------

#[test]
fn chat_stream_error_frame_is_classified_and_ends_the_stream() {
    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n\
          data: {\"error\":{\"type\":\"rate_limit_exceeded\",\"message\":\"slow down\"}}\n\n",
    );
    events.extend(dec.finish());
    assert!(is_rate_limited(assert_terminal_error(&events)));
}

fn tool_uses(resp: &ChatResponse) -> Vec<(String, String, Value)> {
    resp.message
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some((id.clone(), name.clone(), input.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn chat_stream_parallel_tool_calls_sharing_index_zero_are_told_apart_by_id() {
    let mut dec = OpenAiChatStreamDecoder::new("ollama".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}}]}}]}\n\n\
          data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"{\\\"y\\\":2}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n\
          data: [DONE]\n\n",
    );
    events.extend(dec.finish());
    let calls = tool_uses(&accumulate(events));
    assert_eq!(
        calls,
        vec![
            ("a".into(), "f".into(), json!({"x": 1})),
            ("b".into(), "g".into(), json!({"y": 2})),
        ]
    );
}

#[test]
fn chat_stream_tool_call_without_an_id_gets_a_synthesized_one() {
    let mut dec = OpenAiChatStreamDecoder::new("compat".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":\"}}]}}]}\n\n\
          data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n\
          data: [DONE]\n\n",
    );
    events.extend(dec.finish());
    let calls = tool_uses(&accumulate(events));
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert!(!calls[0].0.is_empty());
    assert_eq!(calls[0].1, "f");
    assert_eq!(calls[0].2, json!({"x": 1}));
}

#[test]
fn chat_stream_final_event_without_a_blank_line_is_still_decoded() {
    let mut dec = OpenAiChatStreamDecoder::new("proxy".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n\
          data: {\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}",
    );
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    let text: String = resp
        .message
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hi!");
}

#[test]
fn chat_stream_without_finish_reason_is_truncated_not_stopped() {
    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n");
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn chat_stream_with_finish_reason_but_no_done_still_ends() {
    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"finish_reason\":\"length\"}]}\n\n",
    );
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.finish_reason, FinishReason::Length);
}

#[test]
fn anthropic_stream_error_event_is_classified() {
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-opus-4-8".into(),
        None,
        Vec::new(),
    );
    let mut events = dec.push_bytes(
        b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-4-8\",\"usage\":{\"input_tokens\":3}}}\n\n\
          event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":\"slow\"}}\n\n",
    );
    events.extend(dec.finish());
    assert!(is_rate_limited(assert_terminal_error(&events)));
}

#[test]
fn anthropic_stream_without_message_stop_is_truncated() {
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-opus-4-8".into(),
        None,
        Vec::new(),
    );
    let mut events = dec.push_bytes(
        b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-4-8\",\"usage\":{\"input_tokens\":3}}}\n\n\
          event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
    );
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn responses_stream_failed_and_error_events_are_classified() {
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"slow\"}}}\n\n",
    );
    events.extend(dec.finish());
    assert!(is_rate_limited(assert_terminal_error(&events)));

    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"type\":\"error\",\"code\":\"invalid_api_key\",\"message\":\"bad key\",\"param\":null}\n\n",
    );
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::AuthExpired { .. }
    ));
}

#[test]
fn responses_stream_without_terminal_event_is_truncated() {
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hi\"}\n\n",
    );
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn gemini_stream_error_chunk_is_classified_and_truncation_detected() {
    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-flash".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\",\"message\":\"quota\"}}\n\n",
    );
    events.extend(dec.finish());
    let err = assert_terminal_error(&events);
    assert!(
        matches!(
            err,
            LlmError::RateLimited { .. } | LlmError::QuotaExceeded { .. }
        ),
        "{err:?}"
    );

    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-flash".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]}}]}\n\n",
    );
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn gemini_prompt_block_is_content_filtered() {
    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-flash".into(), None, Vec::new());
    let mut events =
        dec.push_bytes(b"data: {\"promptFeedback\":{\"blockReason\":\"PROHIBITED_CONTENT\"}}\n\n");
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::ContentFiltered { .. }
    ));
}

fn bedrock_event(event_type: &str, payload: Value) -> Vec<u8> {
    encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", event_type)],
        payload.to_string().as_bytes(),
    )
}

#[test]
fn bedrock_stream_exception_is_classified_with_no_message_end() {
    let mut wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    wire.extend(encode_event_stream_message(
        &[
            (":message-type", "exception"),
            (":exception-type", "throttlingException"),
        ],
        br#"{"message":"Too many requests"}"#,
    ));
    let mut dec = BedrockConverseStreamDecoder::new(
        "bedrock".into(),
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0".into(),
        None,
        Vec::new(),
    );
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    assert!(is_rate_limited(assert_terminal_error(&events)));

    let mut wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    wire.extend(encode_event_stream_message(
        &[
            (":message-type", "exception"),
            (":exception-type", "validationException"),
        ],
        br#"{"message":"bad input"}"#,
    ));
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::InvalidRequest { .. } | LlmError::ContextOverflow { .. }
    ));
}

#[test]
fn bedrock_stream_with_leftover_bytes_or_no_stop_is_truncated() {
    let mut wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    wire.extend(bedrock_event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"text": "Hi"}}),
    ));
    let stop = bedrock_event("messageStop", json!({"stopReason": "end_turn"}));
    // Half of the final frame arrives, then the connection drops.
    wire.extend_from_slice(&stop[..stop.len() / 2]);
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));

    let wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn bedrock_stream_with_message_stop_but_no_metadata_ends_with_its_reason() {
    let mut wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    wire.extend(bedrock_event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"text": "Hi"}}),
    ));
    wire.extend(bedrock_event(
        "messageStop",
        json!({"stopReason": "model_context_window_exceeded"}),
    ));
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.text(), "Hi");
    assert_eq!(resp.finish_reason, FinishReason::Length);
}

#[test]
fn lmstudio_stream_error_and_truncation() {
    let mut dec = LmStudioStreamDecoder::new("lmstudio".into(), "qwen".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"event: chat.start\ndata: {\"type\":\"chat.start\"}\n\n\
          event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"model_not_found\",\"message\":\"gone\"}}\n\n",
    );
    events.extend(dec.finish());
    assert_terminal_error(&events);

    let mut dec = LmStudioStreamDecoder::new("lmstudio".into(), "qwen".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"event: message.delta\ndata: {\"type\":\"message.delta\",\"content\":\"Hi\"}\n\n",
    );
    events.extend(dec.finish());
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}

#[test]
fn lmstudio_finish_reason_comes_from_the_response() {
    let lm = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let with_reason = json!({
        "model_instance_id": "qwen",
        "output": [{"type": "message", "content": "Hi"}],
        "stats": {"input_tokens": 3, "total_output_tokens": 1, "stop_reason": "maxPredictedTokensReached"}
    });
    let resp = lm
        .parse_chat_response(
            with_reason.to_string().as_bytes(),
            "qwen",
            None,
            1,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Length);

    let without_reason = json!({
        "model_instance_id": "qwen",
        "output": [{"type": "message", "content": "Hi"}],
        "stats": {"input_tokens": 3, "total_output_tokens": 1}
    });
    let resp = lm
        .parse_chat_response(
            without_reason.to_string().as_bytes(),
            "qwen",
            None,
            1,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Unknown);
}

#[test]
fn lmstudio_flattened_history_warns() {
    let lm = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let req = ChatRequest::new(
        "qwen",
        vec![
            Message::user("Hi"),
            Message::assistant("Hello"),
            Message::user("And?"),
        ],
    );
    let (_, warnings) = lm
        .build_chat_request_body(&lenient("qwen"), &req, false)
        .unwrap();
    assert!(
        warnings.iter().any(|w| w.contains("flattened")),
        "{warnings:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// 2–3. Thinking replay and Claude model families
// ---------------------------------------------------------------------------------------------

#[test]
fn anthropic_replays_signed_thinking_with_empty_text() {
    let req = ChatRequest::new(
        "claude-opus-4-8",
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![signed_empty_thinking("anthropic"), ContentBlock::text("A")],
            ),
            Message::user("Q2"),
        ],
    );
    let (body, _, _) = anthropic()
        .build_request_body(&strict("claude-opus-4-8"), &req, false)
        .unwrap();
    assert_eq!(
        body["messages"][1]["content"][0],
        json!({"type": "thinking", "thinking": "", "signature": "sig_omitted"})
    );
}

#[test]
fn bedrock_replays_signed_reasoning_with_empty_text() {
    let model = "us.anthropic.claude-opus-4-8-v1:0";
    let req = ChatRequest::new(
        model,
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![signed_empty_thinking("bedrock"), ContentBlock::text("A")],
            ),
            Message::user("Q2"),
        ],
    );
    let (body, _, _) = bedrock().build_converse_body(&strict(model), &req).unwrap();
    assert_eq!(
        body["messages"][1]["content"][0]["reasoningContent"]["reasoningText"],
        json!({"text": "", "signature": "sig_omitted"})
    );
}

fn anthropic_thinking(model: &str) -> Value {
    let req = ChatRequest::new(model, vec![Message::user("Q")])
        .with_reasoning(reasoning(ReasoningEffort::High));
    let (body, _, _) = anthropic()
        .build_request_body(&strict(model), &req, false)
        .unwrap();
    body["thinking"].clone()
}

#[test]
fn claude_thinking_form_follows_the_model_family() {
    for model in [
        "claude-opus-4-8",
        "claude-opus-4-7-20260115",
        "claude-sonnet-5-5",
        "claude-haiku-5-0",
        "claude-sonnet-4-6",
    ] {
        assert_eq!(anthropic_thinking(model)["type"], "adaptive", "{model}");
    }
    for model in ["claude-haiku-4-5-20251001", "claude-3-7-sonnet-20250219"] {
        let thinking = anthropic_thinking(model);
        assert_eq!(thinking["type"], "enabled", "{model}");
        assert!(
            thinking["budget_tokens"].as_u64().unwrap() >= 1024,
            "{model}"
        );
    }
}

#[test]
fn bedrock_claude_thinking_parses_region_prefixed_ids() {
    let thinking = |model: &str| {
        let req = ChatRequest::new(model, vec![Message::user("Q")])
            .with_reasoning(reasoning(ReasoningEffort::High));
        let (body, _, _) = bedrock().build_converse_body(&strict(model), &req).unwrap();
        body
    };
    let adaptive = thinking("us.anthropic.claude-opus-4-8-v1:0");
    assert_eq!(
        adaptive["additionalModelRequestFields"]["thinking"]["type"],
        "adaptive"
    );
    assert_eq!(adaptive["outputConfig"]["effort"], "high");

    let budget = thinking("us.anthropic.claude-sonnet-4-5-20250929-v1:0");
    assert_eq!(
        budget["additionalModelRequestFields"]["thinking"]["type"],
        "enabled"
    );
    assert!(budget["outputConfig"].is_null());
}

// ---------------------------------------------------------------------------------------------
// 4, 10. Gemini tool ids and thinking
// ---------------------------------------------------------------------------------------------

#[test]
fn gemini_synthesized_tool_ids_are_unique_across_responses() {
    let body = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}}}]},
            "finishReason": "STOP"
        }]
    })
    .to_string();
    let adapter = gemini();
    let first = adapter
        .parse_response("gemini-2.5-flash", body.as_bytes(), None, 1, Vec::new())
        .unwrap();
    let second = adapter
        .parse_response("gemini-2.5-flash", body.as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(first.finish_reason, FinishReason::ToolCalls);
    assert_ne!(first.tool_uses()[0].0, second.tool_uses()[0].0);
}

#[test]
fn gemini_function_response_name_comes_from_the_nearest_earlier_call() {
    let tool_use = |name: &str| {
        Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "call_0".into(),
                name: name.into(),
                input: json!({}),
                provider_item_id: None,
                extra: Default::default(),
            }],
        )
    };
    let req = ChatRequest::new(
        "gemini-2.5-flash",
        vec![
            Message::user("Q"),
            tool_use("alpha"),
            Message::tool_result("call_0", "a"),
            tool_use("beta"),
            Message::tool_result("call_0", "b"),
        ],
    );
    let (body, _) = gemini()
        .build_request_body(&strict("gemini-2.5-flash"), &req)
        .unwrap();
    let names: Vec<&str> = body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|c| c["parts"].as_array().unwrap())
        .filter_map(|p| p["functionResponse"]["name"].as_str())
        .collect();
    assert_eq!(names, ["alpha", "beta"]);
}

#[test]
fn gemini_25_uses_thinking_budget_and_3x_uses_thinking_level() {
    let config = |model: &str| {
        let req = ChatRequest::new(model, vec![Message::user("Q")])
            .with_reasoning(reasoning(ReasoningEffort::Medium));
        let (body, _) = gemini().build_request_body(&lenient(model), &req).unwrap();
        body["generationConfig"]["thinkingConfig"].clone()
    };
    let flash = config("gemini-2.5-flash");
    assert_eq!(flash["thinkingBudget"], 8192);
    assert!(flash.get("thinkingLevel").is_none());

    let three = config("gemini-3-flash-preview");
    assert!(three.get("thinkingLevel").is_some());
    assert!(three.get("thinkingBudget").is_none());
}

#[test]
fn gemini_does_not_send_other_providers_reasoning() {
    let req = ChatRequest::new(
        "gemini-2.5-flash",
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.text = Some("private chain".into());
                        block.signature = Some(OpaqueToken::new("anthropic", "sig_a"));
                        block
                    }),
                    ContentBlock::text("A"),
                ],
            ),
        ],
    );
    let (body, _) = gemini()
        .build_request_body(&strict("gemini-2.5-flash"), &req)
        .unwrap();
    let text = body["contents"].to_string();
    assert!(!text.contains("private chain"), "{text}");
    assert!(!text.contains("sig_a"), "{text}");
}

#[test]
fn gemini_safety_and_malformed_finish_reasons() {
    let parse = |reason: &str| {
        let body = json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "x"}]},
                "finishReason": reason
            }]
        })
        .to_string();
        gemini()
            .parse_response("gemini-2.5-flash", body.as_bytes(), None, 1, Vec::new())
            .unwrap()
            .finish_reason
    };
    for reason in ["BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"] {
        assert_eq!(parse(reason), FinishReason::ContentFilter, "{reason}");
    }
    assert_eq!(parse("MALFORMED_FUNCTION_CALL"), FinishReason::Error);
}

// ---------------------------------------------------------------------------------------------
// 5–6. Usage, cost and finish reasons
// ---------------------------------------------------------------------------------------------

#[test]
fn anthropic_usage_splits_cache_ttls_and_reads_thinking_tokens() {
    let usage = protocols::parse_usage(
        WireProtocol::AnthropicMessages,
        &json!({"usage": {
            "input_tokens": 10,
            "output_tokens": 90,
            "cache_creation_input_tokens": 300,
            "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
            "output_tokens_details": {"thinking_tokens": 50}
        }}),
    )
    .unwrap();
    assert_eq!(usage.cache_write_tokens, Some(300));
    assert_eq!(usage.cache_write_5m_tokens, Some(100));
    assert_eq!(usage.cache_write_1h_tokens, Some(200));
    assert_eq!(usage.reasoning_tokens, Some(50));
}

#[test]
fn bedrock_usage_reads_cache_details() {
    let usage = protocols::parse_usage(
        WireProtocol::BedrockConverse,
        &json!({"usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "cacheWriteInputTokens": 300,
            "cacheDetails": [{"inputTokens": 100, "ttl": "5m"}, {"inputTokens": 200, "ttl": "1h"}]
        }}),
    )
    .unwrap();
    assert_eq!(usage.cache_write_tokens, Some(300));
    assert_eq!(usage.cache_write_5m_tokens, Some(100));
    assert_eq!(usage.cache_write_1h_tokens, Some(200));
}

#[test]
fn public_parse_usage_dispatches_by_protocol() {
    let gemini = protocols::parse_usage(
        WireProtocol::GeminiGenerate,
        &json!({"usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}}),
    )
    .unwrap();
    assert_eq!((gemini.input_tokens, gemini.output_tokens), (7, 3));

    let responses = protocols::parse_usage(
        WireProtocol::OpenResponses,
        &json!({"response": {"usage": {"input_tokens": 4, "output_tokens": 2}}}),
    )
    .unwrap();
    assert_eq!((responses.input_tokens, responses.output_tokens), (4, 2));

    let anthropic = protocols::parse_usage(
        WireProtocol::AnthropicMessages,
        &json!({"message": {"usage": {"input_tokens": 5, "output_tokens": 1}}}),
    )
    .unwrap();
    assert_eq!(anthropic.input_tokens, 5);

    assert!(protocols::parse_usage(WireProtocol::Custom, &json!({"usage": {}})).is_none());
    assert!(protocols::parse_usage(WireProtocol::OpenAiChat, &json!({})).is_none());
}

#[test]
fn context_window_exceeded_maps_to_length() {
    let body = json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-8",
        "content": [{"type": "text", "text": "partial"}],
        "stop_reason": "model_context_window_exceeded",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
    .to_string();
    let resp = anthropic()
        .parse_response(body.as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Length);

    let body = json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "partial"}]}},
        "stopReason": "model_context_window_exceeded",
        "usage": {"inputTokens": 1, "outputTokens": 1}
    })
    .to_string();
    let resp = bedrock()
        .parse_converse_response("m", body.as_bytes(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Length);
}

// ---------------------------------------------------------------------------------------------
// 7, 12, 13. OpenAI Chat requests
// ---------------------------------------------------------------------------------------------

#[test]
fn chat_tool_results_precede_the_turns_own_text() {
    let req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![
                ContentBlock::ToolResult {
                    extra: Default::default(),
                    tool_use_id: "call_1".into(),
                    is_error: false,
                    content: vec![ToolResultContent::Text { text: "42".into() }],
                    cache_control: None,
                },
                ContentBlock::text("and now?"),
            ],
        )],
    );
    let (body, _) = chat()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "tool");
    assert_eq!(messages[1]["role"], "user");
}

#[test]
fn chat_and_responses_replay_unparseable_tool_arguments_verbatim() {
    // The accumulator keeps arguments that were cut off mid-JSON as `Value::String`; they must go
    // back as the same text, not JSON-encoded a second time.
    let truncated = r#"{"city":"Par"#;
    let req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "call_1".into(),
                name: "weather".into(),
                input: Value::String(truncated.into()),
                provider_item_id: None,
                extra: Default::default(),
            }],
        )],
    );
    let (body, _) = chat()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    assert_eq!(
        body["messages"][0]["tool_calls"][0]["function"]["arguments"],
        truncated
    );
    let (body, _) = responses()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    let call = body["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap();
    assert_eq!(call["arguments"], truncated);
}

#[test]
fn chat_encodes_pdf_audio_and_image_detail() {
    let image = ContentBlock::Media {
        extra: Default::default(),
        kind: MediaKind::Image,
        source: MediaSource::Url {
            url: "https://example.com/a.png".into(),
            mime_type: None,
        },
        detail: Some("low".into()),
        cache_control: None,
    };
    let req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![
                media(MediaKind::Document, "application/pdf"),
                media(MediaKind::Audio, "audio/wav"),
                image,
            ],
        )],
    );
    let (body, _) = chat()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    let parts = &body["messages"][0]["content"];
    assert_eq!(parts[0]["type"], "file");
    assert!(
        parts[0]["file"]["file_data"]
            .as_str()
            .unwrap()
            .starts_with("data:application/pdf;base64,")
    );
    assert!(parts[0]["file"]["filename"].is_string());
    assert_eq!(parts[1]["type"], "input_audio");
    assert_eq!(parts[1]["input_audio"]["format"], "wav");
    assert_eq!(parts[2]["image_url"]["detail"], "low");
}

#[test]
fn chat_rejects_video_and_tool_result_media_when_strict() {
    let video = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![media(MediaKind::Video, "video/mp4")],
        )],
    );
    assert!(matches!(
        chat().build_request_body(&strict("gpt-5.4"), &video, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (_, warnings) = chat()
        .build_request_body(&lenient("gpt-5.4"), &video, false)
        .unwrap();
    assert!(!warnings.is_empty());

    let tool_media = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                extra: Default::default(),
                tool_use_id: "call_1".into(),
                is_error: false,
                content: vec![ToolResultContent::Media {
                    extra: Default::default(),
                    kind: MediaKind::Image,
                    source: MediaSource::Bytes {
                        mime_type: "image/png".into(),
                        data: Bytes::from_static(b"png"),
                    },
                }],
                cache_control: None,
            }],
        )],
    );
    assert!(matches!(
        chat().build_request_body(&strict("gpt-5.4"), &tool_media, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
}

#[test]
fn chat_max_tokens_field_is_configurable() {
    let req = ChatRequest::new("m", vec![Message::user("Q")]).with_max_output_tokens(64);
    let (body, _) = chat()
        .build_request_body(&strict("m"), &req, false)
        .unwrap();
    assert_eq!(body["max_completion_tokens"], 64);
    assert!(body.get("max_tokens").is_none());

    let (body, _) = chat()
        .with_max_tokens_field(MaxTokensField::MaxTokens)
        .build_request_body(&strict("m"), &req, false)
        .unwrap();
    assert_eq!(body["max_tokens"], 64);
    assert!(body.get("max_completion_tokens").is_none());
}

// ---------------------------------------------------------------------------------------------
// 8–9, 15. Responses replay, compaction, refusals and logprobs
// ---------------------------------------------------------------------------------------------

#[test]
fn responses_replays_reasoning_with_id_and_empty_summary() {
    let req = ChatRequest::new(
        "gpt-5.4",
        vec![
            Message::user("Q"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning({
                        let mut block = ReasoningBlock::default();
                        block.signature =
                            Some(OpaqueToken::new("open_responses", "enc_1").with_item_id("rs_1"));
                        block
                    }),
                    ContentBlock::text("A"),
                ],
            ),
        ],
    );
    let (body, _) = responses()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    let item = body["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "reasoning")
        .unwrap();
    assert_eq!(item["id"], "rs_1");
    assert_eq!(item["summary"], json!([]));
    assert_eq!(item["encrypted_content"], "enc_1");
}

#[test]
fn responses_tool_result_media_uses_a_content_array() {
    let req = ChatRequest::new(
        "gpt-5.4",
        vec![Message::new(
            Role::User,
            vec![ContentBlock::ToolResult {
                extra: Default::default(),
                tool_use_id: "call_1".into(),
                is_error: false,
                content: vec![
                    ToolResultContent::Text {
                        text: "see image".into(),
                    },
                    ToolResultContent::Media {
                        extra: Default::default(),
                        kind: MediaKind::Image,
                        source: MediaSource::Bytes {
                            mime_type: "image/png".into(),
                            data: Bytes::from_static(b"png"),
                        },
                    },
                ],
                cache_control: None,
            }],
        )],
    );
    let (body, _) = responses()
        .build_request_body(&strict("gpt-5.4"), &req, false)
        .unwrap();
    let output = &body["input"][0]["output"];
    assert_eq!(output[0]["type"], "input_text");
    assert_eq!(output[1]["type"], "input_image");
}

#[test]
fn responses_stream_carries_reasoning_id_compaction_and_logprobs() {
    let frames = [
        json!({"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.4"}}),
        json!({"type": "response.output_item.done", "output_index": 0,
               "item": {"type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": "enc_9"}}),
        json!({"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "ab",
               "logprobs": [{"token": "a", "logprob": -0.1, "top_logprobs": []},
                            {"token": "b", "logprob": -0.2, "top_logprobs": []}]}),
        json!({"type": "response.output_item.done", "output_index": 2,
               "item": {"type": "compaction", "id": "cmp_1", "encrypted_content": "enc_c"}}),
        json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed",
               "usage": {"input_tokens": 1, "output_tokens": 2}}}),
    ];
    let wire: String = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(wire.as_bytes());
    events.extend(dec.finish());
    let resp = accumulate(events);

    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.text(), "ab");
    assert_eq!(resp.logprobs.len(), 2);
    let sig = resp.reasoning_blocks()[0].signature.clone().unwrap();
    assert_eq!(sig.item_id.as_deref(), Some("rs_9"));
    assert!(resp.message.content.iter().any(|b| matches!(
        b,
        ContentBlock::Compaction { token } if token.item_id.as_deref() == Some("cmp_1")
            || token.value == "enc_c"
    )));
}

fn responses_tool_calls(frames: &[Value]) -> Vec<(String, String, Value)> {
    let wire: String = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
    let mut dec = OpenResponsesStreamDecoder::new("local".into(), "m".into(), None, Vec::new());
    let mut events = dec.push_bytes(wire.as_bytes());
    events.extend(dec.finish());
    tool_uses(&accumulate(events))
}

#[test]
fn responses_function_call_arguments_fall_back_to_the_done_item() {
    let added = json!({"type": "response.output_item.added", "output_index": 0,
        "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": ""}});
    let done = json!({"type": "response.output_item.done", "output_index": 0,
        "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f",
                 "arguments": "{\"x\":1}"}});
    let completed = json!({"type": "response.completed",
        "response": {"id": "r", "status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1}}});

    // No deltas: the done item supplies the arguments.
    let calls = responses_tool_calls(&[added.clone(), done.clone(), completed.clone()]);
    assert_eq!(calls, vec![("call_1".into(), "f".into(), json!({"x": 1}))]);

    // With deltas, the done item's copy is not appended a second time.
    let delta = json!({"type": "response.function_call_arguments.delta", "output_index": 0,
        "item_id": "fc_1", "delta": "{\"x\":1}"});
    let calls = responses_tool_calls(&[added, delta, done, completed]);
    assert_eq!(calls, vec![("call_1".into(), "f".into(), json!({"x": 1}))]);
}

#[test]
fn refusals_keep_their_text_and_finish_as_refusal() {
    let body = json!({
        "id": "chatcmpl_1",
        "model": "gpt-5.4",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": null, "refusal": "I can't help."}}]
    })
    .to_string();
    let resp = chat()
        .parse_response(body.as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.text(), "I can't help.");
    assert_eq!(resp.finish_reason, FinishReason::Refusal);
    assert_eq!(resp.meta.stop_details.as_ref().unwrap()["type"], "refusal");

    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(
        b"data: {\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n\n\
          data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
          data: [DONE]\n\n",
    );
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.text(), "No.");
    assert_eq!(resp.finish_reason, FinishReason::Refusal);
    assert_eq!(resp.meta.stop_details.as_ref().unwrap()["type"], "refusal");

    let body = json!({
        "id": "resp_1",
        "model": "gpt-5.4",
        "status": "completed",
        "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "Declined."}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
    .to_string();
    let resp = responses()
        .parse_response(body.as_bytes(), None, 1, Vec::new())
        .unwrap();
    assert_eq!(resp.text(), "Declined.");
    assert_eq!(resp.finish_reason, FinishReason::Refusal);
    assert_eq!(resp.meta.stop_details.as_ref().unwrap()["type"], "refusal");

    let wire = [
        json!({"type": "response.refusal.delta", "output_index": 0, "content_index": 0, "delta": "Declined."}),
        json!({"type": "response.completed", "response": {"status": "completed",
               "usage": {"input_tokens": 1, "output_tokens": 1}}}),
    ]
    .iter()
    .map(|f| format!("data: {f}\n\n"))
    .collect::<String>();
    let mut dec =
        OpenResponsesStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(wire.as_bytes());
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.text(), "Declined.");
    assert_eq!(resp.finish_reason, FinishReason::Refusal);
    assert_eq!(resp.meta.stop_details.as_ref().unwrap()["type"], "refusal");
}

#[test]
fn chat_stream_keeps_every_logprob_in_a_chunk() {
    let chunk = json!({"choices": [{"delta": {"content": "ab"}, "logprobs": {"content": [
        {"token": "a", "logprob": -0.1, "bytes": [97], "top_logprobs": [{"token": "a", "logprob": -0.1, "bytes": [97]}]},
        {"token": "b", "logprob": -0.2, "bytes": [98], "top_logprobs": []}
    ]}}]});
    let wire = format!(
        "data: {chunk}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    );
    let mut dec = OpenAiChatStreamDecoder::new("openai".into(), "gpt-5.4".into(), None, Vec::new());
    let mut events = dec.push_bytes(wire.as_bytes());
    events.extend(dec.finish());
    let resp = accumulate(events);
    assert_eq!(resp.text(), "ab");
    let tokens: Vec<&str> = resp.logprobs.iter().map(|l| l.token.as_str()).collect();
    assert_eq!(tokens, ["a", "b"]);
    assert_eq!(resp.logprobs[0].top_logprobs[0].bytes, Some(vec![97]));
}

// ---------------------------------------------------------------------------------------------
// 11. Model path segments
// ---------------------------------------------------------------------------------------------

#[test]
fn gemini_and_vertex_reject_path_traversal_and_encode_model_ids() {
    for bad in [
        "gemini-embedding-001/../../files",
        "gemini-embedding-001?alt=media",
        "gemini-embedding-001#x",
        "..",
    ] {
        let req = EmbeddingRequest::new(bad, vec!["x".into()]);
        assert!(
            gemini().build_embed_request_body(&req).is_err(),
            "{bad} must be rejected"
        );
    }
    let (path, _) = gemini()
        .build_embed_request_body(&EmbeddingRequest::new("my model", vec!["x".into()]))
        .unwrap();
    assert!(path.contains("my%20model"), "{path}");

    let vertex = VertexAdapter::new(
        "vertex",
        "proj",
        "us-central1",
        transport(),
        bearer("us-central1-aiplatform.googleapis.com"),
    );
    let req = EmbeddingRequest::new("text-embedding-005/../../x", vec!["x".into()]);
    assert!(vertex.build_embed_requests(&req).is_err());
}

// ---------------------------------------------------------------------------------------------
// 12. Anthropic and Bedrock media
// ---------------------------------------------------------------------------------------------

#[test]
fn anthropic_sends_file_id_images_and_rejects_audio() {
    let req = ChatRequest::new(
        "claude-opus-4-8",
        vec![Message::new(
            Role::User,
            vec![ContentBlock::Media {
                extra: Default::default(),
                kind: MediaKind::Image,
                source: MediaSource::ProviderFileRef {
                    provider: "anthropic".into(),
                    file_id: "file_1".into(),
                    mime_type: Some("image/png".into()),
                },
                detail: None,
                cache_control: None,
            }],
        )],
    );
    let (body, _, _) = anthropic()
        .build_request_body(&strict("claude-opus-4-8"), &req, false)
        .unwrap();
    assert_eq!(
        body["messages"][0]["content"][0],
        json!({"type": "image", "source": {"type": "file", "file_id": "file_1"}})
    );

    let audio = ChatRequest::new(
        "claude-opus-4-8",
        vec![Message::new(
            Role::User,
            vec![media(MediaKind::Audio, "audio/wav")],
        )],
    );
    assert!(matches!(
        anthropic().build_request_body(&strict("claude-opus-4-8"), &audio, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
}

#[test]
fn bedrock_documents_audio_and_tool_choice_none() {
    let model = "us.anthropic.claude-sonnet-4-5-20250929-v1:0";
    let req = ChatRequest::new(
        model,
        vec![Message::new(
            Role::User,
            vec![
                media(MediaKind::Document, "text/markdown"),
                media(MediaKind::Document, "text/markdown"),
                media(MediaKind::Audio, "audio/mpeg"),
                ContentBlock::text("Summarize"),
            ],
        )],
    );
    let (body, _, _) = bedrock().build_converse_body(&strict(model), &req).unwrap();
    let content = &body["messages"][0]["content"];
    assert_eq!(content[0]["document"]["format"], "md");
    assert_ne!(
        content[0]["document"]["name"],
        content[1]["document"]["name"]
    );
    assert_eq!(content[2]["audio"]["format"], "mp3");

    let tool = ToolDefinition::new("lookup", json!({"type": "object"}));
    let none = ChatRequest::new(model, vec![Message::user("Q")])
        .with_tools(vec![tool])
        .with_tool_choice(ToolChoice::None);
    let (body, _, _) = bedrock()
        .build_converse_body(&strict(model), &none)
        .unwrap();
    assert!(body.get("toolConfig").is_none(), "{body}");
}

// ---------------------------------------------------------------------------------------------
// 14. SSE parser
// ---------------------------------------------------------------------------------------------

#[test]
fn sse_accepts_bare_cr_line_endings() {
    let mut p = SseParser::new();
    let frames = p.push_bytes(b"data: a\r\rdata: b\r\r").unwrap();
    let data: Vec<&str> = frames.iter().map(|f| f.data.as_str()).collect();
    assert_eq!(data, ["a", "b"]);
}

#[test]
fn sse_crlf_split_across_chunks_is_one_line_break() {
    let mut p = SseParser::new();
    assert!(p.push_bytes(b"data: a\r").unwrap().is_empty());
    let frames = p.push_bytes(b"\ndata: b\r\n\r\n").unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].data, "a\nb");
}

#[test]
fn sse_event_without_data_is_not_dispatched() {
    let mut p = SseParser::new();
    let frames = p
        .push_bytes(b"event: ping\n\nevent: message\ndata: x\n\n")
        .unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].event.as_deref(), Some("message"));
}

#[test]
fn sse_oversize_event_is_an_error() {
    let mut p = SseParser::new().with_max_buffer_bytes(1024);
    let line = format!("data: {}", "x".repeat(600));
    // Two data lines of one event: each line fits, the event does not.
    let input = format!("{line}\n{line}\n");
    assert_eq!(
        p.push_bytes(input.as_bytes()),
        Err(SseEventTooLarge { limit: 1024 })
    );

    let mut p = SseParser::new().with_max_buffer_bytes(1024);
    let unterminated = "x".repeat(2048);
    assert!(p.push_bytes(unterminated.as_bytes()).is_err());
}

#[test]
fn sse_finish_discards_an_unterminated_event() {
    let mut p = SseParser::new();
    assert!(p.push_bytes(b"data: partial").unwrap().is_empty());
    assert!(p.finish());
    assert!(!p.finish());
    let frames = p.push_bytes(b"data: next\n\n").unwrap();
    assert_eq!(frames[0].data, "next");
}

#[test]
fn audit_chat_decoder_error_is_terminal() {
    let data = b"data: {\n\ndata: [DONE]\n\n";
    for split in 0..=data.len() {
        let mut dec = OpenAiChatStreamDecoder::new("ep".into(), "test".into(), None, Vec::new());
        let mut events = dec.push_bytes(&data[..split]);
        events.extend(dec.push_bytes(&data[split..]));
        events.extend(dec.finish());
        assert_terminal_error(&events);
    }
}

#[test]
fn audit_reject_malformed_embedding() {
    let payload = br#"{"data":[{"index":0,"embedding":[0.2,"bad",0.4]}]}"#;
    assert!(chat().parse_embeddings_response(payload, None, 0).is_err());
}

#[test]
fn reject_embedding_holes_and_inconsistent_dimensions() {
    for rows in [
        json!([]),
        json!([{"index":0,"embedding":[]}]),
        json!([{"index":1,"embedding":[1]}]),
        json!([{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]),
        json!([{"index":0,"embedding":[1]},{"index":1,"embedding":[2,3]}]),
        json!([{"index":0,"embedding":[1e99]}]),
    ] {
        let bytes = serde_json::to_vec(&json!({"data":rows})).unwrap();
        assert!(chat().parse_embeddings_response(&bytes, None, 0).is_err());
    }
}

/// Every chat encoder refuses hosted tools it cannot map under `Strict` and drops them with a
/// warning otherwise, so none is ignored silently.
#[test]
fn builtin_tools_fail_strict_and_warn_when_dropped() {
    let req = |model: &str| {
        ChatRequest::new(model, vec![Message::user("Q")])
            .with_builtin_tool(connectllm_core::BuiltinTool::web_search())
    };
    let lm = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    type Encode = Box<dyn Fn(&CallContext, &ChatRequest) -> Result<Vec<String>, LlmError>>;
    let encoders: Vec<(&str, Encode)> = vec![
        (
            "gpt-5.4",
            Box::new(|c, r| chat().build_request_body(c, r, false).map(|b| b.1)),
        ),
        (
            "anthropic.claude-opus-4-7",
            Box::new(|c, r| bedrock().build_converse_body(c, r).map(|b| b.2)),
        ),
        (
            "qwen3:8b",
            Box::new(move |c, r| lm.build_chat_request_body(c, r, false).map(|b| b.1)),
        ),
    ];
    for (model, encode) in &encoders {
        let err = encode(&strict(model), &req(model)).unwrap_err();
        assert!(
            matches!(&err, LlmError::UnsupportedCapability { capability, .. }
                if capability.contains("web_search")),
            "{model}: {err:?}"
        );
        let warnings = encode(&lenient(model), &req(model)).unwrap();
        assert!(
            warnings.iter().any(|w| w.contains("web_search")),
            "{model}: {warnings:?}"
        );
    }
}

/// An opaque block is replayed verbatim to the protocol that produced it and dropped with a
/// warning everywhere else.
#[test]
fn opaque_blocks_replay_only_to_their_own_protocol() {
    let item = json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                      "input": {"query": "rust"}});
    let req = |model: &str, provider: &str| {
        ChatRequest::new(
            model,
            vec![
                Message::user("Q"),
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::opaque(provider, item.clone()),
                        ContentBlock::text("A"),
                    ],
                ),
                Message::user("Q2"),
            ],
        )
    };
    let model = "claude-opus-4-8";
    let (body, _, warnings) = anthropic()
        .build_request_body(&strict(model), &req(model, "anthropic"), false)
        .unwrap();
    assert_eq!(body["messages"][1]["content"][0], item);
    assert!(warnings.is_empty(), "{warnings:?}");

    let (body, _, warnings) = anthropic()
        .build_request_body(&strict(model), &req(model, "open_responses"), false)
        .unwrap();
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type": "text", "text": "A"}])
    );
    assert!(
        warnings.iter().any(|w| w.contains("opaque")),
        "{warnings:?}"
    );

    let call = json!({"type": "mcp_approval_request", "id": "mcpr_1", "name": "lookup",
                      "server_label": "docs", "arguments": "{}"});
    let mut replay = req("gpt-5.4", "open_responses");
    replay.messages[1].content[0] = ContentBlock::opaque("open_responses", call.clone());
    let (body, warnings) = responses()
        .build_request_body(&strict("gpt-5.4"), &replay, false)
        .unwrap();
    assert!(body["input"].as_array().unwrap().contains(&call), "{body}");
    assert!(warnings.is_empty(), "{warnings:?}");

    let (body, warnings) = chat()
        .build_request_body(&strict("gpt-5.4"), &replay, false)
        .unwrap();
    assert!(!body.to_string().contains("mcpr_1"));
    assert!(
        warnings.iter().any(|w| w.contains("opaque")),
        "{warnings:?}"
    );

    let (body, warnings) = gemini()
        .build_request_body(
            &strict("gemini-3.8-flash"),
            &req("gemini-3.8-flash", "anthropic"),
        )
        .unwrap();
    assert!(!body.to_string().contains("srvtoolu_1"));
    assert!(
        warnings.iter().any(|w| w.contains("opaque")),
        "{warnings:?}"
    );
}

#[test]
fn minimal_effort_maps_to_each_providers_least_reasoning() {
    let req = |model: &str| {
        ChatRequest::new(model, vec![Message::user("Q")])
            .with_reasoning(reasoning(ReasoningEffort::Minimal))
    };
    let (body, _) = responses()
        .build_request_body(&strict("gpt-5.4"), &req("gpt-5.4"), false)
        .unwrap();
    assert_eq!(body["reasoning"]["effort"], "minimal");
    let (body, _, _) = anthropic()
        .build_request_body(&strict("claude-opus-4-8"), &req("claude-opus-4-8"), false)
        .unwrap();
    assert_eq!(body["output_config"]["effort"], "low", "{body}");
    let (body, _) = gemini()
        .build_request_body(&lenient("gemini-4-carbon"), &req("gemini-4-carbon"))
        .unwrap();
    assert_eq!(
        body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "LOW"
    );
}

fn seen_usage(err: &LlmError) -> Option<&connectllm_core::Usage> {
    err.provenance().and_then(|p| p.usage.as_ref())
}

#[test]
fn a_stream_cut_off_after_message_start_reports_the_usage_already_seen() {
    let start = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":120,\"output_tokens\":3}}}\n\n";
    let delta = b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";

    // The server closes the stream cleanly before `message_stop`.
    let mut dec = AnthropicStreamDecoder::new("a".into(), "claude".into(), None, Vec::new());
    let mut events = dec.push_bytes(start);
    events.extend(dec.push_bytes(delta));
    events.extend(dec.finish());
    let err = assert_terminal_error(&events);
    let usage = seen_usage(err).expect("usage from message_start");
    assert_eq!((usage.input_tokens, usage.output_tokens), (120, 3));

    // The connection drops: the transport's error carries the same usage.
    let mut dec = AnthropicStreamDecoder::new("a".into(), "claude".into(), None, Vec::new());
    dec.push_bytes(start);
    let err = dec.interrupted(LlmError::transient("connection reset"));
    assert_eq!(seen_usage(&err).map(|u| u.input_tokens), Some(120));

    // Nothing was seen yet, so there is no usage to report.
    let dec = AnthropicStreamDecoder::new("a".into(), "claude".into(), None, Vec::new());
    assert!(seen_usage(&dec.interrupted(LlmError::transient("reset"))).is_none());
}

#[test]
fn a_gemini_stream_cut_off_reports_the_usage_of_its_last_chunk() {
    let chunk = b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]}}],\"usageMetadata\":{\"promptTokenCount\":40,\"candidatesTokenCount\":2}}\n\n";
    let mut dec =
        GeminiStreamDecoder::new("gemini".into(), "gemini-2.5-flash".into(), None, Vec::new());
    let mut events = dec.push_bytes(chunk);
    events.extend(dec.finish());
    let err = assert_terminal_error(&events);
    let usage = seen_usage(err).expect("usage from the chunk");
    assert_eq!((usage.input_tokens, usage.output_tokens), (40, 2));
}

fn text_of(events: &Events) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            Ok(StreamEvent::TextDelta { text, .. }) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn sse_parser_returns_the_frames_completed_before_an_oversize_event() {
    let mut p = SseParser::new().with_max_buffer_bytes(1024);
    let input = format!("data: one\n\ndata: two\n\ndata: {}", "x".repeat(2048));
    let (frames, err) = p.push_bytes_partial(input.as_bytes());
    assert_eq!(
        frames.iter().map(|f| f.data.as_str()).collect::<Vec<_>>(),
        ["one", "two"]
    );
    assert_eq!(err, Some(SseEventTooLarge { limit: 1024 }));
    // The strict form still reports only the error.
    let mut p = SseParser::new().with_max_buffer_bytes(1024);
    assert!(p.push_bytes(input.as_bytes()).is_err());
}

#[test]
fn a_decoder_error_keeps_the_events_parsed_from_the_same_chunk() {
    // Complete text events, then an event past the 16 MiB limit, in one network chunk.
    let mut chunk = Vec::new();
    chunk.extend_from_slice(
        b"data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
    );
    chunk.extend_from_slice(b"data: ");
    chunk.resize(chunk.len() + 17 * 1024 * 1024, b'x');
    let mut dec = OpenAiChatStreamDecoder::new("ep".into(), "test".into(), None, Vec::new());
    let events = dec.push_bytes(&chunk);
    assert_eq!(text_of(&events), "Hello");
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));

    // A corrupt EventStream frame after good ones in the same chunk.
    let mut wire = bedrock_event("messageStart", json!({"role": "assistant"}));
    wire.extend(bedrock_event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"text": "Hi"}}),
    ));
    let mut bad = bedrock_event("messageStop", json!({"stopReason": "end_turn"}));
    *bad.last_mut().unwrap() ^= 0xFF;
    wire.extend(bad);
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), "m".into(), None, Vec::new());
    let events = dec.push_bytes(&wire);
    assert_eq!(text_of(&events), "Hi");
    assert!(matches!(
        assert_terminal_error(&events),
        LlmError::Transient { .. }
    ));
}
