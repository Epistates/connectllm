//! Bedrock InvokeModel for Claude: the Messages body with Bedrock's envelope, in-place system
//! messages, tool changes and block binding, and the base64-wrapped event stream.

use super::common::{MockResp, spawn_mock_server};
use crate::Client;
use crate::auth::NoAuthSigner;
use crate::protocols::bedrock::encode_event_stream_message;
use crate::protocols::bedrock_invoke::BedrockInvokeStreamDecoder;
use crate::protocols::{BedrockConverseAdapter, BedrockInvokeAdapter};
use crate::transport::{HttpTransport, TransportConfig};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use connectllm_core::{
    CallContext, ChatModel, ChatRequest, ContentBlock, FinishReason, LlmError, Message,
    PrefixMismatchBehavior, ReasoningConfig, StreamEvent, ToolDefinition, WireProtocol,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

const MODEL: &str = "us.anthropic.claude-opus-5-5-v1:0";

fn adapter(url: &str) -> BedrockInvokeAdapter {
    let converse = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        HttpTransport::new(TransportConfig::default()).unwrap(),
        Arc::new(NoAuthSigner::localhost()),
    )
    .with_base_urls(url, url);
    BedrockInvokeAdapter::new(Arc::new(converse))
}

fn weather() -> ToolDefinition {
    ToolDefinition::new(
        "get_weather",
        json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    )
}

/// A conversation that needs what only InvokeModel carries: a tool change and a reminder in
/// place, and block binding.
fn request() -> ChatRequest {
    ChatRequest::new(
        MODEL,
        vec![
            Message::system("You are terse."),
            Message::user("hi"),
            Message::assistant("hello"),
            Message::user("what is the weather?"),
            Message::system_tool_changes(vec![ContentBlock::add_tool(weather())]),
            Message::system_reminder("answer in one line"),
        ],
    )
    .with_reasoning(
        ReasoningConfig::default().with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock),
    )
}

fn strict() -> CallContext {
    CallContext::pinned("bedrock", MODEL)
}

#[test]
fn the_body_is_a_messages_body_with_bedrocks_envelope() {
    let (body, _, _) = adapter("http://127.0.0.1:1")
        .build_invoke_body(&strict(), &request())
        .unwrap();
    // The model is in the URL and streaming is a different operation.
    assert!(body.get("model").is_none());
    assert!(body.get("stream").is_none());
    assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
    let betas: Vec<&str> = body["anthropic_beta"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_str().unwrap())
        .collect();
    for beta in [
        "thinking-binding-controls-2026-08-01",
        "mid-conversation-system-clear-at-2026-08-21",
        "inline-tools-2026-09-15",
    ] {
        assert!(betas.contains(&beta), "{beta} missing from {betas:?}");
    }
    assert_eq!(
        body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
    // The system prompt stays at the top; the rest sits in place, in order.
    assert!(body["system"].to_string().contains("You are terse."));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 5);
    assert_eq!(messages[3]["role"], "system");
    assert!(messages[3].to_string().contains("tool_addition"));
    assert_eq!(messages[4]["role"], "system");
    assert_eq!(messages[4]["clear_at"], "next_user_message");
    // The tool list is not touched: it would change the prefix the thinking is bound to.
    assert!(body.get("tools").is_none());
}

#[test]
fn a_request_without_betas_has_no_beta_field_and_configured_betas_are_sent() {
    let plain = ChatRequest::new(MODEL, vec![Message::user("hi")]);
    let (body, _, _) = adapter("http://127.0.0.1:1")
        .build_invoke_body(&strict(), &plain)
        .unwrap();
    assert!(body.get("anthropic_beta").is_none());
    let (body, _, _) = adapter("http://127.0.0.1:1")
        .with_beta_headers(vec!["extra-beta-1".into()])
        .build_invoke_body(&strict(), &plain)
        .unwrap();
    assert_eq!(body["anthropic_beta"], json!(["extra-beta-1"]));
}

#[test]
fn a_misplaced_in_place_message_is_refused_before_sending() {
    let req = ChatRequest::new(
        MODEL,
        vec![
            Message::user("a"),
            Message::assistant("b"),
            Message::system_in_place("s"),
            Message::user("c"),
        ],
    );
    let err = adapter("http://127.0.0.1:1")
        .build_invoke_body(&strict(), &req)
        .unwrap_err();
    assert!(
        matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("messages[2]")),
        "{err:?}"
    );
}

#[test]
fn capabilities_report_in_place_system_messages_and_preserved_thinking() {
    let adapter = adapter("http://127.0.0.1:1");
    let caps = adapter.capabilities(MODEL).unwrap();
    assert!(caps.mid_conversation_system && caps.preserved_thinking);
    let caps = adapter
        .capabilities("us.anthropic.claude-sonnet-4-5-20250929-v1:0")
        .unwrap();
    assert!(!caps.mid_conversation_system && !caps.preserved_thinking);
    // Converse on the same model takes none in place.
    let converse = adapter.converse().capabilities(MODEL).unwrap();
    assert!(!converse.mid_conversation_system);
}

#[tokio::test]
async fn a_unary_call_posts_to_invoke_and_parses_the_messages_response() {
    let (url, captured) = spawn_mock_server(|_| {
        MockResp::json(
            200,
            json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [
                    {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
                    {"type": "text", "text": "Sunny."}
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3}
            }),
        )
    });
    let mut req = request();
    req.messages.truncate(4);
    let resp = adapter(&url).chat(&strict(), req).await.unwrap();
    assert_eq!(resp.finish_reason, FinishReason::Stop);
    assert_eq!(resp.usage.input_tokens, 12);
    assert_eq!(resp.meta.resolved_protocol, "bedrock_invoke");
    assert!(resp.text().contains("Sunny."));

    let sent = captured.lock().unwrap();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method, "POST");
    assert_eq!(
        sent[0].target,
        "/model/us.anthropic.claude-opus-5-5-v1%3A0/invoke"
    );
    let body = sent[0].json();
    assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
    assert!(body.get("model").is_none());
}

fn chunk(event: Value) -> Vec<u8> {
    encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", "chunk")],
        json!({"bytes": STANDARD.encode(event.to_string())})
            .to_string()
            .as_bytes(),
    )
}

fn events() -> Vec<Value> {
    vec![
        json!({"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": [],
            "usage": {"input_tokens": 9, "output_tokens": 0}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Sun"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ny."}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}),
        json!({"type": "message_stop"}),
    ]
}

fn decode(wire: &[u8], split: usize) -> Vec<Result<StreamEvent, LlmError>> {
    let mut dec =
        BedrockInvokeStreamDecoder::new("bedrock".into(), MODEL.into(), None, vec![], None);
    let mut out = Vec::new();
    for part in wire.chunks(split) {
        out.extend(dec.push_bytes(part));
    }
    out.extend(dec.finish());
    out
}

#[test]
fn chunk_frames_decode_through_the_messages_stream_decoder() {
    let wire: Vec<u8> = events().into_iter().flat_map(chunk).collect();
    // Whole, and cut at awkward places.
    for split in [wire.len(), 7, 1] {
        let out = decode(&wire, split);
        let text: String = out
            .iter()
            .filter_map(|e| match e {
                Ok(StreamEvent::TextDelta { text, .. }) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Sunny.", "split {split}");
        let Some(Ok(StreamEvent::MessageEnd {
            finish_reason,
            usage,
            meta,
        })) = out.last()
        else {
            panic!("no MessageEnd: {out:?}");
        };
        assert_eq!(*finish_reason, FinishReason::Stop);
        assert_eq!((usage.input_tokens, usage.output_tokens), (9, 4));
        assert_eq!(meta.resolved_protocol, "bedrock_invoke");
    }
}

#[test]
fn exceptions_and_cut_off_streams_end_in_one_error() {
    let mut wire = chunk(events().remove(0));
    wire.extend(encode_event_stream_message(
        &[
            (":message-type", "exception"),
            (":exception-type", "throttlingException"),
        ],
        br#"{"message":"Too many requests"}"#,
    ));
    wire.extend(chunk(events().remove(1)));
    let out = decode(&wire, wire.len());
    assert_eq!(out.iter().filter(|e| e.is_err()).count(), 1, "{out:?}");
    assert!(matches!(
        out.last(),
        Some(Err(LlmError::RateLimited { .. }))
    ));

    // Stopped before `message_stop`.
    let wire: Vec<u8> = events().into_iter().take(3).flat_map(chunk).collect();
    let out = decode(&wire, wire.len());
    assert!(matches!(out.last(), Some(Err(LlmError::Transient { .. }))));

    // A cut-off frame.
    let wire: Vec<u8> = events().into_iter().flat_map(chunk).collect();
    let out = decode(&wire[..wire.len() - 5], wire.len());
    assert_eq!(out.iter().filter(|e| e.is_err()).count(), 1, "{out:?}");

    // A chunk that is not base64 of an event.
    let bad = encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", "chunk")],
        br#"{"bytes":"!!!"}"#,
    );
    let out = decode(&bad, bad.len());
    assert!(matches!(out.last(), Some(Err(LlmError::Transient { .. }))));
}

#[tokio::test]
async fn a_streaming_call_posts_to_invoke_with_response_stream() {
    let (url, captured) = spawn_mock_server(|_| {
        MockResp::text(
            200,
            "application/vnd.amazon.eventstream",
            events().into_iter().flat_map(chunk).collect::<Vec<u8>>(),
        )
    });
    let mut req = request();
    req.messages.truncate(4);
    let stream = adapter(&url).chat_stream(&strict(), req).await.unwrap();
    let out: Vec<_> = stream.collect().await;
    assert!(matches!(
        out.last(),
        Some(Ok(StreamEvent::MessageEnd { .. }))
    ));

    let sent = captured.lock().unwrap();
    assert_eq!(
        sent[0].target,
        "/model/us.anthropic.claude-opus-5-5-v1%3A0/invoke-with-response-stream"
    );
    assert_eq!(
        sent[0].headers.get("accept").map(String::as_str),
        Some("application/vnd.amazon.eventstream")
    );
    let body = sent[0].json();
    assert!(body.get("stream").is_none());
    assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
}

#[test]
fn the_builder_registers_an_invoke_endpoint_with_the_rest_of_bedrock() {
    let client = Client::builder()
        .with_bedrock_invoke_custom(
            "bedrock",
            "us-east-1",
            "http://127.0.0.1:1",
            "http://127.0.0.1:1",
            "http://127.0.0.1:1",
            Arc::new(NoAuthSigner::localhost()),
            None,
            None,
        )
        .unwrap()
        .with_bedrock_custom(
            "bedrock-converse",
            "us-east-1",
            "http://127.0.0.1:1",
            "http://127.0.0.1:1",
            "http://127.0.0.1:1",
            Arc::new(NoAuthSigner::localhost()),
            None,
            None,
        )
        .unwrap()
        .build();
    let invoke = &client.endpoints()["bedrock"];
    assert_eq!(invoke.protocol, WireProtocol::BedrockInvoke);
    assert!(invoke.chat.is_some() && invoke.embeddings.is_some() && invoke.rerank.is_some());
    assert!(invoke.token_count.is_some() && invoke.discovery.is_some() && invoke.raw.is_some());
    assert_eq!(
        client.endpoints()["bedrock-converse"].protocol,
        WireProtocol::BedrockConverse
    );
    // The client reports in-place support on InvokeModel and not on Converse.
    assert!(
        client
            .capabilities("bedrock", MODEL)
            .unwrap()
            .mid_conversation_system
    );
    assert!(
        !client
            .capabilities("bedrock-converse", MODEL)
            .unwrap()
            .mid_conversation_system
    );
}
