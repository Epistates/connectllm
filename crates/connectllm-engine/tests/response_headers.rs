//! What the provider's response headers add to `ResponseMeta`, end to end through the
//! adapters against a loopback server, and the checks that run before a request is sent.

#![cfg(all(feature = "openai", feature = "anthropic"))]

mod common;

use common::{MockResp, spawn_mock_server};
use connectllm_core::{
    BuiltinTool, CallContext, ChatModel, ChatRequest, LlmError, Message, StreamEvent,
    ToolDefinition,
};
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::protocols::{AnthropicAdapter, OpenAiChatAdapter};
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use futures_util::StreamExt;
use serde_json::json;
use std::sync::Arc;

fn anthropic(url: String) -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        url,
        HttpTransport::new(TransportConfig::default()).unwrap(),
        Arc::new(NoAuthSigner::localhost()),
    )
}

fn limit_headers() -> Vec<(String, String)> {
    vec![
        ("anthropic-ratelimit-requests-limit".into(), "50".into()),
        ("anthropic-ratelimit-requests-remaining".into(), "7".into()),
        (
            "anthropic-ratelimit-input-tokens-limit".into(),
            "30000".into(),
        ),
        (
            "anthropic-ratelimit-input-tokens-remaining".into(),
            "29000".into(),
        ),
        ("request-id".into(), "req_abc".into()),
    ]
}

fn request() -> ChatRequest {
    ChatRequest::new("claude-sonnet-5-5", vec![Message::user("hi")])
}

#[tokio::test]
async fn anthropic_rate_limits_reach_the_response_meta() {
    let (url, _) = spawn_mock_server(|_| {
        let mut resp = MockResp::json(
            200,
            json!({
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 1}
            }),
        );
        resp.headers.extend(limit_headers());
        resp
    });
    let resp = anthropic(url)
        .chat(
            &CallContext::pinned("anthropic", "claude-sonnet-5-5"),
            request(),
        )
        .await
        .unwrap();
    let limits = resp.meta.rate_limits.expect("rate limits");
    let requests = limits.requests.unwrap();
    assert_eq!((requests.limit, requests.remaining), (Some(50), Some(7)));
    assert_eq!(limits.input_tokens.unwrap().remaining, Some(29_000));
    let (name, tightest) = limits.tightest().unwrap();
    assert_eq!((name, tightest.remaining), ("requests", Some(7)));
    assert_eq!(resp.meta.provider_request_id.as_deref(), Some("req_abc"));
}

#[tokio::test]
async fn anthropic_stream_rate_limits_arrive_on_message_end() {
    let (url, _) = spawn_mock_server(|_| {
        let body = "event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n\
event: content_block_start\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
event: content_block_stop\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";
        let mut resp = MockResp::text(200, "text/event-stream", body);
        resp.headers.extend(limit_headers());
        resp
    });
    let mut stream = anthropic(url)
        .chat_stream(
            &CallContext::pinned("anthropic", "claude-sonnet-5-5"),
            request(),
        )
        .await
        .unwrap();
    let mut end = None;
    while let Some(event) = stream.next().await {
        if let StreamEvent::MessageEnd { meta, .. } = event.unwrap() {
            end = Some(meta);
        }
    }
    let meta = end.expect("a MessageEnd");
    let limits = meta.rate_limits.expect("rate limits");
    assert_eq!(limits.requests.unwrap().remaining, Some(7));
}

#[tokio::test]
async fn openai_rate_limits_reach_the_response_meta() {
    let (url, _) = spawn_mock_server(|_| {
        let mut resp = MockResp::json(
            200,
            json!({
                "id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-5.4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
            }),
        );
        resp.headers.extend([
            ("x-ratelimit-limit-tokens".to_string(), "150000".to_string()),
            (
                "x-ratelimit-remaining-tokens".to_string(),
                "149000".to_string(),
            ),
            ("x-ratelimit-reset-tokens".to_string(), "6m0s".to_string()),
        ]);
        resp
    });
    let adapter = OpenAiChatAdapter::new(
        "openai",
        url,
        HttpTransport::new(TransportConfig::default()).unwrap(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let resp = adapter
        .chat(
            &CallContext::pinned("openai", "gpt-5.4"),
            ChatRequest::new("gpt-5.4", vec![Message::user("hi")]),
        )
        .await
        .unwrap();
    let tokens = resp.meta.rate_limits.expect("limits").tokens.unwrap();
    assert_eq!(tokens.remaining, Some(149_000));
    assert_eq!(tokens.resets_in_ms, Some(360_000));
}

#[tokio::test]
async fn a_response_without_rate_limit_headers_has_none() {
    let (url, _) = spawn_mock_server(|_| {
        MockResp::json(
            200,
            json!({
                "id": "msg_1", "type": "message", "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 1}
            }),
        )
    });
    let resp = anthropic(url)
        .chat(
            &CallContext::pinned("anthropic", "claude-sonnet-5-5"),
            request(),
        )
        .await
        .unwrap();
    assert!(resp.meta.rate_limits.is_none());
}

#[tokio::test]
async fn a_function_named_like_a_provider_run_tool_is_refused_before_the_request_is_sent() {
    let (url, captured) = spawn_mock_server(|_| MockResp::json(500, json!({})));
    let req = request()
        .with_tools(vec![ToolDefinition::new(
            "web_search",
            json!({"type": "object", "properties": {}}),
        )])
        .with_builtin_tool(BuiltinTool::web_search());
    let err = anthropic(url)
        .chat(&CallContext::pinned("anthropic", "claude-sonnet-5-5"), req)
        .await
        .unwrap_err();
    let LlmError::InvalidRequest { message, .. } = &err else {
        panic!("{err:?}");
    };
    assert!(
        message.contains("`web_search`") && message.contains("provider-run"),
        "{message}"
    );
    assert!(captured.lock().unwrap().is_empty(), "nothing was sent");
}
