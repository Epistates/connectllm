//! LM Studio lists the reasoning settings each model accepts. A request names one effort, so
//! the client sends the nearest setting the model lists instead of one LM Studio would replace
//! with `on` and warn about.

#![cfg(feature = "local")]

mod common;

use common::{MockResp, spawn_mock_server};
use connectllm_core::{
    CallContext, ChatRequest, DegradationPolicy, LlmError, Message, ReasoningConfig,
    ReasoningEffort, ToolDefinition, TrustedHostPolicy,
};
use connectllm_engine::Client;
use serde_json::json;
use std::sync::{Arc, Mutex};

type Captured = Arc<Mutex<Vec<common::CapturedReq>>>;

fn models() -> serde_json::Value {
    json!({"models": [
        {"key": "qwen/qwen4-35b-a3b", "loaded_instances": [],
         "capabilities": {"reasoning": {
             "allowed_options": ["off", "low", "high", "xhigh", "on"], "default": "high"}}},
        {"key": "small", "loaded_instances": [],
         "capabilities": {"reasoning": {"allowed_options": ["off", "on"], "default": "on"}}},
        {"key": "silent", "loaded_instances": []}
    ]})
}

fn request(model: &str, effort: ReasoningEffort, with_tool: bool) -> ChatRequest {
    let mut reasoning = ReasoningConfig::default();
    reasoning.effort = Some(effort);
    let mut req = ChatRequest::new(model, vec![Message::user("hi")]).with_reasoning(reasoning);
    if with_tool {
        req.tools
            .push(ToolDefinition::new("lookup", json!({"type": "object"})));
    }
    req
}

fn server() -> (Client, Captured) {
    let (url, captured) = spawn_mock_server(|req| match req.target.as_str() {
        "/api/v1/models" => MockResp::json(200, models()),
        "/v1/chat/completions" => MockResp::json(
            200,
            json!({"id": "c", "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "compat"},
                    "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        ),
        "/api/v1/chat" => MockResp::json(
            200,
            json!({"model_instance_id": "m",
                "output": [{"type": "message", "content": "native"}],
                "stats": {"input_tokens": 1, "total_output_tokens": 1}}),
        ),
        _ => MockResp::text(404, "application/json", "{}"),
    });
    let client = Client::builder()
        .with_lmstudio_trusted("lmstudio", &url, TrustedHostPolicy::localhost_only())
        .unwrap()
        .build();
    (client, captured)
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("lmstudio", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn body_of(captured: &Captured, target: &str) -> serde_json::Value {
    captured
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|r| r.target == target)
        .unwrap_or_else(|| panic!("no request to {target}"))
        .json()
}

#[tokio::test]
async fn a_missing_setting_is_replaced_by_the_nearest_one_the_model_lists() {
    let (client, captured) = server();
    let ctx = lenient("qwen/qwen4-35b-a3b");

    // With tools the chat goes to the OpenAI-compatible endpoint.
    let resp = client
        .chat(
            &ctx,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::Medium, true),
        )
        .await
        .unwrap();
    assert_eq!(
        body_of(&captured, "/v1/chat/completions")["reasoning_effort"],
        "high"
    );
    assert_eq!(resp.meta.warnings.len(), 1, "{:?}", resp.meta.warnings);
    assert!(resp.meta.warnings[0].contains("no `medium` reasoning setting"));
    assert!(resp.meta.warnings[0].contains("sent `high`"));

    // Without tools it goes to the native endpoint.
    let resp = client
        .chat(
            &ctx,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::Medium, false),
        )
        .await
        .unwrap();
    assert_eq!(body_of(&captured, "/api/v1/chat")["reasoning"], "high");
    assert_eq!(resp.meta.warnings.len(), 1);

    // A setting the model lists goes through as asked, with no warning, and the native chat
    // can now reach `xhigh`.
    let resp = client
        .chat(
            &ctx,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::XHigh, false),
        )
        .await
        .unwrap();
    assert_eq!(body_of(&captured, "/api/v1/chat")["reasoning"], "xhigh");
    assert!(resp.meta.warnings.is_empty(), "{:?}", resp.meta.warnings);

    // The list was asked for once, not once per chat.
    let asks = captured
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.target == "/api/v1/models")
        .count();
    assert_eq!(asks, 1);
}

#[tokio::test]
async fn no_reasoning_is_spelled_the_way_each_endpoint_takes_it() {
    let (client, captured) = server();
    let ctx = lenient("qwen/qwen4-35b-a3b");

    // The OpenAI-compatible endpoint rejects `off` and takes `none`.
    let resp = client
        .chat(
            &ctx,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::None, true),
        )
        .await
        .unwrap();
    assert_eq!(
        body_of(&captured, "/v1/chat/completions")["reasoning_effort"],
        "none"
    );
    assert!(resp.meta.warnings.is_empty(), "{:?}", resp.meta.warnings);

    // The native endpoint takes `off`, as the model lists it.
    client
        .chat(
            &ctx,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::None, false),
        )
        .await
        .unwrap();
    assert_eq!(body_of(&captured, "/api/v1/chat")["reasoning"], "off");
}

#[tokio::test]
async fn a_model_with_only_on_and_off_gets_no_effort() {
    let (client, captured) = server();
    let resp = client
        .chat(
            &lenient("small"),
            request("small", ReasoningEffort::Medium, true),
        )
        .await
        .unwrap();
    let body = body_of(&captured, "/v1/chat/completions");
    assert!(body.get("reasoning_effort").is_none(), "{body}");
    assert!(resp.meta.warnings[0].contains("lists only off, on"));
}

#[tokio::test]
async fn a_model_that_lists_nothing_keeps_the_adapters_own_choice() {
    let (client, captured) = server();
    let resp = client
        .chat(
            &lenient("silent"),
            request("silent", ReasoningEffort::Medium, true),
        )
        .await
        .unwrap();
    assert_eq!(
        body_of(&captured, "/v1/chat/completions")["reasoning_effort"],
        "medium"
    );
    assert!(resp.meta.warnings.is_empty());
}

#[tokio::test]
async fn a_strict_call_is_refused_instead_of_changing_the_setting() {
    let (client, captured) = server();
    let strict = CallContext::pinned("lmstudio", "qwen/qwen4-35b-a3b");
    let err = client
        .chat(
            &strict,
            request("qwen/qwen4-35b-a3b", ReasoningEffort::Medium, true),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, LlmError::UnsupportedCapability { .. }),
        "{err:?}"
    );
    assert!(
        captured
            .lock()
            .unwrap()
            .iter()
            .all(|r| r.target != "/v1/chat/completions"),
        "nothing is sent"
    );
}

#[tokio::test]
async fn a_raw_setting_in_extra_params_is_left_alone() {
    let (client, captured) = server();
    let mut req = request("qwen/qwen4-35b-a3b", ReasoningEffort::Medium, true);
    req.extra_params
        .insert("reasoning_effort".into(), json!("low"));
    client
        .chat(&lenient("qwen/qwen4-35b-a3b"), req)
        .await
        .unwrap();
    assert_eq!(
        body_of(&captured, "/v1/chat/completions")["reasoning_effort"],
        "low"
    );
}
