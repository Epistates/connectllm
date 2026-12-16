//! `ChatRequest::provider_betas`: per-request Anthropic beta flags.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::{
    AnthropicAdapter, BedrockConverseAdapter, BedrockInvokeAdapter, GeminiAdapter,
    OpenAiChatAdapter,
};
use connectllm_core::{
    CallContext, ChatRequest, DegradationPolicy, LlmError, Message, PrefixMismatchBehavior,
    ReasoningConfig, TrustedHostPolicy,
};
use serde_json::json;
use std::sync::Arc;

fn bearer(host: &str) -> Arc<BearerAuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "k",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        bearer("api.anthropic.com"),
    )
}

fn converse() -> BedrockConverseAdapter {
    BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        bearer("bedrock-runtime.us-east-1.amazonaws.com"),
    )
}

const BINDING: &str = "thinking-binding-controls-2026-08-01";

fn request(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![Message::user("hi")]).with_provider_betas([
        "files-api-2025-04-14",
        " extra-1 , files-api-2025-04-14",
        "",
    ])
}

fn with_binding(req: ChatRequest) -> ChatRequest {
    req.with_reasoning(
        ReasoningConfig::default().with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock),
    )
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("test", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn strict(model: &str) -> CallContext {
    CallContext::pinned("test", model)
}

#[test]
fn anthropic_merges_request_betas_with_configured_and_derived_ones_once_in_order() {
    let adapter = anthropic().with_beta_headers(vec!["configured-1".into()]);
    let req = with_binding(request("claude-opus-5-5"));
    let header = adapter
        .request_headers(&req)
        .into_iter()
        .find(|(k, _)| k == "anthropic-beta")
        .unwrap()
        .1;
    assert_eq!(
        header,
        format!("configured-1,files-api-2025-04-14,extra-1,{BINDING}")
    );
    // Without the field nothing changes.
    let plain = ChatRequest::new("claude-opus-5-5", vec![Message::user("hi")]);
    assert!(
        adapter
            .request_headers(&plain)
            .iter()
            .any(|(_, v)| v == "configured-1")
    );
    // A newer beta of a family the encoder would add makes it skip its own.
    let mut req = ChatRequest::new(
        "claude-opus-5-5",
        vec![
            Message::user("a"),
            Message::system_tool_changes(vec![connectllm_core::ContentBlock::remove_tool("x")]),
        ],
    );
    req.provider_betas = vec!["mid-conversation-tool-changes-2027-01-01".into()];
    let header = anthropic()
        .request_headers(&req)
        .into_iter()
        .find(|(k, _)| k == "anthropic-beta")
        .unwrap()
        .1;
    assert_eq!(header, "mid-conversation-tool-changes-2027-01-01");
}

#[test]
fn invoke_model_puts_request_betas_in_the_body() {
    let invoke = BedrockInvokeAdapter::new(Arc::new(converse()));
    let model = "us.anthropic.claude-opus-5-5-v1:0";
    let (body, _, _) = invoke
        .build_invoke_body(&strict(model), &with_binding(request(model)))
        .unwrap();
    assert_eq!(
        body["anthropic_beta"],
        json!(["files-api-2025-04-14", "extra-1", BINDING])
    );
}

#[test]
fn converse_puts_request_betas_in_the_additional_model_request_fields() {
    let model = "us.anthropic.claude-opus-5-5-v1:0";
    let (body, _, _) = converse()
        .build_converse_body(&strict(model), &with_binding(request(model)))
        .unwrap();
    assert_eq!(
        body["additionalModelRequestFields"]["anthropic_beta"],
        json!([BINDING, "files-api-2025-04-14", "extra-1"])
    );
    // Without thinking fields the object is created.
    let (body, _, _) = converse()
        .build_converse_body(&strict(model), &request(model))
        .unwrap();
    assert_eq!(
        body["additionalModelRequestFields"]["anthropic_beta"],
        json!(["files-api-2025-04-14", "extra-1"])
    );
    // A model that is not Claude gets none.
    let nova = "amazon.nova-pro-v1:0";
    assert!(matches!(
        converse().build_converse_body(&strict(nova), &request(nova)),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let (body, _, warnings) = converse()
        .build_converse_body(&lenient(nova), &request(nova))
        .unwrap();
    assert!(body.get("additionalModelRequestFields").is_none());
    assert!(warnings.iter().any(|w| w.contains("provider_betas")));
}

#[test]
fn other_protocols_leave_them_out_with_a_warning_or_refuse_under_strict() {
    let chat = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        bearer("api.openai.com"),
    );
    let req = request("gpt-5");
    let (body, warnings) = chat
        .build_request_body(&lenient("gpt-5"), &req, false)
        .unwrap();
    assert!(!body.to_string().contains("files-api"));
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("provider_betas") && w.contains("extra-1")),
        "{warnings:?}"
    );
    assert!(matches!(
        chat.build_request_body(&strict("gpt-5"), &req, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
    let gemini = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        bearer("generativelanguage.googleapis.com"),
    );
    let req = request("gemini-3-pro");
    assert!(
        gemini
            .build_request_body(&strict("gemini-3-pro"), &req)
            .is_err()
    );
    assert!(
        gemini
            .build_request_body(&lenient("gemini-3-pro"), &req)
            .is_ok()
    );
}

#[test]
fn the_field_round_trips_and_is_omitted_when_empty() {
    let req = request("claude-opus-5-5");
    let value = serde_json::to_value(&req).unwrap();
    assert_eq!(value["provider_betas"].as_array().unwrap().len(), 3);
    let back: ChatRequest = serde_json::from_value(value).unwrap();
    assert_eq!(back.provider_betas, req.provider_betas);
    let plain = serde_json::to_value(ChatRequest::new("m", vec![Message::user("x")])).unwrap();
    assert!(plain.get("provider_betas").is_none());
}
