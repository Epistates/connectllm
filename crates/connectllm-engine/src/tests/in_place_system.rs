//! In-place system messages on protocols that cannot keep them as such: the text is sent as a
//! user message at the same position (never moved into the system prompt), with a warning, and
//! `Strict` refuses. Open Responses and OpenAI Chat keep it natively.

use super::dummy_transport;
use crate::auth::{BearerAuthSigner, NoAuthSigner};
use crate::protocols::{
    AnthropicAdapter, GeminiAdapter, GeminiInteractionsAdapter, LmStudioLifecycle,
    OpenAiChatAdapter, OpenResponsesAdapter,
};
use connectllm_core::{
    CallContext, ChatRequest, DegradationPolicy, LlmError, Message, TrustedHostPolicy,
};
use serde_json::Value;
use std::sync::Arc;

fn bearer(host: &str) -> Arc<BearerAuthSigner> {
    Arc::new(BearerAuthSigner::new(
        "k",
        TrustedHostPolicy::https_hosts([host]),
    ))
}

fn lenient(model: &str) -> CallContext {
    CallContext::pinned("test", model).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn strict(model: &str) -> CallContext {
    CallContext::pinned("test", model)
}

fn request(model: &str) -> ChatRequest {
    ChatRequest::new(
        model,
        vec![
            Message::system("You are terse."),
            Message::user("hi"),
            Message::assistant("hello"),
            Message::user("next"),
            Message::system_reminder("be brief"),
        ],
    )
}

type Built = Result<(Value, Vec<String>), LlmError>;

fn downgraded(
    protocol: &str,
    build: &dyn Fn(&CallContext, &ChatRequest) -> Built,
    model: &str,
) -> Value {
    let req = request(model);
    let (body, warnings) = build(&lenient(model), &req).unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("takes no mid-conversation system message")
                && w.contains("does not clear it")),
        "{protocol}: {warnings:?}"
    );
    let text = body.to_string();
    // The text is in the conversation, after "next", and not in the system prompt.
    assert!(
        text.find("next").unwrap() < text.rfind("be brief").unwrap(),
        "{protocol}: {text}"
    );
    assert_eq!(text.matches("be brief").count(), 1, "{protocol}: {text}");
    assert!(
        matches!(
            build(&strict(model), &req),
            Err(LlmError::UnsupportedCapability { .. })
        ),
        "{protocol}"
    );
    body
}

#[test]
fn gemini_sends_an_in_place_system_message_as_a_user_message() {
    let adapter = GeminiAdapter::new(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        dummy_transport(),
        bearer("generativelanguage.googleapis.com"),
    );
    let body = downgraded(
        "gemini",
        &|c, r| adapter.build_request_body(c, r),
        "gemini-3-pro",
    );
    let system = body["systemInstruction"].to_string();
    assert!(system.contains("You are terse.") && !system.contains("be brief"));
    let last = body["contents"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["role"], "user");
    assert!(last.to_string().contains("be brief"));
}

#[test]
fn gemini_interactions_sends_an_in_place_system_message_as_a_user_message() {
    let adapter = GeminiInteractionsAdapter::new(
        "gi",
        "https://generativelanguage.googleapis.com/v1",
        dummy_transport(),
        bearer("generativelanguage.googleapis.com"),
    );
    let body = downgraded(
        "gemini interactions",
        &|c, r| adapter.build_request_body(c, r),
        "gemini-3-pro",
    );
    assert!(!body["system_instruction"].to_string().contains("be brief"));
}

#[test]
fn lm_studio_sends_an_in_place_system_message_as_a_user_message() {
    let lm = LmStudioLifecycle::new(
        "lmstudio",
        "http://localhost:1234",
        dummy_transport(),
        Arc::new(NoAuthSigner::localhost()),
    );
    let body = downgraded(
        "lm studio",
        &|c, r| lm.build_chat_request_body(c, r, false),
        "qwen3",
    );
    assert!(!body["system_prompt"].to_string().contains("be brief"));
}

#[test]
fn open_responses_keeps_an_in_place_system_message_in_the_input() {
    let adapter = OpenResponsesAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        bearer("api.openai.com"),
    );
    let req = request("gpt-5");
    let (body, warnings) = adapter
        .build_request_body(&strict("gpt-5"), &req, false)
        .unwrap();
    // Not moved into `instructions`: that would change the prefix of what was already sent.
    assert!(!body["instructions"].to_string().contains("be brief"));
    let input = body["input"].as_array().unwrap();
    let last = input.last().unwrap();
    assert_eq!(last["role"], "system");
    assert!(last.to_string().contains("be brief"));
    assert!(input.len() >= 4);
    assert!(
        warnings.iter().any(|w| w.contains("cannot clear")),
        "{warnings:?}"
    );

    // A permanent one needs no warning.
    let mut permanent = req.clone();
    permanent.messages.pop();
    permanent
        .messages
        .push(Message::system_in_place("always cite"));
    let (body, warnings) = adapter
        .build_request_body(&strict("gpt-5"), &permanent, false)
        .unwrap();
    assert_eq!(
        body["input"].as_array().unwrap().last().unwrap()["role"],
        "system"
    );
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn openai_chat_keeps_an_in_place_system_message_and_notes_it_is_not_cleared() {
    let adapter = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        bearer("api.openai.com"),
    );
    let req = request("gpt-5");
    let (body, warnings) = adapter
        .build_request_body(&strict("gpt-5"), &req, false)
        .unwrap();
    let last = body["messages"].as_array().unwrap().last().unwrap().clone();
    assert!(last.to_string().contains("be brief"));
    assert!(matches!(
        last["role"].as_str(),
        Some("system" | "developer")
    ));
    assert!(
        warnings.iter().any(|w| w.contains("cannot clear")),
        "{warnings:?}"
    );
}

fn anthropic_error(messages: Vec<Message>) -> Option<String> {
    let adapter = AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        bearer("api.anthropic.com"),
    );
    let req = ChatRequest::new("claude-opus-5-5", messages);
    match adapter.build_request_body(&strict("claude-opus-5-5"), &req, false) {
        Ok(_) => None,
        Err(LlmError::InvalidRequest { message, .. }) => Some(message),
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn anthropic_refuses_an_in_place_system_message_where_the_api_would_answer_400() {
    // Right after an assistant turn.
    let error = anthropic_error(vec![
        Message::user("a"),
        Message::assistant("b"),
        Message::system_in_place("s"),
        Message::user("c"),
    ])
    .unwrap();
    assert!(error.contains("messages[2]"), "{error}");
    // Right before a user message.
    let error = anthropic_error(vec![
        Message::user("a"),
        Message::system_reminder("s"),
        Message::user("b"),
    ])
    .unwrap();
    assert!(error.contains("messages[1]"), "{error}");
    // Fine: after a user turn, at the end or before an assistant turn.
    assert!(anthropic_error(vec![Message::user("a"), Message::system_in_place("s")]).is_none());
    assert!(
        anthropic_error(vec![
            Message::user("a"),
            Message::system_in_place("s"),
            Message::assistant("b"),
            Message::user("c"),
        ])
        .is_none()
    );
}
