//! Mid-conversation tool changes and deferred tools: sent in place with their betas on
//! Anthropic Messages, folded into the tool list (with a warning) elsewhere.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
#[cfg(feature = "anthropic")]
use crate::protocols::AnthropicAdapter;
#[cfg(feature = "bedrock")]
use crate::protocols::BedrockConverseAdapter;
#[cfg(feature = "openai")]
use crate::protocols::OpenAiChatAdapter;
use connectllm_core::{
    CallContext, ChatRequest, ContentBlock, DegradationPolicy, Message, SecretString,
    ToolDefinition, TrustedHostPolicy,
};
#[cfg(feature = "anthropic")]
use connectllm_core::{ClearAt, LlmError, Role, ToolOffer};
use serde_json::{Value, json};
use std::sync::Arc;

fn signer(host: &str) -> Arc<BearerAuthSigner> {
    Arc::new(BearerAuthSigner::new(
        SecretString::from("k"),
        TrustedHostPolicy::https_hosts([host]),
    ))
}

#[cfg(feature = "anthropic")]
fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        signer("api.anthropic.com"),
    )
}

fn schema() -> Value {
    json!({"type": "object", "properties": {"city": {"type": "string"}}})
}

fn weather() -> ToolDefinition {
    ToolDefinition::new("get_weather", schema()).with_description("Weather in a city.")
}

fn request(model: &str, changes: Vec<ContentBlock>) -> ChatRequest {
    let mut req = ChatRequest::new(
        model,
        vec![
            Message::user("hello"),
            Message::system_tool_changes(changes),
        ],
    );
    req.tools = vec![
        ToolDefinition::new("search_tickets", schema()).with_defer_loading(true),
        ToolDefinition::new("calc", schema()),
    ];
    req
}

fn lenient(provider: &str, model: &str) -> CallContext {
    let mut ctx = CallContext::pinned(provider, model);
    ctx.degradation = DegradationPolicy::WarnAndDrop;
    ctx
}

#[cfg(feature = "anthropic")]
fn encode(req: &ChatRequest) -> (Value, Vec<String>, String) {
    let ctx = lenient("test", &req.model);
    let (body, _, warnings) = anthropic().build_request_body(&ctx, req, false).unwrap();
    let betas = anthropic()
        .request_headers(req)
        .into_iter()
        .find(|(k, _)| k == "anthropic-beta")
        .map(|(_, v)| v)
        .unwrap_or_default();
    (body, warnings, betas)
}

#[cfg(feature = "anthropic")]
#[test]
fn a_tool_definition_goes_in_place_and_needs_the_inline_tools_beta() {
    let req = request(
        "claude-opus-5-5",
        vec![
            ContentBlock::offer_tool("search_tickets"),
            ContentBlock::add_tool(weather()),
            ContentBlock::remove_tool("calc"),
        ],
    );
    let (body, warnings, betas) = encode(&req);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(betas, "inline-tools-2026-09-15");
    assert_eq!(
        body["messages"][1],
        json!({"role": "system", "content": [
            {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "search_tickets"}},
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                "name": "get_weather", "description": "Weather in a city.",
                "input_schema": schema()}}},
            {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "calc"}},
        ]})
    );
    // The declared tools stay as they were, with the deferred one marked.
    assert_eq!(body["tools"][0]["defer_loading"], true);
    assert!(body["tools"][1].get("defer_loading").is_none());
    assert_eq!(body["tools"].as_array().unwrap().len(), 2);
}

#[cfg(feature = "anthropic")]
#[test]
fn naming_declared_tools_needs_only_the_tool_changes_beta() {
    let req = request(
        "claude-opus-5-5",
        vec![
            ContentBlock::offer_tool("search_tickets"),
            ContentBlock::remove_tool("calc"),
        ],
    );
    let (_, _, betas) = encode(&req);
    assert_eq!(betas, "mid-conversation-tool-changes-2026-07-01");
}

#[cfg(feature = "anthropic")]
#[test]
fn an_mcp_toolset_adds_the_mcp_client_beta() {
    let req = request(
        "claude-opus-5-5",
        vec![ContentBlock::tool_addition(ToolOffer::Raw {
            definition: json!({"type": "mcp_toolset", "mcp_server_name": "calendar"}),
        })],
    );
    let (body, _, betas) = encode(&req);
    assert_eq!(betas, "inline-tools-2026-09-15,mcp-client-2026-09-15");
    assert_eq!(
        body["messages"][1]["content"][0]["tool"]["definition"],
        json!({"type": "mcp_toolset", "mcp_server_name": "calendar"})
    );
}

#[cfg(feature = "anthropic")]
#[test]
fn a_turn_scoped_message_cannot_change_tools() {
    let mut req = request("claude-opus-5-5", vec![ContentBlock::remove_tool("calc")]);
    req.messages[1].clear_at = Some(ClearAt::NextUserMessage);
    let ctx = CallContext::pinned("test", &req.model);
    let err = anthropic()
        .build_request_body(&ctx, &req, false)
        .unwrap_err();
    assert!(
        matches!(&err, LlmError::InvalidRequest { message, .. } if message.contains("turn-scoped")),
        "{err:?}"
    );
}

#[cfg(feature = "anthropic")]
#[test]
fn a_tool_change_outside_a_system_message_is_refused() {
    let mut req = request("claude-opus-5-5", vec![ContentBlock::remove_tool("calc")]);
    req.messages[1].role = Role::User;
    let ctx = CallContext::pinned("test", &req.model);
    assert!(anthropic().build_request_body(&ctx, &req, false).is_err());
}

#[cfg(feature = "anthropic")]
#[test]
fn a_model_without_in_place_system_messages_gets_the_changes_in_its_tool_list() {
    let req = request(
        "claude-sonnet-5",
        vec![
            ContentBlock::add_tool(weather()),
            ContentBlock::remove_tool("calc"),
        ],
    );
    let (body, warnings, betas) = encode(&req);
    assert_eq!(betas, "");
    let names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["search_tickets", "get_weather"]);
    assert!(body["tools"][0].get("defer_loading").is_none());
    // The message that held only tool changes is not sent.
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert!(
        warnings.iter().any(|w| w.contains("tool changes")),
        "{warnings:?}"
    );

    let mut ctx = CallContext::pinned("test", &req.model);
    ctx.degradation = DegradationPolicy::Strict;
    assert!(matches!(
        anthropic().build_request_body(&ctx, &req, false),
        Err(LlmError::UnsupportedCapability { .. })
    ));
}

#[cfg(feature = "openai")]
#[test]
fn openai_chat_folds_tool_changes_and_ignores_defer_loading_with_a_warning() {
    let adapter = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        signer("api.openai.com"),
    );
    let req = request(
        "gpt-5",
        vec![
            ContentBlock::offer_tool("search_tickets"),
            ContentBlock::add_tool(weather()),
            ContentBlock::remove_tool("calc"),
        ],
    );
    let ctx = lenient("openai", &req.model);
    let (body, warnings) = adapter.build_request_body(&ctx, &req, false).unwrap();
    let names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["search_tickets", "get_weather"]);
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    assert!(warnings.iter().any(|w| w.contains("tool changes")));
    assert!(warnings.iter().any(|w| w.contains("defer loading")));

    let mut strict = ctx.clone();
    strict.degradation = DegradationPolicy::Strict;
    assert!(adapter.build_request_body(&strict, &req, false).is_err());
}

#[cfg(feature = "bedrock")]
#[test]
fn bedrock_converse_folds_tool_changes_into_its_tool_config() {
    let adapter = BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        signer("bedrock-runtime.us-east-1.amazonaws.com"),
    );
    let req = request(
        "anthropic.claude-opus-5-5",
        vec![ContentBlock::add_tool(weather())],
    );
    let ctx = lenient("bedrock", &req.model);
    let (body, _, warnings) = adapter.build_converse_body(&ctx, &req).unwrap();
    let names: Vec<&str> = body["toolConfig"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["toolSpec"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["search_tickets", "calc", "get_weather"]);
    assert!(body.get("system").is_none());
    assert!(warnings.iter().any(|w| w.contains("tool changes")));
}
