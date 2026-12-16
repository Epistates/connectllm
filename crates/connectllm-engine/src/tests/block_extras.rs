//! Fields of Anthropic `document`, `image` and `tool_result` blocks that the IR does not
//! model go back with the block, and tool result parts that only Anthropic understands
//! (`search_result`, `tool_reference`) are replayed to it and dropped with a warning
//! elsewhere.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::{AnthropicAdapter, OpenAiChatAdapter};
use bytes::Bytes;
use connectllm_core::{
    CallContext, ChatRequest, ContentBlock, MediaKind, MediaSource, Message, Role, SecretString,
    ToolResultContent, TrustedHostPolicy,
};
use serde_json::{Map, Value, json};
use std::sync::Arc;

fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(
        "anthropic",
        "https://api.anthropic.com",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            SecretString::from("k"),
            TrustedHostPolicy::https_hosts(["api.anthropic.com"]),
        )),
    )
}

fn extra(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn user_turn() -> Message {
    let search_result = json!({
        "type": "search_result", "source": "https://example.com", "title": "Example",
        "content": [{"type": "text", "text": "body"}],
        "citations": {"enabled": true}
    });
    Message::new(
        Role::User,
        vec![
            ContentBlock::Media {
                kind: MediaKind::Document,
                source: MediaSource::Bytes {
                    mime_type: "application/pdf".into(),
                    data: Bytes::from_static(b"%PDF"),
                },
                detail: None,
                cache_control: None,
                extra: extra(json!({
                    "title": "Spec", "context": "chapter 1", "citations": {"enabled": true}
                })),
            },
            ContentBlock::ToolResult {
                tool_use_id: "toolu_1".into(),
                is_error: false,
                content: vec![
                    ToolResultContent::Media {
                        kind: MediaKind::Document,
                        source: MediaSource::Url {
                            url: "https://example.com/a.pdf".into(),
                            mime_type: None,
                        },
                        extra: extra(json!({"title": "A"})),
                    },
                    ToolResultContent::Opaque {
                        provider: "anthropic".into(),
                        item: search_result,
                    },
                ],
                cache_control: None,
                extra: extra(json!({"future_field": {"a": 1}})),
            },
        ],
    )
}

#[test]
fn anthropic_sends_back_the_fields_of_documents_and_tool_results() {
    let req = ChatRequest::new("claude-opus-5-5", vec![user_turn()]);
    let ctx = CallContext::pinned("test", &req.model);
    let (body, _, warnings) = anthropic().build_request_body(&ctx, &req, false).unwrap();
    let content = &body["messages"][0]["content"];
    assert_eq!(
        content[0],
        json!({
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERg=="},
            "title": "Spec", "context": "chapter 1", "citations": {"enabled": true}
        })
    );
    assert_eq!(content[1]["future_field"], json!({"a": 1}));
    assert_eq!(content[1]["tool_use_id"], "toolu_1");
    assert_eq!(content[1]["is_error"], false);
    assert_eq!(
        content[1]["content"][0],
        json!({"type": "document", "source": {"type": "url", "url": "https://example.com/a.pdf"},
               "title": "A"})
    );
    assert_eq!(content[1]["content"][1]["type"], "search_result");
    assert_eq!(
        content[1]["content"][1]["citations"],
        json!({"enabled": true})
    );
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn a_text_document_goes_as_a_text_source() {
    let doc = ContentBlock::Media {
        kind: MediaKind::Document,
        source: MediaSource::Bytes {
            mime_type: "text/plain".into(),
            data: Bytes::from_static(b"plain words"),
        },
        detail: None,
        cache_control: None,
        extra: Map::new(),
    };
    let req = ChatRequest::new("claude-opus-5-5", vec![Message::new(Role::User, vec![doc])]);
    let ctx = CallContext::pinned("test", &req.model);
    let (body, _, _) = anthropic().build_request_body(&ctx, &req, false).unwrap();
    assert_eq!(
        body["messages"][0]["content"][0]["source"],
        json!({"type": "text", "media_type": "text/plain", "data": "plain words"})
    );
}

#[test]
fn another_protocol_drops_an_anthropic_only_tool_result_part_with_a_warning() {
    let adapter = OpenAiChatAdapter::new(
        "openai",
        "https://api.openai.com/v1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            SecretString::from("k"),
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )),
    );
    let mut tool = user_turn();
    tool.role = Role::Tool;
    tool.content.remove(0);
    if let ContentBlock::ToolResult { content, .. } = &mut tool.content[0] {
        content.remove(0);
    }
    let req = ChatRequest::new("gpt-5", vec![Message::user("hi"), tool]);
    let ctx = CallContext::pinned("openai", &req.model);
    let (_, warnings) = adapter.build_request_body(&ctx, &req, false).unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("opaque tool result part") && w.contains("anthropic")),
        "{warnings:?}"
    );
}
