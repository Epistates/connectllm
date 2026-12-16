//! Bedrock Converse: preserved thinking controls, citations and documents.
//!
//! The shapes follow AWS's Converse and ConverseStream reference (`citationsContent`,
//! `citation` deltas, `additionalModelRequestFields`, `additionalModelResponseFields`) and the
//! "Preserved thinking" page of the Bedrock user guide. Nothing here was run against Bedrock;
//! the fixtures are written from the published shapes.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::BedrockConverseAdapter;
use crate::protocols::bedrock::{BedrockConverseStreamDecoder, encode_event_stream_message};
use bytes::Bytes;
use connectllm_core::{
    CallContext, ChatRequest, ContentBlock, DegradationPolicy, InputTransformation, MediaKind,
    MediaSource, Message, PrefixMismatchBehavior, ReasoningConfig, Role, SecretString,
    StreamAccumulator, TrustedHostPolicy,
};
use serde_json::{Map, Value, json};
use std::sync::Arc;

const MODEL: &str = "us.anthropic.claude-opus-5-5-v1:0";

fn bedrock() -> BedrockConverseAdapter {
    BedrockConverseAdapter::new(
        "bedrock",
        "us-east-1",
        dummy_transport(),
        Arc::new(BearerAuthSigner::new(
            SecretString::from("k"),
            TrustedHostPolicy::https_hosts(["bedrock-runtime.us-east-1.amazonaws.com"]),
        )),
    )
}

fn ctx() -> CallContext {
    CallContext::pinned("test", MODEL).with_degradation(DegradationPolicy::WarnAndDrop)
}

fn build(req: &ChatRequest) -> (Value, Vec<String>) {
    let (body, _, warnings) = bedrock().build_converse_body(&ctx(), req).unwrap();
    (body, warnings)
}

fn citation() -> Value {
    json!({
        "title": "Spec",
        "source": "doc-1",
        "sourceContent": [{"text": "the passage"}],
        "location": {"documentChar": {"documentIndex": 0, "start": 4, "end": 15}}
    })
}

fn cited_content() -> Value {
    json!({"citationsContent": {
        "content": [{"text": "Answer: "}, {"text": "42."}],
        "citations": [citation()]
    }})
}

fn converse_response() -> Value {
    json!({
        "output": {"message": {"role": "assistant", "content": [
            {"text": "plain"}, cited_content()]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 4, "totalTokens": 7},
        "additionalModelResponseFields": {"input_transformations": [
            {"type": "thinking_dropped", "path": "messages.1.content.0",
             "reason": "prefix_binding_mismatch"}]}
    })
}

#[test]
fn the_block_binding_request_asks_for_input_transformations() {
    let mut req = ChatRequest::new(MODEL, vec![Message::user("hi")]);
    req.reasoning = Some(
        ReasoningConfig::default().with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock),
    );
    let (body, _) = build(&req);
    assert_eq!(
        body["additionalModelResponseFieldPaths"],
        json!(["/input_transformations"])
    );
    assert_eq!(
        body["additionalModelRequestFields"]["anthropic_beta"],
        json!(["thinking-binding-controls-2026-08-01"])
    );
    // Not asked for when the setting is off.
    let plain = ChatRequest::new(MODEL, vec![Message::user("hi")]);
    assert!(
        build(&plain)
            .0
            .get("additionalModelResponseFieldPaths")
            .is_none()
    );
}

#[test]
fn a_converse_response_keeps_citations_and_input_transformations() {
    let resp = bedrock()
        .parse_converse_response(
            MODEL,
            converse_response().to_string().as_bytes(),
            None,
            1,
            None,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(
        resp.meta.input_transformations,
        vec![InputTransformation::ThinkingDropped {
            path: "messages.1.content.0".into(),
            reason: "prefix_binding_mismatch".into()
        }]
    );
    let ContentBlock::Text {
        text, citations, ..
    } = &resp.message.content[1]
    else {
        panic!("{:?}", resp.message.content);
    };
    assert_eq!(text, "Answer: 42.");
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].protocol, "bedrock");
    assert_eq!(citations[0].kind, "documentChar");
    assert_eq!(citations[0].title.as_deref(), Some("Spec"));

    // Sending the assistant turn back reproduces what Converse returned.
    let req = ChatRequest::new(
        MODEL,
        vec![
            Message::user("q"),
            resp.message.clone(),
            Message::user("next"),
        ],
    );
    let (body, warnings) = build(&req);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"text": "plain"}, cited_content()])
    );
}

#[test]
fn another_protocols_citations_are_not_replayed_on_converse() {
    let anthropic = connectllm_core::Citation::new("anthropic", "char_location");
    let turn = Message::new(
        Role::Assistant,
        vec![ContentBlock::text_with_citations("x", vec![anthropic])],
    );
    let req = ChatRequest::new(MODEL, vec![Message::user("q"), turn, Message::user("n")]);
    let (body, _) = build(&req);
    assert_eq!(body["messages"][1]["content"], json!([{"text": "x"}]));
}

#[test]
fn a_document_that_asks_for_citations_does_so_on_converse() {
    let mut extra = Map::new();
    extra.insert("citations".into(), json!({"enabled": true}));
    extra.insert("context".into(), json!("chapter 1"));
    extra.insert("title".into(), json!("ignored"));
    let doc = ContentBlock::Media {
        kind: MediaKind::Document,
        source: MediaSource::Bytes {
            mime_type: "application/pdf".into(),
            data: Bytes::from_static(b"%PDF"),
        },
        detail: None,
        cache_control: None,
        extra,
    };
    let req = ChatRequest::new(MODEL, vec![Message::new(Role::User, vec![doc])]);
    let (body, _) = build(&req);
    let block = &body["messages"][0]["content"][0]["document"];
    assert_eq!(block["citations"], json!({"enabled": true}));
    assert_eq!(block["context"], "chapter 1");
    assert_eq!(block["format"], "pdf");
}

fn event(event_type: &str, payload: Value) -> Vec<u8> {
    encode_event_stream_message(
        &[(":message-type", "event"), (":event-type", event_type)],
        payload.to_string().as_bytes(),
    )
}

#[test]
fn a_converse_stream_delivers_citations_and_input_transformations() {
    let mut wire = event("messageStart", json!({"role": "assistant"}));
    wire.extend(event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"text": "Answer: 42."}}),
    ));
    wire.extend(event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"citation": {
            "title": "Spec", "source": "doc-1",
            "sourceContent": [{"text": "the passage"}],
            "location": {"web": {"url": "https://example.com", "domain": "example.com"}}}}}),
    ));
    wire.extend(event("contentBlockStop", json!({"contentBlockIndex": 0})));
    wire.extend(event(
        "messageStop",
        json!({"stopReason": "end_turn", "additionalModelResponseFields": {
            "input_transformations": [{"type": "thinking_mismatch_allowed",
                "path": "messages.3.content.0", "reason": "prefix_binding_mismatch"}]}}),
    ));
    wire.extend(event(
        "metadata",
        json!({"usage": {"inputTokens": 1, "outputTokens": 2, "totalTokens": 3}}),
    ));
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), MODEL.into(), None, vec![]);
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    let events: Vec<_> = events.into_iter().map(Result::unwrap).collect();
    let mut acc = StreamAccumulator::new();
    for ev in &events {
        acc.push(ev);
    }
    let resp = acc.finish();
    let ContentBlock::Text {
        text, citations, ..
    } = &resp.message.content[0]
    else {
        panic!("{:?}", resp.message.content);
    };
    assert_eq!(text, "Answer: 42.");
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].kind, "web");
    assert_eq!(
        resp.meta.input_transformations,
        vec![InputTransformation::ThinkingMismatchAllowed {
            path: "messages.3.content.0".into(),
            reason: "prefix_binding_mismatch".into()
        }]
    );
}

#[test]
fn a_system_message_in_the_middle_goes_in_place_as_a_user_message_with_a_warning() {
    let req = ChatRequest::new(
        MODEL,
        vec![
            Message::user("hi"),
            Message::assistant("hello"),
            Message::user("next"),
            Message::system_reminder("be brief"),
            Message::system_in_place("always cite"),
        ],
    );
    let (body, warnings) = build(&req);
    // Nothing joins `system`: that would change what the earlier turns were answered under.
    assert!(body.get("system").is_none());
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(
        messages[2]["content"],
        json!([{"text": "next"}, {"text": "be brief"}, {"text": "always cite"}])
    );
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings[0].contains("does not clear it"), "{warnings:?}");

    // Under `Strict` the downgrade is refused.
    let strict = CallContext::pinned("test", MODEL);
    assert!(matches!(
        bedrock().build_converse_body(&strict, &req),
        Err(connectllm_core::LlmError::UnsupportedCapability { .. })
    ));
}

#[test]
fn a_converse_request_with_stop_sequences_asks_which_one_fired() {
    let mut req = ChatRequest::new(MODEL, vec![Message::user("hi")]);
    req.stop_sequences = vec!["END".into()];
    let (body, _) = build(&req);
    assert_eq!(body["inferenceConfig"]["stopSequences"], json!(["END"]));
    assert_eq!(
        body["additionalModelResponseFieldPaths"],
        json!(["/stop_sequence"])
    );
    // Both paths when both are wanted.
    req.reasoning = Some(
        ReasoningConfig::default().with_prefix_mismatch_behavior(PrefixMismatchBehavior::DropBlock),
    );
    assert_eq!(
        build(&req).0["additionalModelResponseFieldPaths"],
        json!(["/input_transformations", "/stop_sequence"])
    );
}

#[test]
fn a_converse_response_and_stream_keep_the_stop_sequence() {
    let body = json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "done"}]}},
        "stopReason": "stop_sequence",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        "additionalModelResponseFields": {"stop_sequence": "END"}
    });
    let resp = bedrock()
        .parse_converse_response(
            MODEL,
            body.to_string().as_bytes(),
            None,
            1,
            None,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(resp.meta.stop_sequence.as_deref(), Some("END"));

    let mut wire = event("messageStart", json!({"role": "assistant"}));
    wire.extend(event(
        "contentBlockDelta",
        json!({"contentBlockIndex": 0, "delta": {"text": "done"}}),
    ));
    wire.extend(event("contentBlockStop", json!({"contentBlockIndex": 0})));
    wire.extend(event(
        "messageStop",
        json!({"stopReason": "stop_sequence",
               "additionalModelResponseFields": {"stop_sequence": "END"}}),
    ));
    wire.extend(event(
        "metadata",
        json!({"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}),
    ));
    let mut dec = BedrockConverseStreamDecoder::new("bedrock".into(), MODEL.into(), None, vec![]);
    let mut events = dec.push_bytes(&wire);
    events.extend(dec.finish());
    let mut acc = StreamAccumulator::new();
    for ev in events {
        acc.push(&ev.unwrap());
    }
    assert_eq!(acc.finish().meta.stop_sequence.as_deref(), Some("END"));
}
