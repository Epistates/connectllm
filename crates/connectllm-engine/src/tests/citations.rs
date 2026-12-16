//! Anthropic text blocks that carry `citations`, and the other fields of text and tool call
//! blocks the IR does not model: they go back exactly as the API returned them, so a replayed
//! assistant turn does not differ from the response and thinking after it stays valid.

use super::dummy_transport;
use crate::auth::BearerAuthSigner;
use crate::protocols::AnthropicAdapter;
use crate::protocols::anthropic::AnthropicStreamDecoder;
use connectllm_core::{
    CallContext, ChatRequest, Citation, ContentBlock, FinishReason, Message, Role, SecretString,
    StreamAccumulator, StreamEvent, TrustedHostPolicy,
};
use serde_json::{Value, json};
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

fn replay(content: Vec<ContentBlock>) -> Value {
    let req = ChatRequest::new(
        "claude-opus-5-5",
        vec![
            Message::user("Q"),
            Message::new(Role::Assistant, content),
            Message::user("next"),
        ],
    );
    let ctx = CallContext::pinned("test", &req.model);
    let (body, _, _) = anthropic().build_request_body(&ctx, &req, false).unwrap();
    body["messages"][1]["content"].clone()
}

fn web_search_citation() -> Value {
    json!({
        "type": "web_search_result_location",
        "url": "https://docs.rs/serde",
        "title": "serde",
        "encrypted_index": "Eo8BCioIAhgB",
        "cited_text": "Serde is a framework"
    })
}

/// A realistic assistant turn: a web search, cited text, a document citation of each kind, a
/// search result citation, a tool call made by code execution, and fields the IR does not
/// know.
fn assistant_wire() -> Value {
    json!([
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
         "input": {"query": "serde"}, "caller": {"type": "direct"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
            {"type": "web_search_result", "url": "https://docs.rs/serde", "title": "serde",
             "encrypted_content": "abc", "page_age": null}]},
        {"type": "text", "text": "Serde is a framework", "citations": [web_search_citation()]},
        {"type": "text", "text": " for data.", "citations": [
            {"type": "char_location", "cited_text": "The grass is green. ",
             "document_index": 0, "document_title": "My Document",
             "start_char_index": 0, "end_char_index": 20, "file_id": null},
            {"type": "page_location", "cited_text": "Water", "document_index": 1,
             "document_title": null, "start_page_number": 1, "end_page_number": 2},
            {"type": "content_block_location", "cited_text": "Findings", "document_index": 2,
             "document_title": "Doc", "start_block_index": 0, "end_block_index": 1},
            {"type": "search_result_location", "cited_text": "hit", "source": "https://x.test",
             "title": "X", "search_result_index": 0, "start_block_index": 0,
             "end_block_index": 0, "some_future_field": {"a": [1, 2]}}]},
        {"type": "text", "text": "No citations here.", "citations": null},
        {"type": "text", "text": "Unknown field.", "future_field": {"k": true}},
        {"type": "tool_use", "id": "toolu_1", "name": "run", "input": {"a": 1},
         "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_9"}}
    ])
}

fn response_body() -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": assistant_wire(), "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
}

#[test]
fn a_unary_response_replays_exactly_with_citations_and_unmodelled_fields() {
    let resp = anthropic()
        .parse_response(
            response_body().to_string().as_bytes(),
            None,
            1,
            None,
            Vec::new(),
        )
        .unwrap();
    let ContentBlock::Text { citations, .. } = &resp.message.content[3] else {
        panic!("expected the cited text block");
    };
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].kind, "web_search_result_location");
    assert_eq!(citations[0].url.as_deref(), Some("https://docs.rs/serde"));
    assert_eq!(citations[0].extra["encrypted_index"], "Eo8BCioIAhgB");
    assert_eq!(replay(resp.message.content), assistant_wire());
}

#[test]
fn a_batch_result_row_replays_exactly() {
    // A batch result row is parsed from a value, not bytes.
    let resp = anthropic()
        .parse_response_value(response_body(), None, 1, None, Vec::new())
        .unwrap();
    assert_eq!(replay(resp.message.content), assistant_wire());
}

fn block(index: usize, content_block: Value, deltas: Vec<Value>) -> Vec<Value> {
    let mut out = vec![json!({"type": "content_block_start", "index": index,
                               "content_block": content_block})];
    for delta in deltas {
        out.push(json!({"type": "content_block_delta", "index": index, "delta": delta}));
    }
    out.push(json!({"type": "content_block_stop", "index": index}));
    out
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect()
}

fn decode(frames: &[Value]) -> Vec<StreamEvent> {
    let mut dec = AnthropicStreamDecoder::new(
        "anthropic".into(),
        "claude-opus-5-5".into(),
        None,
        Vec::new(),
    );
    let mut events: Vec<StreamEvent> = dec
        .push_bytes(sse(frames).as_bytes())
        .into_iter()
        .map(Result::unwrap)
        .collect();
    events.extend(dec.finish().into_iter().map(Result::unwrap));
    events
}

fn streamed_frames() -> Vec<Value> {
    let mut frames = vec![json!({"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}}})];
    frames.extend(block(
        0,
        json!({"type": "text", "text": "", "citations": []}),
        vec![
            json!({"type": "text_delta", "text": "Serde is "}),
            json!({"type": "text_delta", "text": "a framework"}),
            json!({"type": "citations_delta", "citation": web_search_citation()}),
            json!({"type": "citations_delta", "citation": {
                "type": "char_location", "cited_text": "The grass", "document_index": 0,
                "document_title": "My Document", "start_char_index": 0, "end_char_index": 9,
                "file_id": null}}),
        ],
    ));
    frames.extend(block(
        1,
        json!({"type": "text", "text": "", "citations": [], "future_field": {"k": true}}),
        vec![json!({"type": "text_delta", "text": "Unknown field."})],
    ));
    frames.extend(block(
        2,
        json!({"type": "tool_use", "id": "toolu_1", "name": "run", "input": {},
               "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_9"}}),
        vec![json!({"type": "input_json_delta", "partial_json": "{\"a\": 1}"})],
    ));
    frames.push(
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                       "usage": {"output_tokens": 9}}),
    );
    frames.push(json!({"type": "message_stop"}));
    frames
}

#[test]
fn citations_delta_events_carry_the_whole_citation() {
    let events = decode(&streamed_frames());
    let citations: Vec<&Citation> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation {
                block_index: 0,
                citation: Some(c),
                ..
            } => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].to_wire(), web_search_citation());
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::BlockExtra { block_index: 1, extra } if extra.get("future_field").is_some()
            && !extra.contains_key("citations")
    )));
}

#[test]
fn a_streamed_response_replays_with_its_citations_and_unmodelled_fields() {
    let mut acc = StreamAccumulator::new();
    for event in decode(&streamed_frames()) {
        acc.push(&event);
    }
    let resp = acc.try_finish().unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
    // The citations are in the block, so nothing is parked in `raw`.
    assert!(resp.raw.is_none());
    assert_eq!(
        replay(resp.message.content),
        json!([
            {"type": "text", "text": "Serde is a framework", "citations": [
                web_search_citation(),
                {"type": "char_location", "cited_text": "The grass", "document_index": 0,
                 "document_title": "My Document", "start_char_index": 0, "end_char_index": 9,
                 "file_id": null}]},
            {"type": "text", "text": "Unknown field.", "future_field": {"k": true}},
            {"type": "tool_use", "id": "toolu_1", "name": "run", "input": {"a": 1},
             "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_9"}}
        ])
    );
}

#[test]
fn another_protocols_citations_are_not_sent_to_anthropic() {
    let mut foreign = Citation::new("open_responses", "url_citation");
    foreign.url = Some("https://x.test".into());
    let content = vec![ContentBlock::text_with_citations(
        "text",
        vec![
            foreign,
            Citation::from_wire("anthropic", &web_search_citation()).unwrap(),
        ],
    )];
    assert_eq!(
        replay(content),
        json!([{"type": "text", "text": "text", "citations": [web_search_citation()]}])
    );
}

#[test]
fn citation_wire_round_trip_keeps_fields_that_are_not_strings() {
    // A `title` that is null stays where it was rather than becoming a missing field.
    let wire = json!({"type": "page_location", "title": null, "url": 3, "cited_text": "x",
                      "start_page_number": 1});
    let citation = Citation::from_wire("anthropic", &wire).unwrap();
    assert_eq!(citation.title, None);
    assert_eq!(citation.cited_text.as_deref(), Some("x"));
    assert_eq!(citation.to_wire(), wire);
    assert!(Citation::from_wire("anthropic", &json!("nope")).is_none());
}

#[test]
fn the_ir_serializes_citations_and_extras_and_reads_old_json_without_them() {
    let mut block = ContentBlock::text_with_citations(
        "t",
        vec![Citation::from_wire("anthropic", &web_search_citation()).unwrap()],
    );
    if let ContentBlock::Text { extra, .. } = &mut block {
        extra.insert("future_field".into(), json!(1));
    }
    let wire = serde_json::to_value(&block).unwrap();
    assert_eq!(serde_json::from_value::<ContentBlock>(wire).unwrap(), block);
    let old: ContentBlock = serde_json::from_value(json!({"type": "text", "text": "t"})).unwrap();
    assert_eq!(old, ContentBlock::text("t"));
    let old: ContentBlock =
        serde_json::from_value(json!({"type": "tool_use", "id": "i", "name": "n", "input": {}}))
            .unwrap();
    assert!(matches!(old, ContentBlock::ToolUse { extra, .. } if extra.is_empty()));
}
