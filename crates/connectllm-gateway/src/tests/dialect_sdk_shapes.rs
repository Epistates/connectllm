//! Stream and unary renderings agree as the official SDKs see them.
//!
//! Each accumulator below mirrors how a client SDK folds a stream into a response object:
//!
//! - OpenAI Responses: `ResponseStreamState` in the Python SDK (a snapshot built from
//!   `response.created`, `output_item.added`, `content_part.added` and the deltas; the final
//!   value is `response.completed.response`), with Codex's use of `output_item.done` items.
//! - Anthropic Messages: `accumulate_event` in the Python SDK's `MessageStream`.
//! - OpenAI Chat Completions: `ChatCompletionStreamState` in the Python SDK, which merges each
//!   chunk's `delta` into the message with `accumulate_delta` (strings concatenate, `tool_calls`
//!   entries merge by `index`) and takes `finish_reason` and `usage` from the chunks that carry
//!   them.
//! - Gemini: concatenating the chunks' parts, merging text deltas and the empty-text part that
//!   carries a closing thought signature.
//!
//! For each scenario the engine events are folded with
//! [`StreamAccumulator`](connectllm_core::StreamAccumulator) and rendered unary; the stream of
//! the same events, accumulated, must equal that unary object.

use crate::dialects::{IngressDialect, SseDialectRenderer, render_response};
use connectllm_core::{
    FinishReason, OpaqueToken, ResponseMeta, StreamAccumulator, StreamEvent, Usage,
};
use serde_json::{Value, json};

const MODEL: &str = "model-x";

fn response_id(dialect: IngressDialect) -> &'static str {
    match dialect {
        IngressDialect::OpenResponses => "resp_sdk",
        IngressDialect::AnthropicMessages => "msg_sdk",
        IngressDialect::OpenAiChat => "chatcmpl-sdk",
        _ => "sdk",
    }
}

/// The protocol of signatures an upstream of `dialect`'s API issues.
fn own_signature(dialect: IngressDialect, value: &str) -> OpaqueToken {
    match dialect {
        IngressDialect::OpenResponses => {
            OpaqueToken::new("open_responses", value).with_item_id("rs_upstream")
        }
        other => OpaqueToken::new(other.opaque_protocol(), value),
    }
}

fn text(block_index: usize, text: &str) -> StreamEvent {
    StreamEvent::TextDelta {
        block_index,
        text: text.into(),
        logprob: None,
    }
}

fn tool(block_index: usize, id: &str, name: &str, parts: &[&str]) -> Vec<StreamEvent> {
    let mut events = vec![StreamEvent::ToolUseStart {
        block_index,
        id: id.into(),
        name: name.into(),
        provider_item_id: None,
    }];
    events.extend(parts.iter().map(|p| StreamEvent::ToolUseInputDelta {
        block_index,
        partial_json: (*p).into(),
    }));
    events.push(StreamEvent::ToolUseEnd { block_index });
    events
}

#[derive(Clone, Copy, Debug)]
enum Scenario {
    Text,
    TextAndTool,
    ParallelTools,
    ReasoningAndTool,
    Refusal,
    LengthCutoff,
}

const SCENARIOS: [Scenario; 6] = [
    Scenario::Text,
    Scenario::TextAndTool,
    Scenario::ParallelTools,
    Scenario::ReasoningAndTool,
    Scenario::Refusal,
    Scenario::LengthCutoff,
];

/// The engine events of `scenario` as an upstream of `dialect`'s API would produce them.
fn events(scenario: Scenario, dialect: IngressDialect) -> Vec<StreamEvent> {
    let mut events = vec![StreamEvent::MessageStart {
        endpoint: "upstream".into(),
        model: MODEL.into(),
        provider_request_id: None,
    }];
    let mut usage = Usage::default();
    usage.input_tokens = 120;
    usage.output_tokens = 40;
    usage.cached_input_tokens = Some(20);
    let mut meta = ResponseMeta::default();
    let finish_reason = match scenario {
        Scenario::Text => {
            events.extend([text(0, "Hel"), text(0, "lo, "), text(0, "world.")]);
            FinishReason::Stop
        }
        Scenario::TextAndTool => {
            events.push(text(0, "Let me look."));
            events.extend(tool(1, "call_a", "lookup", &["{\"q\":", "\"rust\"}"]));
            FinishReason::ToolCalls
        }
        Scenario::ParallelTools => {
            events.extend(tool(0, "call_a", "weather", &["{\"city\":\"Oslo\"}"]));
            events.extend(tool(1, "call_b", "weather", &["{\"city\":", "\"Lima\"}"]));
            FinishReason::ToolCalls
        }
        Scenario::ReasoningAndTool => {
            usage.reasoning_tokens = Some(12);
            if dialect == IngressDialect::OpenResponses {
                // The Responses adapter names the item when `output_item.added` arrives.
                events.push(StreamEvent::ReasoningStart {
                    block_index: 0,
                    item_id: Some("rs_upstream".into()),
                });
            }
            for delta in ["Weighing ", "the options."] {
                events.push(StreamEvent::ReasoningDelta {
                    block_index: 0,
                    text_delta: Some(delta.into()),
                    summary_delta: None,
                    summary_index: 0,
                });
            }
            events.push(StreamEvent::ReasoningSignature {
                block_index: 0,
                signature: own_signature(dialect, "sig_thinking"),
                redacted: false,
            });
            let mut next = 1;
            if dialect == IngressDialect::GeminiGenerate {
                // Gemini signs the function call part itself; the engine emits that signature
                // on its own block just before the call.
                events.push(StreamEvent::ReasoningSignature {
                    block_index: 1,
                    signature: own_signature(dialect, "sig_call"),
                    redacted: false,
                });
                next = 2;
            }
            events.extend(tool(next, "call_a", "lookup", &["{}"]));
            FinishReason::ToolCalls
        }
        Scenario::Refusal => {
            events.push(text(0, "I can't help with that."));
            meta.stop_details = Some(json!({
                "type": "refusal",
                "category": "cyber",
                "explanation": "The request asks for malware."
            }));
            FinishReason::Refusal
        }
        Scenario::LengthCutoff => {
            events.extend([text(0, "The answer is"), text(0, " long and")]);
            FinishReason::Length
        }
    };
    meta.resolved_model = MODEL.into();
    meta.resolved_endpoint = "upstream".into();
    meta.provider_response_id = Some(response_id(dialect).into());
    events.push(StreamEvent::MessageEnd {
        finish_reason,
        usage,
        meta,
    });
    events
}

/// The unary rendering of `events` and the frames of their stream.
fn render_both(dialect: IngressDialect, events: &[StreamEvent]) -> (Value, Vec<String>) {
    let mut acc = StreamAccumulator::new();
    for ev in events {
        acc.push(ev);
    }
    let unary = render_response(dialect, &acc.finish());
    let mut renderer = SseDialectRenderer::with_id(dialect, Some(response_id(dialect).into()));
    let frames = events.iter().flat_map(|ev| renderer.render(ev)).collect();
    assert!(!renderer.failed());
    (unary, frames)
}

/// `(event name, data)` of an SSE frame.
fn parse_frame(frame: &str) -> (Option<String>, Value) {
    assert!(frame.ends_with("\n\n"), "unterminated frame {frame:?}");
    let name = frame
        .lines()
        .find_map(|l| l.strip_prefix("event: "))
        .map(str::to_string);
    let data = frame
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .expect("a data line");
    (name, serde_json::from_str(data).expect("JSON data"))
}

/// Folds a Responses stream as `ResponseStreamState` does, checking each `done` event against
/// the snapshot, and returns the terminal event's response.
fn accumulate_responses(frames: &[String]) -> Value {
    let mut snapshot = Value::Null;
    let mut terminal = None;
    for (seq, frame) in frames.iter().enumerate() {
        let (name, ev) = parse_frame(frame);
        assert_eq!(name.as_deref(), ev["type"].as_str());
        assert_eq!(ev["sequence_number"], seq);
        assert!(terminal.is_none(), "event after the terminal event: {ev}");
        let oi = ev["output_index"].as_u64().unwrap_or(0) as usize;
        let ty = ev["type"].as_str().unwrap();
        match ty {
            "response.created" => {
                assert_eq!(ev["response"]["status"], "in_progress");
                assert_eq!(ev["response"]["output"], json!([]));
                snapshot = ev["response"].clone();
            }
            "response.in_progress" => assert_eq!(ev["response"]["id"], snapshot["id"]),
            "response.output_item.added" => {
                let output = snapshot["output"].as_array_mut().unwrap();
                assert_eq!(oi, output.len(), "output indexes are contiguous");
                output.push(ev["item"].clone());
            }
            "response.content_part.added" => {
                let item = &mut snapshot["output"][oi];
                assert_eq!(ev["item_id"], item["id"]);
                let content = item["content"].as_array_mut().unwrap();
                assert_eq!(ev["content_index"], content.len());
                content.push(ev["part"].clone());
            }
            "response.output_text.delta" => {
                let item = &mut snapshot["output"][oi];
                assert_eq!(ev["item_id"], item["id"]);
                assert!(ev["logprobs"].is_array());
                let part = &mut item["content"][ev["content_index"].as_u64().unwrap() as usize];
                assert_eq!(part["type"], "output_text");
                let text = format!(
                    "{}{}",
                    part["text"].as_str().unwrap(),
                    ev["delta"].as_str().unwrap()
                );
                part["text"] = json!(text);
            }
            "response.output_text.annotation.added" => {
                let item = &mut snapshot["output"][oi];
                assert_eq!(ev["item_id"], item["id"]);
                let part = &mut item["content"][ev["content_index"].as_u64().unwrap() as usize];
                let annotations = part["annotations"].as_array_mut().unwrap();
                assert_eq!(ev["annotation_index"], annotations.len());
                annotations.push(ev["annotation"].clone());
            }
            "response.output_text.done" => {
                let part = &snapshot["output"][oi]["content"]
                    [ev["content_index"].as_u64().unwrap() as usize];
                assert_eq!(ev["text"], part["text"]);
                assert_eq!(ev["item_id"], snapshot["output"][oi]["id"]);
            }
            "response.content_part.done" => {
                let part = &snapshot["output"][oi]["content"]
                    [ev["content_index"].as_u64().unwrap() as usize];
                assert_eq!(&ev["part"], part);
            }
            "response.function_call_arguments.delta" => {
                let item = &mut snapshot["output"][oi];
                assert_eq!(ev["item_id"], item["id"]);
                let args = format!(
                    "{}{}",
                    item["arguments"].as_str().unwrap(),
                    ev["delta"].as_str().unwrap()
                );
                item["arguments"] = json!(args);
            }
            "response.function_call_arguments.done" => {
                let item = &snapshot["output"][oi];
                assert_eq!(ev["item_id"], item["id"]);
                assert_eq!(ev["arguments"], item["arguments"]);
            }
            "response.reasoning_summary_part.added" => {
                let summary = snapshot["output"][oi]["summary"].as_array_mut().unwrap();
                assert_eq!(ev["summary_index"], summary.len());
                summary.push(ev["part"].clone());
            }
            "response.reasoning_summary_text.delta" => {
                let part = &mut snapshot["output"][oi]["summary"]
                    [ev["summary_index"].as_u64().unwrap() as usize];
                let text = format!(
                    "{}{}",
                    part["text"].as_str().unwrap(),
                    ev["delta"].as_str().unwrap()
                );
                part["text"] = json!(text);
            }
            "response.reasoning_summary_text.done" | "response.reasoning_summary_part.done" => {
                let part = &snapshot["output"][oi]["summary"]
                    [ev["summary_index"].as_u64().unwrap() as usize];
                let text = ev.get("text").unwrap_or(&ev["part"]["text"]);
                assert_eq!(text, &part["text"]);
            }
            "response.output_item.done" => {
                let done = &ev["item"];
                let mut expected = snapshot["output"][oi].clone();
                expected["status"] = done["status"].clone();
                if done["type"] == "reasoning" {
                    // The encrypted content arrives with the signature, after the item was
                    // added. The id may not change: accumulators key items by it.
                    if let Some(enc) = done.get("encrypted_content") {
                        expected["encrypted_content"] = enc.clone();
                    }
                }
                assert_eq!(
                    &expected, done,
                    "done item differs from the accumulated item"
                );
                snapshot["output"][oi] = done.clone();
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                assert_eq!(ev["response"]["output"], snapshot["output"]);
                terminal = Some(ev["response"].clone());
            }
            other => panic!("unexpected event {other}"),
        }
    }
    terminal.expect("a terminal event")
}

/// Folds an Anthropic stream as the SDK's `accumulate_event` does.
fn accumulate_anthropic(frames: &[String]) -> Value {
    let mut snapshot = Value::Null;
    let mut json_bufs: Vec<String> = Vec::new();
    let mut stopped = false;
    for frame in frames {
        let (name, ev) = parse_frame(frame);
        assert_eq!(name.as_deref(), ev["type"].as_str());
        assert!(!stopped, "event after message_stop");
        match ev["type"].as_str().unwrap() {
            "message_start" => snapshot = ev["message"].clone(),
            "ping" => {}
            "content_block_start" => {
                let content = snapshot["content"].as_array_mut().unwrap();
                assert_eq!(ev["index"], content.len(), "block indexes are contiguous");
                content.push(ev["content_block"].clone());
                json_bufs.push(String::new());
            }
            "content_block_delta" => {
                let index = ev["index"].as_u64().unwrap() as usize;
                let block = &mut snapshot["content"][index];
                let delta = &ev["delta"];
                let append = |block: &mut Value, field: &str, add: &Value| {
                    let joined = format!(
                        "{}{}",
                        block[field].as_str().unwrap(),
                        add.as_str().unwrap()
                    );
                    block[field] = json!(joined);
                };
                match delta["type"].as_str().unwrap() {
                    "text_delta" => append(block, "text", &delta["text"]),
                    "thinking_delta" => append(block, "thinking", &delta["thinking"]),
                    "signature_delta" => block["signature"] = delta["signature"].clone(),
                    "input_json_delta" => {
                        json_bufs[index].push_str(delta["partial_json"].as_str().unwrap());
                        block["input"] =
                            serde_json::from_str(&json_bufs[index]).unwrap_or(json!({}));
                    }
                    other => panic!("unexpected delta {other}"),
                }
            }
            "content_block_stop" => {
                assert!((ev["index"].as_u64().unwrap() as usize) < json_bufs.len());
            }
            "message_delta" => {
                snapshot["stop_reason"] = ev["delta"]["stop_reason"].clone();
                snapshot["stop_sequence"] = ev["delta"]["stop_sequence"].clone();
                if let Some(details) = ev["delta"].get("stop_details").filter(|d| !d.is_null()) {
                    snapshot["stop_details"] = details.clone();
                }
                let usage = &ev["usage"];
                snapshot["usage"]["output_tokens"] = usage["output_tokens"].clone();
                for field in [
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                    "server_tool_use",
                ] {
                    if let Some(v) = usage.get(field).filter(|v| !v.is_null()) {
                        snapshot["usage"][field] = v.clone();
                    }
                }
            }
            "message_stop" => stopped = true,
            other => panic!("unexpected event {other}"),
        }
    }
    assert!(stopped, "stream ended without message_stop");
    snapshot
}

/// The Python SDK's `accumulate_delta`: a missing or null field takes the delta's value,
/// `index` and `type` are replaced, strings concatenate, numbers add, objects merge, and lists
/// of objects merge entry by entry at each entry's `index`.
fn accumulate_delta(acc: &mut Value, delta: &Value) {
    for (key, delta_value) in delta.as_object().unwrap() {
        let slot = &mut acc[key.as_str()];
        if slot.is_null() || key == "index" || key == "type" {
            *slot = delta_value.clone();
            continue;
        }
        match (slot, delta_value) {
            (Value::String(acc), Value::String(add)) => acc.push_str(add),
            (Value::Number(acc), Value::Number(add)) => {
                *acc = (acc.as_u64().unwrap() + add.as_u64().unwrap()).into();
            }
            (acc @ Value::Object(_), Value::Object(_)) => accumulate_delta(acc, delta_value),
            (Value::Array(acc), Value::Array(entries)) => {
                for entry in entries {
                    let index = entry["index"]
                        .as_u64()
                        .expect("list entries carry an index");
                    match acc.get_mut(index as usize) {
                        Some(existing) => accumulate_delta(existing, entry),
                        None => {
                            assert_eq!(index as usize, acc.len(), "tool indexes are contiguous");
                            acc.push(entry.clone());
                        }
                    }
                }
            }
            (acc, add) => panic!("cannot merge {add} into {acc}"),
        }
    }
}

/// Folds a Chat Completions stream as the Python SDK's `ChatCompletionStreamState` does and
/// returns the completion it builds.
fn accumulate_chat(frames: &[String]) -> Value {
    let mut snapshot = Value::Null;
    let mut done = false;
    for frame in frames {
        assert!(!done, "chunk after [DONE]");
        assert!(frame.ends_with("\n\n"), "unterminated frame {frame:?}");
        assert!(
            !frame.contains("event: "),
            "Chat streams have no event names"
        );
        let data = frame
            .strip_prefix("data: ")
            .expect("a data line")
            .trim_end();
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        assert_eq!(chunk["object"], "chat.completion.chunk");
        if snapshot.is_null() {
            snapshot = json!({
                "id": chunk["id"],
                "object": "chat.completion",
                "created": chunk["created"],
                "model": chunk["model"],
                "choices": [],
            });
        }
        // Every chunk of one completion carries the same id and creation time.
        assert_eq!(chunk["id"], snapshot["id"]);
        assert_eq!(chunk["created"], snapshot["created"]);
        snapshot["model"] = chunk["model"].clone();
        for choice in chunk["choices"].as_array().unwrap() {
            let index = choice["index"].as_u64().unwrap() as usize;
            let choices = snapshot["choices"].as_array_mut().unwrap();
            if choices.len() == index {
                choices.push(json!({"index": index, "message": {}, "finish_reason": null}));
            }
            let slot = &mut choices[index];
            accumulate_delta(&mut slot["message"], &choice["delta"]);
            if !choice["finish_reason"].is_null() {
                slot["finish_reason"] = choice["finish_reason"].clone();
            }
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            snapshot["usage"] = chunk["usage"].clone();
        }
    }
    assert!(done, "stream ended without [DONE]");
    // The SDK's typed message has no `index` on its tool calls.
    for call in snapshot
        .pointer_mut("/choices/0/message/tool_calls")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        call.as_object_mut().unwrap().remove("index");
    }
    snapshot
}

/// Concatenates Gemini chunks into one response.
fn accumulate_gemini(frames: &[String]) -> Value {
    let mut parts: Vec<Value> = Vec::new();
    let (mut finish, mut usage, mut model) = (Value::Null, Value::Null, Value::Null);
    for frame in frames {
        let (name, chunk) = parse_frame(frame);
        assert!(name.is_none(), "Gemini streams have no event names");
        let candidate = &chunk["candidates"][0];
        for part in candidate["content"]["parts"].as_array().unwrap() {
            let mergeable = parts.last().is_some_and(|last: &Value| {
                last.get("text").is_some()
                    && part.get("text").is_some()
                    && last.get("thought") == part.get("thought")
            });
            let last_signed = parts
                .last()
                .is_some_and(|l| l.get("thoughtSignature").is_some());
            let incoming_signed = part.get("thoughtSignature").is_some();
            if mergeable && !incoming_signed {
                let last = parts.last_mut().unwrap();
                let joined = format!(
                    "{}{}",
                    last["text"].as_str().unwrap(),
                    part["text"].as_str().unwrap()
                );
                last["text"] = json!(joined);
            } else if mergeable && !last_signed && part["text"] == "" {
                parts.last_mut().unwrap()["thoughtSignature"] = part["thoughtSignature"].clone();
            } else {
                parts.push(part.clone());
            }
        }
        if let Some(f) = candidate.get("finishReason") {
            finish = f.clone();
        }
        if let Some(u) = chunk.get("usageMetadata") {
            usage = u.clone();
        }
        if let Some(m) = chunk.get("modelVersion") {
            model = m.clone();
        }
    }
    json!({
        "modelVersion": model,
        "candidates": [{
            "index": 0,
            "finishReason": finish,
            "content": {"role": "model", "parts": parts}
        }],
        "usageMetadata": usage
    })
}

#[test]
fn responses_stream_accumulates_to_the_unary_response() {
    let dialect = IngressDialect::OpenResponses;
    for scenario in SCENARIOS {
        let (mut unary, frames) = render_both(dialect, &events(scenario, dialect));
        let mut streamed = accumulate_responses(&frames);
        // Both carry the time they were rendered.
        unary["created_at"] = json!(0);
        streamed["created_at"] = json!(0);
        assert_eq!(streamed, unary, "{scenario:?}");
    }
}

#[test]
fn anthropic_stream_accumulates_to_the_unary_message() {
    let dialect = IngressDialect::AnthropicMessages;
    for scenario in SCENARIOS {
        let (unary, frames) = render_both(dialect, &events(scenario, dialect));
        assert_eq!(accumulate_anthropic(&frames), unary, "{scenario:?}");
    }
}

#[test]
fn chat_stream_accumulates_to_the_unary_completion() {
    let dialect = IngressDialect::OpenAiChat;
    for scenario in SCENARIOS {
        let (mut unary, frames) = render_both(dialect, &events(scenario, dialect));
        let mut streamed = accumulate_chat(&frames);
        // Both carry the time they were rendered.
        unary["created"] = json!(0);
        streamed["created"] = json!(0);
        assert_eq!(streamed, unary, "{scenario:?}");
    }
}

#[test]
fn gemini_stream_accumulates_to_the_unary_response() {
    let dialect = IngressDialect::GeminiGenerate;
    for scenario in SCENARIOS {
        let (unary, frames) = render_both(dialect, &events(scenario, dialect));
        assert_eq!(accumulate_gemini(&frames), unary, "{scenario:?}");
    }
}

#[test]
fn scenarios_render_what_clients_expect() {
    let render = |scenario, dialect| render_both(dialect, &events(scenario, dialect)).0;
    let responses = IngressDialect::OpenResponses;
    let cut = render(Scenario::LengthCutoff, responses);
    assert_eq!(cut["status"], "incomplete");
    assert_eq!(cut["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(cut["output"][0]["status"], "incomplete");
    let reasoning = render(Scenario::ReasoningAndTool, responses);
    assert_eq!(reasoning["output"][0]["id"], "rs_upstream");
    assert_eq!(reasoning["output"][0]["encrypted_content"], "sig_thinking");
    assert_eq!(
        reasoning["output"][0]["summary"][0]["text"],
        "Weighing the options."
    );
    let parallel = render(Scenario::ParallelTools, responses);
    assert_eq!(parallel["output"][1]["arguments"], "{\"city\":\"Lima\"}");

    let anthropic = IngressDialect::AnthropicMessages;
    let refusal = render(Scenario::Refusal, anthropic);
    assert_eq!(refusal["stop_reason"], "refusal");
    assert_eq!(refusal["stop_details"]["category"], "cyber");
    let thinking = render(Scenario::ReasoningAndTool, anthropic);
    assert_eq!(
        thinking["content"][0],
        json!({"type":"thinking","thinking":"Weighing the options.","signature":"sig_thinking"})
    );
    assert_eq!(
        render(Scenario::LengthCutoff, anthropic)["stop_reason"],
        "max_tokens"
    );

    let chat = IngressDialect::OpenAiChat;
    let tools = render(Scenario::ParallelTools, chat);
    let message = &tools["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null);
    assert_eq!(message["tool_calls"][1]["id"], "call_b");
    assert_eq!(
        message["tool_calls"][1]["function"]["arguments"],
        "{\"city\":\"Lima\"}"
    );
    let reasoning = render(Scenario::ReasoningAndTool, chat);
    let message = &reasoning["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Weighing the options.");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
    assert_eq!(
        reasoning["usage"]["completion_tokens_details"]["reasoning_tokens"],
        12
    );
    assert_eq!(
        render(Scenario::LengthCutoff, chat)["choices"][0]["finish_reason"],
        "length"
    );

    let gemini = IngressDialect::GeminiGenerate;
    let signed = render(Scenario::ReasoningAndTool, gemini);
    assert_eq!(
        signed["candidates"][0]["content"]["parts"],
        json!([
            {"thought":true,"text":"Weighing the options.","thoughtSignature":"sig_thinking"},
            {"functionCall":{"id":"call_a","name":"lookup","args":{}},"thoughtSignature":"sig_call"}
        ])
    );
    assert_eq!(
        render(Scenario::Refusal, gemini)["candidates"][0]["finishReason"],
        "SAFETY"
    );
}

/// A Responses reasoning item keeps the id it was added with through its deltas and `done`,
/// whichever upstream produced it, so accumulators that key items by id see one item.
#[test]
fn responses_reasoning_items_keep_their_id_from_added_to_done() {
    let dialect = IngressDialect::OpenResponses;
    let start = |id: &str| StreamEvent::ReasoningStart {
        block_index: 0,
        item_id: Some(id.into()),
    };
    let summary = |delta: &str| StreamEvent::ReasoningDelta {
        block_index: 0,
        text_delta: None,
        summary_delta: Some(delta.into()),
        summary_index: 0,
    };
    let signed = |token: OpaqueToken| StreamEvent::ReasoningSignature {
        block_index: 0,
        signature: token,
        redacted: false,
    };
    let cases: [(&str, Vec<StreamEvent>, &str); 4] = [
        (
            "encrypted, no summary",
            vec![
                start("rs_enc"),
                signed(OpaqueToken::new("open_responses", "enc").with_item_id("rs_enc")),
            ],
            "rs_enc",
        ),
        (
            "stored: an id and no encrypted content",
            vec![
                start("rs_stored"),
                summary("Thinking."),
                signed(OpaqueToken::new("open_responses", "").with_item_id("rs_stored")),
            ],
            "rs_stored",
        ),
        (
            "summary then encrypted content",
            vec![
                start("rs_both"),
                summary("Plan"),
                summary(" ahead."),
                signed(OpaqueToken::new("open_responses", "enc").with_item_id("rs_both")),
            ],
            "rs_both",
        ),
        (
            "another provider's reasoning",
            vec![
                StreamEvent::ReasoningDelta {
                    block_index: 0,
                    text_delta: Some("Hmm.".into()),
                    summary_delta: None,
                    summary_index: 0,
                },
                signed(OpaqueToken::new("anthropic", "sig")),
            ],
            "rs_sdk_0",
        ),
    ];
    for (case, reasoning, id) in cases {
        let mut events = vec![StreamEvent::MessageStart {
            endpoint: "upstream".into(),
            model: MODEL.into(),
            provider_request_id: None,
        }];
        events.extend(reasoning);
        events.push(text(1, "Done."));
        let mut meta = ResponseMeta::default();
        meta.resolved_model = MODEL.into();
        meta.provider_response_id = Some(response_id(dialect).into());
        events.push(StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        });
        let (mut unary, frames) = render_both(dialect, &events);
        let added: Vec<Value> = frames
            .iter()
            .map(|f| parse_frame(f).1)
            .filter(|ev| ev["type"] == "response.output_item.added")
            .collect();
        assert_eq!(added[0]["item"]["id"], id, "{case}");
        let mut streamed = accumulate_responses(&frames);
        unary["created_at"] = json!(0);
        streamed["created_at"] = json!(0);
        assert_eq!(streamed, unary, "{case}");
        assert_eq!(unary["output"][0]["id"], id, "{case}");
    }
}

/// A two-part reasoning summary at `block_index`, as the Responses adapter streams it: each
/// part opens with an empty delta and gets two deltas.
fn summary_parts(block_index: usize) -> Vec<StreamEvent> {
    [
        (0, ""),
        (0, "Plan"),
        (0, " ahead."),
        (1, ""),
        (1, "Check"),
        (1, " twice."),
    ]
    .into_iter()
    .map(|(summary_index, delta)| StreamEvent::ReasoningDelta {
        block_index,
        text_delta: None,
        summary_delta: Some(delta.into()),
        summary_index,
    })
    .collect()
}

/// Summary parts stay separate parts for a Responses client, streamed and unary, and come
/// back as the same parts when the client replays the item. Clients of APIs without parts
/// see one text with the parts separated the same way in the stream and the unary response.
#[test]
fn reasoning_summary_parts_stay_separate() {
    let mut events = vec![
        StreamEvent::MessageStart {
            endpoint: "upstream".into(),
            model: MODEL.into(),
            provider_request_id: None,
        },
        StreamEvent::ReasoningStart {
            block_index: 0,
            item_id: Some("rs_parts".into()),
        },
    ];
    events.extend(summary_parts(0));
    events.push(StreamEvent::ReasoningSignature {
        block_index: 0,
        signature: OpaqueToken::new("open_responses", "enc").with_item_id("rs_parts"),
        redacted: false,
    });
    events.push(text(1, "Done."));
    for dialect in [
        IngressDialect::OpenResponses,
        IngressDialect::AnthropicMessages,
        IngressDialect::OpenAiChat,
        IngressDialect::GeminiGenerate,
    ] {
        let mut events = events.clone();
        let mut meta = ResponseMeta::default();
        meta.resolved_model = MODEL.into();
        meta.provider_response_id = Some(response_id(dialect).into());
        events.push(StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        });
        let (mut unary, frames) = render_both(dialect, &events);
        let mut streamed = match dialect {
            IngressDialect::OpenResponses => accumulate_responses(&frames),
            IngressDialect::AnthropicMessages => accumulate_anthropic(&frames),
            IngressDialect::OpenAiChat => accumulate_chat(&frames),
            _ => accumulate_gemini(&frames),
        };
        match dialect {
            IngressDialect::OpenResponses => {
                unary["created_at"] = json!(0);
                streamed["created_at"] = json!(0);
                assert_eq!(
                    unary["output"][0]["summary"],
                    json!([{"type": "summary_text", "text": "Plan ahead."},
                           {"type": "summary_text", "text": "Check twice."}])
                );
                let indices: Vec<(String, u64)> = frames
                    .iter()
                    .map(|f| parse_frame(f).1)
                    .filter(|ev| ev["type"].as_str().unwrap().contains("reasoning_summary"))
                    .map(|ev| {
                        (
                            ev["type"].as_str().unwrap().to_string(),
                            ev["summary_index"].as_u64().unwrap(),
                        )
                    })
                    .collect();
                let expected: Vec<(String, u64)> = [
                    ("part.added", 0),
                    ("text.delta", 0),
                    ("text.delta", 0),
                    ("text.done", 0),
                    ("part.done", 0),
                    ("part.added", 1),
                    ("text.delta", 1),
                    ("text.delta", 1),
                    ("text.done", 1),
                    ("part.done", 1),
                ]
                .into_iter()
                .map(|(t, i)| {
                    let kind = if t.starts_with("part") {
                        t.replace("part", "response.reasoning_summary_part")
                    } else {
                        t.replace("text", "response.reasoning_summary_text")
                    };
                    (kind, i)
                })
                .collect();
                assert_eq!(indices, expected);

                // The client sends the item back; the engine gets the same two parts.
                let back = history(dialect, &unary);
                let replayed: Vec<_> = back.request.messages[1]
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        connectllm_core::ContentBlock::Reasoning(rb) => Some(rb.summary.clone()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(replayed, [vec!["Plan ahead.", "Check twice."]]);
            }
            IngressDialect::AnthropicMessages => {
                assert_eq!(
                    unary["content"][0]["thinking"],
                    "Plan ahead.\n\nCheck twice."
                );
            }
            IngressDialect::OpenAiChat => {
                assert_eq!(
                    unary["choices"][0]["message"]["reasoning_content"],
                    "Plan ahead.\n\nCheck twice."
                );
            }
            _ => {
                assert_eq!(
                    unary["candidates"][0]["content"]["parts"][0]["text"],
                    "Plan ahead.\n\nCheck twice."
                );
            }
        }
        assert_eq!(streamed, unary, "{dialect:?}");

        // A client without summary parts gets them back to the upstream through the envelope,
        // from the unary response and from the stream alike.
        if matches!(
            dialect,
            IngressDialect::AnthropicMessages | IngressDialect::GeminiGenerate
        ) {
            for rendered in [&unary, &streamed] {
                let back = history(dialect, rendered);
                let signed: Vec<_> = back.request.messages[1]
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        connectllm_core::ContentBlock::Reasoning(rb) if rb.signature.is_some() => {
                            Some((rb.summary.clone(), rb.text.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    signed,
                    [(
                        vec!["Plan ahead.".to_string(), "Check twice.".to_string()],
                        None
                    )],
                    "{dialect:?}"
                );
            }
        }
    }
}

/// A Responses upstream's annotations reach a Responses client in the unary response and as
/// `annotation.added` events, and come back as the same citations when the client replays the
/// message. Another protocol's citations are not rendered.
#[test]
fn responses_annotations_render_and_come_back() {
    let url = json!({"type": "url_citation", "start_index": 0, "end_index": 4,
                     "url": "https://docs.rs", "title": "Docs"});
    let file = json!({"type": "file_path", "file_id": "file_1", "index": 2});
    let cite = |wire: &Value, protocol: &str| StreamEvent::Citation {
        block_index: 0,
        title: None,
        url: None,
        span: None,
        citation: connectllm_core::Citation::from_wire(protocol, wire),
    };
    let mut meta = ResponseMeta::default();
    meta.resolved_model = MODEL.into();
    meta.provider_response_id = Some(response_id(IngressDialect::OpenResponses).into());
    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "upstream".into(),
            model: MODEL.into(),
            provider_request_id: None,
        },
        text(0, "Rust docs."),
        cite(&url, "open_responses"),
        cite(&file, "open_responses"),
        cite(
            &json!({"type": "char_location", "cited_text": "x"}),
            "anthropic",
        ),
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        },
    ];
    let (mut unary, frames) = render_both(IngressDialect::OpenResponses, &events);
    let mut streamed = accumulate_responses(&frames);
    unary["created_at"] = json!(0);
    streamed["created_at"] = json!(0);
    assert_eq!(
        unary["output"][0]["content"][0]["annotations"],
        json!([url, file])
    );
    assert_eq!(streamed, unary);

    let back = crate::dialects::open_responses_value(&json!({"model": MODEL, "input": [
        {"role": "user", "content": "docs?"},
        unary["output"][0].clone(),
        {"role": "user", "content": "thanks"},
    ]}))
    .unwrap();
    let connectllm_core::ContentBlock::Text { citations, .. } =
        &back.request.messages[1].content[0]
    else {
        panic!("text");
    };
    let wire: Vec<Value> = citations.iter().map(|c| c.to_wire()).collect();
    assert_eq!(wire, [url, file]);
    assert!(citations.iter().all(|c| c.protocol == "open_responses"));
}

/// A message item's `phase` reaches a Responses client on its message, unary and streamed;
/// text of two upstream messages stays two messages, and the client's `phase` comes back on
/// the text. Ids and statuses stay the gateway's own.
#[test]
fn responses_message_phase_renders_and_comes_back() {
    let item = |phase: &str| {
        let mut fields = serde_json::Map::new();
        fields.insert("id".into(), json!(format!("msg_up_{phase}")));
        fields.insert("status".into(), json!("completed"));
        fields.insert("phase".into(), json!(phase));
        fields
    };
    let mut meta = ResponseMeta::default();
    meta.resolved_model = MODEL.into();
    meta.provider_response_id = Some(response_id(IngressDialect::OpenResponses).into());
    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "upstream".into(),
            model: MODEL.into(),
            provider_request_id: None,
        },
        StreamEvent::TextItem {
            block_index: 0,
            item: item("commentary"),
        },
        text(0, "Looking."),
        StreamEvent::TextItem {
            block_index: 1,
            item: item("final_answer"),
        },
        text(1, "Done."),
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        },
    ];
    let (mut unary, frames) = render_both(IngressDialect::OpenResponses, &events);
    let mut streamed = accumulate_responses(&frames);
    unary["created_at"] = json!(0);
    streamed["created_at"] = json!(0);
    assert_eq!(streamed, unary);
    let output = unary["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["phase"], "commentary");
    assert_eq!(output[1]["phase"], "final_answer");
    assert!(
        output
            .iter()
            .all(|m| m["id"].as_str().unwrap().starts_with("msg_sdk"))
    );

    let back = crate::dialects::open_responses_value(&json!({"model": MODEL, "input": [
        {"role": "user", "content": "go"}, output[0].clone(), output[1].clone(),
        {"role": "user", "content": "thanks"},
    ]}))
    .unwrap();
    let phases: Vec<serde_json::Map<String, Value>> = back.request.messages[1]
        .content
        .iter()
        .filter_map(|b| match b {
            connectllm_core::ContentBlock::Text { provider_item, .. } => {
                Some(provider_item.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        phases,
        [
            json!({"phase": "commentary"}),
            json!({"phase": "final_answer"})
        ]
        .map(|v| v.as_object().unwrap().clone())
    );
}

/// The reasoning a provider's adapter streams, as `(label, events)`: each upstream that issues
/// reasoning state, in the shapes its adapter emits (a visible block and a redacted one for
/// Claude, a stored or encrypted item for Responses, a thought and a signed call for Gemini).
fn upstream_reasoning() -> Vec<(&'static str, Vec<StreamEvent>)> {
    let thought = |block_index: usize, text: &str| StreamEvent::ReasoningDelta {
        block_index,
        text_delta: Some(text.into()),
        summary_delta: None,
        summary_index: 0,
    };
    let signed = |block_index: usize, signature: OpaqueToken, redacted: bool| {
        StreamEvent::ReasoningSignature {
            block_index,
            signature,
            redacted,
        }
    };
    let mut cases = Vec::new();
    for claude in ["anthropic", "bedrock"] {
        let mut events = vec![
            thought(0, "Weighing the options."),
            signed(0, OpaqueToken::new(claude, "sig_visible"), false),
            signed(1, OpaqueToken::new(claude, "opaque_redacted"), true),
        ];
        events.extend(tool(2, "call_a", "lookup", &["{}"]));
        cases.push((claude, events));
    }
    let start = StreamEvent::ReasoningStart {
        block_index: 0,
        item_id: Some("rs_upstream".into()),
    };
    let mut encrypted = vec![
        start.clone(),
        StreamEvent::ReasoningDelta {
            block_index: 0,
            text_delta: None,
            summary_delta: Some("Plan ahead.".into()),
            summary_index: 0,
        },
        signed(
            0,
            OpaqueToken::new("open_responses", "gAAAA_enc").with_item_id("rs_upstream"),
            false,
        ),
    ];
    encrypted.extend(tool(1, "call_a", "lookup", &["{}"]));
    cases.push(("open_responses encrypted", encrypted));
    let mut stored = vec![
        start,
        StreamEvent::ReasoningDelta {
            block_index: 0,
            text_delta: None,
            summary_delta: Some("Plan ahead.".into()),
            summary_index: 0,
        },
        signed(
            0,
            OpaqueToken::new("open_responses", "").with_item_id("rs_upstream"),
            false,
        ),
    ];
    stored.extend(tool(1, "call_a", "lookup", &["{}"]));
    cases.push(("open_responses stored", stored));
    let mut parts = vec![StreamEvent::ReasoningStart {
        block_index: 0,
        item_id: Some("rs_parts".into()),
    }];
    parts.extend(summary_parts(0));
    parts.push(signed(
        0,
        OpaqueToken::new("open_responses", "gAAAA_parts").with_item_id("rs_parts"),
        false,
    ));
    parts.extend(tool(1, "call_a", "lookup", &["{}"]));
    cases.push(("open_responses summary parts", parts));
    let mut gemini = vec![
        thought(0, "Weighing the options."),
        signed(0, OpaqueToken::new("gemini", "c2lnX3Rob3VnaHQ="), false),
        signed(1, OpaqueToken::new("gemini", "c2lnX2NhbGw="), false),
    ];
    gemini.extend(tool(2, "call_a", "lookup", &["{}"]));
    cases.push(("gemini", gemini));
    cases
}

/// `rendered`, a unary response, sent back by a client of `dialect` as the assistant turn of
/// its next request, with the tool's result after it.
fn history(dialect: IngressDialect, rendered: &Value) -> crate::dialects::ParsedIngressRequest {
    use crate::dialects::{anthropic_messages_value, gemini_generate_value, open_responses_value};
    match dialect {
        IngressDialect::AnthropicMessages => anthropic_messages_value(&json!({
            "model": MODEL, "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "look it up"},
                {"role": "assistant", "content": rendered["content"]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_a", "content": "found"}]}
            ]
        })),
        IngressDialect::OpenResponses => {
            let mut input = vec![json!({"role": "user", "content": "look it up"})];
            input.extend(rendered["output"].as_array().unwrap().iter().cloned());
            input.push(json!({"type": "function_call_output", "call_id": "call_a",
                              "output": "found"}));
            open_responses_value(&json!({"model": MODEL, "input": input}))
        }
        IngressDialect::GeminiGenerate => gemini_generate_value(
            MODEL,
            false,
            &json!({"contents": [
                {"role": "user", "parts": [{"text": "look it up"}]},
                {"role": "model", "parts": rendered["candidates"][0]["content"]["parts"]},
                {"role": "user", "parts": [
                    {"functionResponse": {"id": "call_a", "name": "lookup",
                                          "response": {"result": "found"}}}]}
            ]}),
        ),
        other => panic!("{other:?} carries no reasoning state"),
    }
    .unwrap_or_else(|e| panic!("{dialect:?} history refused: {e}"))
}

/// The reasoning state of a message's blocks: each signature with its redacted flag.
fn reasoning_state(blocks: &[connectllm_core::ContentBlock]) -> Vec<(OpaqueToken, bool)> {
    blocks
        .iter()
        .filter_map(|b| match b {
            connectllm_core::ContentBlock::Reasoning(rb) => {
                rb.signature.clone().map(|s| (s, rb.redacted))
            }
            _ => None,
        })
        .collect()
}

/// Every client API that carries reasoning state, served by every upstream that issues it:
/// the stream accumulates to the unary response, the client sees its own API's state as
/// issued and every other provider's in an envelope, and the history it sends back holds the
/// state exactly as the upstream issued it (provider, bytes, item id, redacted flag).
#[test]
fn reasoning_state_round_trips_between_every_client_and_upstream() {
    use crate::dialects::envelope;
    let clients = [
        IngressDialect::AnthropicMessages,
        IngressDialect::OpenResponses,
        IngressDialect::GeminiGenerate,
    ];
    for client in clients {
        for (upstream, reasoning) in upstream_reasoning() {
            let case = format!("{client:?} client, {upstream} upstream");
            let mut events = vec![StreamEvent::MessageStart {
                endpoint: "upstream".into(),
                model: MODEL.into(),
                provider_request_id: None,
            }];
            events.extend(reasoning);
            let mut meta = ResponseMeta::default();
            meta.resolved_model = MODEL.into();
            meta.provider_response_id = Some(response_id(client).into());
            events.push(StreamEvent::MessageEnd {
                finish_reason: FinishReason::ToolCalls,
                usage: Usage::default(),
                meta,
            });
            let mut acc = StreamAccumulator::new();
            for ev in &events {
                acc.push(ev);
            }
            let issued = reasoning_state(&acc.finish().message.content);
            assert!(!issued.is_empty(), "{case}");

            let (mut unary, frames) = render_both(client, &events);
            let mut streamed = match client {
                IngressDialect::AnthropicMessages => accumulate_anthropic(&frames),
                IngressDialect::OpenResponses => accumulate_responses(&frames),
                _ => accumulate_gemini(&frames),
            };
            if client == IngressDialect::OpenResponses {
                unary["created_at"] = json!(0);
                streamed["created_at"] = json!(0);
            }
            assert_eq!(streamed, unary, "{case}");

            // Native state is passed unchanged; anything else is only ever an envelope.
            let text = unary.to_string();
            for (token, _) in &issued {
                if token.value.is_empty() {
                    continue;
                }
                let native = token.protocol == client.opaque_protocol();
                assert_eq!(
                    text.contains(&format!("\"{}\"", token.value)),
                    native,
                    "{case}: {token:?} {text}"
                );
            }
            let native = issued
                .iter()
                .all(|(t, _)| t.protocol == client.opaque_protocol());
            assert_eq!(
                !envelope::mentions_envelope(text.as_bytes()),
                native,
                "{case}"
            );

            let back = history(client, &unary);
            assert_eq!(
                reasoning_state(&back.request.messages[1].content),
                issued,
                "{case}"
            );
            assert_eq!(back.native_only, None, "{case}");
        }
    }
}
