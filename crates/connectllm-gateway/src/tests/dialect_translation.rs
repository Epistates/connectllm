//! Request and response translation in each ingress dialect: content that must survive
//! translation, input that must be refused rather than dropped, and the stream shapes clients
//! depend on.

use crate::dialects::{
    IngressDialect, SseDialectRenderer, anthropic_messages_value, envelope, gemini_generate_value,
    open_responses_value, openai_chat_value, render_response,
};
use crate::error::GatewayError;
use connectllm_core::{
    BuiltinTool, ChatResponse, ContentBlock, FinishReason, MediaKind, MediaSource, Message,
    OpaqueToken, ReasoningBlock, ResponseMeta, Role, StreamEvent, ToolChoice, ToolOffer,
    ToolReference, ToolResultContent, Usage,
};
use serde_json::{Value, json};

/// The `(event name, data)` of every frame `events` render to.
fn frames(dialect: IngressDialect, events: &[StreamEvent]) -> Vec<(Option<String>, Value)> {
    let mut renderer = SseDialectRenderer::new(dialect);
    events
        .iter()
        .flat_map(|ev| renderer.render(ev))
        .filter_map(|frame| {
            let name = frame
                .lines()
                .find_map(|l| l.strip_prefix("event: "))
                .map(str::to_string);
            let data = frame.lines().find_map(|l| l.strip_prefix("data: "))?;
            serde_json::from_str(data).ok().map(|v| (name, v))
        })
        .collect()
}

fn tool_stream() -> Vec<StreamEvent> {
    vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "m".into(),
            provider_request_id: None,
        },
        StreamEvent::TextDelta {
            block_index: 0,
            text: "hello".into(),
            logprob: None,
        },
        StreamEvent::ToolUseStart {
            block_index: 1,
            id: "call_1".into(),
            name: "lookup".into(),
            provider_item_id: None,
        },
        StreamEvent::ToolUseInputDelta {
            block_index: 1,
            partial_json: "{\"q\":1}".into(),
        },
        StreamEvent::ToolUseEnd { block_index: 1 },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::ToolCalls,
            usage: Usage::default(),
            meta: ResponseMeta::default(),
        },
    ]
}

fn tool_result(message: &Message) -> (&str, &[ToolResultContent]) {
    message
        .content
        .iter()
        .find_map(|b| match b {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => Some((tool_use_id.as_str(), content.as_slice())),
            _ => None,
        })
        .expect("a tool result")
}

#[test]
fn chat_tool_message_keeps_an_array_of_parts() {
    let v = json!({"model":"m","messages":[
        {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"RESULT-42"},{"type":"text","text":"more"}]}]});
    let p = openai_chat_value(&v).unwrap();
    let (id, content) = tool_result(&p.request.messages[1]);
    assert_eq!(id, "c1");
    assert_eq!(
        content,
        [
            ToolResultContent::Text {
                text: "RESULT-42".into()
            },
            ToolResultContent::Text {
                text: "more".into()
            }
        ]
    );
}

#[test]
fn responses_function_call_output_keeps_text_images_and_files() {
    let v = json!({"model":"m","input":[
        {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},
        {"type":"function_call_output","call_id":"c1","output":[
            {"type":"input_text","text":"RESULT-42"},
            {"type":"input_image","image_url":"https://example.com/a.png"},
            {"type":"input_file","file_id":"file_1"}]}]});
    let p = open_responses_value(&v).unwrap();
    let (id, content) = tool_result(&p.request.messages[1]);
    assert_eq!(id, "c1");
    assert_eq!(content.len(), 3);
    assert_eq!(
        content[0],
        ToolResultContent::Text {
            text: "RESULT-42".into()
        }
    );
    assert!(
        matches!(&content[1], ToolResultContent::Media { extra: _, kind: MediaKind::Image, source: MediaSource::Url { url, .. } } if url == "https://example.com/a.png")
    );
    assert!(matches!(
        &content[2],
        ToolResultContent::Media {
            source: MediaSource::ProviderFileRef { .. },
            ..
        }
    ));
}

#[test]
fn anthropic_tool_result_keeps_images_and_documents() {
    let v = json!({"model":"m","max_tokens":10,"messages":[
        {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"screenshot","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[
            {"type":"text","text":"see"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}},
            {"type":"document","source":{"type":"url","url":"https://example.com/a.pdf"}}]}]}]});
    let p = anthropic_messages_value(&v).unwrap();
    let (_, content) = tool_result(&p.request.messages[1]);
    assert_eq!(content.len(), 3);
    assert!(
        matches!(&content[1], ToolResultContent::Media { extra: _, kind: MediaKind::Image, source: MediaSource::Bytes { mime_type, data } } if mime_type == "image/png" && data.starts_with(b"\x89PNG"))
    );
    assert!(matches!(
        &content[2],
        ToolResultContent::Media {
            kind: MediaKind::Document,
            ..
        }
    ));
}

#[test]
fn unknown_content_parts_are_refused_in_every_dialect() {
    let bogus = json!({"type":"hologram","data":"x"});
    let chat = json!({"model":"m","messages":[{"role":"user","content":[bogus]}]});
    assert!(openai_chat_value(&chat).is_err_and(|e| e.contains("hologram")));
    let chat_tool =
        json!({"model":"m","messages":[{"role":"tool","tool_call_id":"c","content":[bogus]}]});
    assert!(openai_chat_value(&chat_tool).is_err());
    let responses = json!({"model":"m","input":[{"type":"function_call_output","call_id":"c","output":[bogus]}]});
    assert!(open_responses_value(&responses).is_err());
    let anthropic = json!({"model":"m","max_tokens":1,"messages":[{"role":"user","content":[
        {"type":"tool_result","tool_use_id":"t","content":[bogus]}]}]});
    assert!(anthropic_messages_value(&anthropic).is_err());
    let role = json!({"model":"m","messages":[{"role":"wizard","content":"hi"}]});
    assert!(openai_chat_value(&role).is_err());
    let choice =
        json!({"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"sometimes"});
    assert!(openai_chat_value(&choice).is_err());
}

#[test]
fn anthropic_server_tools_are_builtin_tools_not_functions() {
    let v = json!({"model":"m","max_tokens":10,"messages":[{"role":"user","content":"hi"}],
        "tools":[
            {"type":"web_search_20250305","name":"web_search","max_uses":3,"allowed_domains":["example.com"]},
            {"type":"code_execution_20250825","name":"code_execution"},
            {"type":"tool_search_tool_regex_20251119","name":"tool_search"},
            {"name":"calc","input_schema":{"type":"object"}}]});
    let p = anthropic_messages_value(&v).unwrap();
    assert_eq!(p.request.tools.len(), 1);
    assert_eq!(p.request.tools[0].name, "calc");
    assert_eq!(
        p.request.builtin_tools[0],
        BuiltinTool::WebSearch {
            max_uses: Some(3),
            allowed_domains: vec!["example.com".into()],
            blocked_domains: Vec::new(),
            user_location: None,
        }
    );
    assert_eq!(p.request.builtin_tools[1], BuiltinTool::CodeExecution {});
    assert!(
        matches!(&p.request.builtin_tools[2], BuiltinTool::Provider { provider, spec }
        if provider == "anthropic" && spec["type"] == "tool_search_tool_regex_20251119")
    );
}

#[test]
fn responses_non_function_tools_are_builtin_tools() {
    let v = json!({"model":"m","input":"hi","tools":[
        {"type":"web_search"},
        {"type":"file_search","vector_store_ids":["vs_1"],"max_num_results":4},
        {"type":"image_generation"},
        {"type":"function","name":"calc","parameters":{"type":"object"}}]});
    let p = open_responses_value(&v).unwrap();
    assert_eq!(p.request.tools.len(), 1);
    assert_eq!(p.request.builtin_tools.len(), 3);
    assert!(matches!(
        p.request.builtin_tools[0],
        BuiltinTool::WebSearch { .. }
    ));
    assert_eq!(
        p.request.builtin_tools[1],
        BuiltinTool::FileSearch {
            vector_store_ids: vec!["vs_1".into()],
            max_num_results: Some(4)
        }
    );
    assert!(
        matches!(&p.request.builtin_tools[2], BuiltinTool::Provider { provider, .. } if provider == "open_responses")
    );
}

#[test]
fn invalid_base64_is_refused() {
    let v = json!({"model":"m","max_tokens":10,"messages":[{"role":"user","content":[
        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"!!!not base64!!!"}}]}]});
    assert!(anthropic_messages_value(&v).is_err());
    let chat = json!({"model":"m","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,!!!"}}]}]});
    assert!(openai_chat_value(&chat).is_err());
    let gemini = json!({"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"!!!"}}]}]});
    assert!(gemini_generate_value("m", false, &gemini).is_err());
}

#[test]
fn gemini_parallel_same_name_calls_get_distinct_ids_and_matched_responses() {
    let v = json!({"contents":[
        {"role":"user","parts":[{"text":"weather in A and B"}]},
        {"role":"model","parts":[{"functionCall":{"name":"weather","args":{"c":"A"}}},{"functionCall":{"name":"weather","args":{"c":"B"}}}]},
        {"role":"user","parts":[{"functionResponse":{"name":"weather","response":{"t":1}}},{"functionResponse":{"name":"weather","response":{"t":2}}}]}]});
    let p = gemini_generate_value("m", false, &v).unwrap();
    let calls: Vec<(String, Value)> = p.request.messages[1]
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolUse { id, input, .. } => Some((id.clone(), input.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0].0, calls[1].0);
    for (id, _) in &calls {
        assert!(
            id.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        );
    }
    let answered: Vec<(String, Value)> = p.request.messages[2]
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => match &content[0] {
                ToolResultContent::Json { value } => Some((tool_use_id.clone(), value.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(
        answered,
        vec![
            (calls[0].0.clone(), json!({"t":1})),
            (calls[1].0.clone(), json!({"t":2}))
        ]
    );
}

#[test]
fn gemini_any_with_several_allowed_functions_restricts_instead_of_forcing_one() {
    let v = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],
        "tools":[{"functionDeclarations":[{"name":"a"},{"name":"b"},{"name":"c"}]}],
        "toolConfig":{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["a","c"]}}});
    let p = gemini_generate_value("m", false, &v).unwrap();
    assert_eq!(p.request.tool_choice, Some(ToolChoice::Required));
    let names: Vec<&str> = p.request.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "c"]);
}

#[test]
fn gemini_file_data_is_a_url_with_its_mime_type() {
    let v = json!({"contents":[{"role":"user","parts":[
        {"fileData":{"mimeType":"video/mp4","fileUri":"gs://bucket/clip.mp4"}},
        {"inlineData":{"mimeType":"application/pdf","data":"JVBERi0="}}]}]});
    let p = gemini_generate_value("m", false, &v).unwrap();
    assert!(
        matches!(&p.request.messages[0].content[0], ContentBlock::Media {
        kind: MediaKind::Video,
        source: MediaSource::Url { url, mime_type: Some(mime) }, ..
    } if url == "gs://bucket/clip.mp4" && mime == "video/mp4")
    );
    assert!(matches!(
        &p.request.messages[0].content[1],
        ContentBlock::Media {
            kind: MediaKind::Document,
            ..
        }
    ));
}

#[test]
fn gemini_signatures_return_on_the_parts_they_came_from() {
    let parts = json!([
        {"thought":true,"text":"weighing","thoughtSignature":"sig_thought"},
        {"text":"Checking.","thoughtSignature":"sig_text"},
        {"functionCall":{"id":"c1","name":"lookup","args":{"q":1}},"thoughtSignature":"sig_call"},
        {"functionCall":{"id":"c2","name":"lookup","args":{"q":2}}}
    ]);
    let v = json!({"contents":[{"role":"user","parts":[{"text":"go"}]},{"role":"model","parts":parts}]});
    let p = gemini_generate_value("m", false, &v).unwrap();
    let sig = |b: &ContentBlock| match b {
        ContentBlock::Reasoning(rb) => rb.signature.as_ref().map(|s| s.value.clone()),
        _ => None,
    };
    let content = &p.request.messages[1].content;
    assert_eq!(content.len(), 6);
    assert_eq!(sig(&content[0]).as_deref(), Some("sig_thought"));
    assert_eq!(sig(&content[1]).as_deref(), Some("sig_text"));
    assert!(matches!(&content[2], ContentBlock::Text { text, .. } if text == "Checking."));
    assert_eq!(sig(&content[3]).as_deref(), Some("sig_call"));
    assert!(
        matches!(&content[4], ContentBlock::ToolUse { id, provider_item_id: None, .. } if id == "c1")
    );

    let mut response = ChatResponse::new(
        Message::new(Role::Assistant, content.clone()),
        FinishReason::ToolCalls,
    );
    response.meta.resolved_model = "m".into();
    let rendered = render_response(IngressDialect::GeminiGenerate, &response);
    assert_eq!(rendered["candidates"][0]["content"]["parts"], parts);
}

#[test]
fn foreign_signatures_reach_a_gemini_client_only_in_an_envelope() {
    let mut rb = ReasoningBlock::text("thinking");
    rb.signature = Some(OpaqueToken::new("anthropic", "sig_a"));
    let response = ChatResponse::new(
        Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Reasoning(rb.clone()),
                ContentBlock::text("done"),
            ],
        ),
        FinishReason::Stop,
    );
    let rendered = render_response(IngressDialect::GeminiGenerate, &response);
    let parts = &rendered["candidates"][0]["content"]["parts"];
    let carried = parts[0]["thoughtSignature"].as_str().unwrap();
    assert_ne!(carried, "sig_a");
    assert_eq!(
        envelope::unwrap(carried),
        Some((OpaqueToken::new("anthropic", "sig_a"), false))
    );
    assert_eq!(
        *parts,
        json!([{"thought":true,"text":"thinking","thoughtSignature":carried},{"text":"done"}])
    );
    // Sent back as history, the block is the one the upstream returned.
    let history = json!({"contents":[
        {"role":"user","parts":[{"text":"hi"}]},
        {"role":"model","parts":parts}]});
    let parsed = gemini_generate_value("m", false, &history).unwrap();
    assert_eq!(
        parsed.request.messages[1].content,
        vec![ContentBlock::Reasoning(rb), ContentBlock::text("done")]
    );
}

#[test]
fn anthropic_message_start_is_a_full_message() {
    let f = frames(IngressDialect::AnthropicMessages, &tool_stream());
    assert_eq!(f[0].0.as_deref(), Some("message_start"));
    let start = &f[0].1["message"];
    assert!(start["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(start["type"], "message");
    assert_eq!(start["role"], "assistant");
    assert_eq!(start["model"], "m");
    assert_eq!(start["content"], json!([]));
    assert!(start["stop_reason"].is_null() && start["stop_sequence"].is_null());
    assert_eq!(start["usage"]["output_tokens"], 0);
    assert_eq!(start["usage"]["cache_read_input_tokens"], 0);
    assert_eq!(start["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(f[1].0.as_deref(), Some("ping"));
    let other = frames(IngressDialect::AnthropicMessages, &tool_stream());
    assert_ne!(other[0].1["message"]["id"], start["id"]);
    // Block indexes are contiguous: the text is 0 and the tool 1.
    let starts: Vec<u64> = f
        .iter()
        .filter(|(_, v)| v["type"] == "content_block_start")
        .map(|(_, v)| v["index"].as_u64().unwrap())
        .collect();
    assert_eq!(starts, [0, 1]);
    assert_eq!(f.last().unwrap().0.as_deref(), Some("message_stop"));
}

#[test]
fn responses_stream_emits_whole_items_and_a_complete_response() {
    let f = frames(IngressDialect::OpenResponses, &tool_stream());
    for (i, (name, v)) in f.iter().enumerate() {
        assert_eq!(name.as_deref(), v["type"].as_str());
        assert_eq!(v["sequence_number"], i, "sequence numbers count from 0");
    }
    assert_eq!(f[0].1["type"], "response.created");
    assert_eq!(f[1].1["type"], "response.in_progress");
    let done: Vec<&Value> = f
        .iter()
        .filter(|(_, v)| v["type"] == "response.output_item.done")
        .map(|(_, v)| &v["item"])
        .collect();
    assert_eq!(done[0]["type"], "message");
    assert_eq!(done[0]["content"][0]["text"], "hello");
    assert_eq!(done[1]["type"], "function_call");
    assert_eq!(done[1]["call_id"], "call_1");
    assert_eq!(done[1]["name"], "lookup");
    assert_eq!(done[1]["arguments"], "{\"q\":1}");
    let delta = f
        .iter()
        .find(|(_, v)| v["type"] == "response.output_text.delta")
        .unwrap();
    assert_eq!(delta.1["item_id"], done[0]["id"]);
    assert_eq!(delta.1["output_index"], 0);
    assert_eq!(delta.1["content_index"], 0);
    assert_eq!(delta.1["logprobs"], json!([]));
    let completed = &f.last().unwrap().1;
    assert_eq!(completed["type"], "response.completed");
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["model"], "m");
    assert_eq!(
        completed["response"]["output"],
        json!(done.into_iter().cloned().collect::<Vec<_>>())
    );
    assert!(completed["response"]["usage"]["input_tokens_details"].is_object());
}

#[test]
fn responses_stream_errors_end_with_a_failed_response() {
    let mut renderer = SseDialectRenderer::new(IngressDialect::OpenResponses);
    renderer.render(&StreamEvent::MessageStart {
        endpoint: "e".into(),
        model: "m".into(),
        provider_request_id: None,
    });
    let out = renderer.render_error(&GatewayError::ShuttingDown);
    assert!(renderer.failed());
    let events: Vec<Value> = out
        .iter()
        .map(|f| {
            serde_json::from_str(f.lines().nth(1).unwrap().strip_prefix("data: ").unwrap()).unwrap()
        })
        .collect();
    assert_eq!(events[0]["type"], "error");
    assert_eq!(events[0]["sequence_number"], 2);
    assert!(events[0]["code"].is_string() && events[0]["message"].is_string());
    assert_eq!(events[1]["type"], "response.failed");
    assert_eq!(events[1]["response"]["status"], "failed");
    assert!(
        renderer
            .render_error(&GatewayError::ShuttingDown)
            .is_empty()
    );
}

#[test]
fn requests_that_need_upstream_state_are_marked_native_only_or_refused() {
    let reference = json!({"model":"m","input":[{"type":"item_reference","id":"msg_1"}]});
    assert!(
        open_responses_value(&reference)
            .unwrap()
            .native_only
            .is_some()
    );
    let background = json!({"model":"m","input":"hi","background":true});
    let refused = open_responses_value(&background)
        .unwrap()
        .native_only
        .expect("background needs a native pass-through");
    assert!(refused.contains("`background`"), "{refused}");
    let foreground = json!({"model":"m","input":"hi","background":false});
    assert!(
        open_responses_value(&foreground)
            .unwrap()
            .native_only
            .is_none()
    );
    let cached = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"cachedContent":"cachedContents/1"});
    assert!(
        gemini_generate_value("m", false, &cached)
            .unwrap()
            .native_only
            .is_some()
    );
    let plain = json!({"model":"m","input":"hi"});
    assert!(open_responses_value(&plain).unwrap().native_only.is_none());
}

#[test]
fn request_fields_map_into_the_ir() {
    let responses = json!({"model":"m","input":"hi","store":false,"service_tier":"flex",
        "parallel_tool_calls":false,"safety_identifier":"u1","text":{"verbosity":"low"},
        "prompt_cache_key":"k"});
    let r = open_responses_value(&responses).unwrap().request;
    assert_eq!(r.store, Some(false));
    assert_eq!(r.service_tier.as_deref(), Some("flex"));
    assert_eq!(r.parallel_tool_calls, Some(false));
    assert_eq!(r.safety_identifier.as_deref(), Some("u1"));
    assert!(r.verbosity.is_some());

    let chat = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"store":true,
        "verbosity":"high","parallel_tool_calls":true,"user":"u2","service_tier":"priority"});
    let c = openai_chat_value(&chat).unwrap().request;
    assert_eq!(c.store, Some(true));
    assert!(c.verbosity.is_some());
    assert_eq!(c.parallel_tool_calls, Some(true));
    assert_eq!(c.safety_identifier.as_deref(), Some("u2"));
    assert_eq!(c.service_tier.as_deref(), Some("priority"));

    let anthropic = json!({"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}],
        "speed":"fast","inference_geo":"us","service_tier":"auto","metadata":{"user_id":"u3"},
        "thinking":{"type":"adaptive","display":"omitted"},
        "tool_choice":{"type":"auto","disable_parallel_tool_use":true}});
    let a = anthropic_messages_value(&anthropic).unwrap().request;
    assert_eq!(a.speed.as_deref(), Some("fast"));
    assert_eq!(a.inference_geo.as_deref(), Some("us"));
    assert_eq!(a.service_tier.as_deref(), Some("auto"));
    assert_eq!(a.safety_identifier.as_deref(), Some("u3"));
    assert_eq!(a.parallel_tool_calls, Some(false));
    assert_eq!(
        a.reasoning.as_ref().and_then(|r| r.include_thoughts),
        Some(false)
    );

    let gemini = json!({"contents":[{"role":"user","parts":[{"text":"hi"}]}],"serviceTier":"flex",
        "generationConfig":{"thinkingConfig":{"thinkingLevel":"low","includeThoughts":true}}});
    let g = gemini_generate_value("m", false, &gemini).unwrap().request;
    assert_eq!(g.service_tier.as_deref(), Some("flex"));
    let reasoning = g.reasoning.unwrap();
    assert_eq!(reasoning.include_thoughts, Some(true));
    assert!(reasoning.effort.is_some());
}

#[test]
fn same_protocol_opaque_blocks_round_trip_and_others_are_dropped() {
    let server_call = json!({"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}});
    let v = json!({"model":"m","max_tokens":5,"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":[server_call]}]});
    let p = anthropic_messages_value(&v).unwrap();
    let block = &p.request.messages[1].content[0];
    assert_eq!(
        block,
        &ContentBlock::Opaque {
            provider: "anthropic".into(),
            item: server_call.clone()
        }
    );
    let response = ChatResponse::new(
        Message::new(
            Role::Assistant,
            vec![
                block.clone(),
                ContentBlock::Opaque {
                    provider: "gemini".into(),
                    item: json!({"executableCode":{}}),
                },
            ],
        ),
        FinishReason::Stop,
    );
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["content"], json!([server_call]));
}

#[test]
fn refusals_carry_their_stop_details() {
    let mut response = ChatResponse::new(Message::assistant("No."), FinishReason::Refusal);
    response.meta.stop_details =
        Some(json!({"type":"refusal","category":"cyber","explanation":"x"}));
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["stop_reason"], "refusal");
    assert_eq!(rendered["stop_details"]["category"], "cyber");
    let pause = ChatResponse::new(Message::assistant(""), FinishReason::PauseTurn);
    assert_eq!(
        render_response(IngressDialect::AnthropicMessages, &pause)["stop_reason"],
        "pause_turn"
    );
}

#[test]
fn usage_is_rendered_with_each_dialects_cache_fields() {
    let mut usage = Usage::default();
    usage.input_tokens = 100;
    usage.output_tokens = 20;
    usage.cached_input_tokens = Some(30);
    usage.cache_write_tokens = Some(40);
    usage.cache_write_1h_tokens = Some(10);
    usage.reasoning_tokens = Some(5);
    let mut response = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
    response.usage = usage;

    let anthropic = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(
        anthropic["usage"],
        json!({"input_tokens":30,"output_tokens":20,"cache_read_input_tokens":30,
            "cache_creation_input_tokens":40,
            "cache_creation":{"ephemeral_5m_input_tokens":30,"ephemeral_1h_input_tokens":10}})
    );
    let responses = render_response(IngressDialect::OpenResponses, &response);
    assert_eq!(
        responses["usage"]["input_tokens_details"],
        json!({"cached_tokens":30,"cache_write_tokens":40})
    );
    assert_eq!(
        responses["usage"]["output_tokens_details"]["reasoning_tokens"],
        5
    );
    let chat = render_response(IngressDialect::OpenAiChat, &response);
    assert_eq!(chat["usage"]["prompt_tokens_details"]["cached_tokens"], 30);
    assert_eq!(
        chat["usage"]["prompt_tokens_details"]["cache_write_tokens"],
        40
    );
    let gemini = render_response(IngressDialect::GeminiGenerate, &response);
    assert_eq!(
        gemini["usageMetadata"],
        json!({"promptTokenCount":100,"candidatesTokenCount":15,"thoughtsTokenCount":5,
            "cachedContentTokenCount":30,"totalTokenCount":120})
    );
}

#[test]
fn anthropic_context_management_compaction_and_fallbacks_map_into_the_ir() {
    use connectllm_core::{
        CompactionRequest, ContextEdit, ContextTrigger, FallbackModel, ReasoningEffort,
        RefusalFallbacks, ThinkingKeep,
    };
    let raw_edit = json!({"type":"clear_tool_uses_20250919","clear_tool_inputs":["bash"]});
    let newer = json!({"type":"clear_everything_20991231"});
    let v = json!({"model":"claude-fable-5-2","max_tokens":5,
        "messages":[{"role":"user","content":"hi"}],
        "context_management":{"edits":[
            {"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":2}},
            {"type":"clear_thinking_20251015","keep":"all"},
            {"type":"compact_20260112","trigger":{"type":"input_tokens","value":100000},
             "instructions":"Keep the plan.","pause_after_compaction":true},
            {"type":"clear_tool_uses_20250919","trigger":{"type":"tool_uses","value":8},
             "keep":{"type":"tool_uses","value":2},
             "clear_at_least":{"type":"input_tokens","value":5000},
             "exclude_tools":["memory"],"clear_tool_inputs":true},
            raw_edit, newer]},
        "fallbacks":[
            {"model":"claude-opus-4-8","max_tokens":8000,"thinking":{"type":"adaptive"},
             "output_config":{"effort":"high"}},
            {"model":"claude-sonnet-4-6","speed":"fast"}]});
    let req = anthropic_messages_value(&v).unwrap().request;
    assert_eq!(
        req.context_edits,
        vec![
            ContextEdit::clear_thinking(ThinkingKeep::Turns(2)),
            ContextEdit::clear_thinking(ThinkingKeep::All),
            ContextEdit::Compact {
                trigger_input_tokens: Some(100_000),
                instructions: Some("Keep the plan.".into()),
                pause_after_compaction: true,
            },
            ContextEdit::ClearToolUses {
                trigger: Some(ContextTrigger::ToolUses(8)),
                keep_tool_uses: Some(2),
                clear_at_least_input_tokens: Some(5_000),
                exclude_tools: vec!["memory".into()],
                clear_tool_inputs: true,
            },
            ContextEdit::Provider {
                provider: "anthropic".into(),
                spec: raw_edit,
            },
            ContextEdit::Provider {
                provider: "anthropic".into(),
                spec: newer,
            },
        ]
    );
    let Some(RefusalFallbacks::Models(models)) = &req.refusal_fallbacks else {
        panic!("{:?}", req.refusal_fallbacks);
    };
    assert_eq!(models[0].model, "claude-opus-4-8");
    assert_eq!(models[0].max_output_tokens, Some(8_000));
    let reasoning = models[0].reasoning.as_ref().unwrap();
    assert_eq!(reasoning.effort, Some(ReasoningEffort::High));
    assert_eq!(models[1], {
        let mut sonnet = FallbackModel::new("claude-sonnet-4-6");
        sonnet.speed = Some("fast".into());
        sonnet
    });

    let v = json!({"model":"claude-opus-5-5","max_tokens":5,
        "messages":[{"role":"user","content":"hi"}],
        "compaction":{"type":"summarize","instructions":"Keep file paths."},
        "fallbacks":"default"});
    let req = anthropic_messages_value(&v).unwrap().request;
    assert_eq!(
        req.compaction,
        Some(CompactionRequest::new().with_instructions("Keep file paths."))
    );
    assert_eq!(req.refusal_fallbacks, Some(RefusalFallbacks::Default));

    for bad in [
        json!({"compaction":{"type":"shrink"}}),
        json!({"fallbacks":"sometimes"}),
        json!({"fallbacks":[{"max_tokens":5}]}),
        json!({"context_management":{"edits":[{"keep":"all"}]}}),
        json!({"context_management":{"edits":{"type":"compact_20260112"}}}),
    ] {
        let mut v = json!({"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}]});
        v.as_object_mut()
            .unwrap()
            .extend(bad.as_object().unwrap().clone());
        assert!(anthropic_messages_value(&v).is_err(), "{bad}");
    }
}

#[test]
fn anthropic_renders_compaction_fallbacks_iterations_and_applied_edits() {
    use connectllm_core::{AppliedContextEdit, UsageIteration};
    let fallback = json!({"type":"fallback","from":{"model":"claude-fable-5-2"},
        "to":{"model":"claude-opus-4-8"},"trigger":{"type":"refusal","category":"cyber"}});
    let compaction = json!({"type":"compaction","content":"Summary."});
    let mut response = ChatResponse::new(
        Message::new(
            Role::Assistant,
            vec![
                ContentBlock::opaque("anthropic", compaction.clone()),
                ContentBlock::opaque("anthropic", fallback.clone()),
                ContentBlock::text("Hi!"),
            ],
        ),
        FinishReason::Stop,
    );
    response.meta.resolved_model = "claude-opus-4-8".into();
    response.meta.served_by_fallback = true;
    let mut edit = AppliedContextEdit::new("clear_tool_uses_20250919", 50_000);
    edit.cleared_tool_uses = Some(8);
    response.meta.applied_context_edits = vec![edit];
    response.usage.input_tokens = 412;
    response.usage.output_tokens = 264;
    let mut declined = Usage::default();
    declined.input_tokens = 535;
    let mut served = Usage::default();
    served.input_tokens = 412;
    served.output_tokens = 264;
    response.usage.iterations = vec![
        UsageIteration::new("message", declined).with_model("claude-fable-5-2"),
        UsageIteration::new("fallback_message", served).with_model("claude-opus-4-8"),
    ];

    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["model"], "claude-opus-4-8");
    assert_eq!(
        rendered["content"],
        json!([compaction, fallback, {"type":"text","text":"Hi!"}])
    );
    let applied = json!({"applied_edits":[{"type":"clear_tool_uses_20250919",
        "cleared_input_tokens":50000,"cleared_tool_uses":8}]});
    assert_eq!(rendered["context_management"], applied);
    let zero_cache = json!({"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0});
    assert_eq!(
        rendered["usage"]["iterations"],
        json!([
            {"type":"message","model":"claude-fable-5-2","input_tokens":535,"output_tokens":0,
             "cache_read_input_tokens":0,"cache_creation_input_tokens":0,
             "cache_creation":zero_cache},
            {"type":"fallback_message","model":"claude-opus-4-8","input_tokens":412,
             "output_tokens":264,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,
             "cache_creation":zero_cache},
        ])
    );
    let paused = ChatResponse::new(Message::assistant(""), FinishReason::Compaction);
    assert_eq!(
        render_response(IngressDialect::AnthropicMessages, &paused)["stop_reason"],
        "compaction"
    );
    // Dialects without a compaction stop render it as an ordinary stop.
    assert_eq!(
        render_response(IngressDialect::OpenAiChat, &paused)["choices"][0]["finish_reason"],
        "stop"
    );

    // The stream: blocks whole, then the edits and iterations on `message_delta`.
    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "claude-fable-5-2".into(),
            provider_request_id: None,
        },
        StreamEvent::OpaqueBlock {
            block_index: 0,
            provider: "anthropic".into(),
            item: fallback.clone(),
        },
        StreamEvent::TextDelta {
            block_index: 1,
            text: "Hi!".into(),
            logprob: None,
        },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: response.usage.clone(),
            meta: response.meta.clone(),
        },
    ];
    let frames = frames(IngressDialect::AnthropicMessages, &events);
    let start = frames
        .iter()
        .find(|(name, _)| name.as_deref() == Some("content_block_start"))
        .unwrap();
    assert_eq!(start.1["content_block"], fallback);
    let (_, delta) = frames
        .iter()
        .find(|(name, _)| name.as_deref() == Some("message_delta"))
        .unwrap();
    assert_eq!(delta["context_management"], applied);
    assert_eq!(delta["usage"]["iterations"][1]["model"], "claude-opus-4-8");
}

#[test]
fn anthropic_renders_the_stop_sequence_that_fired() {
    let mut meta = ResponseMeta::default();
    meta.resolved_model = "m".into();
    meta.stop_sequence = Some("END".into());
    let mut response = ChatResponse::new(
        Message::new(Role::Assistant, vec![ContentBlock::text("done")]),
        FinishReason::Stop,
    );
    response.meta = meta.clone();
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["stop_reason"], "stop_sequence");
    assert_eq!(rendered["stop_sequence"], "END");

    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "m".into(),
            provider_request_id: None,
        },
        StreamEvent::TextDelta {
            block_index: 0,
            text: "done".into(),
            logprob: None,
        },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        },
    ];
    let frames = frames(IngressDialect::AnthropicMessages, &events);
    let (_, delta) = frames
        .iter()
        .find(|(name, _)| name.as_deref() == Some("message_delta"))
        .unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "stop_sequence");
    assert_eq!(delta["delta"]["stop_sequence"], "END");

    // Without one, an ordinary stop stays `end_turn` with a null sequence.
    response.meta.stop_sequence = None;
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["stop_reason"], "end_turn");
    assert!(rendered["stop_sequence"].is_null());
}

#[test]
fn anthropic_block_binding_and_mid_conversation_system_messages_map_into_the_ir() {
    use connectllm_core::{ClearAt, PrefixMismatchBehavior};
    let v = json!({"model":"claude-opus-5-5","max_tokens":5,
        "thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}},
        "system":"base",
        "messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"","signature":"sig"},
                {"type":"text","text":"a"}]},
            {"role":"user","content":"again"},
            {"role":"system","content":"Plan mode is off."},
            {"role":"system","clear_at":"next_user_message","content":"Short."}]});
    let req = anthropic_messages_value(&v).unwrap().request;
    let reasoning = req.reasoning.as_ref().unwrap();
    assert_eq!(
        reasoning.prefix_mismatch_behavior,
        Some(PrefixMismatchBehavior::DropBlock)
    );
    // The system prompt is an ordinary system message; the others keep their scope.
    let scopes: Vec<_> = req.messages.iter().map(|m| (m.role, m.clear_at)).collect();
    assert_eq!(
        scopes,
        vec![
            (Role::System, None),
            (Role::User, None),
            (Role::Assistant, None),
            (Role::User, None),
            (Role::System, Some(ClearAt::Never)),
            (Role::System, Some(ClearAt::NextUserMessage)),
        ]
    );
    // Thinking with no text and a signature stays a signed block.
    let ContentBlock::Reasoning(block) = &req.messages[2].content[0] else {
        panic!("{:?}", req.messages[2]);
    };
    assert_eq!(block.signature.as_ref().unwrap().value, "sig");

    // The setting alone asks for thinking; with thinking off, or a value the API doesn't
    // know, the request is refused here.
    let alone = json!({"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}],
        "thinking":{"block_binding":{"prefix_mismatch_behavior":"error"}}});
    let req = anthropic_messages_value(&alone).unwrap().request;
    assert_eq!(
        req.reasoning.unwrap().prefix_mismatch_behavior,
        Some(PrefixMismatchBehavior::Error)
    );
    for bad in [
        json!({"thinking":{"type":"disabled",
            "block_binding":{"prefix_mismatch_behavior":"error"}}}),
        json!({"thinking":{"type":"adaptive",
            "block_binding":{"prefix_mismatch_behavior":"ignore"}}}),
    ] {
        let mut v = json!({"model":"m","max_tokens":5,"messages":[{"role":"user","content":"hi"}]});
        v.as_object_mut()
            .unwrap()
            .extend(bad.as_object().unwrap().clone());
        assert!(anthropic_messages_value(&v).is_err(), "{bad}");
    }
    let bad_scope = json!({"model":"m","max_tokens":5,
        "messages":[{"role":"user","content":"hi"},
                    {"role":"system","clear_at":"later","content":"x"}]});
    assert!(anthropic_messages_value(&bad_scope).is_err());
}

#[test]
fn anthropic_renders_input_transformations_on_the_message_and_the_stream_end() {
    use connectllm_core::InputTransformation;
    let entries = json!([
        {"type":"thinking_dropped","path":"messages.1.content.0","reason":"prefix_binding_mismatch"},
        {"type":"something_new","path":"messages.2"}
    ]);
    let mut meta = ResponseMeta::default();
    meta.input_transformations = entries
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .map(InputTransformation::from_value)
        .collect();
    let mut response = ChatResponse::new(Message::assistant("Hi!"), FinishReason::Stop);
    response.meta = meta.clone();
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["input_transformations"], entries);
    // Nothing reported, nothing rendered.
    let plain = ChatResponse::new(Message::assistant("Hi!"), FinishReason::Stop);
    assert!(
        render_response(IngressDialect::AnthropicMessages, &plain)
            .get("input_transformations")
            .is_none()
    );

    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "m".into(),
            provider_request_id: None,
        },
        StreamEvent::TextDelta {
            block_index: 0,
            text: "Hi!".into(),
            logprob: None,
        },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta,
        },
    ];
    let frames = frames(IngressDialect::AnthropicMessages, &events);
    let (_, delta) = frames
        .iter()
        .find(|(name, _)| name.as_deref() == Some("message_delta"))
        .unwrap();
    assert_eq!(delta["input_transformations"], entries);
}

#[test]
fn anthropic_thinking_blocks_with_empty_text_render_with_their_signature_in_order() {
    let mut empty = ReasoningBlock::default();
    empty.signature = Some(OpaqueToken::new("anthropic", "sig-empty"));
    let mut redacted = ReasoningBlock::default();
    redacted.signature = Some(OpaqueToken::new("anthropic", "red"));
    redacted.redacted = true;
    let response = ChatResponse::new(
        Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Reasoning(empty.clone()),
                ContentBlock::Reasoning(redacted.clone()),
                ContentBlock::text("a"),
                ContentBlock::Reasoning(empty.clone()),
            ],
        ),
        FinishReason::Stop,
    );
    let expected = json!([
        {"type":"thinking","thinking":"","signature":"sig-empty"},
        {"type":"redacted_thinking","data":"red"},
        {"type":"text","text":"a"},
        {"type":"thinking","thinking":"","signature":"sig-empty"}
    ]);
    assert_eq!(
        render_response(IngressDialect::AnthropicMessages, &response)["content"],
        expected
    );
    // The same turn streamed.
    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "m".into(),
            provider_request_id: None,
        },
        StreamEvent::ReasoningSignature {
            block_index: 0,
            signature: empty.signature.clone().unwrap(),
            redacted: false,
        },
        StreamEvent::ReasoningSignature {
            block_index: 1,
            signature: redacted.signature.clone().unwrap(),
            redacted: true,
        },
        StreamEvent::TextDelta {
            block_index: 2,
            text: "a".into(),
            logprob: None,
        },
        StreamEvent::ReasoningSignature {
            block_index: 3,
            signature: empty.signature.clone().unwrap(),
            redacted: false,
        },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            meta: ResponseMeta::default(),
        },
    ];
    let frames = frames(IngressDialect::AnthropicMessages, &events);
    let starts: Vec<&Value> = frames
        .iter()
        .filter(|(name, _)| name.as_deref() == Some("content_block_start"))
        .map(|(_, v)| &v["content_block"])
        .collect();
    assert_eq!(starts.len(), 4);
    assert_eq!(starts[0]["type"], "thinking");
    assert_eq!(starts[1], &json!({"type":"redacted_thinking","data":"red"}));
    assert_eq!(starts[2]["type"], "text");
    assert_eq!(starts[3]["type"], "thinking");
    let signatures: Vec<&str> = frames
        .iter()
        .filter(|(_, v)| v["delta"]["type"] == "signature_delta")
        .map(|(_, v)| v["delta"]["signature"].as_str().unwrap())
        .collect();
    assert_eq!(signatures, ["sig-empty", "sig-empty"]);
}

fn cited_assistant_content() -> Value {
    json!([
        {"type": "text", "text": "Serde is a framework", "citations": [
            {"type": "web_search_result_location", "url": "https://docs.rs/serde",
             "title": "serde", "encrypted_index": "Eo8B", "cited_text": "Serde"}]},
        {"type": "text", "text": "No citations.", "citations": null},
        {"type": "text", "text": "Extra.", "future_field": {"k": true}},
        {"type": "tool_use", "id": "toolu_1", "name": "run", "input": {"a": 1},
         "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_9"}}
    ])
}

#[test]
fn anthropic_ingress_and_egress_keep_citations_and_unmodelled_fields() {
    let parsed = anthropic_messages_value(&json!({
        "model": "m", "max_tokens": 10,
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": cited_assistant_content()}
        ]
    }))
    .unwrap();
    let assistant = parsed.request.messages[1].clone();
    // Egress renders what ingress read: the client's own turn comes back unchanged.
    let response = ChatResponse::new(assistant, FinishReason::ToolCalls);
    let rendered = render_response(IngressDialect::AnthropicMessages, &response);
    assert_eq!(rendered["content"], cited_assistant_content());
}

#[test]
fn anthropic_stream_egress_sends_citations_and_block_fields() {
    let citation = json!({"type": "char_location", "cited_text": "x", "document_index": 0,
                          "document_title": null, "start_char_index": 0, "end_char_index": 1});
    let events = vec![
        StreamEvent::MessageStart {
            endpoint: "e".into(),
            model: "m".into(),
            provider_request_id: None,
        },
        StreamEvent::BlockExtra {
            block_index: 0,
            extra: json!({"future_field": 1}).as_object().unwrap().clone(),
        },
        StreamEvent::TextDelta {
            block_index: 0,
            text: "x".into(),
            logprob: None,
        },
        StreamEvent::Citation {
            block_index: 0,
            title: None,
            url: None,
            span: Some((0, 1)),
            citation: connectllm_core::Citation::from_wire("anthropic", &citation),
        },
        // Another protocol's citation has no place on this wire.
        StreamEvent::Citation {
            block_index: 0,
            title: None,
            url: Some("https://x.test".into()),
            span: None,
            citation: Some(connectllm_core::Citation::new(
                "open_responses",
                "url_citation",
            )),
        },
        StreamEvent::BlockExtra {
            block_index: 1,
            extra: json!({"caller": {"type": "direct"}})
                .as_object()
                .unwrap()
                .clone(),
        },
        StreamEvent::ToolUseStart {
            block_index: 1,
            id: "toolu_1".into(),
            name: "run".into(),
            provider_item_id: None,
        },
        StreamEvent::ToolUseInputDelta {
            block_index: 1,
            partial_json: "{}".into(),
        },
        StreamEvent::ToolUseEnd { block_index: 1 },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::ToolCalls,
            usage: Usage::default(),
            meta: ResponseMeta::default(),
        },
    ];
    let frames = frames(IngressDialect::AnthropicMessages, &events);
    let starts: Vec<&Value> = frames
        .iter()
        .filter(|(name, _)| name.as_deref() == Some("content_block_start"))
        .map(|(_, v)| &v["content_block"])
        .collect();
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[0]["future_field"], 1);
    assert_eq!(starts[1]["caller"], json!({"type": "direct"}));
    let cited: Vec<&Value> = frames
        .iter()
        .filter(|(_, v)| v["delta"]["type"] == "citations_delta")
        .map(|(_, v)| &v["delta"]["citation"])
        .collect();
    assert_eq!(cited, [&citation]);
}

#[test]
fn anthropic_ingress_keeps_the_fields_of_documents_images_and_tool_results() {
    let search_result = json!({"type": "search_result", "source": "s", "title": "t",
        "content": [{"type": "text", "text": "x"}], "citations": {"enabled": true}});
    let parsed = anthropic_messages_value(&json!({
        "model": "m", "max_tokens": 10,
        "messages": [{"role": "user", "content": [
            {"type": "document", "title": "Spec", "context": "ch 1", "citations": {"enabled": true},
             "source": {"type": "url", "url": "https://example.com/a.pdf"}},
            {"type": "document", "title": "Custom",
             "source": {"type": "content", "content": [{"type": "text", "text": "hi"}]}},
            {"type": "tool_result", "tool_use_id": "t1", "future_field": 7,
             "content": [
                {"type": "document", "title": "Inner",
                 "source": {"type": "url", "url": "https://example.com/b.pdf"}},
                search_result,
                {"type": "tool_reference", "tool_name": "get_weather"}]}
        ]}]
    }))
    .unwrap();
    let blocks = &parsed.request.messages[0].content;
    let ContentBlock::Media { extra, .. } = &blocks[0] else {
        panic!("{:?}", blocks[0]);
    };
    assert_eq!(
        Value::Object(extra.clone()),
        json!({"title": "Spec", "context": "ch 1", "citations": {"enabled": true}})
    );
    // A source the IR cannot model keeps the whole block.
    assert!(matches!(&blocks[1], ContentBlock::Opaque { provider, item }
        if provider == "anthropic" && item["source"]["type"] == "content"));
    let ContentBlock::ToolResult { extra, content, .. } = &blocks[2] else {
        panic!("{:?}", blocks[2]);
    };
    assert_eq!(Value::Object(extra.clone()), json!({"future_field": 7}));
    assert!(matches!(&content[0], ToolResultContent::Media { extra, .. }
        if extra["title"] == "Inner"));
    assert!(matches!(&content[1], ToolResultContent::Opaque { item, .. }
        if item["type"] == "search_result"));
    assert!(matches!(&content[2], ToolResultContent::Opaque { item, .. }
        if item["tool_name"] == "get_weather"));
}

#[test]
fn anthropic_ingress_reads_tool_changes_and_deferred_tools() {
    let parsed = anthropic_messages_value(&json!({
        "model": "m", "max_tokens": 10,
        "tools": [
            {"name": "calc", "input_schema": {"type": "object"}},
            {"name": "search_tickets", "input_schema": {"type": "object"}, "defer_loading": true}
        ],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": [
                {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "search_tickets"}},
                {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                    "name": "get_weather", "description": "d",
                    "input_schema": {"type": "object"}, "defer_loading": true}}},
                {"type": "tool_addition", "tool": {"type": "tool_definition",
                    "definition": {"type": "mcp_toolset", "mcp_server_name": "calendar"}}},
                {"type": "tool_addition", "tool": {"type": "mcp_toolset_reference", "server_name": "calendar"}},
                {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "calc"}},
                {"type": "tool_removal", "tool": {"type": "mcp_tool_reference",
                    "server_name": "calendar", "name": "delete"}}
            ]}
        ]
    }))
    .unwrap();
    assert!(!parsed.request.tools[0].defer_loading);
    assert!(parsed.request.tools[1].defer_loading);
    let msg = &parsed.request.messages[1];
    assert_eq!(msg.role, Role::System);
    assert_eq!(msg.clear_at, Some(connectllm_core::ClearAt::Never));
    let c = &msg.content;
    assert!(matches!(&c[0], ContentBlock::ToolAddition {
        tool: ToolOffer::Reference { tool: ToolReference::Tool { name } } } if name == "search_tickets"));
    assert!(matches!(&c[1], ContentBlock::ToolAddition {
        tool: ToolOffer::Definition { definition } }
        if definition.name == "get_weather" && definition.defer_loading
            && definition.description.as_deref() == Some("d")));
    assert!(matches!(&c[2], ContentBlock::ToolAddition {
        tool: ToolOffer::Raw { definition } } if definition["type"] == "mcp_toolset"));
    assert!(matches!(
        &c[3],
        ContentBlock::ToolAddition {
            tool: ToolOffer::Reference {
                tool: ToolReference::McpToolset { .. }
            }
        }
    ));
    assert!(
        matches!(&c[4], ContentBlock::ToolRemoval { tool: ToolReference::Tool { name } }
        if name == "calc")
    );
    assert!(matches!(
        &c[5],
        ContentBlock::ToolRemoval {
            tool: ToolReference::McpTool { .. }
        }
    ));

    let bad = anthropic_messages_value(&json!({
        "model": "m", "max_tokens": 10,
        "messages": [{"role": "system", "content": [
            {"type": "tool_removal", "tool": {"type": "hologram"}}]}]
    }));
    assert!(bad.is_err());
}
