use crate::otel::build_otlp_genai_span_json;
use connectllm_core::{
    ChatResponse, FinishReason, Message, ResponseMeta, StreamEvent, WireProtocol,
};
use serde_json::json;

#[test]
fn gateway_dialect_parity_tools_stop_reasoning_and_sse_framing() {
    use crate::dialects::{
        IngressDialect, SseDialectRenderer, parse_anthropic_messages, parse_gemini_generate,
        parse_open_responses, parse_openai_chat, render_response,
    };
    use connectllm_core::{OpaqueToken, ToolChoice};

    // 1. OpenResponses tools, tool_choice, reasoning, and reasoning item
    let or_req = br#"{
        "model": "gpt-5.4-mini",
        "input": [
            {"type":"reasoning","encrypted_content":"enc_1","summary":[{"type":"summary_text","text":"sum"}]},
            {"role":"user","content":"hi"}
        ],
        "tools": [{"type":"function","name":"fn_a","parameters":{"type":"object"},"strict":true}],
        "tool_choice": {"type":"function","name":"fn_a"},
        "reasoning": {"effort":"high","summary":"auto"},
        "top_logprobs": 2
    }"#;
    let parsed_or = parse_open_responses(or_req).unwrap();
    assert_eq!(parsed_or.request.tools[0].name, "fn_a");
    assert_eq!(
        parsed_or.request.tool_choice,
        Some(ToolChoice::Named {
            name: "fn_a".into()
        })
    );
    assert!(parsed_or.request.logprobs.is_some());
    assert_eq!(
        parsed_or.request.messages[0].content[0],
        connectllm_core::ContentBlock::Reasoning({
            let mut block = connectllm_core::ReasoningBlock::default();
            block.summary = vec!["sum".into()];
            block.signature = Some(OpaqueToken::new("open_responses", "enc_1"));
            block
        })
    );

    // 2. OpenAI Chat stop + tool_choice + reasoning_effort
    let oai_req = br#"{
        "model": "gpt-5.4-mini",
        "messages": [{"role":"user","content":"hi"}],
        "stop": ["END"],
        "reasoning_effort": "medium",
        "tool_choice": "required"
    }"#;
    let parsed_oai = parse_openai_chat(oai_req).unwrap();
    assert_eq!(parsed_oai.request.stop_sequences, vec!["END"]);
    assert_eq!(parsed_oai.request.tool_choice, Some(ToolChoice::Required));

    // 3. Anthropic stop_sequences + output_config.format + Total Input round-trip
    let ant_req = br#"{
        "model": "claude-sonnet-4-6",
        "max_tokens": 100,
        "stop_sequences": ["STOP"],
        "output_config": {"format":{"type":"json_schema","name":"Out","schema":{"type":"object"}}},
        "messages": [{"role":"user","content":"go"}]
    }"#;
    let parsed_ant = parse_anthropic_messages(ant_req).unwrap();
    assert_eq!(parsed_ant.request.stop_sequences, vec!["STOP"]);
    assert!(parsed_ant.request.response_format.is_some());
    let u_ant = connectllm_engine::protocols::parse_usage(
        WireProtocol::AnthropicMessages,
        &json!({"usage":{"input_tokens":10,"cache_read_input_tokens":50,"cache_creation_input_tokens":20,"output_tokens":5}}),
    )
    .unwrap();
    assert_eq!(u_ant.input_tokens, 80);

    let rendered_ant = render_response(IngressDialect::AnthropicMessages, &{
        let mut resp = ChatResponse::new(Message::assistant("hi"), FinishReason::Stop);
        resp.usage = u_ant;
        resp.meta = {
            let mut meta = ResponseMeta::default();
            meta.resolved_model = "claude-sonnet-4-6".into();
            meta
        };
        resp
    });
    assert_eq!(rendered_ant["usage"]["input_tokens"], 10);

    // 4. Gemini functionResponse + tools + toolConfig
    let gem_req = br#"{
        "contents": [
            {"role":"user","parts":[{"functionResponse":{"name":"calc","response":{"v":2}}}]}
        ],
        "tools": [{"functionDeclarations":[{"name":"calc","parameters":{"type":"object"}}]}],
        "toolConfig": {"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["calc"]}},
        "generationConfig": {"stopSequences":["DONE"]}
    }"#;
    let parsed_gem = parse_gemini_generate("gemini-2.5-pro", false, gem_req).unwrap();
    assert_eq!(parsed_gem.request.tools[0].name, "calc");
    assert_eq!(parsed_gem.request.stop_sequences, vec!["DONE"]);
    assert_eq!(
        parsed_gem.request.tool_choice,
        Some(ToolChoice::Named {
            name: "calc".into()
        })
    );
    assert_eq!(
        parsed_gem.request.messages[0].role,
        connectllm_core::Role::Tool
    );

    // 5. OpenAI SSE uses 0-based tool index even when tool block_index > 0; Gemini SSE emits functionCall on ToolUseEnd
    let mut oai_sse = SseDialectRenderer::new(IngressDialect::OpenAiChat);
    let s1 = oai_sse.render(&StreamEvent::ToolUseStart {
        block_index: 2,
        id: "call_1".into(),
        name: "f".into(),
        provider_item_id: None,
    });
    assert!(s1[0].contains("\"index\":0"), "{}", s1[0]);

    let mut gem_sse = SseDialectRenderer::new(IngressDialect::GeminiGenerate);
    assert!(
        gem_sse
            .render(&StreamEvent::ToolUseStart {
                block_index: 1,
                id: "c1".into(),
                name: "f".into(),
                provider_item_id: None,
            })
            .is_empty()
    );
    assert!(
        gem_sse
            .render(&StreamEvent::ToolUseInputDelta {
                block_index: 1,
                partial_json: "{\"a\":1}".into(),
            })
            .is_empty()
    );
    let g_end = gem_sse.render(&StreamEvent::ToolUseEnd { block_index: 1 });
    assert_eq!(g_end.len(), 1);
    assert!(g_end[0].contains("functionCall"));
    assert!(g_end[0].contains("\"a\":1"));
}

#[test]
fn gateway_dialects_support_q4_2026_anthropic_adaptive_strict_and_gemini4() {
    use connectllm_core::{ReasoningEffort, ResponseFormat};

    let ant = crate::dialects::parse_anthropic_messages(
        &serde_json::to_vec(&json!({
            "model": "claude-sonnet-5-5",
            "thinking": { "type": "adaptive" },
            "output_config": {
                "effort": "xhigh",
                "format": {
                    "type": "json_schema",
                    "schema": { "type": "object", "properties": { "ok": { "type": "boolean" } } }
                }
            },
            "tools": [{
                "name": "search",
                "input_schema": { "type": "object" },
                "strict": true
            }],
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        ant.request.reasoning.as_ref().and_then(|r| r.effort),
        Some(ReasoningEffort::XHigh)
    );
    assert!(matches!(
        ant.request.response_format,
        Some(ResponseFormat::JsonSchema { .. })
    ));
    assert!(ant.request.tools[0].strict);

    let gem = crate::dialects::parse_gemini_generate(
        "gemini-4-carbon",
        false,
        &serde_json::to_vec(&json!({
            "generationConfig": {
                "thinkingConfig": { "thinkingLevel": "XHIGH", "includeThoughts": true },
                "responseJsonSchema": {
                    "type": "object",
                    "$defs": { "Item": { "type": "string" } }
                }
            },
            "contents": [{ "role": "user", "parts": [{ "text": "go" }] }]
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        gem.request.reasoning.as_ref().and_then(|r| r.effort),
        Some(ReasoningEffort::XHigh)
    );
    assert!(matches!(
        gem.request.response_format,
        Some(ResponseFormat::JsonSchema { .. })
    ));
}

/// Split out of `gateway_metrics_rerank_otlp_and_streaming_passthrough` when the OTLP span
/// builder and the dialect codecs became crate-private.
#[test]
fn gateway_otlp_span_and_gemini_dialect_keep_ids_and_usage() {
    // 1. OTLP span builder generates valid GenAI JSON span
    let span_entry = crate::AuditEntry {
        timestamp_ms: 1_700_000_000_000,
        request_id: "gw_1".into(),
        key_id: "dev".into(),
        usage_source: None,
        ingress_dialect: "anthropic_messages".into(),
        endpoint: "anthropic".into(),
        model: "claude-sonnet-4-6".into(),
        input_tokens: 17,
        output_tokens: 9,
        cached_input_tokens: 5,
        reasoning_tokens: 0,
        cost_microdollars: 150,
        latency_ms: 42,
        status: 200,
        zdr: true,
        passthrough: true,
    };
    let span = crate::otel::GenAiSpan {
        http_status: 200,
        operation: "chat",
        provider: "anthropic".into(),
        server_address: None,
        server_port: None,
        request_model: "claude-sonnet-4-6".into(),
        stream: false,
        response_model: Some("claude-sonnet-4-6-20260101".into()),
        response_id: None,
        finish_reasons: Vec::new(),
        error_type: None,
        cache_write_input_tokens: 2,
        trace: crate::otel::TraceContext::from_headers(&http::HeaderMap::new()),
    };
    let span_doc = build_otlp_genai_span_json(&span_entry, &span);
    let otlp_span = &span_doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
    assert_eq!(otlp_span["name"], "chat claude-sonnet-4-6");
    assert!(otlp_span.get("parentSpanId").is_none());
    assert!(span_doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"].is_array());

    // 2. Gemini gateway dialect preserves functionCall/functionResponse ids and Total Output Semantics
    let gem_payload = br#"{
        "contents": [
            {"role": "model", "parts": [{"functionCall": {"id": "fc_g1", "name": "lookup", "args": {"q": "rust"}}, "thoughtSignature": "tsig_g1"}]},
            {"role": "user", "parts": [{"functionResponse": {"id": "fc_g1", "name": "lookup", "response": {"ok": true}}}]}
        ]
    }"#;
    let parsed_gem =
        crate::dialects::parse_gemini_generate("gemini-2.5-pro", false, gem_payload).unwrap();
    // The signature becomes a signature-only reasoning block just before its call, the IR
    // the engine's Gemini codec puts back on the `functionCall` part.
    assert_eq!(parsed_gem.request.messages[0].content.len(), 2);
    if let connectllm_core::ContentBlock::Reasoning(rb) = &parsed_gem.request.messages[0].content[0]
    {
        assert!(rb.text.is_none());
        let sig = rb.signature.as_ref().expect("thought signature");
        assert_eq!(
            (sig.protocol.as_str(), sig.value.as_str()),
            ("gemini", "tsig_g1")
        );
    } else {
        panic!("expected the signature as a reasoning block");
    }
    if let connectllm_core::ContentBlock::ToolUse {
        id,
        provider_item_id,
        ..
    } = &parsed_gem.request.messages[0].content[1]
    {
        assert_eq!(id, "fc_g1");
        assert_eq!(provider_item_id.as_deref(), None);
    } else {
        panic!("expected ToolUse");
    }
    if let connectllm_core::ContentBlock::ToolResult { tool_use_id, .. } =
        &parsed_gem.request.messages[1].content[0]
    {
        assert_eq!(tool_use_id, "fc_g1");
    } else {
        panic!("expected ToolResult");
    }

    let extracted_gem = connectllm_engine::protocols::parse_usage(
        WireProtocol::GeminiGenerate,
        &json!({"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":30,"thoughtsTokenCount":50}}),
    )
    .unwrap();
    assert_eq!(extracted_gem.output_tokens, 80);
    assert_eq!(extracted_gem.reasoning_tokens, Some(50));

    let rendered_gem =
        crate::dialects::render_response(crate::dialects::IngressDialect::GeminiGenerate, &{
            let mut resp = ChatResponse::new(
                Message::new(
                    connectllm_core::Role::Assistant,
                    parsed_gem.request.messages[0].content.clone(),
                ),
                FinishReason::Stop,
            );
            resp.usage = extracted_gem;
            resp.meta = {
                let mut meta = ResponseMeta::default();
                meta.resolved_model = "gemini-2.5-pro".into();
                meta
            };
            resp
        });
    assert_eq!(
        rendered_gem["candidates"][0]["content"]["parts"][0]["functionCall"]["id"],
        "fc_g1"
    );
    assert_eq!(
        rendered_gem["candidates"][0]["content"]["parts"][0]["thoughtSignature"],
        "tsig_g1"
    );
    assert_eq!(
        rendered_gem["candidates"][0]["content"]["parts"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(rendered_gem["usageMetadata"]["candidatesTokenCount"], 30);
    assert_eq!(rendered_gem["usageMetadata"]["thoughtsTokenCount"], 50);
}

#[test]
fn audit_gemini_stream_usage_matches_unary() {
    use crate::dialects::{IngressDialect, SseDialectRenderer, render_response};
    let dialect = IngressDialect::GeminiGenerate;
    let mut response = ChatResponse::new(Message::assistant("ok"), FinishReason::Stop);
    response.usage.output_tokens = 10;
    response.usage.reasoning_tokens = Some(4);
    let unary = render_response(dialect, &response);
    let frames = SseDialectRenderer::new(dialect).render(&StreamEvent::MessageEnd {
        finish_reason: response.finish_reason,
        usage: response.usage,
        meta: response.meta,
    });
    let event: serde_json::Value =
        serde_json::from_str(frames[0].trim_start_matches("data:").trim()).unwrap();
    assert_eq!(event["usageMetadata"], unary["usageMetadata"]);
}

#[test]
fn audit_responses_length_is_not_completed() {
    use crate::dialects::{IngressDialect, SseDialectRenderer};
    let frames =
        SseDialectRenderer::new(IngressDialect::OpenResponses).render(&StreamEvent::MessageEnd {
            finish_reason: FinishReason::Length,
            usage: Default::default(),
            meta: Default::default(),
        });
    assert!(
        frames.iter().any(|s| s.contains("response.incomplete")),
        "{frames:?}"
    );
}

#[test]
fn audit_no_wrapping_token_limits() {
    let parsed = crate::dialects::parse_openai_chat(
        br#"{"model":"test","messages":[],"max_completion_tokens":4294967297}"#,
    );
    assert!(
        parsed.is_err(),
        "limit parsed as {:?}",
        parsed.unwrap().request.max_output_tokens
    );
}

#[test]
#[ignore = "local timing diagnostic"]
fn audit_rate_window_scaling() {
    for n in [2_000, 4_000, 8_000, 16_000] {
        let mut samples = Vec::new();
        for _ in 0..5 {
            let mut key = crate::VirtualKeyConfig::from_plaintext("test", "dummy");
            key.tpm_limit = Some(1_000_000);
            let keys = crate::VirtualKeyStore::new(vec![key.clone()]);
            let start = std::time::Instant::now();
            for _ in 0..n {
                let ticket = keys.check_and_record_rate(&key, 2).unwrap();
                keys.settle_tokens(&key.id, ticket, 1);
            }
            samples.push(start.elapsed());
        }
        samples.sort();
        eprintln!("{n} pairs median {:?}", samples[2]);
    }
}

#[test]
fn diligence_parallel_tool_deltas_keep_their_call() {
    use crate::dialects::{IngressDialect, SseDialectRenderer};
    let mut renderer = SseDialectRenderer::new(IngressDialect::AnthropicMessages);
    let start = |i| StreamEvent::ToolUseStart {
        block_index: i,
        id: format!("call_{i}"),
        name: format!("lookup_{i}"),
        provider_item_id: None,
    };
    let args = |i| StreamEvent::ToolUseInputDelta {
        block_index: i,
        partial_json: format!("{{\"lookup\":{i}}}"),
    };
    let events = [
        start(0),
        start(1),
        args(0),
        args(1),
        StreamEvent::ToolUseEnd { block_index: 0 },
        StreamEvent::ToolUseEnd { block_index: 1 },
        StreamEvent::MessageEnd {
            finish_reason: FinishReason::Stop,
            usage: Default::default(),
            meta: Default::default(),
        },
    ];
    let mut deltas = vec![];
    for event in events {
        for frame in renderer.render(&event) {
            for line in frame.lines().filter_map(|s| s.strip_prefix("data:")) {
                let obj: serde_json::Value = serde_json::from_str(line).unwrap();
                if let Some(text) = obj.pointer("/delta/partial_json").and_then(|v| v.as_str()) {
                    deltas.push((obj["index"].as_u64().unwrap(), text.to_owned()));
                }
            }
        }
    }
    assert_eq!(
        deltas,
        vec![(0, "{\"lookup\":0}".into()), (1, "{\"lookup\":1}".into())]
    );
}

#[test]
fn diligence_responses_compaction_round_trip() {
    use crate::dialects::{IngressDialect, open_responses_value, render_response};
    use connectllm_core::{ContentBlock, OpaqueToken, Role};
    let block = ContentBlock::Compaction {
        token: OpaqueToken::new("open_responses", "opaque").with_item_id("cmp_example"),
    };
    let response = ChatResponse::new(
        Message::new(Role::Assistant, vec![block.clone()]),
        FinishReason::Stop,
    );
    let out = render_response(IngressDialect::OpenResponses, &response);
    let next=open_responses_value(&json!({"model":"gpt-5.4-mini","input":[out["output"][0],{"role":"user","content":"next"}]})).unwrap();
    assert_eq!(next.request.messages[0].content, vec![block]);
}

#[test]
fn parallel_tools_finish_in_reverse_order_and_replay_by_id() {
    use crate::dialects::{IngressDialect, SseDialectRenderer, anthropic_messages_value};
    use connectllm_core::ContentBlock;
    let mut renderer = SseDialectRenderer::new(IngressDialect::AnthropicMessages);
    // Every stream opens with `message_start` and a `ping`; the tool frames come after.
    let start = renderer.render(&StreamEvent::MessageStart {
        endpoint: "e".into(),
        model: "m".into(),
        provider_request_id: None,
    });
    assert_eq!(start.len(), 2);
    assert!(start[0].starts_with("event: message_start\n"));
    assert!(start[1].starts_with("event: ping\n"));
    let mut blocks = Vec::new();
    for i in [9, 4] {
        assert!(
            renderer
                .render(&StreamEvent::ToolUseStart {
                    block_index: i,
                    id: format!("id{i}"),
                    name: format!("tool{i}"),
                    provider_item_id: None
                })
                .is_empty()
        );
        renderer.render(&StreamEvent::ToolUseInputDelta {
            block_index: i,
            partial_json: "{\"key\":".into(),
        });
    }
    for i in [4, 9] {
        renderer.render(&StreamEvent::ToolUseInputDelta {
            block_index: i,
            partial_json: format!("{i}}}"),
        });
        for frame in renderer.render(&StreamEvent::ToolUseEnd { block_index: i }) {
            let data = frame.lines().find_map(|l| l.strip_prefix("data:")).unwrap();
            let value: serde_json::Value = serde_json::from_str(data).unwrap();
            let index = value["index"].as_u64().unwrap() as usize;
            match value["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert_eq!(index, blocks.len());
                    blocks.push(value["content_block"].clone());
                }
                "content_block_delta" => {
                    blocks[index]["input"] =
                        serde_json::from_str(value["delta"]["partial_json"].as_str().unwrap())
                            .unwrap()
                }
                "content_block_stop" => assert_eq!(blocks.len(), index + 1),
                other => panic!("unexpected event {other}"),
            }
        }
    }
    let followup=anthropic_messages_value(&json!({"model":"m","messages":[{"role":"assistant","content":blocks},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"id9","content":"ok"},{"type":"tool_result","tool_use_id":"id4","content":"ok"}]}]})).unwrap();
    for (idx, i) in [9, 4].into_iter().enumerate() {
        assert_eq!(
            blocks[idx],
            json!({"type":"tool_use","id":format!("id{i}"),"name":format!("tool{i}"),"input":{"key":i}})
        );
        assert!(
            matches!(&followup.request.messages[0].content[idx], ContentBlock::ToolUse{id,name,input,..}
            if id==&format!("id{i}") && name==&format!("tool{i}") && input==&json!({"key":i}))
        );
    }
}

#[test]
fn impossible_tool_sequences_stop_translation() {
    use crate::dialects::{IngressDialect, SseDialectRenderer};
    for dialect in [
        IngressDialect::AnthropicMessages,
        IngressDialect::GeminiGenerate,
    ] {
        let mut renderer = SseDialectRenderer::new(dialect);
        let frame = renderer.render(&StreamEvent::ToolUseEnd { block_index: 7 });
        assert!(renderer.failed() && frame[0].contains("error"));
        assert!(
            renderer
                .render(&StreamEvent::MessageEnd {
                    finish_reason: FinishReason::Stop,
                    usage: Default::default(),
                    meta: Default::default()
                })
                .is_empty()
        );
        let mut renderer = SseDialectRenderer::new(dialect);
        for i in 0..129 {
            renderer.render(&StreamEvent::ToolUseStart {
                block_index: i,
                id: i.to_string(),
                name: "f".into(),
                provider_item_id: None,
            });
        }
        assert!(renderer.failed());
    }
}

#[test]
fn partial_usage_preserves_explicit_zero_in_either_direction() {
    use crate::metering::settled_usage;
    use connectllm_engine::protocols::parse_usage;
    for (fields, input, output, estimated) in [
        (json!({"prompt_tokens":0}), 0, 3, true),
        (json!({"completion_tokens":0}), 15, 0, true),
        (
            json!({"prompt_tokens":0,"completion_tokens":0}),
            0,
            0,
            false,
        ),
    ] {
        let parsed = parse_usage(WireProtocol::OpenAiChat, &json!({"usage":fields})).unwrap();
        let result = settled_usage(&parsed, true, false, 15, 11);
        assert_eq!(
            (result.input_tokens, result.output_tokens, result.estimated),
            (input, output, estimated)
        );
    }
}
